use std::cmp::Ordering;
use std::collections::HashMap;
use std::iter::once;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};

use super::apply::apply;
use super::error::{TraceError, TraceResult};
use super::flatten::{Shape, rebuild};
use super::graph::{Graph, Node, Op};
use super::interpret::trace;
use super::jit::{Signature, hollow, signature, statics_of};
use super::record::unrecorded;
use crate::tensor::{Tensor, TensorError, TensorResult};
use crate::tree::{self, Tree, from_leaves};

type Batched = (Tensor, bool);

fn bump(axes: &[usize]) -> Vec<usize> {
    axes.iter().map(|a| a + 1).collect()
}

fn with_batch(size: usize, dims: &[usize]) -> Vec<usize> {
    once(size).chain(dims.iter().copied()).collect()
}

/// Insert unit dimensions after the batch axis so per-example rank `rank` reaches `target`.
fn lift(t: &Batched, rank: usize, target: usize) -> TensorResult<Tensor> {
    let mut out = t.0.clone();
    if t.1 {
        for _ in rank..target {
            out = out.unsqueeze(1)?;
        }
    }
    Ok(out)
}

fn expand(t: &Batched, size: usize) -> TensorResult<Tensor> {
    if t.1 {
        return Ok(t.0.clone());
    }
    t.0.unsqueeze(0)?
        .broadcast_to(&with_batch(size, t.0.dims()))?
        .contiguous()
}

fn run(op: &Op, args: &[&Tensor]) -> TraceResult<Option<Vec<Batched>>> {
    Ok(Some(
        apply(op, args)?.into_iter().map(|t| (t, true)).collect(),
    ))
}

/// `op` acting on inputs that carry a leading batch axis of `size`.
fn shifted(op: &Op, size: usize) -> Option<Op> {
    Some(match op {
        Op::Reduce {
            kind,
            axes,
            keepdim,
        } => Op::Reduce {
            kind: *kind,
            axes: bump(axes),
            keepdim: *keepdim,
        },
        Op::ArgReduce { max, axis, keepdim } => Op::ArgReduce {
            max: *max,
            axis: axis + 1,
            keepdim: *keepdim,
        },
        Op::Softmax { axis, log } => Op::Softmax {
            axis: axis + 1,
            log: *log,
        },
        Op::Sort { axis, descending } => Op::Sort {
            axis: axis + 1,
            descending: *descending,
        },
        Op::Scan { kind, axis } => Op::Scan {
            kind: *kind,
            axis: axis + 1,
        },
        Op::SoftmaxBackward { axis, log } => Op::SoftmaxBackward {
            axis: axis + 1,
            log: *log,
        },
        Op::Reshape(dims) => Op::Reshape(with_batch(size, dims)),
        Op::BroadcastTo(dims) => Op::BroadcastTo(with_batch(size, dims)),
        Op::Permute(perm) => Op::Permute(once(0).chain(bump(perm)).collect()),
        Op::Transpose(a, b) => Op::Transpose(a + 1, b + 1),
        Op::Flip(axes) => Op::Flip(bump(axes)),
        Op::Slice {
            axis,
            start,
            end,
            step,
        } => Op::Slice {
            axis: axis + 1,
            start: *start,
            end: *end,
            step: *step,
        },
        Op::Unsqueeze(axis) => Op::Unsqueeze(axis + 1),
        Op::Squeeze(axis) => Op::Squeeze(axis + 1),
        Op::ScatterSlice {
            dims,
            axis,
            start,
            end,
            step,
        } => Op::ScatterSlice {
            dims: with_batch(size, dims),
            axis: axis + 1,
            start: *start,
            end: *end,
            step: *step,
        },
        Op::ScatterSlices { dims, axis, ranges } => Op::ScatterSlices {
            dims: with_batch(size, dims),
            axis: axis + 1,
            ranges: ranges.clone(),
        },
        Op::Gather(axis) => Op::Gather(axis + 1),
        Op::ScatterAdd { axis, dims } => Op::ScatterAdd {
            axis: axis + 1,
            dims: with_batch(size, dims),
        },
        Op::BinaryScalar(..)
        | Op::Unary(_)
        | Op::Math(_)
        | Op::Classify(_)
        | Op::ToDType(_)
        | Op::ToDevice(_)
        | Op::Contiguous
        | Op::Copy
        | Op::StopGradient => op.clone(),
        _ => return None,
    })
}

fn dims_of(graph: &Graph, ids: &[super::ValueId], at: usize) -> Vec<usize> {
    ids.get(at)
        .map_or_else(Vec::new, |&id| graph.info(id).dims.clone())
}

fn unflatten(
    outs: Vec<Tensor>,
    graph: &Graph,
    node: &Node,
    size: usize,
) -> TensorResult<Vec<Batched>> {
    outs.into_iter()
        .enumerate()
        .map(|(i, out)| {
            let dims = with_batch(size, &dims_of(graph, &node.outputs, i));
            Ok((out.reshape(&dims)?, true))
        })
        .collect()
}

/// Batched form of `node` over `args`, or `None` when it has no batching rule.
fn rule(
    graph: &Graph,
    node: &Node,
    args: &[Batched],
    size: usize,
) -> TraceResult<Option<Vec<Batched>>> {
    let rank = |i: usize| dims_of(graph, &node.inputs, i).len();
    let all = args.iter().all(|a| a.1);
    let first_batched = args.first().is_some_and(|a| a.1);
    let rest_shared = args.iter().skip(1).all(|a| !a.1);
    match &node.op {
        Op::Remat(body) => Ok(Some(batch_graph(&body.0, args, size)?)),
        Op::CustomVjp { forward: body, .. } | Op::CustomJvp { function: body, .. } => Ok(Some(
            batch_graph(&body.0, &args[..body.0.inputs.len()], size)?,
        )),
        Op::ScanLoop {
            body,
            carry,
            xs,
            length,
        } => {
            let (state, rest) = args.split_at(*carry);
            let (scanned, captures) = rest.split_at(*xs);
            let mut state = state.to_vec();
            let mut steps: Vec<Vec<Batched>> = Vec::with_capacity(*length);
            for at in 0..*length {
                let mut step = state.clone();
                for (x, batched) in scanned {
                    let axis = usize::from(*batched);
                    step.push((x.narrow(at, 1, axis)?.squeeze(axis)?, *batched));
                }
                step.extend_from_slice(captures);
                let mut outs = batch_graph(&body.0, &step, size)?;
                steps.push(outs.split_off(*carry));
                state = outs;
            }
            let count = steps.first().map_or(0, Vec::len);
            for k in 0..count {
                let batched = steps.iter().any(|s| s[k].1);
                let parts = steps
                    .iter()
                    .map(|s| {
                        let t = if batched {
                            expand(&s[k], size)?
                        } else {
                            s[k].0.clone()
                        };
                        t.unsqueeze(usize::from(batched))
                    })
                    .collect::<TensorResult<Vec<_>>>()?;
                state.push((Tensor::cat(&parts, usize::from(batched))?, batched));
            }
            Ok(Some(state))
        }
        Op::Cond { branches } => {
            let first = branches[0].0.inputs.len();
            let yes = batch_graph(&branches[0].0, &args[1..1 + first], size)?;
            let no = batch_graph(&branches[1].0, &args[1 + first..], size)?;
            let pred = &args[0];
            yes.iter()
                .zip(&no)
                .map(|(a, b)| -> TraceResult<Batched> {
                    let batched = pred.1 || a.1 || b.1;
                    let (a, b) = if batched {
                        (expand(a, size)?, expand(b, size)?)
                    } else {
                        (a.0.clone(), b.0.clone())
                    };
                    let mut dims = vec![1; a.rank()];
                    if pred.1 {
                        dims[0] = size;
                    }
                    let choice = if dims.is_empty() {
                        pred.0.reshape(&[])?
                    } else {
                        pred.0.reshape(&dims)?
                    };
                    Ok((choice.select(&a, &b)?, batched))
                })
                .collect::<TraceResult<Vec<_>>>()
                .map(Some)
        }
        Op::GeluBackward => {
            let (x, g) = (expand(&args[0], size)?, expand(&args[1], size)?);
            run(&node.op, &[&x, &g])
        }
        Op::Binary(_) | Op::Atan2 | Op::Compare(_) | Op::Where | Op::Matmul => {
            let target = (0..args.len()).map(rank).max().unwrap_or(0);
            let lifted = args
                .iter()
                .enumerate()
                .map(|(i, a)| lift(a, rank(i), target))
                .collect::<TensorResult<Vec<_>>>()?;
            let refs: Vec<&Tensor> = lifted.iter().collect();
            run(&node.op, &refs)
        }
        Op::Cholesky | Op::Slogdet | Op::Qr | Op::Eigh | Op::Svd if first_batched => {
            run(&node.op, &[&args[0].0])
        }
        Op::TriangularSolve { .. } | Op::Solve => {
            let (a, b) = (expand(&args[0], size)?, expand(&args[1], size)?);
            run(&node.op, &[&a, &b])
        }
        Op::BroadcastTo(dims) => {
            let lifted = lift(&args[0], rank(0), dims.len())?;
            run(&Op::BroadcastTo(with_batch(size, dims)), &[&lifted])
        }
        Op::Gather(_) | Op::ScatterAdd { .. } => {
            let Some(op) = shifted(&node.op, size) else {
                return Ok(None);
            };
            let (a, b) = (expand(&args[0], size)?, expand(&args[1], size)?);
            run(&op, &[&a, &b])
        }
        Op::SoftmaxBackward { .. } if all => match shifted(&node.op, size) {
            Some(op) => run(&op, &[&args[0].0, &args[1].0]),
            None => Ok(None),
        },
        Op::LayerNorm { .. } if first_batched && rest_shared => {
            let refs: Vec<&Tensor> = args.iter().map(|a| &a.0).collect();
            let outs = apply(&node.op, &refs)?;
            Ok(Some(unflatten(outs, graph, node, size)?))
        }
        Op::CrossEntropyRows | Op::CrossEntropyBackward if all => {
            let flat = args
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let mut dims = dims_of(graph, &node.inputs, i);
                    dims[0] *= size;
                    a.0.reshape(&dims)
                })
                .collect::<TensorResult<Vec<_>>>()?;
            let refs: Vec<&Tensor> = flat.iter().collect();
            Ok(Some(unflatten(apply(&node.op, &refs)?, graph, node, size)?))
        }
        Op::Conv2d(_)
        | Op::Unfold2d(_)
        | Op::Fold2d { .. }
        | Op::MaxPool2d(_)
        | Op::AvgPool2d(_)
        | Op::AdaptiveAvgPool2d(_)
            if first_batched && rest_shared =>
        {
            let mut dims = dims_of(graph, &node.inputs, 0);
            dims[0] *= size;
            let x = args[0].0.reshape(&dims)?;
            let mut refs: Vec<&Tensor> = vec![&x];
            refs.extend(args[1..].iter().map(|a| &a.0));
            Ok(Some(unflatten(apply(&node.op, &refs)?, graph, node, size)?))
        }
        op => match (shifted(op, size), args.first()) {
            (Some(op), Some(a)) if a.1 && args.len() == 1 => run(&op, &[&a.0]),
            _ => Ok(None),
        },
    }
}

static WARNED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Slow path: run `node` once per example and stack the results.
fn per_example(node: &Node, args: &[Batched], size: usize) -> TraceResult<Vec<Batched>> {
    let name = node.op.name();
    let mut warned = WARNED.lock().unwrap_or_else(PoisonError::into_inner);
    if !warned.contains(&name) {
        warned.push(name);
        log::warn!("vmap has no batching rule for {name}; it runs once per example");
    }
    drop(warned);
    let mut stacks: Vec<Vec<Tensor>> = Vec::new();
    for b in 0..size {
        let picked = args
            .iter()
            .map(|(t, batched)| {
                if *batched {
                    t.narrow(b, 1, 0)?.squeeze(0)
                } else {
                    Ok(t.clone())
                }
            })
            .collect::<TensorResult<Vec<_>>>()?;
        let refs: Vec<&Tensor> = picked.iter().collect();
        for (i, out) in apply(&node.op, &refs)?.into_iter().enumerate() {
            if stacks.len() <= i {
                stacks.push(Vec::with_capacity(size));
            }
            stacks[i].push(out.unsqueeze(0)?);
        }
    }
    stacks
        .iter()
        .map(|parts| Ok((Tensor::cat0(parts)?, true)))
        .collect()
}

fn dead() -> TensorError {
    TensorError::NotTraceable { op: "dead value" }
}

fn batch_graph(graph: &Graph, inputs: &[Batched], size: usize) -> TraceResult<Vec<Batched>> {
    let mut env: Vec<Option<Batched>> = vec![None; graph.values.len()];
    for node in &graph.nodes {
        let outs: Vec<Batched> = match &node.op {
            Op::Input(index) => vec![inputs.get(*index).cloned().ok_or(TraceError::Arity {
                expected: *index + 1,
                got: inputs.len(),
            })?],
            Op::Const(t) => vec![(t.clone(), false)],
            op => {
                let args = node
                    .inputs
                    .iter()
                    .map(|id| env[id.index()].clone().ok_or_else(dead))
                    .collect::<TensorResult<Vec<Batched>>>()?;
                if args.iter().any(|a| a.1) {
                    match rule(graph, node, &args, size)? {
                        Some(outs) => outs,
                        None => per_example(node, &args, size)?,
                    }
                } else {
                    let refs: Vec<&Tensor> = args.iter().map(|a| &a.0).collect();
                    apply(op, &refs)?.into_iter().map(|t| (t, false)).collect()
                }
            }
        };
        for (id, out) in node.outputs.iter().zip(outs) {
            env[id.index()] = Some(out);
        }
    }
    graph
        .outputs
        .iter()
        .map(|id| env[id.index()].clone().ok_or_else(|| dead().into()))
        .collect()
}

fn check_axis(axis: usize, rank: usize) -> TraceResult<()> {
    if axis >= rank {
        return Err(TraceError::AxisOutOfRange { axis, rank });
    }
    Ok(())
}

fn move_to_front(t: &Tensor, axis: usize) -> TraceResult<Tensor> {
    check_axis(axis, t.rank())?;
    if axis == 0 {
        return Ok(t.clone());
    }
    let perm: Vec<usize> = once(axis)
        .chain((0..t.rank()).filter(|&d| d != axis))
        .collect();
    Ok(t.permute(&perm)?)
}

fn move_from_front(t: &Tensor, axis: usize) -> TraceResult<Tensor> {
    check_axis(axis, t.rank())?;
    if axis == 0 {
        return Ok(t.clone());
    }
    let perm: Vec<usize> = (0..t.rank())
        .map(|j| match j.cmp(&axis) {
            Ordering::Equal => 0,
            Ordering::Less => j + 1,
            Ordering::Greater => j,
        })
        .collect();
    Ok(t.permute(&perm)?)
}

/// The batched form of one traced example signature: its graph, the shape of its
/// result and the batch axis of every output leaf.
struct Mapped<O> {
    graph: Graph,
    out: O,
    out_axes: Vec<usize>,
}

type Cache<O> = Mutex<HashMap<(u64, Signature), Arc<Mapped<O>>>>;

struct Vmapped<F, A, O, E> {
    f: F,
    cache: Cache<O>,
    types: PhantomData<fn(&A, &O, &E)>,
}

impl<F, A, O, E> Vmapped<F, A, O, E>
where
    F: Fn(&A) -> Result<O, E>,
    A: Tree,
    O: Tree,
    E: From<TraceError>,
{
    fn new(f: F) -> Self {
        Vmapped {
            f,
            cache: Mutex::new(HashMap::new()),
            types: PhantomData,
        }
    }

    fn mapped(
        &self,
        args: &A,
        examples: &[Tensor],
        out_axes: &dyn Fn(&O) -> Vec<usize>,
    ) -> Result<Arc<Mapped<O>>, E> {
        let key = (statics_of(args), signature(examples));
        let cached = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        if let Some(mapped) = cached {
            return Ok(mapped);
        }
        let shape = Shape::new();
        let (graph, _) = trace(
            |v: &[Tensor]| Ok::<_, E>(shape.keep((self.f)(&rebuild(args, v)?)?)),
            examples,
        )?;
        let out = hollow(&shape.take()?)?;
        let mapped = Mapped {
            graph,
            out_axes: out_axes(&out),
            out,
        };
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Arc::clone(cache.entry(key).or_insert(Arc::new(mapped))))
    }

    fn call(
        &self,
        args: &A,
        in_axes: &[Option<usize>],
        out_axes: &dyn Fn(&O) -> Vec<usize>,
    ) -> Result<O, E> {
        let (moved, size, examples) = split(&tree::leaves(args), in_axes)?;
        let mapped = self.mapped(args, &examples, out_axes)?;
        let outs = join(&mapped.graph, &mapped.out_axes, &moved, size)?;
        Ok(from_leaves(&mapped.out, outs).map_err(TraceError::from)?)
    }
}

fn split(
    inputs: &[Tensor],
    in_axes: &[Option<usize>],
) -> TraceResult<(Vec<Batched>, usize, Vec<Tensor>)> {
    if inputs.len() != in_axes.len() {
        return Err(TraceError::Arity {
            expected: in_axes.len(),
            got: inputs.len(),
        });
    }
    let mut size = None;
    let mut moved = Vec::with_capacity(inputs.len());
    for (t, axis) in inputs.iter().zip(in_axes) {
        let Some(axis) = *axis else {
            moved.push((t.clone(), false));
            continue;
        };
        let front = move_to_front(t, axis)?;
        let got = front.dims()[0];
        let expected = *size.get_or_insert(got);
        if expected != got {
            return Err(TraceError::BatchSize { expected, got });
        }
        moved.push((front, true));
    }
    let size = size.ok_or(TraceError::NoBatchedInput)?;
    let examples = unrecorded(|| {
        moved
            .iter()
            .map(|(t, batched)| {
                if *batched {
                    t.narrow(0, 1, 0)?.squeeze(0)
                } else {
                    Ok(t.clone())
                }
            })
            .collect::<TensorResult<Vec<_>>>()
    })?;
    Ok((moved, size, examples))
}

fn join(
    graph: &Graph,
    out_axes: &[usize],
    moved: &[Batched],
    size: usize,
) -> TraceResult<Vec<Tensor>> {
    if out_axes.len() != graph.outputs.len() {
        return Err(TraceError::OutputAxes {
            expected: graph.outputs.len(),
            got: out_axes.len(),
        });
    }
    batch_graph(graph, moved, size)?
        .into_iter()
        .zip(out_axes)
        .map(|((t, batched), &axis)| {
            if batched {
                return move_from_front(&t, axis);
            }
            check_axis(axis, t.rank() + 1)?;
            let mut dims = t.dims().to_vec();
            dims.insert(axis, size);
            Ok(t.unsqueeze(axis)?.broadcast_to(&dims)?.contiguous()?)
        })
        .collect()
}

/// Map `f`, written for one example, over a batch.
///
/// `in_axes` gets the index and name of each leaf of the argument, in the order
/// [`names`](crate::tree::names) lists them, and gives the axis that holds the batch,
/// or `None` to share that leaf between examples; a lone tensor's name is empty.
/// `out_axes` gives the batch axis of each leaf of the result the same way, so a flat
/// list can index a slice of axes: `|i, _| axes[i]`. `f` is traced once per example
/// signature and replayed with per-operation batching rules; operations without a rule
/// run once per example and are stacked, which is correct but slow.
pub fn vmap<A: Tree, O: Tree, E: From<TraceError>>(
    f: impl Fn(&A) -> Result<O, E>,
    in_axes: impl Fn(usize, &str) -> Option<usize>,
    out_axes: impl Fn(usize, &str) -> usize,
) -> impl Fn(&A) -> Result<O, E> {
    let mapped = Vmapped::new(f);
    let out_axes = move |out: &O| {
        let names = tree::names(out);
        names
            .iter()
            .enumerate()
            .map(|(i, n)| out_axes(i, n))
            .collect()
    };
    move |args| {
        let names = tree::names(args);
        let axes: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(i, n)| in_axes(i, n))
            .collect();
        mapped.call(args, &axes, &out_axes)
    }
}

/// [`vmap`] over a flat list, with one input axis per input and one output axis per
/// output.
pub(crate) fn flat_vmap<E: From<TraceError>>(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    in_axes: &[Option<usize>],
    out_axes: &[usize],
) -> impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E> {
    let mapped = Vmapped::new(move |v: &Vec<Tensor>| f(v));
    let (in_axes, out_axes) = (in_axes.to_vec(), out_axes.to_vec());
    move |inputs| mapped.call(&inputs.to_vec(), &in_axes, &|_| out_axes.clone())
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::*;
    use crate::device::Device;
    use crate::tensor::{Conv2dSpec, Pool2dSpec};
    use crate::trace::check::{assert_close, gpu, rand};
    use numina::DType;

    fn stacked(
        f: &dyn Fn(&[Tensor]) -> TraceResult<Vec<Tensor>>,
        inputs: &[Tensor],
        in_axes: &[Option<usize>],
    ) -> Vec<Tensor> {
        let size = inputs
            .iter()
            .zip(in_axes)
            .find_map(|(t, a)| (*a).map(|a| t.dims()[a]))
            .unwrap();
        let mut stacks: Vec<Vec<Tensor>> = Vec::new();
        for b in 0..size {
            let picked: Vec<Tensor> = inputs
                .iter()
                .zip(in_axes)
                .map(|(t, a)| match a {
                    Some(a) => t.narrow(b, 1, *a).unwrap().squeeze(*a).unwrap(),
                    None => t.clone(),
                })
                .collect();
            for (i, out) in f(&picked).unwrap().into_iter().enumerate() {
                if stacks.len() <= i {
                    stacks.push(Vec::new());
                }
                stacks[i].push(out.unsqueeze(0).unwrap());
            }
        }
        stacks.iter().map(|s| Tensor::cat0(s).unwrap()).collect()
    }

    fn rich(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let (x, w, bias, shared) = (&v[0], &v[1], &v[2], &v[3]);
        let h = x.matmul(w)?.add(bias)?.gelu()?;
        let soft = h.softmax(1)?;
        let mask = h.gt(&h.mean(&[1], true)?)?;
        let picked = mask.select(&h, &h.neg()?)?;
        let col = picked.sum(&[0], false)?.mul(shared)?;
        let index = Tensor::from_slice(&[1i32, 0, 2, 1], &[2, 2], &x.device())?;
        let gathered = soft.gather(&index, 1)?;
        let (y, _, _) = h.layer_norm(shared, &shared.neg()?, 1e-5)?;
        let flat = y.reshape(&[6])?.unsqueeze(0)?.broadcast_to(&[2, 6])?;
        let top = h.max(&[1], true)?.sub(&h.min(&[0], true)?)?.exp()?;
        Ok(vec![
            col,
            gathered.transpose(0, 1)?.contiguous()?,
            flat.mul_scalar(0.5)?.narrow(1, 3, 1)?,
            top.sum(&[0, 1], false)?,
            shared.mul_scalar(2.0)?,
        ])
    }

    #[test]
    fn vmap_equals_stacked_examples() {
        let cpu = Device::cpu();
        let in_axes = [Some(0), None, Some(1), None];
        let out_axes = [0, 2, 1, 0, 0];
        let mut devices = vec![(cpu.clone(), 0.0)];
        if let Some(device) = gpu() {
            devices.push((device, 2e-3));
        }
        for (device, tol) in devices {
            let inputs = vec![
                rand(&[4, 2, 3], 1, &device),
                rand(&[3, 3], 2, &device),
                rand(&[3, 4], 3, &device),
                rand(&[3], 4, &device),
            ];
            let want = stacked(&rich, &inputs, &in_axes);
            let got =
                vmap(|v: &Vec<Tensor>| rich(v), |i, _| in_axes[i], |_, _| 0)(&inputs).unwrap();
            assert_close(&got, &want, tol);
            let moved = vmap(
                |v: &Vec<Tensor>| rich(v),
                |i, _| in_axes[i],
                |i, _| out_axes[i],
            )(&inputs)
            .unwrap();
            assert_eq!(moved[1].dims(), [2, 2, 4]);
            assert_eq!(moved[2].dims(), [2, 4, 3]);
            assert_close(
                &[moved[1].permute(&[2, 0, 1]).unwrap()],
                &[want[1].clone()],
                tol,
            );
        }
    }

    #[test]
    fn vmap_falls_back_for_ops_without_rules() {
        let cpu = Device::cpu();
        let spec = Conv2dSpec::default();
        let f = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let conv = v[0].conv2d(&v[1], &spec)?;
            let (pooled, idx) = conv.max_pool2d(&Pool2dSpec::new(2))?;
            let back = pooled.max_pool2d_backward(&idx, conv.dims(), &Pool2dSpec::new(2))?;
            let weights = v[2].reshape(&[2, 3])?;
            let (loss, lse) = weights.cross_entropy_rows(&v[3])?;
            let dw = weights.cross_entropy_backward(&v[3], &lse, &loss)?;
            let joined = Tensor::cat0(&[dw.clone(), dw])?;
            let x2 = v[2].reshape(&[3, 2])?;
            let (y, mean, rstd) = x2.layer_norm(&v[4], &v[4], 1e-5)?;
            let (n, _, _) = x2.layer_norm_backward(&y, &v[4], &mean, &rstd)?;
            Ok(vec![back.add(&conv)?, loss, joined, n])
        };
        let inputs = vec![
            rand(&[3, 1, 2, 6, 6], 5, &cpu),
            rand(&[2, 2, 3, 3], 6, &cpu),
            rand(&[3, 6], 7, &cpu),
            Tensor::from_slice(&[0i32, 2], &[2], &cpu).unwrap(),
            rand(&[2], 8, &cpu),
        ];
        let in_axes = [Some(0), None, Some(0), None, None];
        let want = stacked(&f, &inputs, &in_axes);
        let got = vmap(|v: &Vec<Tensor>| f(v), |i, _| in_axes[i], |_, _| 0)(&inputs).unwrap();
        assert_close(&got, &want, 0.0);
    }

    #[test]
    fn vmap_rejects_bad_batches() {
        let cpu = Device::cpu();
        let f = |v: &[Tensor]| Ok(vec![v[0].exp()?]);
        let a = rand(&[3, 2], 1, &cpu);
        assert!(matches!(
            flat_vmap(f, &[None], &[0])(from_ref(&a)),
            Err(TraceError::NoBatchedInput)
        ));
        let g = |v: &[Tensor]| Ok(vec![v[0].add(&v[1])?]);
        assert!(matches!(
            flat_vmap(g, &[Some(0), Some(0)], &[0])(&[a.clone(), rand(&[4, 2], 2, &cpu)]),
            Err(TraceError::BatchSize { .. })
        ));
        assert!(matches!(
            flat_vmap(f, &[Some(2)], &[0])(from_ref(&a)),
            Err(TraceError::AxisOutOfRange { .. })
        ));
        assert!(matches!(
            flat_vmap(f, &[Some(0)], &[0, 0])(from_ref(&a)),
            Err(TraceError::OutputAxes { .. })
        ));
        assert!(matches!(
            flat_vmap(f, &[Some(0)], &[0])(&[]),
            Err(TraceError::Arity { .. })
        ));
        let traced = trace(flat_vmap(f, &[Some(0)], &[0]), from_ref(&a))
            .unwrap()
            .0;
        let fresh = rand(&[3, 2], 9, &cpu);
        assert_close(
            &traced.run(from_ref(&fresh)).unwrap(),
            &[fresh.exp().unwrap()],
            0.0,
        );
        assert_eq!(a.dtype(), DType::F32);
    }
}
