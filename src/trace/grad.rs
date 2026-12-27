use std::collections::{HashMap, HashSet};

use numina::DType;

use super::anomaly;
use super::apply::apply;
use super::error::{TraceError, TraceResult};
use super::flatten::{Shape, flat, rebuild};
use super::graph::{Node, Op, ValueId};
use super::record::{Pin, Recording, pin, pin_remat, recording, unrecorded, with_session};
use super::remat::{record_node, trace_closed};
use super::vjp::{sum_to_dims, vjp_rule};
use crate::tensor::{Tensor, TensorError};
use crate::tree::{self, Tree, from_leaves};

/// Outputs of a function together with gradients of its inputs.
type OutsAndGrads = (Vec<Tensor>, Vec<Tensor>);

pub(crate) fn is_float(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32 | DType::F64)
}

#[derive(Default)]
pub(crate) struct Tape {
    pub(crate) nodes: Vec<Node>,
    /// The value of each input and output of each node, `None` where the session let a
    /// cheap one go to be computed again.
    pub(crate) ins: Vec<Vec<Option<Tensor>>>,
    pub(crate) outs: Vec<Vec<Option<Tensor>>>,
    /// The dtype of each output of each node.
    pub(crate) out_dtypes: Vec<Vec<DType>>,
}

pub(crate) fn released() -> TraceError {
    TraceError::Tensor(TensorError::NotTraceable {
        op: "released value",
    })
}

/// The nodes the active session recorded from `start` on, under a [`Pin`] taken before,
/// with their values.
pub(crate) fn capture(start: usize) -> Tape {
    with_session(|session| {
        let nodes: Vec<Node> = session.graph.nodes[start..].to_vec();
        let values = |ids: &[ValueId]| ids.iter().map(|&id| session.tensor(id)).collect();
        let dtypes = |ids: &[ValueId]| ids.iter().map(|&id| session.graph.info(id).dtype).collect();
        Tape {
            ins: nodes.iter().map(|n| values(&n.inputs)).collect(),
            outs: nodes.iter().map(|n| values(&n.outputs)).collect(),
            out_dtypes: nodes.iter().map(|n| dtypes(&n.outputs)).collect(),
            nodes,
        }
    })
    .unwrap_or_default()
}

/// Every value of `values`, or [`released`] if one is missing.
pub(crate) fn all(values: &[Option<Tensor>]) -> TraceResult<Vec<Tensor>> {
    values
        .iter()
        .map(|t| t.clone().ok_or_else(released))
        .collect()
}

/// Value `id` of `tape`, kept or computed again from the node that made it, recorded as a
/// rematerialized node so it is not merged with the original.
fn value(
    tape: &Tape,
    producer: &HashMap<ValueId, (usize, usize)>,
    id: ValueId,
    kept: Option<&Tensor>,
) -> TraceResult<Tensor> {
    if let Some(t) = kept {
        return Ok(t.clone());
    }
    let &(at, slot) = producer.get(&id).ok_or_else(released)?;
    let node = &tape.nodes[at];
    if let Some(Some(t)) = tape.outs[at].get(slot) {
        return Ok(t.clone());
    }
    let ins = node
        .inputs
        .iter()
        .zip(&tape.ins[at])
        .map(|(&id, t)| value(tape, producer, id, t.as_ref()))
        .collect::<TraceResult<Vec<Tensor>>>()?;
    let op = node.op.clone();
    let run = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
        let refs: Vec<&Tensor> = v.iter().collect();
        apply(&op, &refs)
    };
    let (body, outs, captures) = trace_closed(run, &ins)?;
    let mut args = ins;
    args.extend(captures);
    let outs = record_node(Op::Remat(body), &args, outs)?;
    outs.into_iter().nth(slot).ok_or_else(released)
}

/// Session value of each tensor, `None` for tensors the active session never saw.
pub(crate) fn ids_of(ts: &[Tensor]) -> Vec<Option<ValueId>> {
    with_session(|s| ts.iter().map(|t| s.value_of(t)).collect())
        .unwrap_or_else(|| vec![None; ts.len()])
}

fn accumulate(grads: &mut HashMap<ValueId, Tensor>, id: ValueId, grad: Tensor) -> TraceResult<()> {
    let total = match grads.remove(&id) {
        Some(total) => total.add(&grad)?,
        None => grad,
    };
    grads.insert(id, total);
    Ok(())
}

/// Gradients of slices of one value along one axis, written into a single tensor when the
/// value's own gradient is needed rather than each scattered and summed.
struct Slices {
    axis: usize,
    dims: Vec<usize>,
    parts: Vec<Tensor>,
    ranges: Vec<(usize, usize)>,
}

/// Cotangents gathered during a reverse sweep.
#[derive(Default)]
struct Cotangents {
    dense: HashMap<ValueId, Tensor>,
    sliced: HashMap<ValueId, Slices>,
}

impl Cotangents {
    fn is_empty(&self) -> bool {
        self.dense.is_empty() && self.sliced.is_empty()
    }

    fn add(&mut self, id: ValueId, grad: Tensor) -> TraceResult<()> {
        accumulate(&mut self.dense, id, grad)
    }

    fn add_slice(
        &mut self,
        id: ValueId,
        dims: &[usize],
        axis: usize,
        range: (usize, usize),
        grad: Tensor,
    ) -> TraceResult<()> {
        if let Some(held) = self.sliced.get(&id)
            && held.axis != axis
            && let Some(dense) = self.flush(id)?
        {
            self.add(id, dense)?;
        }
        let held = self.sliced.entry(id).or_insert_with(|| Slices {
            axis,
            dims: dims.to_vec(),
            parts: Vec::new(),
            ranges: Vec::new(),
        });
        held.parts.push(grad);
        held.ranges.push(range);
        Ok(())
    }

    fn flush(&mut self, id: ValueId) -> TraceResult<Option<Tensor>> {
        let Some(held) = self.sliced.remove(&id) else {
            return Ok(None);
        };
        Ok(Some(Tensor::scatter_slices(
            &held.parts,
            &held.dims,
            held.axis,
            &held.ranges,
        )?))
    }

    fn take(&mut self, id: ValueId) -> TraceResult<Option<Tensor>> {
        let dense = self.dense.remove(&id);
        Ok(match (dense, self.flush(id)?) {
            (Some(dense), Some(sliced)) => Some(dense.add(&sliced)?),
            (dense, sliced) => dense.or(sliced),
        })
    }
}

/// Reverse sweep over the nodes recorded from `start`: cotangents of `wrt` given a
/// cotangent for each of `roots`, `None` where `wrt` does not reach a root.
fn backward(
    start: usize,
    roots: &[Tensor],
    seeds: &[Option<Tensor>],
    wrt: &[Tensor],
    pinned: Pin,
) -> TraceResult<Vec<Option<Tensor>>> {
    let mut tape = capture(start);
    drop(pinned);
    let wrt_ids = ids_of(wrt);
    let root_ids = ids_of(roots);
    let mut producer = HashMap::new();
    for (at, node) in tape.nodes.iter().enumerate() {
        for (slot, id) in node.outputs.iter().enumerate() {
            producer.insert(*id, (at, slot));
        }
    }

    let mut requires: HashSet<ValueId> = wrt_ids.iter().flatten().copied().collect();
    for (node, outs) in tape.nodes.iter().zip(&tape.out_dtypes) {
        if node.inputs.iter().any(|id| requires.contains(id)) {
            for (id, dtype) in node.outputs.iter().zip(outs) {
                if is_float(*dtype) {
                    requires.insert(*id);
                }
            }
        }
    }

    let mut grads = Cotangents::default();
    for (id, seed) in root_ids.iter().zip(seeds) {
        if let (Some(id), Some(seed)) = (id, seed)
            && requires.contains(id)
        {
            grads.add(*id, seed.clone())?;
        }
    }
    for at in (0..tape.nodes.len()).rev() {
        if grads.is_empty() {
            break;
        }
        let node = &tape.nodes[at];
        let gs = node
            .outputs
            .iter()
            .map(|id| grads.take(*id))
            .collect::<TraceResult<Vec<Option<Tensor>>>>()?;
        if gs.iter().all(Option::is_none) {
            continue;
        }
        if let (
            Op::Slice {
                axis,
                start,
                end,
                step: 1,
            },
            [id],
            [input],
            [Some(g)],
        ) = (
            &node.op,
            node.inputs.as_slice(),
            tape.ins[at].as_slice(),
            gs.as_slice(),
        ) {
            if requires.contains(id) {
                let input = value(&tape, &producer, *id, input.as_ref())?;
                grads.add_slice(*id, input.dims(), *axis, (*start, *end), g.clone())?;
            }
            continue;
        }
        let ins = node
            .inputs
            .iter()
            .zip(&tape.ins[at])
            .map(|(&id, t)| value(&tape, &producer, id, t.as_ref()))
            .collect::<TraceResult<Vec<Tensor>>>()?;
        let outs = node
            .outputs
            .iter()
            .zip(&tape.outs[at])
            .map(|(&id, t)| value(&tape, &producer, id, t.as_ref()))
            .collect::<TraceResult<Vec<Tensor>>>()?;
        tape.ins[at] = Vec::new();
        tape.outs[at] = Vec::new();
        let need: Vec<bool> = node.inputs.iter().map(|id| requires.contains(id)).collect();
        let input_grads = vjp_rule(&node.op, &ins, &outs, &gs, &need)?;
        for grad in input_grads.iter().flatten() {
            anomaly::check_grad(&node.op, grad)?;
        }
        for ((id, input), grad) in node.inputs.iter().zip(&ins).zip(input_grads) {
            let Some(grad) = grad.filter(|_| requires.contains(id)) else {
                continue;
            };
            grads.add(*id, sum_to_dims(&grad, input.dims())?)?;
        }
    }
    let mut done: HashMap<ValueId, Option<Tensor>> = HashMap::new();
    let mut found = Vec::with_capacity(wrt_ids.len());
    for id in wrt_ids {
        found.push(match id {
            Some(id) => match done.get(&id) {
                Some(grad) => grad.clone(),
                None => {
                    let grad = grads.take(id)?;
                    done.insert(id, grad.clone());
                    grad
                }
            },
            None => None,
        });
    }
    Ok(found)
}

/// Run `f` on `inputs` and pull the cotangents `seeds(outputs)` back to the inputs
/// marked in `wrt`.
///
/// Inside an active recording every primitive, forward and backward, lands in it, so
/// the result can be differentiated again; otherwise a private session holds the
/// forward pass and the results come back untagged.
pub(crate) fn pull<E: From<TraceError>>(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>, E>,
    inputs: &[Tensor],
    wrt: &[bool],
    seeds: impl FnOnce(&[Tensor]) -> TraceResult<Vec<Option<Tensor>>>,
) -> Result<(Vec<Tensor>, Vec<Option<Tensor>>), E> {
    let own = !recording();
    let (session, placeholders) = if own {
        let (session, placeholders) = Recording::begin(inputs);
        (Some(session), placeholders)
    } else {
        let placeholders = with_session(|s| s.adopt_distinct(inputs)).unwrap_or_default();
        (None, placeholders)
    };
    let start = with_session(|s| s.graph.nodes.len()).unwrap_or(0);
    let pinned = if own { pin() } else { pin_remat() };
    let outer = anomaly::take();
    let outs = f(&placeholders)?;
    let found = anomaly::take();
    anomaly::restore(outer);
    anomaly::forward_error(found)?;
    let seeds = seeds(&outs)?;
    let targets: Vec<Tensor> = placeholders
        .iter()
        .zip(wrt)
        .filter(|(_, wanted)| **wanted)
        .map(|(t, _)| t.clone())
        .collect();
    let sweep = || backward(start, &outs, &seeds, &targets, pinned);
    let found = if own { unrecorded(sweep) } else { sweep() };
    anomaly::restore(outer);
    let found = found?;
    let mut found = found.into_iter();
    let grads: Vec<Option<Tensor>> = wrt
        .iter()
        .map(|&wanted| if wanted { found.next().flatten() } else { None })
        .collect();
    let Some(session) = session else {
        return Ok((outs, grads));
    };
    session.finish(&[]);
    let outs = outs.iter().map(Tensor::detached).collect();
    let grads = grads.into_iter().map(|g| g.map(|g| g.detached())).collect();
    Ok((outs, grads))
}

fn check_float(argnum: usize, inputs: &[Tensor]) -> TraceResult<()> {
    let input = inputs.get(argnum).ok_or(TraceError::ArgNumOutOfRange {
        argnum,
        inputs: inputs.len(),
    })?;
    if !is_float(input.dtype()) {
        return Err(TraceError::NotFloat {
            argnum,
            dtype: input.dtype(),
        });
    }
    Ok(())
}

fn zeros_for(grad: Option<Tensor>, like: &Tensor) -> TraceResult<Tensor> {
    match grad {
        Some(grad) => Ok(grad),
        None => Ok(Tensor::zeros(like.dims(), like.dtype(), &like.device())?),
    }
}

fn scalar_seed(outs: &[Tensor]) -> TraceResult<Vec<Option<Tensor>>> {
    let root = outs.first().ok_or(TraceError::Arity {
        expected: 1,
        got: 0,
    })?;
    if root.numel() != 1 {
        return Err(TraceError::NotScalar {
            dims: root.dims().to_vec(),
        });
    }
    Ok(vec![Some(Tensor::ones(
        root.dims(),
        root.dtype(),
        &root.device(),
    )?)])
}

#[cfg(test)]
fn run<E: From<TraceError>>(
    f: &impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    argnums: &[usize],
    inputs: &[Tensor],
) -> Result<OutsAndGrads, E> {
    for &argnum in argnums {
        check_float(argnum, inputs)?;
    }
    let mut wrt = vec![false; inputs.len()];
    for &argnum in argnums {
        wrt[argnum] = true;
    }
    let (outs, grads) = pull(f, inputs, &wrt, scalar_seed)?;
    let grads = argnums
        .iter()
        .map(|&a| zeros_for(grads[a].clone(), &inputs[a]))
        .collect::<TraceResult<Vec<_>>>()?;
    Ok((outs, grads))
}

/// Function computing `f` and the gradient of the loss it returns, a one-element tensor,
/// with respect to every floating-point leaf of its first argument; the gradient tree
/// has the shape of that argument, with zeros for leaves that are not floating point.
/// The second argument is not differentiated.
///
/// Outside a transform the forward pass is recorded on a private tape and the backward
/// pass runs right away. Inside [`jit`](super::jit) or another transform the backward
/// ops are recorded too, so gradients nest: `grad(grad(f))` is the second derivative.
pub fn value_and_grad<P: Tree, A: Tree, E: From<TraceError>>(
    f: impl Fn(&P, &A) -> Result<Tensor, E>,
) -> impl Fn(&P, &A) -> Result<(Tensor, P), E> {
    let with_aux = value_and_grad_aux(move |params: &P, args: &A| Ok((f(params, args)?, ())));
    move |params, args| with_aux(params, args).map(|((loss, ()), grads)| (loss, grads))
}

/// Like [`value_and_grad`] returning only the gradient tree.
pub fn grad<P: Tree, A: Tree, E: From<TraceError>>(
    f: impl Fn(&P, &A) -> Result<Tensor, E>,
) -> impl Fn(&P, &A) -> Result<P, E> {
    let both = value_and_grad(f);
    move |params, args| both(params, args).map(|(_, grads)| grads)
}

/// Like [`value_and_grad`] for an `f` that also returns a tree of other results, such as
/// new running statistics, which come back beside the loss and are not differentiated.
pub fn value_and_grad_aux<P: Tree, A: Tree, X: Tree, E: From<TraceError>>(
    f: impl Fn(&P, &A) -> Result<(Tensor, X), E>,
) -> impl Fn(&P, &A) -> Result<((Tensor, X), P), E> {
    move |params, args| {
        let mut inputs = tree::leaves(params);
        let n = inputs.len();
        inputs.extend(tree::leaves(args));
        let wrt: Vec<bool> = inputs
            .iter()
            .enumerate()
            .map(|(i, t)| i < n && is_float(t.dtype()))
            .collect();
        let mut aux = None;
        let flat = |v: &[Tensor]| -> Result<Vec<Tensor>, E> {
            let p = from_leaves(params, v[..n].to_vec()).map_err(TraceError::from)?;
            let a = from_leaves(args, v[n..].to_vec()).map_err(TraceError::from)?;
            let (loss, extra) = f(&p, &a)?;
            let mut outs = vec![loss];
            outs.extend(tree::leaves(&extra));
            aux = Some(extra);
            Ok(outs)
        };
        let (mut outs, grads) = pull(flat, &inputs, &wrt, scalar_seed)?;
        let grads = grads
            .into_iter()
            .zip(&inputs)
            .take(n)
            .map(|(g, like)| zeros_for(g, like))
            .collect::<TraceResult<Vec<_>>>()?;
        let grads = from_leaves(params, grads).map_err(TraceError::from)?;
        let extra = outs.split_off(1);
        let aux = match aux {
            Some(aux) => from_leaves(&aux, extra).map_err(TraceError::from)?,
            None => {
                return Err(TraceError::Arity {
                    expected: 1,
                    got: 0,
                }
                .into());
            }
        };
        let loss = outs.remove(0);
        Ok(((loss, aux), grads))
    }
}

/// [`value_and_grad`] over a flat list: every output of `f` and the gradient of the first
/// with respect to each input at `argnums`.
#[cfg(test)]
pub(crate) fn flat_value_and_grad<E: From<TraceError>>(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    argnums: &[usize],
) -> impl Fn(&[Tensor]) -> Result<OutsAndGrads, E> {
    let argnums = argnums.to_vec();
    move |inputs| run(&f, &argnums, inputs)
}

/// Like [`flat_value_and_grad`] returning only the gradients.
#[cfg(test)]
pub(crate) fn flat_grad<E: From<TraceError>>(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    argnums: &[usize],
) -> impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E> {
    let argnums = argnums.to_vec();
    move |inputs| run(&f, &argnums, inputs).map(|(_, grads)| grads)
}

/// Output of `f` at `primals` and the vector-Jacobian product of `cotangents`, shaped
/// like the output, with `primals`; every leaf of `primals` must be floating point.
pub fn vjp<P: Tree, O: Tree, E: From<TraceError>>(
    f: impl FnOnce(&P) -> Result<O, E>,
    primals: &P,
    cotangents: &O,
) -> Result<(O, P), E> {
    let shape = Shape::new();
    let (outs, grads) = flat_vjp(
        flat(primals, &shape, f),
        &tree::leaves(primals),
        &tree::leaves(cotangents),
    )?;
    Ok((shape.rebuild(outs)?, rebuild(primals, &grads)?))
}

/// [`vjp`] over flat lists: one cotangent per output and one gradient per primal.
pub(crate) fn flat_vjp<E: From<TraceError>>(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>, E>,
    primals: &[Tensor],
    cotangents: &[Tensor],
) -> Result<OutsAndGrads, E> {
    for argnum in 0..primals.len() {
        check_float(argnum, primals)?;
    }
    let seed = |outs: &[Tensor]| -> TraceResult<Vec<Option<Tensor>>> {
        if outs.len() != cotangents.len() {
            return Err(TraceError::Arity {
                expected: outs.len(),
                got: cotangents.len(),
            });
        }
        for (index, (out, cot)) in outs.iter().zip(cotangents).enumerate() {
            if out.dims() != cot.dims() || out.dtype() != cot.dtype() {
                return Err(TraceError::InputMismatch {
                    index,
                    expected_dims: out.dims().to_vec(),
                    expected_dtype: out.dtype(),
                    got_dims: cot.dims().to_vec(),
                    got_dtype: cot.dtype(),
                });
            }
        }
        Ok(cotangents.iter().cloned().map(Some).collect())
    };
    let (outs, grads) = pull(f, primals, &vec![true; primals.len()], seed)?;
    let grads = grads
        .into_iter()
        .zip(primals)
        .map(|(g, p)| zeros_for(g, p))
        .collect::<TraceResult<Vec<_>>>()?;
    Ok((outs, grads))
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::autodiff::check::{Input, Op, gpu, grads, input, tensor, weighted};
    use crate::autodiff::{AutodiffError, AutodiffResult, Var};
    use crate::device::Device;
    use crate::tensor::{Conv2dSpec, Pool2dSpec};
    use crate::tensor::{TensorError, TensorResult};
    use crate::trace::Op as GraphOp;
    use crate::trace::check::assert_close;
    use crate::trace::trace;

    type Case = (
        &'static str,
        Box<dyn Fn(&[Var]) -> AutodiffResult<Var>>,
        Vec<Input>,
    );

    fn loss_fn(op: Op<'_>) -> impl Fn(&[Tensor]) -> TraceResult<Vec<Tensor>> + '_ {
        move |ts| {
            let vars: Vec<Var> = ts.iter().map(|t| Var::new(t.clone())).collect();
            let loss = weighted(op, &vars).map_err(|error| match error {
                AutodiffError::Tensor(error) => TraceError::Tensor(error),
                _ => TraceError::Tensor(TensorError::NotTraceable { op: "test" }),
            })?;
            Ok(vec![loss.value()])
        }
    }

    fn cases() -> Vec<Case> {
        let cpu = Device::cpu();
        let ids = Tensor::from_slice(&[2i32, 0, 0, 1, 1, 1], &[2, 3], &cpu).unwrap();
        let mask = tensor(&input(&[2, 3], 6, 0.0, 1.0), DType::F64, &cpu)
            .gt(&tensor(&input(&[1], 7, 0.5, 0.5), DType::F64, &cpu))
            .unwrap();
        let spec = Conv2dSpec {
            stride: [2, 1],
            padding: [1, 2],
            dilation: [1, 2],
            groups: 2,
        };
        let pool = Pool2dSpec {
            kernel: [3, 2],
            stride: [2, 1],
            padding: [1, 1],
            ..Pool2dSpec::new(1)
        };
        let ab = vec![input(&[2, 3], 1, -1.5, 1.5), input(&[3], 2, 0.5, 2.0)];
        let pos = vec![input(&[2, 4], 11, 0.3, 1.8)];
        let any = vec![input(&[2, 4], 12, -1.8, 1.8)];
        let cube = vec![input(&[2, 3, 4], 21, -2.0, 2.0)];
        let mm = vec![
            input(&[2, 3, 4], 43, -1.0, 1.0),
            input(&[4, 5], 46, -1.0, 1.0),
        ];
        let img = vec![input(&[2, 3, 7, 6], 130, -1.0, 1.0)];
        vec![
            (
                "arith",
                Box::new(|v| v[0].add(&v[1])?.mul(&v[1])?.sub(&v[0])?.div(&v[1])),
                ab.clone(),
            ),
            (
                "scalar",
                Box::new(|v| {
                    v[0].mul_scalar(3.0)?
                        .add_scalar(1.0)?
                        .sub_scalar(2.0)?
                        .div_scalar(4.0)
                }),
                ab[..1].to_vec(),
            ),
            (
                "pow",
                Box::new(|v| v[0].pow(&v[1])?.pow_scalar(1.5)),
                vec![input(&[2, 3], 4, 0.5, 2.0), input(&[3], 5, 0.5, 1.5)],
            ),
            (
                "extremum",
                Box::new(|v| {
                    v[0].maximum(&v[1])?
                        .minimum(&v[1])?
                        .maximum_scalar(0.2)?
                        .minimum_scalar(1.1)
                }),
                ab.clone(),
            ),
            (
                "where",
                {
                    let m = mask.clone();
                    Box::new(move |v| Var::select(&m, &v[0], &v[1]))
                },
                ab.clone(),
            ),
            ("unary_pos", Box::new(|v| v[0].exp()?.log()?.sqrt()), pos),
            (
                "unary_any",
                Box::new(|v| {
                    v[0].tanh()?
                        .sigmoid()?
                        .gelu()?
                        .silu()?
                        .relu()?
                        .add(&v[0].neg()?.abs()?)
                }),
                any,
            ),
            (
                "reduce",
                Box::new(|v| {
                    v[0].sum(&[0, 2], true)?
                        .add(&v[0].mean(&[1], true)?)?
                        .max(&[2], false)?
                        .min(&[0], false)
                }),
                cube.clone(),
            ),
            (
                "softmax",
                Box::new(|v| v[0].softmax(1)?.mul(&v[0].log_softmax(2)?)),
                cube.clone(),
            ),
            (
                "split",
                Box::new(|v| {
                    v[0].narrow(0, 1, 1)?
                        .exp()?
                        .add(&v[0].narrow(1, 1, 1)?.sigmoid()?)?
                        .add(&v[0].narrow(2, 1, 1)?.mul_scalar(3.0)?.tanh()?)
                }),
                cube.clone(),
            ),
            (
                "trig",
                Box::new(|v| {
                    v[0].sin()?
                        .add(&v[0].cos()?.mul_scalar(2.0)?)?
                        .clamp(-0.9, 1.2)
                }),
                cube.clone(),
            ),
            (
                "assemble",
                Box::new(|v| {
                    let parts = v[0].chunk(2, 2)?;
                    let joined = Var::cat(&[parts[1].clone(), parts[0].clone()], 2)?;
                    let stacked = Var::stack(&[joined.exp()?, v[0].tanh()?], 1)?;
                    stacked.tril(0)?.add(&stacked.triu(1)?.mul_scalar(0.5)?)
                }),
                cube.clone(),
            ),
            ("matmul", Box::new(|v| v[0].matmul(&v[1])), mm),
            (
                "linalg",
                Box::new(|v| {
                    let (q, r) = v[0].qr()?;
                    let (u, s, vh) = v[0].svd()?;
                    q.add(&u)?.mul(&s.unsqueeze(1)?)?.matmul(&r.add(&vh)?)
                }),
                vec![input(&[2, 4, 3], 93, -1.0, 1.0)],
            ),
            (
                "views",
                Box::new(|v| {
                    v[0].reshape(&[6, 4])?
                        .transpose(0, 1)?
                        .contiguous()?
                        .reshape(&[2, 3, 4])?
                        .permute(&[2, 0, 1])?
                        .slice(0, 3, 2, 2)?
                        .unsqueeze(1)?
                        .squeeze(1)?
                        .narrow(1, 2, 0)?
                        .unsqueeze(0)?
                        .broadcast_to(&[3, 2, 2, 2])
                }),
                cube.clone(),
            ),
            (
                "gather",
                {
                    let i = ids.clone();
                    Box::new(move |v| v[0].gather(&i, 1)?.exp())
                },
                vec![input(&[2, 4], 33, -1.0, 1.0)],
            ),
            (
                "conv",
                Box::new(move |v| v[0].conv2d(&v[1], &spec)),
                vec![
                    input(&[2, 4, 6, 5], 120, -1.0, 1.0),
                    input(&[4, 2, 2, 3], 121, -1.0, 1.0),
                ],
            ),
            (
                "pool",
                Box::new(move |v| {
                    v[0].max_pool2d(&pool)?
                        .avg_pool2d(&Pool2dSpec::new(1))?
                        .adaptive_avg_pool2d([2, 2])
                }),
                img,
            ),
        ]
    }

    fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
        assert_eq!(got.len(), want.len());
        for (e, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "{what} element {e}: {g} vs {w}"
            );
        }
    }

    fn host64(t: &Tensor) -> Vec<f64> {
        t.to(&Device::cpu())
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
    }

    #[test]
    fn grads_match_var_and_finite_differences() {
        let cpu = Device::cpu();
        for (name, op, inputs) in cases() {
            let f = loss_fn(op.as_ref());
            let tensors: Vec<Tensor> = inputs.iter().map(|i| tensor(i, DType::F64, &cpu)).collect();
            let argnums: Vec<usize> = (0..inputs.len()).collect();
            let (values, got) = flat_value_and_grad(&f, &argnums)(&tensors).unwrap();
            assert_eq!(values.len(), 1, "{name}");
            let want = grads(
                op.as_ref(),
                &inputs,
                DType::F64,
                &cpu,
                &vec![true; inputs.len()],
            );
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                close(
                    &host64(g),
                    w.as_ref().unwrap(),
                    1e-9,
                    &format!("{name} vs var, input {k}"),
                );
            }
            let eps = 1e-6;
            for (k, g) in got.iter().enumerate() {
                let analytic = host64(g);
                for e in 0..inputs[k].values.len() {
                    let at = |delta: f64| {
                        let mut shifted = inputs.to_vec();
                        shifted[k].values[e] += delta;
                        let ts: Vec<Tensor> = shifted
                            .iter()
                            .map(|i| tensor(i, DType::F64, &cpu))
                            .collect();
                        f(&ts).unwrap()[0].item::<f64>().unwrap()
                    };
                    let numeric = (at(eps) - at(-eps)) / (2.0 * eps);
                    assert!(
                        (numeric - analytic[e]).abs() <= 1e-4 * (1.0 + numeric.abs()),
                        "{name} input {k} element {e}: {} vs fd {numeric}",
                        analytic[e]
                    );
                }
            }
        }
    }

    #[test]
    fn recorded_gradient_graph_replays_and_runs_on_device() {
        let cpu = Device::cpu();
        let mut devices = vec![(cpu.clone(), 1e-9)];
        if let Some(device) = gpu() {
            devices.push((device, 1e-3));
        }
        for (device, tol) in devices {
            let dtype = if device.is_cpu() {
                DType::F64
            } else {
                DType::F32
            };
            for (name, op, inputs) in cases().into_iter().filter(|c| {
                matches!(
                    c.0,
                    "composite" | "matmul" | "softmax" | "unary_any" | "reduce" | "split"
                ) && (device.is_cpu() || c.0 != "composite")
            }) {
                let f = loss_fn(op.as_ref());
                let argnums: Vec<usize> = (0..inputs.len()).collect();
                let vg = |ts: &[Tensor]| -> TraceResult<Vec<Tensor>> {
                    let (mut values, grads) = flat_value_and_grad(&f, &argnums)(ts)?;
                    values.extend(grads);
                    Ok(values)
                };
                let make = |shift: f64| -> Vec<Tensor> {
                    inputs
                        .iter()
                        .map(|i| {
                            let mut i = i.clone();
                            i.values.iter_mut().for_each(|v| *v += shift);
                            tensor(&i, dtype, &device)
                        })
                        .collect()
                };
                let (graph, _) = trace(vg, &make(0.0)).unwrap();
                assert!(graph.nodes().len() > inputs.len() + 2, "{name}");
                if name == "split" {
                    let merged = graph.optimize().unwrap();
                    let joined = merged
                        .nodes()
                        .iter()
                        .any(|n| matches!(n.op, GraphOp::ScatterSlices { .. }));
                    assert!(joined, "narrow gradients are written into one buffer");
                    let fresh = make(0.05);
                    assert_close(
                        &merged.run(&fresh).unwrap(),
                        &graph.run(&fresh).unwrap(),
                        tol as f32,
                    );
                }
                let fresh = make(0.05);
                let replayed = graph.run(&fresh).unwrap();
                let direct = vg(&fresh).unwrap();
                assert_close(&replayed, &direct, tol as f32);
                let want = grads(
                    op.as_ref(),
                    &inputs
                        .iter()
                        .map(|i| {
                            let mut i = i.clone();
                            i.values.iter_mut().for_each(|v| *v += 0.05);
                            i
                        })
                        .collect::<Vec<_>>(),
                    DType::F64,
                    &cpu,
                    &vec![true; inputs.len()],
                );
                for (k, w) in want.iter().enumerate() {
                    close(
                        &host64(&replayed[1 + k]),
                        w.as_ref().unwrap(),
                        if device.is_cpu() { 1e-9 } else { 5e-3 },
                        name,
                    );
                }
            }
        }
    }

    #[test]
    fn grad_reports_misuse_and_zero_for_unused_inputs() {
        let cpu = Device::cpu();
        let x = tensor(&input(&[3], 1, -1.0, 1.0), DType::F32, &cpu);
        let y = tensor(&input(&[3], 2, -1.0, 1.0), DType::F32, &cpu);
        let f = |v: &[Tensor]| Ok(vec![v[0].mul(&v[0])?.sum(&[0], false)?]);
        let g = flat_grad(f, &[0, 1])(&[x.clone(), y.clone()]).unwrap();
        assert_close(&g[..1], &[x.mul_scalar(2.0).unwrap()], 1e-6);
        assert!(host64(&g[1]).iter().all(|&v| v == 0.0));
        let wide = |v: &[Tensor]| Ok(vec![v[0].exp()?]);
        assert!(matches!(
            flat_grad(wide, &[0])(from_ref(&x)),
            Err(TraceError::NotScalar { .. })
        ));
        assert!(matches!(
            flat_grad(f, &[2])(&[x.clone(), y.clone()]),
            Err(TraceError::ArgNumOutOfRange { .. })
        ));
        let gamma = Tensor::ones(&[3], DType::F32, &cpu).unwrap();
        let beta = Tensor::zeros(&[3], DType::F32, &cpu).unwrap();
        let stats = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let x = v[0].reshape(&[1, 3])?;
            let (_, mean, _) = x.layer_norm(&gamma, &beta, 1e-5)?;
            Ok(vec![mean.sum(&[0], false)?])
        };
        let spread = flat_grad(stats, &[0])(from_ref(&x)).unwrap();
        assert!(
            host64(&spread[0])
                .iter()
                .all(|v| (v - 1.0 / 3.0).abs() < 1e-6)
        );
        let ids = Tensor::from_slice(&[1i32, 2], &[2], &cpu).unwrap();
        let int = |v: &[Tensor]| Ok(vec![v[0].to_dtype(DType::F32)?.sum(&[0], false)?]);
        assert!(matches!(
            flat_grad(int, &[0])(&[ids]),
            Err(TraceError::NotFloat { argnum: 0, .. })
        ));
        let (_, values) = flat_value_and_grad(f, &[0])(&[x.clone(), y]).unwrap();
        assert_eq!(values.len(), 1);
    }

    use std::slice::from_ref;

    type Loss = Box<dyn Fn(&[Tensor]) -> TensorResult<Tensor>>;

    fn total(t: &Tensor) -> TensorResult<Tensor> {
        let axes: Vec<usize> = (0..t.rank()).collect();
        t.sum(&axes, false)
    }

    fn weigh(t: &Tensor, seed: u64) -> TensorResult<Tensor> {
        let w = tensor(&input(t.dims(), seed, -1.0, 1.0), DType::F64, &t.device());
        total(&t.to_dtype(DType::F64)?.mul(&w)?)
    }

    fn second_order_cases() -> Vec<(&'static str, Loss, Vec<Input>)> {
        let cpu = Device::cpu();
        let targets = Tensor::from_slice(&[1i32, 0, 3], &[3], &cpu).unwrap();
        let ids = Tensor::from_slice(&[2i32, 0, 1, 1, 3, 0], &[2, 3], &cpu).unwrap();
        let spec = Conv2dSpec {
            stride: [2, 1],
            padding: [1, 1],
            ..Conv2dSpec::default()
        };
        let mask = tensor(&input(&[3, 4], 90, -0.5, 0.5), DType::F64, &cpu);
        let qkv = vec![
            input(&[1, 2, 3, 4], 81, -1.0, 1.0),
            input(&[1, 2, 4, 4], 82, -1.0, 1.0),
            input(&[1, 2, 4, 4], 83, -1.0, 1.0),
        ];
        vec![
            (
                "elementwise",
                Box::new(|v| {
                    let h = v[0].tanh()?.mul(&v[1])?.add(&v[0].exp()?.mul(&v[0])?)?;
                    let h = h.div(&v[1].add_scalar(2.0)?)?.gelu()?.sigmoid()?.silu()?;
                    let r = v[1]
                        .sqrt()?
                        .log()?
                        .mul(&v[0].sin()?)?
                        .add(&v[0].pow(&v[1])?)?;
                    weigh(&h.add(&r.pow_scalar(2.0)?)?.sub(&v[0].cos()?)?, 1)
                }),
                vec![input(&[2, 3], 1, 0.2, 1.5), input(&[2, 3], 2, 0.5, 2.0)],
            ),
            (
                "matmul",
                Box::new(|v| weigh(&v[0].matmul(&v[1])?.tanh()?, 2)),
                vec![
                    input(&[2, 3, 4], 3, -1.0, 1.0),
                    input(&[4, 5], 4, -1.0, 1.0),
                ],
            ),
            (
                "softmax",
                Box::new(|v| {
                    let a = v[0].softmax(1)?.mul(&v[0])?;
                    weigh(&a.add(&v[0].log_softmax(2)?.exp()?.log_softmax(0)?)?, 3)
                }),
                vec![input(&[2, 3, 4], 5, -2.0, 2.0)],
            ),
            (
                "layer_norm",
                Box::new(|v| {
                    let (y, mean, rstd) = v[0].layer_norm(&v[1], &v[2], 1e-5)?;
                    let stats = weigh(&mean, 4)?.add(&weigh(&rstd, 5)?)?;
                    weigh(&y.mul(&y)?, 6)?.add(&stats)
                }),
                vec![
                    input(&[3, 5], 6, -2.0, 2.0),
                    input(&[5], 7, 0.5, 1.5),
                    input(&[5], 8, -0.5, 0.5),
                ],
            ),
            (
                "conv",
                Box::new(move |v| {
                    let y = v[0].conv2d(&v[1], &spec)?;
                    weigh(&y.mul(&y)?, 7)
                }),
                vec![
                    input(&[2, 2, 5, 4], 9, -1.0, 1.0),
                    input(&[3, 2, 2, 3], 10, -1.0, 1.0),
                ],
            ),
            (
                "attention",
                Box::new(move |v| {
                    let (out, lse) = v[0].attention(&v[1], &v[2], Some(&mask), true, 0.5)?;
                    weigh(&out.mul(&out)?, 8)?.add(&weigh(&lse, 9)?)
                }),
                qkv,
            ),
            (
                "cross_entropy",
                Box::new(move |v| {
                    let (loss, lse) = v[0].tanh()?.cross_entropy_rows(&targets)?;
                    weigh(&loss, 10)?.add(&weigh(&lse, 11)?)
                }),
                vec![input(&[3, 4], 12, -1.0, 1.0)],
            ),
            (
                "pool",
                Box::new(|v| {
                    let (top, _) = v[0].max_pool2d(&Pool2dSpec::new(2))?;
                    let avg = v[0]
                        .avg_pool2d(&Pool2dSpec::new(2))?
                        .adaptive_avg_pool2d([1, 2])?;
                    weigh(&top.mul(&top)?, 12)?.add(&weigh(&avg.exp()?, 13)?)
                }),
                vec![input(&[1, 2, 4, 4], 14, -1.0, 1.0)],
            ),
            (
                "assorted",
                Box::new(|v| {
                    let a = v[0].narrow(0, 2, 1)?.exp()?;
                    let b = v[0].narrow(2, 2, 1)?.mul(&v[0].narrow(1, 2, 1)?)?;
                    let joined =
                        Tensor::cat(&[a, b.transpose(0, 1)?.contiguous()?.transpose(0, 1)?], 0)?;
                    let picked = joined.gt(&v[1])?.select(&joined, &v[1].mul(&v[1])?)?;
                    let top = picked.max(&[1], true)?.add(&picked.min(&[0], true)?)?;
                    let mixed = v[0].matmul_bias(&v[2], &v[1].narrow(0, 1, 0)?.squeeze(0)?)?;
                    let tail = mixed.abs()?.add(&mixed.relu()?.maximum_scalar(0.1)?)?;
                    weigh(&top.mul(&top)?, 15)?.add(&weigh(&tail.mul(&mixed)?, 16)?)
                }),
                vec![
                    input(&[2, 4], 16, -1.0, 1.0),
                    input(&[4, 2], 17, -1.0, 1.0),
                    input(&[4, 2], 18, -1.0, 1.0),
                ],
            ),
            (
                "gather",
                Box::new(move |v| {
                    let picked = v[0].gather(&ids, 1)?;
                    weigh(&picked.mul(&picked)?.exp()?, 14)
                }),
                vec![input(&[2, 4], 15, -1.0, 1.0)],
            ),
            (
                "math_scan_sort",
                Box::new(|v| {
                    let smooth = v[0].erf()?.mul(&v[0].erfc()?)?.add(&v[0].gelu_erf()?)?;
                    let logs = v[1].log1p()?.mul(&v[0].expm1()?)?;
                    let angle = v[0].atan2(&v[1])?;
                    let (sorted, _) = v[0].mul(&v[1])?.sort(1, false)?;
                    let runs = v[1].cumprod(1)?.mul(&v[0].flip(&[1])?.cumsum(0)?)?;
                    let total = v[1].prod(&[1], true)?;
                    let h = smooth.add(&logs)?.add(&angle.mul(&angle)?)?;
                    let h = h.add(&sorted.mul(&sorted)?)?.add(&runs)?;
                    weigh(&h, 17)?.add(&weigh(&total.mul(&total)?, 18)?)
                }),
                vec![input(&[2, 4], 19, -1.0, 1.0), input(&[2, 4], 20, 0.5, 1.5)],
            ),
        ]
    }

    fn all_grads(f: &Loss, xs: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let argnums: Vec<usize> = (0..xs.len()).collect();
        flat_grad(|v: &[Tensor]| Ok::<_, TraceError>(vec![f(v)?]), &argnums)(xs)
    }

    #[test]
    fn second_derivatives_match_finite_differences_of_gradient() {
        let cpu = Device::cpu();
        for (name, f, inputs) in second_order_cases() {
            let xs: Vec<Tensor> = inputs.iter().map(|i| tensor(i, DType::F64, &cpu)).collect();
            let directions: Vec<Input> = inputs
                .iter()
                .enumerate()
                .map(|(k, i)| input(&i.dims, 500 + k as u64, -1.0, 1.0))
                .collect();
            let vs: Vec<Tensor> = directions
                .iter()
                .map(|d| tensor(d, DType::F64, &cpu))
                .collect();
            let argnums: Vec<usize> = (0..xs.len()).collect();
            let along = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
                let g = all_grads(&f, v)?;
                let mut sum = total(&g[0].mul(&vs[0])?)?;
                for (gk, vk) in g.iter().zip(&vs).skip(1) {
                    sum = sum.add(&total(&gk.mul(vk)?)?)?;
                }
                Ok(vec![sum])
            };
            let hvp = flat_grad(&along, &argnums)(&xs).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (graph, _) = trace(flat_grad(&along, &argnums), &xs).unwrap();
            assert_close(&graph.run(&xs).unwrap(), &hvp, 1e-9);
            let eps = 1e-4;
            let shifted = |sign: f64| -> Vec<Vec<f64>> {
                let moved: Vec<Tensor> = inputs
                    .iter()
                    .zip(&directions)
                    .map(|(i, d)| {
                        let mut i = i.clone();
                        for (x, dx) in i.values.iter_mut().zip(&d.values) {
                            *x += sign * eps * dx;
                        }
                        tensor(&i, DType::F64, &cpu)
                    })
                    .collect();
                all_grads(&f, &moved).unwrap().iter().map(host64).collect()
            };
            let (up, down) = (shifted(1.0), shifted(-1.0));
            for (k, h) in hvp.iter().enumerate() {
                let numeric: Vec<f64> = up[k]
                    .iter()
                    .zip(&down[k])
                    .map(|(a, b)| (a - b) / (2.0 * eps))
                    .collect();
                close(&host64(h), &numeric, 1e-4, &format!("{name} hvp input {k}"));
            }
        }
    }

    #[test]
    fn nested_gradients_reach_third_order() {
        let cpu = Device::cpu();
        let x = tensor(&input(&[4], 1, -2.0, 2.0), DType::F64, &cpu);
        let sin = |v: &[Tensor]| Ok::<_, TraceError>(vec![total(&v[0].sin()?)?]);
        let sum = |t: Tensor| -> TraceResult<Vec<Tensor>> { Ok(vec![total(&t)?]) };
        let d1 = |v: &[Tensor]| sum(flat_grad(sin, &[0])(v)?.remove(0));
        let d2 = |v: &[Tensor]| sum(flat_grad(d1, &[0])(v)?.remove(0));
        let d3 = flat_grad(d2, &[0])(from_ref(&x)).unwrap();
        let want: Vec<f64> = host64(&x).iter().map(|v| -v.cos()).collect();
        close(&host64(&d3[0]), &want, 1e-12, "third derivative of sin");
    }

    #[derive(Debug)]
    enum ModelError {
        Trace(TraceError),
        EmptyBatch,
    }

    impl From<TraceError> for ModelError {
        fn from(error: TraceError) -> Self {
            ModelError::Trace(error)
        }
    }

    impl From<TensorError> for ModelError {
        fn from(error: TensorError) -> Self {
            ModelError::Trace(error.into())
        }
    }

    #[test]
    fn transforms_carry_the_function_error_type() {
        use crate::trace::{flat_jit, flat_vmap};

        let cpu = Device::cpu();
        let x = tensor(&input(&[2, 3], 1, -1.0, 1.0), DType::F64, &cpu);
        let f = |v: &[Tensor]| -> Result<Vec<Tensor>, ModelError> {
            if v[0].dims()[0] == 0 {
                return Err(ModelError::EmptyBatch);
            }
            Ok(vec![v[0].mul(&v[0])?.sum(&[0, 1], false)?])
        };
        let g = flat_grad(f, &[0])(from_ref(&x)).unwrap();
        assert_close(&g, &[x.mul_scalar(2.0).unwrap()], 1e-12);
        let empty = Tensor::zeros(&[0, 3], DType::F64, &cpu).unwrap();
        assert!(matches!(
            flat_grad(f, &[0])(from_ref(&empty)),
            Err(ModelError::EmptyBatch)
        ));
        assert!(matches!(
            flat_jit(f).call(from_ref(&empty)),
            Err(ModelError::EmptyBatch)
        ));
        assert!(matches!(
            flat_vmap(f, &[Some(1)], &[0])(from_ref(&empty)),
            Err(ModelError::EmptyBatch)
        ));
        assert!(matches!(
            flat_grad(f, &[3])(from_ref(&x)),
            Err(ModelError::Trace(TraceError::ArgNumOutOfRange { .. }))
        ));
    }
}
