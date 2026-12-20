use std::collections::{HashMap, HashSet};

use numina::DType;

use super::error::{TraceError, TraceResult};
use super::graph::{Node, Op, ValueId};
use super::record::{Recording, tracing, unrecorded, with_session};
use crate::autodiff::rules::activation::unary_vjp;
use crate::autodiff::rules::conv::conv2d_vjp;
use crate::autodiff::rules::elementwise::{binary_scalar_vjp, binary_vjp, where_vjp};
use crate::autodiff::rules::linalg::matmul_vjp;
use crate::autodiff::rules::reduce::{reduce_vjp, softmax_vjp};
use crate::autodiff::rules::view::{gather_vjp, permute_vjp, reshape_vjp, slice_vjp};
use crate::autodiff::sum_to_dims;
use crate::tensor::{Tensor, TensorError, TensorResult};

fn is_float(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32 | DType::F64)
}

fn arg(items: &[Tensor], at: usize) -> TensorResult<&Tensor> {
    items
        .get(at)
        .ok_or(TensorError::NotDifferentiable { op: "graph node" })
}

/// Gradients of `node` with respect to each input given the gradient `g` of its first
/// output, using the rules that [`Var`](crate::autodiff::Var) records. `ins` and `outs`
/// are the forward values.
fn vjp(
    op: &Op,
    ins: &[Tensor],
    outs: &[Tensor],
    g: &Tensor,
    need: &[bool],
) -> TensorResult<Vec<Option<Tensor>>> {
    let need2 = |at: usize| {
        [
            need.get(at).copied().unwrap_or(false),
            need.get(at + 1).copied().unwrap_or(false),
        ]
    };
    let some = |t: TensorResult<Tensor>| t.map(|t| vec![Some(t)]);
    match op {
        Op::Input(_)
        | Op::Const(_)
        | Op::Compare(_)
        | Op::ArgReduce { .. }
        | Op::TargetWeights { .. } => Ok(vec![None; ins.len()]),
        Op::Binary(kind) => binary_vjp(
            *kind,
            arg(ins, 0)?,
            arg(ins, 1)?,
            arg(outs, 0)?,
            g,
            need2(0),
        ),
        Op::BinaryScalar(kind, s) => some(binary_scalar_vjp(*kind, arg(ins, 0)?, *s, g)),
        Op::Unary(kind) => some(unary_vjp(*kind, arg(ins, 0)?, arg(outs, 0)?, g)),
        Op::Where => {
            let mut grads = where_vjp(arg(ins, 0)?, g, need2(1))?.into_iter();
            Ok(vec![None, grads.next().flatten(), grads.next().flatten()])
        }
        Op::Reduce {
            kind,
            axes,
            keepdim,
        } => some(reduce_vjp(
            *kind,
            arg(ins, 0)?,
            arg(outs, 0)?,
            g,
            axes,
            *keepdim,
        )),
        Op::Softmax { axis, log } => some(softmax_vjp(arg(outs, 0)?, g, *axis, *log)),
        Op::Matmul => matmul_vjp(arg(ins, 0)?, arg(ins, 1)?, g, need2(0)),
        Op::MatmulBias => {
            let mut grads = matmul_vjp(arg(ins, 0)?, arg(ins, 1)?, g, need2(0))?;
            grads.push(Some(g.clone()));
            Ok(grads)
        }
        Op::Reshape(_) => some(reshape_vjp(g, arg(ins, 0)?.dims())),
        Op::Permute(perm) => some(permute_vjp(g, perm)),
        Op::Transpose(a, b) => some(g.transpose(*a, *b)),
        Op::Slice {
            axis,
            start,
            end,
            step,
        } => some(slice_vjp(
            g,
            arg(ins, 0)?.dims(),
            *axis,
            *start,
            *end,
            *step,
        )),
        Op::BroadcastTo(_) | Op::Contiguous | Op::Copy => Ok(vec![Some(g.clone())]),
        Op::Unsqueeze(axis) => some(g.squeeze(*axis)),
        Op::Squeeze(axis) => some(g.unsqueeze(*axis)),
        Op::ScatterSlice {
            axis,
            start,
            end,
            step,
            ..
        } => some(g.slice(*axis, *start, *end, *step)),
        Op::ScatterSlices { axis, ranges, .. } => ranges
            .iter()
            .map(|&(start, end)| g.slice(*axis, start, end, 1).map(Some))
            .collect(),
        Op::ToDType(_) => some(g.to_dtype(arg(ins, 0)?.dtype())),
        Op::ToDevice(_) => some(g.to(&arg(ins, 0)?.device())),
        Op::Gather(axis) => Ok(vec![
            Some(gather_vjp(g, *axis, arg(ins, 1)?, arg(ins, 0)?.dims())?),
            None,
        ]),
        Op::ScatterAdd { axis, .. } => Ok(vec![Some(g.gather(*axis, arg(ins, 1)?)?), None]),
        Op::Cat0 => {
            let mut at = 0;
            ins.iter()
                .map(|part| {
                    let rows = part.dims().first().copied().unwrap_or(0);
                    let piece = g.narrow(0, at, rows);
                    at += rows;
                    piece.map(Some)
                })
                .collect()
        }
        Op::LayerNorm { .. } => {
            let (dx, dgamma, dbeta) =
                arg(ins, 0)?.layer_norm_backward(g, arg(ins, 1)?, arg(outs, 1)?, arg(outs, 2)?)?;
            Ok(vec![Some(dx), Some(dgamma), Some(dbeta)])
        }
        Op::CrossEntropyRows => {
            let dx = arg(ins, 0)?.cross_entropy_backward(arg(ins, 1)?, arg(outs, 1)?, g)?;
            Ok(vec![Some(dx), None])
        }
        Op::Conv2d(spec) => conv2d_vjp(arg(ins, 0)?, arg(ins, 1)?, g, spec, need2(0)),
        Op::MaxPool2d(spec) => {
            some(g.max_pool2d_backward(arg(outs, 1)?, arg(ins, 0)?.dims(), spec))
        }
        Op::AvgPool2d(spec) => some(g.avg_pool2d_backward(arg(ins, 0)?.dims(), spec)),
        Op::AdaptiveAvgPool2d(_) => some(g.adaptive_avg_pool2d_backward(arg(ins, 0)?.dims())),
        _ => Err(TensorError::NotDifferentiable { op: op.name() }),
    }
}

#[derive(Default)]
struct Tape {
    nodes: Vec<Node>,
    ins: Vec<Vec<Tensor>>,
    outs: Vec<Vec<Tensor>>,
}

fn capture(start: usize) -> Option<Tape> {
    with_session(|session| {
        let nodes: Vec<Node> = session.graph.nodes[start..].to_vec();
        let ins = nodes
            .iter()
            .map(|n| n.inputs.iter().map(|&id| session.tensor(id)).collect())
            .collect();
        let outs = nodes
            .iter()
            .map(|n| n.outputs.iter().map(|&id| session.tensor(id)).collect())
            .collect();
        Tape { nodes, ins, outs }
    })
}

fn backward(start: usize, root: &Tensor, wrt: &[Tensor]) -> TraceResult<Vec<Tensor>> {
    let tape = capture(start).unwrap_or_default();
    let ids = |ts: &[&Tensor]| -> Vec<Option<ValueId>> {
        with_session(|s| ts.iter().map(|t| s.value_of(t)).collect()).unwrap_or_default()
    };
    let wrt_ids = ids(&wrt.iter().collect::<Vec<_>>());
    let root_id = ids(&[root])[0];

    let mut requires: HashSet<ValueId> = wrt_ids.iter().flatten().copied().collect();
    for (node, outs) in tape.nodes.iter().zip(&tape.outs) {
        if node.inputs.iter().any(|id| requires.contains(id)) {
            for (id, out) in node.outputs.iter().zip(outs) {
                if is_float(out.dtype()) {
                    requires.insert(*id);
                }
            }
        }
    }

    let mut grads: HashMap<ValueId, Tensor> = HashMap::new();
    if let Some(root_id) = root_id.filter(|id| requires.contains(id)) {
        let seed = Tensor::ones(root.dims(), root.dtype(), &root.device())?;
        grads.insert(root_id, seed);
        for ((node, ins), outs) in tape.nodes.iter().zip(&tape.ins).zip(&tape.outs).rev() {
            for id in node.outputs.iter().skip(1) {
                if grads.remove(id).is_some() {
                    return Err(TensorError::NotDifferentiable {
                        op: "secondary output",
                    }
                    .into());
                }
            }
            let Some(g) = node.outputs.first().and_then(|id| grads.remove(id)) else {
                continue;
            };
            let need: Vec<bool> = node.inputs.iter().map(|id| requires.contains(id)).collect();
            let input_grads = vjp(&node.op, ins, outs, &g, &need)?;
            for ((id, input), grad) in node.inputs.iter().zip(ins).zip(input_grads) {
                let Some(grad) = grad.filter(|_| requires.contains(id)) else {
                    continue;
                };
                let grad = sum_to_dims(&grad, input.dims())?;
                let total = match grads.remove(id) {
                    Some(total) => total.add(&grad)?,
                    None => grad,
                };
                grads.insert(*id, total);
            }
        }
    }
    wrt.iter()
        .zip(&wrt_ids)
        .map(|(t, id)| match id.and_then(|id| grads.get(&id)) {
            Some(grad) => Ok(grad.clone()),
            None => Ok(Tensor::zeros(t.dims(), t.dtype(), &t.device())?),
        })
        .collect()
}

fn run<F>(f: &F, argnums: &[usize], inputs: &[Tensor]) -> TraceResult<(Vec<Tensor>, Vec<Tensor>)>
where
    F: Fn(&[Tensor]) -> TraceResult<Vec<Tensor>>,
{
    for &argnum in argnums {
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
    }
    let own = !tracing();
    let (recording, placeholders) = if own {
        let (recording, placeholders) = Recording::begin(inputs);
        (Some(recording), placeholders)
    } else {
        let placeholders =
            with_session(|s| inputs.iter().map(|t| s.adopt(t)).collect()).unwrap_or_default();
        (None, placeholders)
    };
    let start = with_session(|s| s.graph.nodes.len()).unwrap_or(0);
    let result = (|| {
        let outs = f(&placeholders)?;
        let root = outs.first().ok_or(TraceError::Arity {
            expected: 1,
            got: 0,
        })?;
        if root.numel() != 1 {
            return Err(TraceError::NotScalar {
                dims: root.dims().to_vec(),
            });
        }
        let wrt: Vec<Tensor> = argnums.iter().map(|&a| placeholders[a].clone()).collect();
        let grads = if own {
            unrecorded(|| backward(start, root, &wrt))?
        } else {
            backward(start, root, &wrt)?
        };
        Ok((outs, grads))
    })();
    let (outs, grads) = result?;
    if let Some(recording) = recording {
        recording.finish(&[]);
    }
    if !own {
        return Ok((outs, grads));
    }
    let strip = |ts: Vec<Tensor>| ts.iter().map(Tensor::detached).collect();
    Ok((strip(outs), strip(grads)))
}

/// Function computing `f` and the gradient of its first output, which must have one
/// element, with respect to the inputs at `argnums`.
///
/// Returns every output of `f` and one gradient per argnum, each shaped like its input.
/// The backward pass uses the same rules as [`Var`](crate::autodiff::Var). Inside
/// [`trace`](super::trace) or a [`Jit`](super::Jit) the backward ops are recorded too.
pub fn value_and_grad(
    f: impl Fn(&[Tensor]) -> TraceResult<Vec<Tensor>>,
    argnums: &[usize],
) -> impl Fn(&[Tensor]) -> TraceResult<(Vec<Tensor>, Vec<Tensor>)> {
    let argnums = argnums.to_vec();
    move |inputs| run(&f, &argnums, inputs)
}

/// Like [`value_and_grad`] returning only the gradients.
pub fn grad(
    f: impl Fn(&[Tensor]) -> TraceResult<Vec<Tensor>>,
    argnums: &[usize],
) -> impl Fn(&[Tensor]) -> TraceResult<Vec<Tensor>> {
    let argnums = argnums.to_vec();
    move |inputs| run(&f, &argnums, inputs).map(|(_, grads)| grads)
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::autodiff::check::{Input, Op, gpu, grads, input, tensor, weighted};
    use crate::autodiff::{AutodiffResult, Var, functional};
    use crate::device::Device;
    use crate::tensor::{Conv2dSpec, Pool2dSpec};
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
            Ok(vec![weighted(op, &vars)?.value()])
        }
    }

    fn cases() -> Vec<Case> {
        let cpu = Device::cpu();
        let ids = Tensor::from_slice(&[2i32, 0, 0, 1, 1, 1], &[2, 3], &cpu).unwrap();
        let tokens = Tensor::from_slice(&[5i32, 0, 5, 2], &[2, 2], &cpu).unwrap();
        let targets = Tensor::from_slice(&[1i32, 0, 3, 3, 2, 1], &[2, 3], &cpu).unwrap();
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
                    Box::new(move |v| Var::where_(&m, &v[0], &v[1]))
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
                    v[0].narrow(1, 0, 1)?
                        .exp()?
                        .add(&v[0].narrow(1, 1, 1)?.sigmoid()?)?
                        .add(&v[0].narrow(1, 2, 1)?.mul_scalar(3.0)?.tanh()?)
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
                "views",
                Box::new(|v| {
                    v[0].reshape(&[6, 4])?
                        .transpose(0, 1)?
                        .contiguous()?
                        .reshape(&[2, 3, 4])?
                        .permute(&[2, 0, 1])?
                        .slice(2, 0, 3, 2)?
                        .unsqueeze(1)?
                        .squeeze(1)?
                        .narrow(0, 1, 2)?
                        .unsqueeze(0)?
                        .broadcast_to(&[3, 2, 2, 2])
                }),
                cube.clone(),
            ),
            (
                "gather",
                {
                    let i = ids.clone();
                    Box::new(move |v| v[0].gather(1, &i)?.exp())
                },
                vec![input(&[2, 4], 33, -1.0, 1.0)],
            ),
            (
                "composite",
                {
                    let (t, y) = (tokens.clone(), targets.clone());
                    Box::new(move |v| {
                        let x = functional::embedding(&v[0], &t)?.reshape(&[2, 2, 3])?;
                        let h = functional::layer_norm(&x, &v[1], &v[2], 1e-5)?;
                        let logits = functional::linear(&h, &v[3], Some(&v[4]))?;
                        let rows = logits.add(&Var::new(Tensor::zeros(
                            &[2, 2, 4],
                            DType::F64,
                            &Device::cpu(),
                        )?))?;
                        functional::cross_entropy(
                            &rows
                                .narrow(1, 0, 2)?
                                .broadcast_to(&[2, 2, 4])?
                                .reshape(&[2, 2, 4])?,
                            &y.narrow(1, 0, 2)?.contiguous()?,
                        )
                    })
                },
                vec![
                    input(&[6, 3], 67, -1.0, 1.0),
                    input(&[3], 62, 0.5, 1.5),
                    input(&[3], 63, -0.5, 0.5),
                    input(&[4, 3], 64, -1.0, 1.0),
                    input(&[4], 65, -1.0, 1.0),
                ],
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
            let (values, got) = value_and_grad(&f, &argnums)(&tensors).unwrap();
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
                let vg = |ts: &[Tensor]| {
                    let (mut values, grads) = value_and_grad(&f, &argnums)(ts)?;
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
        let g = grad(f, &[0, 1])(&[x.clone(), y.clone()]).unwrap();
        assert_close(&g[..1], &[x.mul_scalar(2.0).unwrap()], 1e-6);
        assert!(host64(&g[1]).iter().all(|&v| v == 0.0));
        let wide = |v: &[Tensor]| Ok(vec![v[0].exp()?]);
        assert!(matches!(
            grad(wide, &[0])(from_ref(&x)),
            Err(TraceError::NotScalar { .. })
        ));
        assert!(matches!(
            grad(f, &[2])(&[x.clone(), y.clone()]),
            Err(TraceError::ArgNumOutOfRange { .. })
        ));
        let gamma = Tensor::ones(&[3], DType::F32, &cpu).unwrap();
        let beta = Tensor::zeros(&[3], DType::F32, &cpu).unwrap();
        let stats = |v: &[Tensor]| {
            let x = v[0].reshape(&[1, 3])?;
            let (_, mean, _) = x.layer_norm(&gamma, &beta, 1e-5)?;
            Ok(vec![mean.sum(&[0], false)?])
        };
        assert!(matches!(
            grad(stats, &[0])(from_ref(&x)),
            Err(TraceError::Tensor(TensorError::NotDifferentiable { .. }))
        ));
        let ids = Tensor::from_slice(&[1i32, 2], &[2], &cpu).unwrap();
        let int = |v: &[Tensor]| Ok(vec![v[0].to_dtype(DType::F32)?.sum(&[0], false)?]);
        assert!(matches!(
            grad(int, &[0])(&[ids]),
            Err(TraceError::NotFloat { argnum: 0, .. })
        ));
        let (_, values) = value_and_grad(f, &[0])(&[x.clone(), y]).unwrap();
        assert_eq!(values.len(), 1);
    }

    use std::slice::from_ref;
}
