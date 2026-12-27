use std::collections::HashMap;
use std::marker::PhantomData;

use super::error::{TraceError, TraceResult};
use super::flatten::{Shape, flat, rebuild};
use super::grad::{all, capture, ids_of, is_float};
use super::graph::{Graph, ValueId};
use super::interpret::trace;
use super::jit::hollow;
use super::jvp::jvp_rule;
use super::record::{Pin, Recording, pin, recording, unrecorded, with_session};
use crate::tensor::Tensor;
use crate::tree::{self, Tree, from_leaves};

/// Outputs of a function together with their tangents.
type OutsAndTangents = (Vec<Tensor>, Vec<Tensor>);

/// Forward sweep over the nodes recorded from `start`: tangents of `outs` given a
/// tangent for each of `inputs`.
fn forward(
    start: usize,
    inputs: &[Tensor],
    tangents: &[Option<Tensor>],
    outs: &[Tensor],
    pinned: Pin,
) -> TraceResult<Vec<Option<Tensor>>> {
    let tape = capture(start);
    drop(pinned);
    let mut known: HashMap<ValueId, Tensor> = HashMap::new();
    for (id, t) in ids_of(inputs).into_iter().zip(tangents) {
        if let (Some(id), Some(t)) = (id, t) {
            let total = match known.remove(&id) {
                Some(total) => total.add(t)?,
                None => t.clone(),
            };
            known.insert(id, total);
        }
    }
    for ((node, ins), values) in tape.nodes.iter().zip(&tape.ins).zip(&tape.outs) {
        let ts: Vec<Option<Tensor>> = node
            .inputs
            .iter()
            .map(|id| known.get(id).cloned())
            .collect();
        if ts.iter().all(Option::is_none) {
            continue;
        }
        let (ins, values) = (all(ins)?, all(values)?);
        let found = jvp_rule(&node.op, &ins, &values, &ts)?;
        for ((id, value), t) in node.outputs.iter().zip(&values).zip(found) {
            let Some(t) = t.filter(|_| is_float(value.dtype())) else {
                continue;
            };
            let t = if t.dims() == value.dims() {
                t
            } else {
                t.broadcast_to(value.dims())?
            };
            known.insert(*id, t);
        }
    }
    Ok(ids_of(outs)
        .into_iter()
        .map(|id| id.and_then(|id| known.get(&id).cloned()))
        .collect())
}

/// Run `f` on `inputs` and push `tangents` forward to its outputs.
///
/// Like [`pull`](super::grad::pull), the tangent ops land in an active recording so
/// they can be differentiated again.
pub(crate) fn push<E: From<TraceError>>(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>, E>,
    inputs: &[Tensor],
    tangents: &[Option<Tensor>],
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
    let pinned = pin();
    let outs = f(&placeholders)?;
    let sweep = || forward(start, &placeholders, tangents, &outs, pinned);
    let found = if own { unrecorded(sweep)? } else { sweep()? };
    let Some(session) = session else {
        return Ok((outs, found));
    };
    session.finish(&[]);
    let outs = outs.iter().map(Tensor::detached).collect();
    let found = found.into_iter().map(|t| t.map(|t| t.detached())).collect();
    Ok((outs, found))
}

fn check_tangents(primals: &[Tensor], tangents: &[Tensor]) -> TraceResult<()> {
    if primals.len() != tangents.len() {
        return Err(TraceError::Arity {
            expected: primals.len(),
            got: tangents.len(),
        });
    }
    for (index, (p, t)) in primals.iter().zip(tangents).enumerate() {
        if !is_float(p.dtype()) {
            return Err(TraceError::NotFloat {
                argnum: index,
                dtype: p.dtype(),
            });
        }
        if p.dims() != t.dims() || p.dtype() != t.dtype() {
            return Err(TraceError::InputMismatch {
                index,
                expected_dims: p.dims().to_vec(),
                expected_dtype: p.dtype(),
                got_dims: t.dims().to_vec(),
                got_dtype: t.dtype(),
            });
        }
    }
    Ok(())
}

fn zeros_for(tangents: Vec<Option<Tensor>>, outs: &[Tensor]) -> TraceResult<Vec<Tensor>> {
    tangents
        .into_iter()
        .zip(outs)
        .map(|(t, out)| match t {
            Some(t) => Ok(t),
            None => Ok(Tensor::zeros(out.dims(), out.dtype(), &out.device())?),
        })
        .collect()
}

/// Output of `f` at `primals` and the Jacobian-vector product of `tangents`, shaped like
/// `primals`, giving a tangent shaped like the output.
///
/// Forward mode costs one pass whatever the number of outputs; it nests with
/// [`grad`](super::grad) and [`vmap`](super::vmap) in either order.
pub fn jvp<P: Tree, O: Tree, E: From<TraceError>>(
    f: impl FnOnce(&P) -> Result<O, E>,
    primals: &P,
    tangents: &P,
) -> Result<(O, O), E> {
    let shape = Shape::new();
    let (outs, found) = flat_jvp(
        flat(primals, &shape, f),
        &tree::leaves(primals),
        &tree::leaves(tangents),
    )?;
    Ok((shape.rebuild(outs)?, shape.rebuild(found)?))
}

/// [`jvp`] over flat lists: one tangent per primal and one per output.
pub(crate) fn flat_jvp<E: From<TraceError>>(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>, E>,
    primals: &[Tensor],
    tangents: &[Tensor],
) -> Result<OutsAndTangents, E> {
    check_tangents(primals, tangents)?;
    let given: Vec<Option<Tensor>> = tangents.iter().cloned().map(Some).collect();
    let (outs, found) = push(f, primals, &given)?;
    let found = zeros_for(found, &outs)?;
    Ok((outs, found))
}

/// The linear map `tangents -> J tangents` of a function at fixed primals, as a graph
/// with the primal work already done.
#[derive(Debug, Clone)]
pub struct Linearized<P, O> {
    graph: Graph,
    out: O,
    primals: PhantomData<fn(&P)>,
}

impl<P: Tree, O: Tree> Linearized<P, O> {
    /// The Jacobian-vector product with `tangents`, shaped like the primals.
    pub fn call(&self, tangents: &P) -> TraceResult<O> {
        let found = self.graph.run(&tree::leaves(tangents))?;
        Ok(from_leaves(&self.out, found)?)
    }

    /// The graph run by [`call`](Linearized::call).
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
}

/// Output of `f` at `primals` and its linearization there, which evaluates
/// Jacobian-vector products without repeating the primal computation.
pub fn linearize<P: Tree, O: Tree, E: From<TraceError>>(
    f: impl Fn(&P) -> Result<O, E>,
    primals: &P,
) -> Result<(O, Linearized<P, O>), E> {
    let shape = Shape::new();
    let flat_f =
        |v: &[Tensor]| -> Result<Vec<Tensor>, E> { Ok(shape.keep(f(&rebuild(primals, v)?)?)) };
    let (values, graph) = flat_linearize(flat_f, &tree::leaves(primals))?;
    let out = shape.rebuild(values)?;
    let linear = Linearized {
        graph,
        out: hollow(&out)?,
        primals: PhantomData,
    };
    Ok((out, linear))
}

/// [`linearize`] over a flat list: the outputs and the graph from tangents to tangents.
fn flat_linearize<E: From<TraceError>>(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    primals: &[Tensor],
) -> Result<(Vec<Tensor>, Graph), E> {
    let both = |tangents: &[Tensor]| -> Result<Vec<Tensor>, E> {
        let (mut outs, found) = flat_jvp(&f, primals, tangents)?;
        outs.extend(found);
        Ok(outs)
    };
    let (mut graph, mut values) = trace(both, primals)?;
    values.truncate(values.len() / 2);
    graph.outputs = graph.outputs.split_off(values.len());
    let graph = graph
        .fold_up_to(usize::MAX)?
        .eliminate_dead_code()
        .eliminate_common_subexpressions();
    Ok((values, graph))
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::autodiff::check::{Input, input, tensor};
    use crate::device::Device;
    use crate::tensor::{Conv2dSpec, Pool2dSpec, TensorResult, identity_like};
    use crate::trace::check::assert_close;
    use crate::trace::{flat_grad, grad, jacfwd, jacrev};

    type Map = Box<dyn Fn(&[Tensor]) -> TensorResult<Vec<Tensor>>>;

    fn host64(t: &Tensor) -> Vec<f64> {
        t.to_dtype(DType::F64).unwrap().to_vec::<f64>().unwrap()
    }

    fn cases() -> Vec<(&'static str, Map, Vec<Input>)> {
        let cpu = Device::cpu();
        let targets = Tensor::from_slice(&[1i32, 0, 3], &[3], &cpu).unwrap();
        let ids = Tensor::from_slice(&[2i32, 0, 1, 1, 3, 0], &[2, 3], &cpu).unwrap();
        let spec = Conv2dSpec {
            padding: [1, 0],
            ..Conv2dSpec::default()
        };
        let mask = tensor(&input(&[2, 3], 90, -0.5, 0.5), DType::F64, &cpu);
        vec![
            (
                "linalg",
                Box::new(|v| {
                    let eye = identity_like(&v[0])?;
                    let a = v[0]
                        .add(&v[0].transpose(1, 2)?)?
                        .add(&eye.mul_scalar(4.0)?)?;
                    let g = v[0].add(&eye.mul_scalar(3.0)?)?;
                    let l = a.cholesky()?;
                    let (sign, logabs) = g.slogdet()?;
                    let (w, vecs) = a.eigh()?;
                    Ok(vec![
                        l.triangular_solve(&v[1], true, false, false)?,
                        g.triangular_solve(&v[1], false, true, true)?,
                        g.solve(&v[1])?,
                        l,
                        sign,
                        logabs,
                        w,
                        vecs,
                    ])
                }),
                vec![
                    input(&[2, 3, 3], 91, -1.0, 1.0),
                    input(&[2, 3, 2], 92, -1.0, 1.0),
                ],
            ),
            (
                "elementwise",
                Box::new(|v| {
                    let h = v[0].tanh()?.mul(&v[1])?.div(&v[1].add_scalar(2.0)?)?;
                    let h = h
                        .gelu()?
                        .silu()?
                        .add(&v[0].pow(&v[1])?)?
                        .sub(&v[1].sqrt()?.log()?)?;
                    let top = h
                        .max(&[1], false)?
                        .add(&h.min(&[0], false)?.sum(&[0], true)?)?;
                    let picked = h.gt(&v[1])?.select(&h.exp()?, &v[1].sin()?)?;
                    Ok(vec![picked, top, h.maximum(&v[0])?.mul_scalar(3.0)?])
                }),
                vec![input(&[2, 3], 1, 0.2, 1.5), input(&[2, 3], 2, 0.5, 2.0)],
            ),
            (
                "linear",
                Box::new(|v| {
                    let y = v[0].matmul_bias(&v[1], &v[2])?;
                    let s = y.softmax(1)?.add(&y.log_softmax(0)?)?;
                    let parts = Tensor::cat(&[s.narrow(0, 1, 1)?, y.transpose(0, 1)?], 1)?;
                    Ok(vec![parts.reshape(&[12])?.mean(&[0], true)?, s])
                }),
                vec![
                    input(&[3, 2], 3, -1.0, 1.0),
                    input(&[2, 3], 4, -1.0, 1.0),
                    input(&[3], 5, -1.0, 1.0),
                ],
            ),
            (
                "norm_attention",
                Box::new(move |v| {
                    let (y, mean, rstd) = v[0].layer_norm(&v[1], &v[2], 1e-5)?;
                    let q = y.reshape(&[1, 1, 3, 4])?;
                    let (out, lse) =
                        q.attention(&q.mul_scalar(0.7)?, &q.exp()?, None, true, 0.5)?;
                    let (masked, _) =
                        q.narrow(0, 2, 2)?
                            .attention(&q, &q.tanh()?, Some(&mask), false, 0.3)?;
                    Ok(vec![out, lse, mean, rstd, masked])
                }),
                vec![
                    input(&[3, 4], 6, -2.0, 2.0),
                    input(&[4], 7, 0.5, 1.5),
                    input(&[4], 8, -0.5, 0.5),
                ],
            ),
            (
                "backward_ops",
                Box::new(move |v| {
                    let (x, g) = (&v[0], &v[1]);
                    let (_, mean, rstd) = x.layer_norm(&v[2], &v[2].neg()?, 1e-5)?;
                    let (dx, dgamma, dbeta) = x.layer_norm_backward(g, &v[2], &mean, &rstd)?;
                    let (loss, lse) = x.cross_entropy_rows(&targets)?;
                    let dlogits = x.cross_entropy_backward(&targets, &lse, &loss)?;
                    let soft = x.softmax(1)?.softmax_backward(g, 1, false)?;
                    let logsoft = x.log_softmax(0)?.softmax_backward(g, 0, true)?;
                    Ok(vec![
                        dx,
                        dgamma,
                        dbeta,
                        dlogits,
                        soft,
                        logsoft,
                        x.gelu_backward(g)?,
                    ])
                }),
                vec![
                    input(&[3, 4], 9, -1.0, 1.0),
                    input(&[3, 4], 10, -1.0, 1.0),
                    input(&[4], 11, 0.5, 1.5),
                ],
            ),
            (
                "attention_backward",
                Box::new(|v| {
                    let q = v[0].reshape(&[1, 1, 3, 2])?;
                    let k = v[1].reshape(&[1, 1, 3, 2])?;
                    let (out, lse) = q.attention(&k, &k, None, true, 0.8)?;
                    let (dq, dk, dv) =
                        q.attention_backward(&k, &k, None, [&out, &lse, &q], true, 0.8)?;
                    Ok(vec![dq, dk, dv])
                }),
                vec![input(&[3, 2], 12, -1.0, 1.0), input(&[3, 2], 13, -1.0, 1.0)],
            ),
            (
                "conv_pool",
                Box::new(move |v| {
                    let y = v[0].conv2d(&v[1], &spec)?;
                    let dx = y.conv2d_backward_input(&v[1], v[0].dims(), &spec)?;
                    let dw = y
                        .tanh()?
                        .conv2d_backward_weight(&v[0], v[1].dims(), &spec)?;
                    let pool = Pool2dSpec::new(2);
                    let (top, arg) = v[0].max_pool2d(&pool)?;
                    let spread = top.max_pool2d_backward(&arg, v[0].dims(), &pool)?;
                    let avg = v[0].avg_pool2d(&pool)?;
                    let back = avg.avg_pool2d_backward(v[0].dims(), &pool)?;
                    let ad = v[0].adaptive_avg_pool2d([1, 2])?;
                    let adb = ad.adaptive_avg_pool2d_backward(v[0].dims())?;
                    Ok(vec![dx, dw, spread, back.add(&adb)?])
                }),
                vec![
                    input(&[1, 2, 4, 4], 14, -1.0, 1.0),
                    input(&[2, 2, 3, 2], 15, -1.0, 1.0),
                ],
            ),
            (
                "gather",
                Box::new(move |v| {
                    let picked = v[0].gather(&ids, 1)?.exp()?;
                    Ok(vec![picked.scatter_add(&ids, &[2, 4], 1)?])
                }),
                vec![input(&[2, 4], 16, -1.0, 1.0)],
            ),
            (
                "math_scan_sort",
                Box::new(|v| {
                    let smooth = v[0].erf()?.add(&v[0].erfc()?.mul(&v[0].gelu_erf()?)?)?;
                    let logs = v[0].abs()?.log1p()?.add(&v[0].expm1()?)?;
                    let angle = v[0].atan2(&v[1])?.add(&v[0].floor()?.mul(&v[0].sign()?)?)?;
                    let (sorted, _) = v[0].sort(1, true)?;
                    let runs = v[1].cumprod(1)?.add(&v[0].flip(&[1])?.cumsum(0)?)?;
                    Ok(vec![
                        smooth,
                        logs,
                        angle,
                        sorted,
                        runs,
                        v[1].prod(&[0, 1], false)?,
                    ])
                }),
                vec![input(&[2, 4], 17, -1.0, 1.0), input(&[2, 4], 18, 0.5, 1.5)],
            ),
        ]
    }

    fn all_close(got: &[Tensor], want: &[Tensor], tol: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            close(&host64(g), &host64(w), tol, &format!("{what} {k}"));
        }
    }

    fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (e, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "{what} element {e}: {g} vs {w}"
            );
        }
    }

    #[test]
    fn tangents_match_finite_differences_and_reverse_mode() {
        let cpu = Device::cpu();
        for (name, f, inputs) in cases() {
            let f = |v: &Vec<Tensor>| -> TraceResult<Vec<Tensor>> { Ok(f(v)?) };
            let xs: Vec<Tensor> = inputs.iter().map(|i| tensor(i, DType::F64, &cpu)).collect();
            let dirs: Vec<Input> = inputs
                .iter()
                .enumerate()
                .map(|(k, i)| input(&i.dims, 700 + k as u64, -1.0, 1.0))
                .collect();
            let ts: Vec<Tensor> = dirs.iter().map(|d| tensor(d, DType::F64, &cpu)).collect();
            let (outs, tangents) = jvp(f, &xs, &ts).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_close(&outs, &f(&xs).unwrap(), 0.0);
            let eps = 1e-3;
            let at = |sign: f64| -> Vec<Tensor> {
                let moved: Vec<Tensor> = inputs
                    .iter()
                    .zip(&dirs)
                    .map(|(i, d)| {
                        let mut i = i.clone();
                        for (x, dx) in i.values.iter_mut().zip(&d.values) {
                            *x += sign * eps * dx;
                        }
                        tensor(&i, DType::F64, &cpu)
                    })
                    .collect();
                f(&moved).unwrap()
            };
            let (up, down) = (at(1.0), at(-1.0));
            for (k, t) in tangents.iter().enumerate() {
                let numeric: Vec<f64> = host64(&up[k])
                    .iter()
                    .zip(host64(&down[k]))
                    .map(|(a, b)| (a - b) / (2.0 * eps))
                    .collect();
                let tol = if up[k].dtype() == DType::F32 {
                    1e-3
                } else {
                    2e-4
                };
                close(&host64(t), &numeric, tol, &format!("{name} tangent {k}"));
            }
            let (_, linear) = linearize(f, &xs).unwrap();
            all_close(
                &linear.call(&ts).unwrap(),
                &tangents,
                1e-9,
                &format!("{name} linearized"),
            );
            let (graph, _) = trace(
                |v: &[Tensor]| Ok::<_, TraceError>(jvp(f, &xs, &v.to_vec())?.1),
                &ts,
            )
            .unwrap();
            all_close(&graph.run(&ts).unwrap(), &tangents, 1e-9, name);
            for argnum in 0..xs.len() {
                let at = |x: &Tensor, (): &()| {
                    let mut moved = xs.clone();
                    moved[argnum] = x.clone();
                    f(&moved)
                };
                let forward = jacfwd(at)(&xs[argnum], &()).unwrap();
                let reverse = jacrev(at)(&xs[argnum], &()).unwrap();
                all_close(
                    &forward,
                    &reverse,
                    1e-6,
                    &format!("{name} jacobians {argnum}"),
                );
                for (j, out) in forward.iter().zip(&outs) {
                    let mut dims = out.dims().to_vec();
                    dims.extend_from_slice(xs[argnum].dims());
                    assert_eq!(j.dims(), dims.as_slice(), "{name}");
                }
            }
        }
    }

    #[test]
    fn forward_over_reverse_matches_reverse_over_reverse() {
        let cpu = Device::cpu();
        let x = tensor(&input(&[2, 3], 1, -1.0, 1.0), DType::F64, &cpu);
        let w = tensor(&input(&[3, 3], 2, -1.0, 1.0), DType::F64, &cpu);
        let v = tensor(&input(&[2, 3], 3, -1.0, 1.0), DType::F64, &cpu);
        let tree_loss = |x: &Tensor, (): &()| -> TraceResult<Tensor> {
            let h = x.matmul(&w)?.tanh()?.softmax(1)?;
            Ok(h.mul(&h)?.sum(&[0, 1], false)?)
        };
        let loss =
            |xs: &[Tensor]| -> TraceResult<Vec<Tensor>> { Ok(vec![tree_loss(&xs[0], &())?]) };
        let (_, hvp) = jvp(|x: &Tensor| grad(tree_loss)(x, &()), &x, &v).unwrap();
        let hvp = [hvp];
        let along = |xs: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let g = flat_grad(loss, &[0])(xs)?;
            Ok(vec![g[0].mul(&v)?.sum(&[0, 1], false)?])
        };
        let want = flat_grad(along, &[0])(from_ref(&x)).unwrap();
        assert_close(&hvp, &want, 1e-12);
        let hessian = jacfwd(grad(tree_loss))(&x, &()).unwrap();
        assert_eq!(hessian[0].dims(), &[2, 3, 2, 3]);
        let flat = hessian[0].reshape(&[6, 6]).unwrap();
        let product = flat.matmul(&v.reshape(&[6, 1]).unwrap()).unwrap();
        assert_close(&[product.reshape(&[2, 3]).unwrap()], &hvp, 1e-12);
    }

    use std::slice::from_ref;
}
