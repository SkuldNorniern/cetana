use super::error::TraceError;
use super::flatten::{Shape, flat};
use super::graph::{Body, Op};
use super::record::{Recording, record_many, recording};
use crate::tensor::Tensor;
use crate::tree::{self, Tree};

/// Trace `f` on `inputs` in a session that turns values of the sessions around it into
/// extra inputs. Gives the function, its outputs, and the captured outer values its
/// extra inputs stand for.
pub(crate) fn trace_closed<E: From<TraceError>>(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>, E>,
    inputs: &[Tensor],
) -> Result<(Body, Vec<Tensor>, Vec<Tensor>), E> {
    let (session, placeholders) = Recording::begin_closed(inputs);
    let outs = f(&placeholders)?;
    let (graph, captures) = session.finish_closed(&outs);
    let graph = graph.optimize()?;
    let outs = outs.iter().map(Tensor::detached).collect();
    Ok((Body::new(graph), outs, captures))
}

/// Record `op` over `inputs` with results already computed.
pub(crate) fn record_node(
    op: Op,
    inputs: &[Tensor],
    outs: Vec<Tensor>,
) -> Result<Vec<Tensor>, TraceError> {
    let refs: Vec<&Tensor> = inputs.iter().collect();
    Ok(record_many(|| op, &refs, || Ok(outs))?)
}

/// `f` with its intermediates rematerialized: inside a traced transform it becomes one
/// node, so a gradient keeps only its inputs and runs it again during the backward pass
/// instead of holding every value it computed. Outside tracing it is `f`.
///
/// Values `f` captures from an enclosing trace, such as parameters, become inputs of
/// the node and receive gradients.
pub fn remat<A: Tree, O: Tree, E: From<TraceError>>(
    f: impl Fn(&A) -> Result<O, E>,
) -> impl Fn(&A) -> Result<O, E> {
    move |args| {
        let shape = Shape::new();
        let outs = flat_remat(flat(args, &shape, &f), &tree::leaves(args))?;
        Ok(shape.rebuild(outs)?)
    }
}

/// [`remat`] of `f` over a flat list, run on `inputs`.
fn flat_remat<E: From<TraceError>>(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>, E>,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, E> {
    {
        if !recording() {
            return f(inputs);
        }
        let (body, outs, captures) = trace_closed(f, inputs)?;
        let mut args = inputs.to_vec();
        args.extend(captures);
        Ok(record_node(Op::Remat(body), &args, outs)?)
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::autodiff::check::{input, tensor};
    use crate::device::Device;
    use crate::trace::check::{assert_near as assert_close, gpu};
    use crate::trace::{TraceResult, flat_grad, flat_jit, flat_jvp, flat_vmap, trace};

    #[test]
    fn remat_keeps_values_and_derivatives() {
        let cpu = Device::cpu();
        let w = tensor(&input(&[3, 3], 1, -1.0, 1.0), DType::F64, &cpu);
        let x = tensor(&input(&[2, 3], 2, -1.0, 1.0), DType::F64, &cpu);
        let block = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let h = v[0]
                .matmul(&v[1])?
                .gelu()?
                .layer_norm(
                    &v[1].narrow(0, 1, 0)?.squeeze(0)?,
                    &v[1].narrow(1, 1, 0)?.squeeze(0)?,
                    1e-5,
                )?
                .0;
            Ok(vec![h.tanh()?.add(&v[0])?])
        };
        let model = |rematerialize: bool| {
            move |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
                let step = |h: &Tensor| -> TraceResult<Tensor> {
                    let inner = |a: &Tensor| Ok(block(&[a.clone(), v[1].clone()])?.remove(0));
                    if rematerialize {
                        remat(inner)(h)
                    } else {
                        inner(h)
                    }
                };
                let h = step(&step(&v[0])?)?;
                Ok(vec![h.mul(&h)?.sum(&[0, 1], false)?])
            }
        };
        let inputs = [x.clone(), w.clone()];
        let want = flat_grad(model(false), &[0, 1])(&inputs).unwrap();
        let got = flat_grad(model(true), &[0, 1])(&inputs).unwrap();
        assert_close(&got, &want, 1e-12);
        let (graph, _) = trace(flat_grad(model(true), &[0, 1]), &inputs).unwrap();
        let remats = graph
            .nodes()
            .iter()
            .filter(|n| matches!(&n.op, Op::Remat(body) if body.graph().nodes().len() > 4))
            .count();
        assert_eq!(remats, 2);
        assert_close(&graph.run(&inputs).unwrap(), &want, 1e-12);
        let compiled = flat_jit(flat_grad(model(true), &[0, 1]));
        assert_close(&compiled.call(&inputs).unwrap(), &want, 1e-12);
        let hess = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let g = flat_grad(model(true), &[0, 1])(v)?;
            Ok(vec![g[0].sum(&[0, 1], false)?])
        };
        let plain = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let g = flat_grad(model(false), &[0, 1])(v)?;
            Ok(vec![g[0].sum(&[0, 1], false)?])
        };
        assert_close(
            &flat_grad(hess, &[0, 1])(&inputs).unwrap(),
            &flat_grad(plain, &[0, 1])(&inputs).unwrap(),
            1e-6,
        );
        let t = [
            tensor(&input(&[2, 3], 3, -1.0, 1.0), DType::F64, &cpu),
            w.mul_scalar(0.5).unwrap(),
        ];
        assert_close(
            &flat_jvp(model(true), &inputs, &t).unwrap().1,
            &flat_jvp(model(false), &inputs, &t).unwrap().1,
            1e-12,
        );
        if let Some(device) = gpu() {
            let on = |t: &Tensor| t.to_dtype(DType::F32).unwrap().to(&device).unwrap();
            let moved = [on(&x), on(&w)];
            let compiled = flat_jit(flat_grad(model(true), &[0, 1]));
            assert_close(&compiled.call(&moved).unwrap(), &want, 1e-3);
            let fused = compiled.graph(&moved).unwrap();
            let bodies_fused = fused.nodes().iter().any(|n| match &n.op {
                Op::Remat(body) => body
                    .graph()
                    .nodes()
                    .iter()
                    .any(|n| matches!(n.op, Op::Fused(_))),
                _ => false,
            });
            assert!(bodies_fused);
        }
        let batch = tensor(&input(&[4, 2, 3], 4, -1.0, 1.0), DType::F64, &cpu);
        let mapped = |rematerialize: bool| {
            flat_vmap(model(rematerialize), &[Some(0), None], &[0])(&[batch.clone(), w.clone()])
                .unwrap()
        };
        assert_close(&mapped(true), &mapped(false), 1e-12);
    }
}
