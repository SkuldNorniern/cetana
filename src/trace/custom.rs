//! Functions with derivative rules supplied by the caller.

use std::cell::Cell;
use std::sync::Arc;

use super::apply::apply;
use super::error::{TraceError, TraceResult};
use super::flatten::{Shape, rebuild};
use super::grad::{is_float, pull};
use super::graph::{HostRule, Op};
use super::record::{record_node_with, recording, unrecorded};
use super::remat::trace_closed;
use super::vjp::through;
use crate::tensor::{Tensor, TensorError};
use crate::tree::{self, Tree};

fn zeros_like(ts: &[Tensor]) -> TraceResult<Vec<Tensor>> {
    unrecorded(|| {
        ts.iter()
            .map(|t| Ok(Tensor::zeros(t.dims(), t.dtype(), &t.device())?))
            .collect()
    })
}

fn check_like(found: &[Tensor], like: &[Tensor]) -> TraceResult<()> {
    if found.len() != like.len() {
        return Err(TraceError::Arity {
            expected: like.len(),
            got: found.len(),
        });
    }
    for (index, (f, l)) in found.iter().zip(like).enumerate() {
        if f.dims() != l.dims() {
            return Err(TraceError::RuleGradient {
                index,
                expected: l.dims().to_vec(),
                got: f.dims().to_vec(),
            });
        }
    }
    Ok(())
}

fn or_zeros(ts: &[Option<Tensor>], like: &[Tensor]) -> TraceResult<Vec<Tensor>> {
    like.iter()
        .enumerate()
        .map(|(i, l)| match ts.get(i).cloned().flatten() {
            Some(t) => Ok(t),
            None => Ok(Tensor::zeros(l.dims(), l.dtype(), &l.device())?),
        })
        .collect()
}

/// `forward` with the gradient rule `backward` in place of differentiating it.
///
/// `forward(inputs)` gives the output and residuals, values kept for the backward
/// pass; `backward(residuals, cotangent)` gives a gradient shaped like the inputs from
/// a cotangent shaped like the output. Under [`grad`](super::grad) the rule replaces
/// the forward's own derivative; under [`jvp`](super::jvp) tangents come from
/// transposing it, so it must be linear in the cotangent. Only `inputs` get gradients.
pub fn custom_vjp<A: Tree, O: Tree, R: Tree, E: From<TraceError>>(
    forward: impl Fn(&A) -> Result<(O, R), E>,
    backward: impl Fn(&R, &O) -> Result<A, E>,
) -> impl Fn(&A) -> Result<O, E> {
    move |args| {
        if !recording() {
            return Ok(forward(args)?.0);
        }
        let (outs, residuals) = (Shape::new(), Shape::new());
        let rule = flat_custom_vjp(
            |x: &[Tensor]| -> Result<_, E> {
                let (out, kept) = forward(&rebuild(args, x)?)?;
                Ok((outs.keep(out), residuals.keep(kept)))
            },
            |r: &[Tensor], c: &[Tensor]| -> Result<_, E> {
                let kept = residuals.rebuild(r.to_vec())?;
                let cotangent = outs.rebuild(c.to_vec())?;
                Ok(tree::leaves(&backward(&kept, &cotangent)?))
            },
        );
        let found = rule(&tree::leaves(args))?;
        Ok(outs.rebuild(found)?)
    }
}

/// [`custom_vjp`] over flat lists: one gradient per input from one cotangent per output.
fn flat_custom_vjp<E: From<TraceError>>(
    forward: impl Fn(&[Tensor]) -> Result<(Vec<Tensor>, Vec<Tensor>), E>,
    backward: impl Fn(&[Tensor], &[Tensor]) -> Result<Vec<Tensor>, E>,
) -> impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E> {
    move |inputs| {
        if !recording() {
            return Ok(forward(inputs)?.0);
        }
        let count = Cell::new(0);
        let run = |xs: &[Tensor]| -> Result<Vec<Tensor>, E> {
            let (mut outs, residuals) = forward(xs)?;
            count.set(outs.len());
            outs.extend(residuals);
            Ok(outs)
        };
        let (forward_body, all, forward_captures) = trace_closed(run, inputs)?;
        let outputs = count.get();
        let mut examples = all[outputs..].to_vec();
        let residuals = examples.len();
        examples.extend(zeros_like(&all[..outputs])?);
        let rule = |a: &[Tensor]| -> Result<Vec<Tensor>, E> {
            let grads = backward(&a[..residuals], &a[residuals..])?;
            check_like(&grads, inputs)?;
            Ok(grads)
        };
        let (backward_body, _, backward_captures) = trace_closed(rule, &examples)?;
        let mut args = inputs.to_vec();
        args.extend(forward_captures);
        args.extend(backward_captures);
        let op = Op::CustomVjp {
            forward: forward_body,
            backward: backward_body,
            inputs: inputs.len(),
            outputs,
        };
        let mut outs = apply(&op, &args.iter().collect::<Vec<_>>())?;
        outs.truncate(outputs);
        Ok(outs)
    }
}

/// `f` with the tangent rule `tangent` in place of differentiating it.
///
/// `tangent(primals, tangents)` gives a tangent shaped like the output of `f` from
/// tangents shaped like its inputs. Under [`jvp`](super::jvp) the rule replaces `f`'s
/// own derivative; under [`grad`](super::grad) gradients come from transposing it, so
/// it must be linear in the tangents.
pub fn custom_jvp<A: Tree, O: Tree, E: From<TraceError>>(
    f: impl Fn(&A) -> Result<O, E>,
    tangent: impl Fn(&A, &A) -> Result<O, E>,
) -> impl Fn(&A) -> Result<O, E> {
    move |args| {
        if !recording() {
            return f(args);
        }
        let outs = Shape::new();
        let rule = flat_custom_jvp(
            |x: &[Tensor]| -> Result<_, E> { Ok(outs.keep(f(&rebuild(args, x)?)?)) },
            |x: &[Tensor], t: &[Tensor]| -> Result<_, E> {
                let found = tangent(&rebuild(args, x)?, &rebuild(args, t)?)?;
                Ok(tree::leaves(&found))
            },
        );
        let found = rule(&tree::leaves(args))?;
        Ok(outs.rebuild(found)?)
    }
}

/// [`custom_jvp`] over flat lists: one tangent per output from one per input.
fn flat_custom_jvp<E: From<TraceError>>(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    tangent: impl Fn(&[Tensor], &[Tensor]) -> Result<Vec<Tensor>, E>,
) -> impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E> {
    move |inputs| {
        if !recording() {
            return f(inputs);
        }
        let (function, outs, function_captures) = trace_closed(&f, inputs)?;
        let n = inputs.len();
        let mut examples = inputs.to_vec();
        examples.extend(zeros_like(inputs)?);
        let rule = |a: &[Tensor]| -> Result<Vec<Tensor>, E> {
            let found = tangent(&a[..n], &a[n..])?;
            check_like(&found, &outs)?;
            Ok(found)
        };
        let (tangent_body, _, tangent_captures) = trace_closed(rule, &examples)?;
        let mut args = inputs.to_vec();
        args.extend(function_captures);
        args.extend(tangent_captures);
        let op = Op::CustomJvp {
            function,
            tangent: tangent_body,
            inputs: n,
        };
        Ok(apply(&op, &args.iter().collect::<Vec<_>>())?)
    }
}

/// Run `forward` on `inputs` as one node whose gradient comes from `backward`, given the
/// inputs, the outputs and one cotangent per output. Both run as host code, so the node
/// may hold a collective; jit replays it by calling `forward` again.
pub(crate) fn host_op(
    name: &'static str,
    inputs: &[Tensor],
    forward: impl Fn(&[Tensor]) -> TraceResult<Vec<Tensor>> + Send + Sync + 'static,
    backward: impl Fn(&[Tensor], &[Tensor], &[Option<Tensor>]) -> TraceResult<Vec<Option<Tensor>>>
    + Send
    + Sync
    + 'static,
) -> TraceResult<Vec<Tensor>> {
    let rule = Arc::new(HostRule {
        name,
        forward: Box::new(forward),
        backward: Box::new(backward),
    });
    let refs: Vec<&Tensor> = inputs.iter().collect();
    record_node_with(
        || Op::Host(Arc::clone(&rule)),
        &refs,
        || (rule.forward)(inputs),
    )
}

/// Gradients of a node with a caller-supplied rule.
pub(crate) fn custom_vjp_rule(
    op: &Op,
    ins: &[Tensor],
    outs: &[Tensor],
    gs: &[Option<Tensor>],
    need: &[bool],
) -> TraceResult<Vec<Option<Tensor>>> {
    match op {
        Op::CustomVjp {
            forward,
            backward,
            outputs,
            ..
        } => {
            let mut args = outs[*outputs..].to_vec();
            args.extend(or_zeros(gs, &outs[..*outputs])?);
            args.extend_from_slice(&ins[forward.0.inputs.len()..]);
            let mut grads: Vec<Option<Tensor>> =
                backward.0.run(&args)?.into_iter().map(Some).collect();
            grads.resize(ins.len(), None);
            if gs[*outputs..].iter().any(Option::is_some) {
                let mut seeds = vec![None; *outputs];
                seeds.extend_from_slice(&gs[*outputs..]);
                let width = forward.0.inputs.len();
                let rerun = |xs: &[Tensor]| forward.0.run(xs);
                let more = through(rerun, &ins[..width], &seeds, need)?;
                for (total, extra) in grads.iter_mut().zip(more) {
                    *total = match (total.take(), extra) {
                        (Some(a), Some(b)) => Some(a.add(&b)?),
                        (a, b) => a.or(b),
                    };
                }
            }
            Ok(grads)
        }
        Op::CustomJvp {
            function,
            tangent,
            inputs,
        } => {
            let primals = &ins[..*inputs];
            let captures = &ins[function.0.inputs.len()..];
            let wrt: Vec<bool> = primals
                .iter()
                .enumerate()
                .map(|(i, t)| need.get(i).copied().unwrap_or(false) && is_float(t.dtype()))
                .collect();
            let run = |ts: &[Tensor]| -> TraceResult<Vec<Tensor>> {
                let mut args = primals.to_vec();
                args.extend_from_slice(ts);
                args.extend_from_slice(captures);
                tangent.0.run(&args)
            };
            let seeds = gs.to_vec();
            let (_, mut grads) = pull(run, &zeros_like(primals)?, &wrt, |_| Ok(seeds))?;
            grads.resize(ins.len(), None);
            Ok(grads)
        }
        _ => Err(TensorError::NotDifferentiable { op: op.name() }.into()),
    }
}

/// Tangents of a node with a caller-supplied rule.
pub(crate) fn custom_jvp_rule(
    op: &Op,
    ins: &[Tensor],
    outs: &[Tensor],
    ts: &[Option<Tensor>],
) -> TraceResult<Vec<Option<Tensor>>> {
    match op {
        Op::CustomJvp {
            function,
            tangent,
            inputs,
        } => {
            let mut args = ins[..*inputs].to_vec();
            args.extend(or_zeros(ts, &ins[..*inputs])?);
            args.extend_from_slice(&ins[function.0.inputs.len()..]);
            Ok(tangent.0.run(&args)?.into_iter().map(Some).collect())
        }
        Op::CustomVjp {
            forward,
            backward,
            inputs,
            outputs,
        } => {
            let residuals = &outs[*outputs..];
            let captures = &ins[forward.0.inputs.len()..];
            let run = |us: &[Tensor]| -> TraceResult<Vec<Tensor>> {
                let mut args = residuals.to_vec();
                args.extend_from_slice(us);
                args.extend_from_slice(captures);
                backward.0.run(&args)
            };
            let cotangents = zeros_like(&outs[..*outputs])?;
            let wrt: Vec<bool> = cotangents.iter().map(|t| is_float(t.dtype())).collect();
            let seeds = ts[..*inputs].to_vec();
            let (_, mut found) = pull(run, &cotangents, &wrt, |_| Ok(seeds))?;
            found.resize(outs.len(), None);
            Ok(found)
        }
        _ => Err(TensorError::NotDifferentiable { op: op.name() }.into()),
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use numina::DType;

    use super::*;
    use crate::autodiff::check::{input, tensor};
    use crate::device::Device;
    use crate::trace::check::assert_near;
    use crate::trace::{flat_grad, flat_jit, flat_jvp, flat_vmap, trace};

    fn data(dims: &[usize], seed: u64) -> Tensor {
        tensor(&input(dims, seed, -2.0, 2.0), DType::F64, &Device::cpu())
    }

    fn softplus(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let rule = custom_vjp(
            |x: &Tensor| -> TraceResult<(Tensor, Tensor)> {
                Ok((x.exp()?.add_scalar(1.0)?.log()?, x.sigmoid()?))
            },
            |slope: &Tensor, cot: &Tensor| Ok(cot.mul(slope)?),
        );
        Ok(vec![rule(&v[0])?])
    }

    fn halved(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let y = custom_vjp(
            |(a, b): &(Tensor, Tensor)| Ok::<_, TraceError>((a.sin()?.mul(b)?, ())),
            |(): &(), cot: &Tensor| Ok((cot.mul_scalar(0.5)?, cot.mul_scalar(-1.0)?)),
        )(&(v[0].clone(), v[1].clone()))?;
        Ok(vec![y])
    }

    fn total(
        f: fn(&[Tensor]) -> TraceResult<Vec<Tensor>>,
    ) -> impl Fn(&[Tensor]) -> TraceResult<Vec<Tensor>> {
        move |v| Ok(vec![f(v)?[0].sum(&[0], false)?])
    }

    #[test]
    fn custom_vjp_replaces_the_gradient_everywhere() {
        let x = data(&[4], 1);
        let sigmoid = x.sigmoid().unwrap();
        assert_near(
            &softplus(from_ref(&x)).unwrap(),
            &[x.exp().unwrap().add_scalar(1.0).unwrap().log().unwrap()],
            1e-12,
        );
        assert_near(
            &flat_grad(total(softplus), &[0])(from_ref(&x)).unwrap(),
            from_ref(&sigmoid),
            1e-12,
        );
        let second = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            Ok(vec![
                flat_grad(total(softplus), &[0])(v)?[0].sum(&[0], false)?,
            ])
        };
        let slope = sigmoid
            .mul(&sigmoid.neg().unwrap().add_scalar(1.0).unwrap())
            .unwrap();
        assert_near(
            &flat_grad(second, &[0])(from_ref(&x)).unwrap(),
            from_ref(&slope),
            1e-12,
        );
        let pair = [data(&[3], 2), data(&[3], 3)];
        let ones = Tensor::ones(&[3], DType::F64, &Device::cpu()).unwrap();
        let want = [ones.mul_scalar(0.5).unwrap(), ones.neg().unwrap()];
        assert_near(
            &flat_grad(total(halved), &[0, 1])(&pair).unwrap(),
            &want,
            1e-12,
        );
        assert_near(
            &flat_jit(flat_grad(total(halved), &[0, 1]))
                .call(&pair)
                .unwrap(),
            &want,
            1e-12,
        );
        let (graph, _) = trace(flat_grad(total(halved), &[0, 1]), &pair).unwrap();
        assert!(graph.nodes().iter().any(|n| n.op.name() == "custom_vjp"));
        let t = [data(&[3], 4), data(&[3], 5)];
        let tangent = t[0].mul_scalar(0.5).unwrap().sub(&t[1]).unwrap();
        assert_near(
            &flat_jvp(halved, &pair, &t).unwrap().1,
            from_ref(&tangent),
            1e-12,
        );
        let batch = data(&[2, 4], 6);
        let mapped = flat_vmap(softplus, &[Some(0)], &[0])(from_ref(&batch)).unwrap();
        assert_near(
            &mapped,
            &[batch.exp().unwrap().add_scalar(1.0).unwrap().log().unwrap()],
            1e-12,
        );
        let wrong = custom_vjp(
            |x: &Tensor| Ok::<_, TraceError>((x.exp()?, ())),
            |(): &(), cot: &Tensor| Ok(cot.sum(&[0], true)?),
        );
        assert!(matches!(
            trace(|v: &[Tensor]| Ok(vec![wrong(&v[0])?]), from_ref(&x)),
            Err(TraceError::RuleGradient { index: 0, .. })
        ));
    }

    fn doubled_sin(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let y = custom_jvp(
            |x: &Tensor| Ok::<_, TraceError>(x.sin()?),
            |x: &Tensor, t: &Tensor| Ok(x.cos()?.mul(t)?.mul_scalar(2.0)?),
        )(&v[0])?;
        Ok(vec![y])
    }

    #[test]
    fn custom_jvp_replaces_tangents_and_transposes_to_gradients() {
        let x = data(&[4], 7);
        let t = data(&[4], 8);
        let twice = x.cos().unwrap().mul_scalar(2.0).unwrap();
        assert_near(
            &doubled_sin(from_ref(&x)).unwrap(),
            &[x.sin().unwrap()],
            0.0,
        );
        assert_near(
            &flat_jvp(doubled_sin, from_ref(&x), from_ref(&t)).unwrap().1,
            &[twice.mul(&t).unwrap()],
            1e-12,
        );
        assert_near(
            &flat_grad(total(doubled_sin), &[0])(from_ref(&x)).unwrap(),
            from_ref(&twice),
            1e-12,
        );
        assert_near(
            &flat_jit(flat_grad(total(doubled_sin), &[0]))
                .call(from_ref(&x))
                .unwrap(),
            from_ref(&twice),
            1e-12,
        );
    }
}
