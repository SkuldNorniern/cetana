//! The tangent rule of every [`Op`], for forward-mode differentiation.

use super::apply::apply;
use super::control::{cond_jvp, scan_loop_jvp};
use super::custom::custom_jvp_rule;
use super::decompose::decompose;
use super::error::TraceResult;
use super::forward::push;
use super::grad::is_float;
use super::graph::{Op, ReduceOp};
use super::vjp::{
    atan2_vjp, binary_scalar_vjp, binary_vjp, diag_embed, diagonal, expand_reduced, gaps, math_vjp,
    reduce_vjp, scalar_like, symmetric, unary_vjp,
};
use crate::tensor::ScanOp;
use crate::tensor::{Tensor, TensorError, TensorResult};

fn arg(items: &[Tensor], at: usize) -> TensorResult<&Tensor> {
    items
        .get(at)
        .ok_or(TensorError::NotDifferentiable { op: "graph node" })
}

fn plus(total: Option<Tensor>, term: Option<Tensor>) -> TensorResult<Option<Tensor>> {
    Ok(match (total, term) {
        (Some(a), Some(b)) => Some(a.add(&b)?),
        (a, b) => a.or(b),
    })
}

fn zeros_like(t: &Tensor) -> TensorResult<Tensor> {
    Tensor::zeros(t.dims(), t.dtype(), &t.device())
}

/// Tangents of `ins` with zeros where an input has none and the value itself where it is
/// not floating point, for operations linear in their float inputs.
fn filled(ins: &[Tensor], ts: &[Option<Tensor>]) -> TensorResult<Vec<Tensor>> {
    ins.iter()
        .enumerate()
        .map(|(i, x)| match ts.get(i).cloned().flatten() {
            Some(t) => Ok(t),
            None if is_float(x.dtype()) => zeros_like(x),
            None => Ok(x.clone()),
        })
        .collect()
}

/// `op` applied to the tangents of its inputs: the rule of every operation that is
/// linear in its float inputs.
fn linear(op: &Op, ins: &[Tensor], ts: &[Option<Tensor>]) -> TraceResult<Vec<Option<Tensor>>> {
    let args = filled(ins, ts)?;
    let refs: Vec<&Tensor> = args.iter().collect();
    Ok(apply(op, &refs)?
        .into_iter()
        .map(|t| is_float(t.dtype()).then_some(t))
        .collect())
}

/// Sum of the two partial products of a bilinear `f(a, b)` for tangents `ta` and `tb`.
fn bilinear(
    ts: &[Option<Tensor>],
    ins: &[Tensor],
    f: impl Fn(&Tensor, &Tensor) -> TensorResult<Tensor>,
) -> TensorResult<Vec<Option<Tensor>>> {
    let left = ts
        .first()
        .cloned()
        .flatten()
        .map(|ta| f(&ta, &ins[1]))
        .transpose()?;
    let right = ts
        .get(1)
        .cloned()
        .flatten()
        .map(|tb| f(&ins[0], &tb))
        .transpose()?;
    Ok(vec![plus(left, right)?])
}

fn swap_last(t: &Tensor) -> TensorResult<Tensor> {
    t.transpose(t.rank() - 2, t.rank() - 1)
}

/// Tangent of `cholesky(a) = l` for the symmetric part of the tangent `ta`.
fn cholesky_jvp(l: &Tensor, ta: &Tensor) -> TensorResult<Tensor> {
    let x = l.triangular_solve(&symmetric(ta)?, true, false, false)?;
    let m = swap_last(&l.triangular_solve(&swap_last(&x)?, true, false, false)?)?;
    let phi = m
        .tril(0)?
        .sub(&diag_embed(&diagonal(&m)?)?.mul_scalar(0.5)?)?;
    l.matmul(&phi)
}

/// Tangent of `x = op(a)^-1 b` from tangents of `a` and `b`.
fn triangular_solve_jvp(
    a: &Tensor,
    x: &Tensor,
    ta: Option<Tensor>,
    tb: Option<Tensor>,
    [lower, transpose, unit]: [bool; 3],
) -> TensorResult<Option<Tensor>> {
    let mut rhs = tb;
    if let Some(ta) = ta {
        let edge = isize::from(unit);
        let part = if lower {
            ta.tril(-edge)?
        } else {
            ta.triu(edge)?
        };
        let part = if transpose { swap_last(&part)? } else { part };
        let term = part.matmul(x)?.neg()?;
        rhs = plus(rhs, Some(term))?;
    }
    rhs.map(|r| a.triangular_solve(&r, lower, transpose, unit))
        .transpose()
}

fn solve_jvp(
    a: &Tensor,
    x: &Tensor,
    ta: Option<Tensor>,
    tb: Option<Tensor>,
) -> TensorResult<Option<Tensor>> {
    let term = ta.map(|ta| ta.matmul(x)?.neg()).transpose()?;
    plus(tb, term)?.map(|r| a.solve(&r)).transpose()
}

fn eigh_jvp(w: &Tensor, v: &Tensor, ta: &Tensor) -> TensorResult<Vec<Option<Tensor>>> {
    let m = swap_last(v)?.matmul(&symmetric(ta)?)?.matmul(v)?;
    let dv = v.matmul(&gaps(w)?.mul(&m)?)?;
    Ok(vec![Some(diagonal(&m)?), Some(dv)])
}

fn decomposed(op: &Op, ins: &[Tensor], ts: &[Option<Tensor>]) -> TraceResult<Vec<Option<Tensor>>> {
    let (_, tangents) = push(|xs: &[Tensor]| decompose(op, xs), ins, ts)?;
    Ok(tangents)
}

/// Tangents of every output of `op` given a tangent per input, `None` where an input
/// has none, from the forward values `ins` and `outs`.
pub(crate) fn jvp_rule(
    op: &Op,
    ins: &[Tensor],
    outs: &[Tensor],
    ts: &[Option<Tensor>],
) -> TraceResult<Vec<Option<Tensor>>> {
    let t = |at: usize| ts.get(at).cloned().flatten();
    let one = |r: TensorResult<Tensor>| r.map(|t| vec![Some(t)]);
    Ok(match op {
        Op::Host(_) | Op::WriteSliceAt { .. } | Op::Kda(_) | Op::KdaBackward { .. } => {
            return Err(TensorError::NotDifferentiable { op: op.name() }.into());
        }
        Op::Input(_)
        | Op::Const(_)
        | Op::Random { .. }
        | Op::FoldIn { .. }
        | Op::SampleLogits(_)
        | Op::IntBinary(_)
        | Op::Compare(_)
        | Op::Classify(_)
        | Op::ArgReduce { .. }
        | Op::StopGradient
        | Op::TargetWeights { .. } => vec![None; outs.len()],
        Op::Binary(kind) => {
            let (a, b, out) = (arg(ins, 0)?, arg(ins, 1)?, arg(outs, 0)?);
            let left = match t(0) {
                Some(ta) => binary_vjp(*kind, a, b, out, &ta, [true, false])?.remove(0),
                None => None,
            };
            let right = match t(1) {
                Some(tb) => binary_vjp(*kind, a, b, out, &tb, [false, true])?.remove(1),
                None => None,
            };
            vec![plus(left, right)?]
        }
        Op::BinaryScalar(kind, s) => match t(0) {
            Some(ta) => one(binary_scalar_vjp(*kind, arg(ins, 0)?, *s, &ta))?,
            None => vec![None],
        },
        Op::Unary(kind) => match t(0) {
            Some(tx) => one(unary_vjp(*kind, arg(ins, 0)?, arg(outs, 0)?, &tx))?,
            None => vec![None],
        },
        Op::Math(kind) => match t(0) {
            Some(tx) => one(math_vjp(*kind, arg(ins, 0)?, arg(outs, 0)?, &tx))?,
            None => vec![None],
        },
        Op::Atan2 => {
            let (y, x) = (arg(ins, 0)?, arg(ins, 1)?);
            let left = match t(0) {
                Some(ty) => atan2_vjp(y, x, &ty, [true, false])?.remove(0),
                None => None,
            };
            let right = match t(1) {
                Some(tx) => atan2_vjp(y, x, &tx, [false, true])?.remove(1),
                None => None,
            };
            vec![plus(left, right)?]
        }
        Op::Reduce {
            kind: ReduceOp::Prod,
            axes,
            keepdim,
        } => {
            let (x, out) = (arg(ins, 0)?, arg(outs, 0)?);
            let Some(tx) = t(0) else {
                return Ok(vec![None]);
            };
            let ones = Tensor::full(out.dims(), 1.0, out.dtype(), &out.device())?;
            let slopes = reduce_vjp(ReduceOp::Prod, x, out, &ones, axes, *keepdim)?;
            one(tx.mul(&slopes)?.sum(axes, *keepdim))?
        }
        Op::Scan {
            kind: ScanOp::Prod,
            axis,
        } => {
            let (x, out) = (arg(ins, 0)?, arg(outs, 0)?);
            let Some(tx) = t(0) else {
                return Ok(vec![None]);
            };
            one(out.mul(&tx.div(x)?.cumsum(*axis)?))?
        }
        Op::Sort { axis, .. } => {
            let Some(tx) = t(0) else {
                return Ok(vec![None, None]);
            };
            vec![Some(tx.gather(arg(outs, 1)?, *axis)?), None]
        }
        Op::Where => {
            let zero = scalar_like(arg(outs, 0)?, 0.0)?;
            let on = t(1).unwrap_or_else(|| zero.clone());
            let off = t(2).unwrap_or(zero);
            one(arg(ins, 0)?.select(&on, &off))?
        }
        Op::Reduce {
            kind: ReduceOp::Max | ReduceOp::Min,
            axes,
            keepdim,
        } => {
            let (x, out) = (arg(ins, 0)?, arg(outs, 0)?);
            let Some(tx) = t(0) else {
                return Ok(vec![None]);
            };
            let picked = expand_reduced(out, x.dims(), axes, *keepdim)?;
            let (one_, zero) = (scalar_like(x, 1.0)?, scalar_like(x, 0.0)?);
            let share = x.eq(&picked)?.select(&one_, &zero)?;
            let count = share.sum(axes, *keepdim)?;
            one(tx.mul(&share)?.sum(axes, *keepdim)?.div(&count))?
        }
        Op::Softmax { axis, log } => {
            let (y, Some(tx)) = (arg(outs, 0)?, t(0)) else {
                return Ok(vec![None]);
            };
            if *log {
                one(tx.sub(&y.exp()?.mul(&tx)?.sum(&[*axis], true)?))?
            } else {
                one(y.softmax_backward(&tx, *axis, false))?
            }
        }
        Op::Matmul => bilinear(ts, ins, |a, b| a.matmul(b))?,
        Op::MatmulBias => {
            let mut product = bilinear(ts, ins, |a, b| a.matmul(b))?;
            vec![plus(product.remove(0), t(2))?]
        }
        Op::Cholesky => match t(0) {
            Some(ta) => one(cholesky_jvp(arg(outs, 0)?, &ta))?,
            None => vec![None],
        },
        Op::TriangularSolve {
            lower,
            transpose,
            unit,
        } => vec![triangular_solve_jvp(
            arg(ins, 0)?,
            arg(outs, 0)?,
            t(0),
            t(1),
            [*lower, *transpose, *unit],
        )?],
        Op::Solve => vec![solve_jvp(arg(ins, 0)?, arg(outs, 0)?, t(0), t(1))?],
        Op::Slogdet => match t(0) {
            Some(ta) => {
                let a = arg(ins, 0)?;
                let r = a.rank();
                let inv_t = swap_last(&a.inverse()?)?;
                vec![None, Some(inv_t.mul(&ta)?.sum(&[r - 2, r - 1], false)?)]
            }
            None => vec![None, None],
        },
        Op::Eigh => match t(0) {
            Some(ta) => eigh_jvp(arg(outs, 0)?, arg(outs, 1)?, &ta)?,
            None => vec![None, None],
        },
        Op::Conv2d(spec) => bilinear(ts, ins, |x, w| x.conv2d(w, spec))?,
        Op::Conv2dBackwardInput { input_dims, spec } => {
            bilinear(ts, ins, |g, w| g.conv2d_backward_input(w, input_dims, spec))?
        }
        Op::Conv2dBackwardWeight { weight_dims, spec } => bilinear(ts, ins, |g, x| {
            g.conv2d_backward_weight(x, weight_dims, spec)
        })?,
        Op::MaxPool2d(_) => {
            let (out, indices) = (arg(outs, 0)?, arg(outs, 1)?);
            let Some(tx) = t(0) else {
                return Ok(vec![None, None]);
            };
            let d = out.dims();
            let plane = |x: &Tensor| x.reshape(&[d[0], d[1], x.numel() / (d[0] * d[1]).max(1)]);
            let picked = plane(&tx)?.gather(&plane(indices)?, 2)?.reshape(d)?;
            vec![Some(picked), None]
        }
        Op::Reduce { .. }
        | Op::Reshape(_)
        | Op::Permute(_)
        | Op::Transpose(..)
        | Op::Flip(_)
        | Op::Scan { .. }
        | Op::Slice { .. }
        | Op::BroadcastTo(_)
        | Op::Unsqueeze(_)
        | Op::Squeeze(_)
        | Op::ScatterSlice { .. }
        | Op::ScatterSlices { .. }
        | Op::Contiguous
        | Op::Copy
        | Op::ToDType(_)
        | Op::ToDevice(_)
        | Op::Gather(_)
        | Op::ScatterAdd { .. }
        | Op::Cat0
        | Op::MaxPool2dBackward { .. }
        | Op::Unfold2d(_)
        | Op::Fold2d { .. }
        | Op::AvgPool2d(_)
        | Op::AvgPool2dBackward { .. }
        | Op::AdaptiveAvgPool2d(_)
        | Op::AdaptiveAvgPool2dBackward { .. } => linear(op, ins, ts)?,
        Op::LayerNorm { .. }
        | Op::LayerNormBackward
        | Op::RmsNorm { .. }
        | Op::Rope
        | Op::ShortConv
        | Op::Attention { .. }
        | Op::AttentionBackward { .. }
        | Op::AttentionWith(_)
        | Op::AttentionWithBackward(_)
        | Op::GeluBackward
        | Op::SoftmaxBackward { .. }
        | Op::CrossEntropyRows
        | Op::CrossEntropyBackward
        | Op::Fused(_)
        | Op::MatmulEpilogue { .. } => return decomposed(op, ins, ts),
        Op::Remat(body) => push(|xs: &[Tensor]| body.0.run(xs), ins, ts)?.1,
        Op::ScanLoop { .. } => return scan_loop_jvp(op, ins, ts),
        Op::Cond { .. } => return cond_jvp(op, ins, ts),
        Op::CustomVjp { .. } | Op::CustomJvp { .. } => return custom_jvp_rule(op, ins, outs, ts),
        Op::While { .. } | Op::GroupedMatmul | Op::GroupedMatmulWeight | Op::Qr | Op::Svd => {
            return Err(TensorError::NotDifferentiable { op: op.name() }.into());
        }
    })
}
