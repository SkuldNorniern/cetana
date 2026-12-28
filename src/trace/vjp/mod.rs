//! The gradient rule of every [`Op`], shared by eager autodiff and traced `grad`.

mod activation;
mod conv;
mod elementwise;
mod linalg;
mod reduce;
mod view;

use numina::NuminaError;

use super::control::{cond_vjp, scan_loop_vjp};
use super::custom::custom_vjp_rule;
use super::decompose::decompose;
use super::error::TraceResult;
use super::grad::{is_float, pull};
use super::graph::Op;
use crate::tensor::{KdaSpec, Tensor, TensorError, TensorResult, kda_backward_recorded};
pub(crate) use activation::{atan2_vjp, math_vjp, unary_vjp};
use conv::conv2d_vjp;
use elementwise::where_vjp;
pub(crate) use elementwise::{binary_scalar_vjp, binary_vjp};
use linalg::{
    cholesky_vjp, eigh_vjp, matmul_vjp, qr_vjp, slogdet_vjp, solve_vjp, svd_vjp,
    triangular_solve_vjp,
};
pub(crate) use linalg::{diag_embed, diagonal, gaps, symmetric};
pub(crate) use reduce::expand_reduced;
pub(crate) use reduce::reduce_vjp;
use reduce::{scan_vjp, softmax_vjp};
use view::{gather_vjp, permute_vjp, reshape_vjp, slice_vjp};

pub(crate) fn when(
    needed: bool,
    f: impl FnOnce() -> TensorResult<Tensor>,
) -> TensorResult<Option<Tensor>> {
    if needed { Ok(Some(f()?)) } else { Ok(None) }
}

pub(crate) fn scalar_like(t: &Tensor, value: f64) -> TensorResult<Tensor> {
    Tensor::full(&[1], value, t.dtype(), &t.device())
}

/// Sum `grad` over broadcast dimensions so it has shape `dims`.
pub(crate) fn sum_to_dims(grad: &Tensor, dims: &[usize]) -> TensorResult<Tensor> {
    if grad.dims() == dims {
        return Ok(grad.clone());
    }
    let lead = grad
        .rank()
        .checked_sub(dims.len())
        .ok_or_else(|| NuminaError::ShapeMismatch {
            expected: dims.to_vec(),
            got: grad.dims().to_vec(),
        })?;
    let mut axes: Vec<usize> = (0..lead).collect();
    axes.extend(
        dims.iter()
            .enumerate()
            .filter(|&(i, &extent)| extent == 1 && grad.dims()[lead + i] != 1)
            .map(|(i, _)| lead + i),
    );
    grad.sum(&axes, true)?.reshape(dims)
}

fn arg(items: &[Tensor], at: usize) -> TensorResult<&Tensor> {
    items
        .get(at)
        .ok_or(TensorError::NotDifferentiable { op: "graph node" })
}

/// Gradients through `op` computed from its decomposition into primitives.
fn decomposed(
    op: &Op,
    ins: &[Tensor],
    gs: &[Option<Tensor>],
    need: &[bool],
) -> TraceResult<Vec<Option<Tensor>>> {
    through(|xs| decompose(op, xs), ins, gs, need)
}

/// Gradients through `f`, run again on `ins`, for the output cotangents `gs`.
pub(crate) fn through(
    f: impl FnOnce(&[Tensor]) -> TraceResult<Vec<Tensor>>,
    ins: &[Tensor],
    gs: &[Option<Tensor>],
    need: &[bool],
) -> TraceResult<Vec<Option<Tensor>>> {
    let wrt: Vec<bool> = ins
        .iter()
        .enumerate()
        .map(|(i, t)| need.get(i).copied().unwrap_or(false) && is_float(t.dtype()))
        .collect();
    let seeds = |_: &[Tensor]| Ok(gs.to_vec());
    let (_, grads) = pull(f, ins, &wrt, seeds)?;
    Ok(grads)
}

/// Gradients of `op` with respect to each input given the cotangent of each of its
/// outputs, `None` where an output has none, from the forward values `ins` and `outs`.
///
/// Every rule is built from primitives that have rules of their own, so the gradient
/// can itself be differentiated.
pub(crate) fn vjp_rule(
    op: &Op,
    ins: &[Tensor],
    outs: &[Tensor],
    gs: &[Option<Tensor>],
    need: &[bool],
) -> TraceResult<Vec<Option<Tensor>>> {
    match op {
        Op::Remat(body) => return through(|xs| body.0.run(xs), ins, gs, need),
        Op::ScanLoop { .. } => return scan_loop_vjp(op, ins, gs, need),
        Op::Cond { .. } => return cond_vjp(op, ins, outs, gs),
        Op::CustomVjp { .. } | Op::CustomJvp { .. } => {
            return custom_vjp_rule(op, ins, outs, gs, need);
        }
        Op::While { .. } | Op::KdaBackward { .. } => {
            return Err(TensorError::NotDifferentiable { op: op.name() }.into());
        }
        Op::Kda(spec) => return Ok(kda_vjp(spec, ins, outs, gs)?),
        Op::Host(rule) => return (rule.backward)(ins, outs, gs),
        Op::Slogdet | Op::Qr | Op::Eigh | Op::Svd => return Ok(factor_vjp(op, ins, outs, gs)?),
        _ => {}
    }
    let secondary = gs.iter().skip(1).any(Option::is_some);
    let Some(g) = gs.first().cloned().flatten() else {
        return if secondary {
            decomposed(op, ins, gs, need)
        } else {
            Ok(vec![None; ins.len()])
        };
    };
    if secondary {
        return decomposed(op, ins, gs, need);
    }
    match primary_vjp(op, ins, outs, &g, need)? {
        Some(grads) => Ok(grads),
        None => decomposed(op, ins, gs, need),
    }
}

/// Gradients of Kimi delta attention from the cotangents of its output and final state.
fn kda_vjp(
    spec: &KdaSpec,
    ins: &[Tensor],
    outs: &[Tensor],
    gs: &[Option<Tensor>],
) -> TensorResult<Vec<Option<Tensor>>> {
    if gs.iter().all(Option::is_none) {
        return Ok(vec![None; ins.len()]);
    }
    let o = arg(outs, 0)?;
    let dout = match gs.first().cloned().flatten() {
        Some(g) => g,
        None => Tensor::zeros(o.dims(), o.dtype(), &o.device())?,
    };
    let dstate = gs.get(1).cloned().flatten();
    let mut args: Vec<&Tensor> = ins.iter().collect();
    args.push(&dout);
    args.extend(dstate.as_ref());
    let grads = kda_backward_recorded(&args, spec, dstate.is_some())?;
    let mut grads: Vec<Option<Tensor>> = grads.into_iter().map(Some).collect();
    grads.resize(ins.len(), None);
    Ok(grads)
}

/// Gradients of the several-output factorizations from any subset of output cotangents.
fn factor_vjp(
    op: &Op,
    ins: &[Tensor],
    outs: &[Tensor],
    gs: &[Option<Tensor>],
) -> TensorResult<Vec<Option<Tensor>>> {
    let g = |at: usize| gs.get(at).and_then(Option::as_ref);
    let a = arg(ins, 0)?;
    let grad = match op {
        Op::Slogdet => g(1).map(|g| slogdet_vjp(a, g)).transpose()?,
        Op::Qr if g(0).is_some() || g(1).is_some() => {
            Some(qr_vjp(a, arg(outs, 0)?, arg(outs, 1)?, g(0), g(1))?)
        }
        Op::Eigh if g(0).is_some() || g(1).is_some() => {
            Some(eigh_vjp(arg(outs, 0)?, arg(outs, 1)?, g(0), g(1))?)
        }
        Op::Svd if (0..3).any(|i| g(i).is_some()) => Some(svd_vjp(
            [arg(outs, 0)?, arg(outs, 1)?, arg(outs, 2)?],
            g(0),
            g(1),
            g(2),
        )?),
        _ => None,
    };
    Ok(vec![grad])
}

fn primary_vjp(
    op: &Op,
    ins: &[Tensor],
    outs: &[Tensor],
    g: &Tensor,
    need: &[bool],
) -> TraceResult<Option<Vec<Option<Tensor>>>> {
    let need2 = |at: usize| {
        [
            need.get(at).copied().unwrap_or(false),
            need.get(at + 1).copied().unwrap_or(false),
        ]
    };
    let some = |t: TensorResult<Tensor>| t.map(|t| vec![Some(t)]);
    Ok(match op {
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
        Op::Math(kind) => some(math_vjp(*kind, arg(ins, 0)?, arg(outs, 0)?, g)),
        Op::Atan2 => atan2_vjp(arg(ins, 0)?, arg(ins, 1)?, g, need2(0)),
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
        Op::Scan { kind, axis } => some(scan_vjp(*kind, arg(ins, 0)?, arg(outs, 0)?, g, *axis)),
        Op::Sort { axis, .. } => {
            let x = arg(ins, 0)?;
            some(g.scatter_add(arg(outs, 1)?, x.dims(), *axis))
        }
        Op::Softmax { axis, log } => some(softmax_vjp(arg(outs, 0)?, g, *axis, *log)),
        Op::Matmul => matmul_vjp(arg(ins, 0)?, arg(ins, 1)?, g, need2(0)),
        Op::MatmulBias => {
            let mut grads = matmul_vjp(arg(ins, 0)?, arg(ins, 1)?, g, need2(0))?;
            grads.push(Some(g.clone()));
            Ok(grads)
        }
        Op::Cholesky => some(cholesky_vjp(arg(outs, 0)?, g)),
        Op::TriangularSolve {
            lower,
            transpose,
            unit,
        } => triangular_solve_vjp(
            arg(ins, 0)?,
            arg(outs, 0)?,
            g,
            [*lower, *transpose, *unit],
            need2(0),
        ),
        Op::Solve => solve_vjp(arg(ins, 0)?, arg(outs, 0)?, g, need2(0)),
        Op::Reshape(_) => some(reshape_vjp(g, arg(ins, 0)?.dims())),
        Op::Permute(perm) => some(permute_vjp(g, perm)),
        Op::Transpose(a, b) => some(g.transpose(*a, *b)),
        Op::Flip(axes) => some(g.flip(axes)),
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
        } => some(g.slice(*start, *end, *step, *axis)),
        Op::ScatterSlices { axis, ranges, .. } => ranges
            .iter()
            .map(|&(start, end)| g.slice(start, end, 1, *axis).map(Some))
            .collect(),
        Op::ToDType(_) => some(g.to_dtype(arg(ins, 0)?.dtype())),
        Op::ToDevice(_) => some(g.to(&arg(ins, 0)?.device())),
        Op::Gather(axis) => Ok(vec![
            Some(gather_vjp(g, *axis, arg(ins, 1)?, arg(ins, 0)?.dims())?),
            None,
        ]),
        Op::ScatterAdd { axis, .. } => Ok(vec![Some(g.gather(arg(ins, 1)?, *axis)?), None]),
        Op::Cat0 => {
            let mut at = 0;
            ins.iter()
                .map(|part| {
                    let rows = part.dims().first().copied().unwrap_or(0);
                    let piece = g.narrow(at, rows, 0);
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
        Op::Attention { causal, scale } => {
            let (dq, dk, dv) = arg(ins, 0)?.attention_backward(
                arg(ins, 1)?,
                arg(ins, 2)?,
                ins.get(3),
                [arg(outs, 0)?, arg(outs, 1)?, g],
                *causal,
                *scale,
            )?;
            let mut grads = vec![Some(dq), Some(dk), Some(dv)];
            grads.resize(ins.len(), None);
            Ok(grads)
        }
        Op::AttentionWith(spec) => {
            let extras: Vec<&Tensor> = ins.get(3..).unwrap_or_default().iter().collect();
            let config = spec.config(&extras)?;
            let (dq, dk, dv) = arg(ins, 0)?.attention_with_backward(
                arg(ins, 1)?,
                arg(ins, 2)?,
                [arg(outs, 0)?, arg(outs, 1)?, g],
                &config,
            )?;
            let mut grads = vec![Some(dq), Some(dk), Some(dv)];
            grads.resize(ins.len(), None);
            Ok(grads)
        }
        Op::GroupedMatmul => {
            let (x, w, offsets) = (arg(ins, 0)?, arg(ins, 1)?, arg(ins, 2)?);
            let [want_x, want_w] = need2(0);
            let dx = want_x
                .then(|| g.grouped_matmul(&w.transpose(1, 2)?, offsets))
                .transpose()?;
            let dw = want_w
                .then(|| x.grouped_matmul_weight(g, offsets))
                .transpose()?;
            Ok(vec![dx, dw, None])
        }
        Op::CrossEntropyRows => {
            let dx = arg(ins, 0)?.cross_entropy_backward(arg(ins, 1)?, arg(outs, 1)?, g)?;
            Ok(vec![Some(dx), None])
        }
        Op::Conv2d(spec) => conv2d_vjp(arg(ins, 0)?, arg(ins, 1)?, g, spec, need2(0)),
        Op::Unfold2d(spec) => {
            let d = arg(ins, 0)?.dims();
            some(g.fold2d([d[2], d[3]], spec))
        }
        Op::Fold2d { spec, .. } => some(g.unfold2d(spec)),
        Op::MaxPool2d(spec) => {
            some(g.max_pool2d_backward(arg(outs, 1)?, arg(ins, 0)?.dims(), spec))
        }
        Op::AvgPool2d(spec) => some(g.avg_pool2d_backward(arg(ins, 0)?.dims(), spec)),
        Op::AdaptiveAvgPool2d(_) => some(g.adaptive_avg_pool2d_backward(arg(ins, 0)?.dims())),
        Op::Conv2dBackwardInput { spec, .. } => {
            let (dy, w) = (arg(ins, 0)?, arg(ins, 1)?);
            Ok(vec![
                when(need2(0)[0], || g.conv2d(w, spec))?,
                when(need2(0)[1], || dy.conv2d_backward_weight(g, w.dims(), spec))?,
            ])
        }
        Op::Conv2dBackwardWeight { spec, .. } => {
            let (dy, x) = (arg(ins, 0)?, arg(ins, 1)?);
            Ok(vec![
                when(need2(0)[0], || x.conv2d(g, spec))?,
                when(need2(0)[1], || dy.conv2d_backward_input(g, x.dims(), spec))?,
            ])
        }
        Op::MaxPool2dBackward { .. } => {
            let (dy, indices) = (arg(ins, 0)?, arg(ins, 1)?);
            let d = dy.dims();
            let plane = |t: &Tensor| t.reshape(&[d[0], d[1], t.numel() / (d[0] * d[1]).max(1)]);
            let picked = plane(g)?.gather(&plane(indices)?, 2)?.reshape(d);
            Ok(vec![Some(picked?), None])
        }
        Op::AvgPool2dBackward { spec, .. } => some(g.avg_pool2d(spec)),
        Op::AdaptiveAvgPool2dBackward { .. } => {
            let d = arg(ins, 0)?.dims();
            some(g.adaptive_avg_pool2d([d[2], d[3]]))
        }
        Op::LayerNormBackward
        | Op::RmsNorm { .. }
        | Op::Rope
        | Op::ShortConv
        | Op::AttentionBackward { .. }
        | Op::AttentionWithBackward(_)
        | Op::GroupedMatmulWeight
        | Op::GeluBackward
        | Op::SoftmaxBackward { .. }
        | Op::CrossEntropyBackward
        | Op::Fused(_)
        | Op::MatmulEpilogue { .. }
        | Op::Remat(_)
        | Op::ScanLoop { .. }
        | Op::Cond { .. }
        | Op::While { .. }
        | Op::CustomVjp { .. }
        | Op::CustomJvp { .. }
        | Op::WriteSliceAt { .. }
        | Op::Slogdet
        | Op::Qr
        | Op::Eigh
        | Op::Svd
        | Op::Kda(_)
        | Op::KdaBackward { .. }
        | Op::Host(_) => return Ok(None),
    }
    .map(Some)?)
}
