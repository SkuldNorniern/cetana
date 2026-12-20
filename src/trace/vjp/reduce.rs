use super::scalar_like;
use crate::tensor::{Tensor, TensorResult};
use crate::trace::ReduceOp;

/// Gradient of a reduction over `axes` spread back to the input shape.
pub(crate) fn expand_reduced(
    grad: &Tensor,
    dims: &[usize],
    axes: &[usize],
    keepdim: bool,
) -> TensorResult<Tensor> {
    let grad = if keepdim {
        grad.clone()
    } else {
        let kept: Vec<usize> = dims
            .iter()
            .enumerate()
            .map(|(i, &extent)| if axes.contains(&i) { 1 } else { extent })
            .collect();
        grad.reshape(&kept)?
    };
    grad.broadcast_to(dims)
}

/// Gradient of a max or min over `axes`: split evenly among the elements that attain it.
fn extremum_grad(
    grad: &Tensor,
    x: &Tensor,
    y: &Tensor,
    axes: &[usize],
    keepdim: bool,
) -> TensorResult<Tensor> {
    let picked = expand_reduced(y, x.dims(), axes, keepdim)?;
    let (one, zero) = (scalar_like(x, 1.0)?, scalar_like(x, 0.0)?);
    let share = x.eq(&picked)?.where_(&one, &zero)?;
    let count = share.sum(axes, true)?;
    let spread = expand_reduced(grad, x.dims(), axes, keepdim)?;
    share.mul(&spread.div(&count)?)
}

/// Gradient of reducing `x` to `out` over `axes` with `kind`, given the output gradient `g`.
pub(crate) fn reduce_vjp(
    kind: ReduceOp,
    x: &Tensor,
    out: &Tensor,
    g: &Tensor,
    axes: &[usize],
    keepdim: bool,
) -> TensorResult<Tensor> {
    match kind {
        ReduceOp::Sum => expand_reduced(g, x.dims(), axes, keepdim),
        ReduceOp::Mean => {
            let count: usize = axes
                .iter()
                .map(|&a| x.dims().get(a).copied().unwrap_or(1))
                .product();
            expand_reduced(g, x.dims(), axes, keepdim)?.div_scalar(count as f64)
        }
        ReduceOp::Max | ReduceOp::Min => extremum_grad(g, x, out, axes, keepdim),
    }
}

/// Gradient of softmax, or of log-softmax when `log`, along `axis` given the forward
/// output `y`.
pub(crate) fn softmax_vjp(y: &Tensor, g: &Tensor, axis: usize, log: bool) -> TensorResult<Tensor> {
    y.softmax_backward(g, axis, log)
}
