use super::scalar_like;
use crate::tensor::{ScanOp, Tensor, TensorResult};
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
        ReduceOp::Prod => prod_grad(g, x, axes, keepdim),
    }
}

/// Products of the elements before each one along the last axis.
fn exclusive_cumprod(t: &Tensor) -> TensorResult<Tensor> {
    let last = t.rank() - 1;
    let n = t.dims()[last];
    let mut dims = t.dims().to_vec();
    dims[last] = 1;
    let ones = Tensor::full(&dims, 1.0, t.dtype(), &t.device())?;
    Tensor::cat(&[ones, t.narrow(last, 0, n - 1)?], last)?.cumprod(last)
}

/// Gradient of a product over `axes`: the product of every other element, built from
/// prefix and suffix products so zeros need no division.
fn prod_grad(g: &Tensor, x: &Tensor, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
    let dims = x.dims();
    let rank = dims.len();
    let kept: Vec<usize> = (0..rank).filter(|i| !axes.contains(i)).collect();
    let perm: Vec<usize> = kept.iter().chain(axes).copied().collect();
    let n: usize = axes.iter().map(|&i| dims[i]).product();
    if n == 0 || x.numel() == 0 {
        return Tensor::zeros(dims, x.dtype(), &x.device());
    }
    let mut flat: Vec<usize> = kept.iter().map(|&i| dims[i]).collect();
    flat.push(n);
    let last = flat.len() - 1;
    let rows = x.permute(&perm)?.contiguous()?.reshape(&flat)?;
    let left = exclusive_cumprod(&rows)?;
    let right = exclusive_cumprod(&rows.flip(&[last])?)?.flip(&[last])?;
    let spread = expand_reduced(g, dims, axes, keepdim)?
        .permute(&perm)?
        .contiguous()?
        .reshape(&flat)?;
    let moved: Vec<usize> = perm.iter().map(|&i| dims[i]).collect();
    let mut inverse = vec![0; rank];
    for (at, &i) in perm.iter().enumerate() {
        inverse[i] = at;
    }
    left.mul(&right)?
        .mul(&spread)?
        .reshape(&moved)?
        .permute(&inverse)
}

/// Gradient of a running `kind` along `axis`; the product rule divides by `x`, so zero
/// elements get a non-finite gradient.
pub(super) fn scan_vjp(
    kind: ScanOp,
    x: &Tensor,
    out: &Tensor,
    g: &Tensor,
    axis: usize,
) -> TensorResult<Tensor> {
    let reverse_cumsum = |t: &Tensor| t.flip(&[axis])?.cumsum(axis)?.flip(&[axis]);
    match kind {
        ScanOp::Sum => reverse_cumsum(g),
        ScanOp::Prod => reverse_cumsum(&g.mul(out)?)?.div(x),
    }
}

/// Gradient of softmax, or of log-softmax when `log`, along `axis` given the forward
/// output `y`.
pub(super) fn softmax_vjp(y: &Tensor, g: &Tensor, axis: usize, log: bool) -> TensorResult<Tensor> {
    y.softmax_backward(g, axis, log)
}
