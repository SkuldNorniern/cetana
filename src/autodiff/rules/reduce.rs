use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::{Tensor, TensorResult};

/// Gradient of a reduction over `axes` spread back to the input shape.
pub(super) fn expand_reduced(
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

impl Var {
    /// Sum over `axes`.
    pub fn sum(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        let value = self.value().sum(axes, keepdim)?;
        let (dims, axes) = (self.dims(), axes.to_vec());
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(expand_reduced(g, &dims, &axes, keepdim)?)])
        }))
    }

    /// Mean over `axes`.
    pub fn mean(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        let value = self.value().mean(axes, keepdim)?;
        let (dims, axes) = (self.dims(), axes.to_vec());
        let count: usize = axes
            .iter()
            .map(|&a| dims.get(a).copied().unwrap_or(1))
            .product();
        Ok(Var::from_op(value, &[self], move |g| {
            let spread = expand_reduced(g, &dims, &axes, keepdim)?;
            Ok(vec![Some(spread.div_scalar(count as f64)?)])
        }))
    }

    /// Sum of every element as a rank-0 value.
    pub fn sum_all(&self) -> AutodiffResult<Var> {
        let axes: Vec<usize> = (0..self.dims().len()).collect();
        self.sum(&axes, false)
    }

    /// Mean of every element as a rank-0 value.
    pub fn mean_all(&self) -> AutodiffResult<Var> {
        let axes: Vec<usize> = (0..self.dims().len()).collect();
        self.mean(&axes, false)
    }
}
