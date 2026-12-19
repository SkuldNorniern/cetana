use super::scalar_like;
use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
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

impl Var {
    fn reduce(&self, kind: ReduceOp, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        let x = self.value();
        let value = match kind {
            ReduceOp::Sum => x.sum(axes, keepdim)?,
            ReduceOp::Mean => x.mean(axes, keepdim)?,
            ReduceOp::Max => x.max(axes, keepdim)?,
            ReduceOp::Min => x.min(axes, keepdim)?,
        };
        let (saved, axes) = (value.clone(), axes.to_vec());
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(reduce_vjp(kind, &x, &saved, g, &axes, keepdim)?)])
        }))
    }

    /// Sum over `axes`.
    pub fn sum(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        self.reduce(ReduceOp::Sum, axes, keepdim)
    }

    /// Mean over `axes`.
    pub fn mean(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        self.reduce(ReduceOp::Mean, axes, keepdim)
    }

    /// Maximum over `axes`; ties share the gradient.
    pub fn max(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        self.reduce(ReduceOp::Max, axes, keepdim)
    }

    /// Minimum over `axes`; ties share the gradient.
    pub fn min(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        self.reduce(ReduceOp::Min, axes, keepdim)
    }

    /// Softmax along `axis`.
    pub fn softmax(&self, axis: usize) -> AutodiffResult<Var> {
        let value = self.value().softmax(axis)?;
        let y = value.clone();
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(softmax_vjp(&y, g, axis, false)?)])
        }))
    }

    /// Log-softmax along `axis`.
    pub fn log_softmax(&self, axis: usize) -> AutodiffResult<Var> {
        let value = self.value().log_softmax(axis)?;
        let y = value.clone();
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(softmax_vjp(&y, g, axis, true)?)])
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

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, input};

    #[test]
    fn reductions_match_finite_differences() {
        let x = [input(&[2, 3, 4], 21, -2.0, 2.0)];
        for keepdim in [false, true] {
            check_numeric(&|v| v[0].sum(&[0, 2], keepdim), &x, 1e-6);
            check_numeric(&|v| v[0].mean(&[1], keepdim), &x, 1e-6);
            check_numeric(&|v| v[0].max(&[2], keepdim), &x, 1e-6);
            check_numeric(&|v| v[0].min(&[0, 1], keepdim), &x, 1e-6);
        }
        check_numeric(&|v| v[0].softmax(1), &x, 1e-5);
        check_numeric(&|v| v[0].log_softmax(2), &x, 1e-5);
        check_numeric(&|v| v[0].max(&[0, 1, 2], false), &x, 1e-6);
    }

    #[test]
    fn reductions_agree_on_device() {
        let x = [input(&[3, 5, 4], 22, -2.0, 2.0)];
        let op = |v: &[Var]| {
            let soft = v[0].softmax(1)?.mul(&v[0].log_softmax(2)?)?;
            soft.max(&[1], true)?
                .add(&v[0].mean(&[1], true)?)?
                .min(&[2], false)
        };
        check_device(&op, &x, DType::F32, 1e-3);
        check_device(&|v| v[0].sum(&[0, 2], false), &x, DType::BF16, 5e-2);
    }

    #[test]
    fn max_splits_ties() {
        use crate::device::Device;
        use crate::tensor::Tensor;
        let t = Tensor::from_slice(&[1.0f32, 3.0, 3.0, 2.0], &[4], &Device::cpu()).unwrap();
        let x = Var::parameter(t);
        x.max(&[0], false).unwrap().backward().unwrap();
        assert_eq!(
            x.grad().unwrap().to_vec::<f32>().unwrap(),
            [0.0, 0.5, 0.5, 0.0]
        );
    }
}
