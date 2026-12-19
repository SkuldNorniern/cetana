use super::scalar_like;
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

    /// Maximum over `axes`; ties share the gradient.
    pub fn max(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.max(axes, keepdim)?;
        let (saved, axes) = (value.clone(), axes.to_vec());
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(extremum_grad(g, &x, &saved, &axes, keepdim)?)])
        }))
    }

    /// Minimum over `axes`; ties share the gradient.
    pub fn min(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.min(axes, keepdim)?;
        let (saved, axes) = (value.clone(), axes.to_vec());
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(extremum_grad(g, &x, &saved, &axes, keepdim)?)])
        }))
    }

    /// Softmax along `axis`.
    pub fn softmax(&self, axis: usize) -> AutodiffResult<Var> {
        let value = self.value().softmax(axis)?;
        let y = value.clone();
        Ok(Var::from_op(value, &[self], move |g| {
            let dot = g.mul(&y)?.sum(&[axis], true)?;
            Ok(vec![Some(y.mul(&g.sub(&dot)?)?)])
        }))
    }

    /// Log-softmax along `axis`.
    pub fn log_softmax(&self, axis: usize) -> AutodiffResult<Var> {
        let value = self.value().log_softmax(axis)?;
        let y = value.clone();
        Ok(Var::from_op(value, &[self], move |g| {
            let total = g.sum(&[axis], true)?;
            Ok(vec![Some(g.sub(&y.exp()?.mul(&total)?)?)])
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
        let op = |v: &[crate::autodiff::Var]| {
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
        use crate::autodiff::Var;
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
