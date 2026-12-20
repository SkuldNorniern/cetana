use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::{ScanOp, Tensor, finite_max, reduced_count, reduced_dims, variance_divisor};
use crate::trace::Op;
use crate::trace::ReduceOp;
impl Var {
    fn reduce(&self, kind: ReduceOp, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        let x = self.value();
        let value = match kind {
            ReduceOp::Sum => x.sum(axes, keepdim)?,
            ReduceOp::Mean => x.mean(axes, keepdim)?,
            ReduceOp::Max => x.max(axes, keepdim)?,
            ReduceOp::Min => x.min(axes, keepdim)?,
            ReduceOp::Prod => x.prod(axes, keepdim)?,
        };
        let op = Op::Reduce {
            kind,
            axes: axes.to_vec(),
            keepdim,
        };
        Ok(Var::recorded(op, &[self], vec![x], vec![value], None))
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
        let op = Op::Softmax { axis, log: false };
        Ok(Var::recorded(
            op,
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
    }

    /// Log-softmax along `axis`.
    pub fn log_softmax(&self, axis: usize) -> AutodiffResult<Var> {
        let value = self.value().log_softmax(axis)?;
        let op = Op::Softmax { axis, log: true };
        Ok(Var::recorded(
            op,
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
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

    /// Product over `axes`; the gradient needs no division, so zeros are fine.
    pub fn prod(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        self.reduce(ReduceOp::Prod, axes, keepdim)
    }

    /// Running `kind` along `axis`.
    pub fn scan(&self, kind: ScanOp, axis: usize) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.scan(kind, axis)?;
        Ok(Var::recorded(
            Op::Scan { kind, axis },
            &[self],
            vec![x],
            vec![value],
            None,
        ))
    }

    /// Running sum along `axis`.
    pub fn cumsum(&self, axis: usize) -> AutodiffResult<Var> {
        self.scan(ScanOp::Sum, axis)
    }

    /// Running product along `axis`; zero elements get a non-finite gradient.
    pub fn cumprod(&self, axis: usize) -> AutodiffResult<Var> {
        self.scan(ScanOp::Prod, axis)
    }

    /// Variance over `axes` divided by `count - correction`.
    pub fn var(&self, axes: &[usize], correction: usize, keepdim: bool) -> AutodiffResult<Var> {
        let centered = self.sub(&self.mean(axes, true)?)?;
        let divisor = variance_divisor(reduced_count(&self.dims(), axes), correction);
        centered
            .mul(&centered)?
            .sum(axes, keepdim)?
            .div_scalar(divisor)
    }

    /// Standard deviation over `axes`.
    pub fn std(&self, axes: &[usize], correction: usize, keepdim: bool) -> AutodiffResult<Var> {
        self.var(axes, correction, keepdim)?.sqrt()
    }

    /// `ln(sum(exp(x)))` over `axes`, shifted by the maximum so it cannot overflow.
    pub fn logsumexp(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        let shift = Var::new(finite_max(&self.value(), axes)?);
        self.sub(&shift)?
            .exp()?
            .sum(axes, true)?
            .log()?
            .add(&shift)?
            .reshape(&reduced_dims(&self.dims(), axes, keepdim))
    }

    /// `p`-norm over `axes`: `sum(|x|^p)^(1/p)`, the largest `|x|` for infinite `p`.
    pub fn norm(&self, p: f64, axes: &[usize], keepdim: bool) -> AutodiffResult<Var> {
        let magnitude = self.abs()?;
        if p == f64::INFINITY {
            return magnitude.max(axes, keepdim);
        }
        if p == 1.0 {
            return magnitude.sum(axes, keepdim);
        }
        if p == 2.0 {
            return self.mul(self)?.sum(axes, keepdim)?.sqrt();
        }
        magnitude
            .pow_scalar(p)?
            .sum(axes, keepdim)?
            .pow_scalar(1.0 / p)
    }

    /// Values along `axis` in stable order, NaN largest, and the `I32` position each came
    /// from; the gradient flows back to those positions.
    pub fn sort(&self, axis: usize, descending: bool) -> AutodiffResult<(Var, Tensor)> {
        let x = self.value();
        let (values, index) = x.sort(axis, descending)?;
        let out = Var::recorded(
            Op::Sort { axis, descending },
            &[self],
            vec![x],
            vec![values, index.clone()],
            None,
        );
        Ok((out, index))
    }

    /// The `k` largest values along `axis`, or the smallest unless `largest`, with their
    /// `I32` positions.
    pub fn topk(&self, k: usize, axis: usize, largest: bool) -> AutodiffResult<(Var, Tensor)> {
        let (values, index) = self.sort(axis, largest)?;
        Ok((values.narrow(axis, 0, k)?, index.narrow(axis, 0, k)?))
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

    #[test]
    fn statistics_and_scans_match_finite_differences() {
        let x = [input(&[2, 3, 4], 23, -2.0, 2.0)];
        let pos = [input(&[2, 3, 4], 24, 0.5, 1.5)];
        for keepdim in [false, true] {
            check_numeric(&|v| v[0].var(&[1, 2], 1, keepdim), &x, 1e-6);
            check_numeric(&|v| v[0].std(&[0], 0, keepdim), &x, 1e-6);
            check_numeric(&|v| v[0].logsumexp(&[2], keepdim), &x, 1e-6);
            check_numeric(&|v| v[0].prod(&[0, 2], keepdim), &x, 1e-6);
            check_numeric(&|v| v[0].norm(3.0, &[1], keepdim), &pos, 1e-6);
        }
        check_numeric(&|v| v[0].norm(2.0, &[0, 1, 2], false), &x, 1e-6);
        check_numeric(&|v| v[0].cumsum(1)?.mul(&v[0]), &x, 1e-6);
        check_numeric(&|v| v[0].cumprod(2), &x, 1e-6);
        let op = |v: &[Var]| {
            v[0].cumsum(2)?
                .mul(&v[0].cumprod(1)?)?
                .add(&v[0].prod(&[1], true)?)?
                .add(&v[0].logsumexp(&[0], true)?)?
                .add(&v[0].var(&[2], 1, true)?)
        };
        check_device(&op, &x, DType::F32, 1e-4);
    }

    #[test]
    fn prod_gradient_survives_zeros() {
        use crate::device::Device;
        use crate::tensor::Tensor;
        let t = Tensor::from_slice(&[2.0f32, 0.0, 3.0, 0.0, 5.0, 4.0], &[2, 3], &Device::cpu())
            .unwrap();
        let x = Var::parameter(t);
        x.prod(&[1], false)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(
            x.grad().unwrap().to_vec::<f32>().unwrap(),
            [0.0, 6.0, 0.0, 20.0, 0.0, 0.0]
        );
    }

    #[test]
    fn sort_gradient_follows_positions() {
        let x = [input(&[3, 5], 25, -2.0, 2.0)];
        check_numeric(&|v| v[0].sort(1, false)?.0.exp(), &x, 1e-6);
        check_numeric(&|v| Ok(v[0].topk(2, 0, true)?.0), &x, 1e-6);
        check_device(&|v| v[0].topk(3, 1, false)?.0.exp(), &x, DType::F32, 1e-5);
    }
}
