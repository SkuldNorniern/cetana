use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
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
