use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::Pool2dSpec;

impl Var {
    /// Maximum over each window of `[n, c, h, w]`; the gradient goes to the first maximum.
    pub fn max_pool2d(&self, spec: &Pool2dSpec) -> AutodiffResult<Var> {
        let (value, indices) = self.value().max_pool2d(spec)?;
        let (dims, spec) = (self.dims(), *spec);
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.max_pool2d_backward(&indices, &dims, &spec)?)])
        }))
    }

    /// Mean over each window of `[n, c, h, w]`, counting zero padding in the divisor.
    pub fn avg_pool2d(&self, spec: &Pool2dSpec) -> AutodiffResult<Var> {
        let value = self.value().avg_pool2d(spec)?;
        let (dims, spec) = (self.dims(), *spec);
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.avg_pool2d_backward(&dims, &spec)?)])
        }))
    }

    /// Mean over the `out[0] x out[1]` regions that partition each image.
    pub fn adaptive_avg_pool2d(&self, out: [usize; 2]) -> AutodiffResult<Var> {
        let value = self.value().adaptive_avg_pool2d(out)?;
        let dims = self.dims();
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.adaptive_avg_pool2d_backward(&dims)?)])
        }))
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, input};
    use crate::tensor::Pool2dSpec;

    #[test]
    fn pooling_matches_finite_differences() {
        let x = [input(&[2, 3, 7, 6], 130, -1.0, 1.0)];
        let spec = Pool2dSpec {
            kernel: [3, 2],
            stride: [2, 1],
            padding: [1, 1],
        };
        check_numeric(&|v| v[0].max_pool2d(&spec), &x, 1e-6);
        check_numeric(&|v| v[0].max_pool2d(&Pool2dSpec::new(2)), &x, 1e-6);
        check_numeric(&|v| v[0].avg_pool2d(&spec), &x, 1e-6);
        check_numeric(&|v| v[0].adaptive_avg_pool2d([3, 4]), &x, 1e-6);
        check_numeric(&|v| v[0].adaptive_avg_pool2d([1, 1]), &x, 1e-6);
    }

    #[test]
    fn pooling_agrees_on_device() {
        let x = [input(&[2, 3, 9, 8], 131, -1.0, 1.0)];
        let spec = Pool2dSpec {
            kernel: [3, 3],
            stride: [2, 2],
            padding: [1, 1],
        };
        let chain = |v: &[Var]| {
            v[0].max_pool2d(&spec)?
                .avg_pool2d(&Pool2dSpec::new(2))?
                .adaptive_avg_pool2d([2, 2])
        };
        check_device(&chain, &x, DType::F32, 1e-3);
        check_device(&chain, &x, DType::BF16, 5e-2);
    }
}
