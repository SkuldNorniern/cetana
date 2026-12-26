use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::{Pool1dSpec, Pool2dSpec, adaptive_max_pool2d, drop_line, lift_line};
use crate::trace::Op;

impl Var {
    /// Maximum over each window of `[n, c, h, w]`; the gradient goes to the first maximum.
    pub fn max_pool2d(&self, spec: &Pool2dSpec) -> AutodiffResult<Var> {
        let (value, indices) = self.value().max_pool2d(spec)?;
        Var::recorded(
            Op::MaxPool2d(*spec),
            &[self],
            vec![self.value()],
            vec![value, indices],
            None,
        )
    }

    /// Mean over each window of `[n, c, h, w]`, counting zero padding in the divisor.
    pub fn avg_pool2d(&self, spec: &Pool2dSpec) -> AutodiffResult<Var> {
        let value = self.value().avg_pool2d(spec)?;
        Var::recorded(
            Op::AvgPool2d(*spec),
            &[self],
            vec![self.value()],
            vec![value],
            None,
        )
    }

    /// [`Tensor::max_pool1d`](crate::tensor::Tensor::max_pool1d) without the indices.
    pub fn max_pool1d(&self, spec: &Pool1dSpec) -> AutodiffResult<Var> {
        drop_line(&lift_line(self)?.max_pool2d(&spec.planar())?)
    }

    /// [`Tensor::avg_pool1d`](crate::tensor::Tensor::avg_pool1d).
    pub fn avg_pool1d(&self, spec: &Pool1dSpec) -> AutodiffResult<Var> {
        drop_line(&lift_line(self)?.avg_pool2d(&spec.planar())?)
    }

    /// Maximum of each adaptive region; the gradient goes to the first maximum.
    pub fn adaptive_max_pool2d(&self, out: [usize; 2]) -> AutodiffResult<Var> {
        Ok(adaptive_max_pool2d(self, out)?.0)
    }

    /// Mean over the `out[0] x out[1]` regions that partition each image.
    pub fn adaptive_avg_pool2d(&self, out: [usize; 2]) -> AutodiffResult<Var> {
        let value = self.value().adaptive_avg_pool2d(out)?;
        Var::recorded(
            Op::AdaptiveAvgPool2d(out),
            &[self],
            vec![self.value()],
            vec![value],
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, input};
    use crate::tensor::{Pool1dSpec, Pool2dSpec};

    #[test]
    fn pooling_matches_finite_differences() {
        let x = [input(&[2, 3, 7, 6], 130, -1.0, 1.0)];
        let spec = Pool2dSpec {
            kernel: [3, 2],
            stride: [2, 1],
            padding: [1, 1],
            ..Pool2dSpec::new(1)
        };
        check_numeric(&|v| v[0].max_pool2d(&spec), &x, 1e-6);
        check_numeric(&|v| v[0].max_pool2d(&Pool2dSpec::new(2)), &x, 1e-6);
        check_numeric(&|v| v[0].avg_pool2d(&spec), &x, 1e-6);
        check_numeric(&|v| v[0].adaptive_avg_pool2d([3, 4]), &x, 1e-6);
        check_numeric(&|v| v[0].adaptive_avg_pool2d([1, 1]), &x, 1e-6);
    }

    #[test]
    fn pooling_options_match_finite_differences() {
        let x = [input(&[2, 2, 7, 6], 132, -1.0, 1.0)];
        let ceil = Pool2dSpec {
            ceil_mode: true,
            ..Pool2dSpec::new(2)
        };
        let padded = Pool2dSpec {
            kernel: [3, 3],
            stride: [2, 2],
            padding: [1, 1],
            ceil_mode: true,
            count_include_pad: false,
            ..Pool2dSpec::new(1)
        };
        let dilated = Pool2dSpec {
            kernel: [2, 2],
            stride: [1, 2],
            dilation: [2, 3],
            ..Pool2dSpec::new(1)
        };
        for spec in [ceil, padded] {
            check_numeric(&|v| v[0].avg_pool2d(&spec), &x, 1e-6);
            check_numeric(&|v| v[0].max_pool2d(&spec), &x, 1e-6);
        }
        check_numeric(&|v| v[0].max_pool2d(&dilated), &x, 1e-6);
    }

    #[test]
    fn line_and_adaptive_max_pools_match_finite_differences() {
        let x = [input(&[2, 3, 9], 133, -1.0, 1.0)];
        let spec = Pool1dSpec {
            stride: 2,
            padding: 1,
            ..Pool1dSpec::new(3)
        };
        check_numeric(&|v| v[0].max_pool1d(&spec), &x, 1e-6);
        check_numeric(&|v| v[0].avg_pool1d(&spec), &x, 1e-6);
        check_device(&|v| v[0].max_pool1d(&spec), &x, DType::F32, 1e-4);
        let image = [input(&[2, 3, 7, 5], 134, -1.0, 1.0)];
        for out in [[1, 1], [3, 2], [4, 5]] {
            check_numeric(&|v| v[0].adaptive_max_pool2d(out), &image, 1e-6);
            check_device(&|v| v[0].adaptive_max_pool2d(out), &image, DType::F32, 1e-4);
        }
    }

    #[test]
    fn pooling_agrees_on_device() {
        let x = [input(&[2, 3, 9, 8], 131, -1.0, 1.0)];
        let spec = Pool2dSpec {
            kernel: [3, 3],
            stride: [2, 2],
            padding: [1, 1],
            ..Pool2dSpec::new(1)
        };
        let odd = Pool2dSpec {
            ceil_mode: true,
            count_include_pad: false,
            ..spec
        };
        let dilated = Pool2dSpec {
            kernel: [2, 3],
            stride: [1, 2],
            dilation: [2, 1],
            ..Pool2dSpec::new(1)
        };
        let chain = |v: &[Var]| {
            v[0].max_pool2d(&dilated)?
                .max_pool2d(&spec)?
                .avg_pool2d(&odd)?
                .avg_pool2d(&Pool2dSpec::new(2))?
                .adaptive_avg_pool2d([2, 2])
        };
        check_device(&chain, &x, DType::F32, 1e-3);
        check_device(&chain, &x, DType::BF16, 5e-2);
    }
}
