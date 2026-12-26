use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::{Conv2dSpec, Unfold2dSpec};
use crate::trace::Op;
impl Var {
    /// Cross-correlation of `[n, c, h, w]` with `[o, c / groups, kh, kw]` weights.
    pub fn conv2d(&self, weight: &Var, spec: &Conv2dSpec) -> AutodiffResult<Var> {
        let (x, w) = (self.value(), weight.value());
        let value = x.conv2d(&w, spec)?;
        Var::recorded(
            Op::Conv2d(*spec),
            &[self, weight],
            vec![x, w],
            vec![value],
            None,
        )
    }
}

impl Var {
    /// [`Tensor::unfold2d`](crate::tensor::Tensor::unfold2d).
    pub fn unfold2d(&self, spec: &Unfold2dSpec) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.unfold2d(spec)?;
        Var::recorded(Op::Unfold2d(*spec), &[self], vec![x], vec![value], None)
    }

    /// [`Tensor::fold2d`](crate::tensor::Tensor::fold2d).
    pub fn fold2d(&self, output: [usize; 2], spec: &Unfold2dSpec) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.fold2d(output, spec)?;
        let op = Op::Fold2d {
            output,
            spec: *spec,
        };
        Var::recorded(op, &[self], vec![x], vec![value], None)
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::check::{check_device, check_numeric, input};
    use crate::tensor::Conv2dSpec;

    #[test]
    fn conv2d_matches_finite_differences() {
        let cases = [
            ([2, 3, 5, 6], [4, 3, 3, 2], Conv2dSpec::default()),
            (
                [2, 4, 6, 5],
                [4, 2, 2, 3],
                Conv2dSpec {
                    stride: [2, 1],
                    padding: [1, 2],
                    dilation: [1, 2],
                    groups: 2,
                },
            ),
            (
                [1, 3, 5, 5],
                [3, 1, 3, 3],
                Conv2dSpec {
                    stride: [1, 2],
                    padding: [2, 1],
                    dilation: [2, 1],
                    groups: 3,
                },
            ),
        ];
        for (i, (xd, wd, spec)) in cases.iter().enumerate() {
            let x = input(xd, 100 + i as u64, -1.0, 1.0);
            let w = input(wd, 110 + i as u64, -1.0, 1.0);
            check_numeric(&|v| v[0].conv2d(&v[1], spec), &[x, w], 1e-6);
        }
    }

    #[test]
    fn conv2d_agrees_on_device() {
        let spec = Conv2dSpec {
            stride: [2, 1],
            padding: [1, 1],
            dilation: [1, 1],
            groups: 2,
        };
        let inputs = [
            input(&[3, 4, 9, 8], 120, -1.0, 1.0),
            input(&[6, 2, 3, 3], 121, -1.0, 1.0),
        ];
        check_device(&|v| v[0].conv2d(&v[1], &spec), &inputs, DType::F32, 1e-3);
        check_device(&|v| v[0].conv2d(&v[1], &spec), &inputs, DType::BF16, 5e-2);
    }
}
