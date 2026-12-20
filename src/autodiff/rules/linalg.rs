use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::TensorError;
use crate::trace::vjp::linalg::matmul_vjp;
impl Var {
    /// Matrix product over the last two dimensions with batch broadcasting.
    pub fn matmul(&self, rhs: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), rhs.value());
        if a.rank() < 2 || b.rank() < 2 {
            return Err(TensorError::MatmulShape {
                left: a.dims().to_vec(),
                right: b.dims().to_vec(),
            }
            .into());
        }
        let value = a.matmul(&b)?;
        let need = [self.requires_grad(), rhs.requires_grad()];
        Ok(Var::from_op(value, &[self, rhs], move |g| {
            Ok(matmul_vjp(&a, &b, g, need)?)
        }))
    }
}

impl Var {
    /// Matrix product plus `bias` per output column, as one operation.
    pub fn matmul_bias(&self, rhs: &Var, bias: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), rhs.value());
        let value = a.matmul_bias(&b, &bias.value())?;
        let need = [self.requires_grad(), rhs.requires_grad()];
        Ok(Var::from_op(value, &[self, rhs, bias], move |g| {
            let mut grads = matmul_vjp(&a, &b, g, need)?;
            grads.push(Some(g.clone()));
            Ok(grads)
        }))
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::check::{check_device, check_numeric, input};

    #[test]
    fn matmul_matches_finite_differences() {
        let plain = [input(&[3, 4], 41, -1.0, 1.0), input(&[4, 2], 42, -1.0, 1.0)];
        check_numeric(&|v| v[0].matmul(&v[1]), &plain, 1e-6);
        let batched = [
            input(&[2, 3, 4], 43, -1.0, 1.0),
            input(&[2, 4, 2], 44, -1.0, 1.0),
        ];
        check_numeric(&|v| v[0].matmul(&v[1]), &batched, 1e-6);
        let shared = [
            input(&[2, 3, 4], 45, -1.0, 1.0),
            input(&[4, 5], 46, -1.0, 1.0),
        ];
        check_numeric(&|v| v[0].matmul(&v[1]), &shared, 1e-6);
        let broadcast = [
            input(&[3, 4], 47, -1.0, 1.0),
            input(&[2, 4, 5], 48, -1.0, 1.0),
        ];
        check_numeric(&|v| v[0].matmul(&v[1]), &broadcast, 1e-6);
        check_numeric(&|v| v[0].transpose(0, 1)?.matmul(&v[0]), &plain[..1], 1e-6);
        let linear = [
            input(&[2, 3, 4], 53, -1.0, 1.0),
            input(&[5, 4], 54, -1.0, 1.0),
        ];
        check_numeric(&|v| v[0].matmul(&v[1].transpose(0, 1)?), &linear, 1e-6);
        let biased = [
            input(&[2, 3, 4], 57, -1.0, 1.0),
            input(&[5, 4], 58, -1.0, 1.0),
            input(&[5], 59, -1.0, 1.0),
        ];
        check_numeric(
            &|v| v[0].matmul_bias(&v[1].transpose(0, 1)?, &v[2]),
            &biased,
            1e-6,
        );
    }

    #[test]
    fn matmul_agrees_on_device() {
        let batched = [
            input(&[2, 5, 7], 49, -1.0, 1.0),
            input(&[2, 7, 3], 50, -1.0, 1.0),
        ];
        check_device(&|v| v[0].matmul(&v[1]), &batched, DType::F32, 1e-3);
        let shared = [
            input(&[2, 5, 7], 51, -1.0, 1.0),
            input(&[7, 3], 52, -1.0, 1.0),
        ];
        check_device(&|v| v[0].matmul(&v[1]), &shared, DType::F32, 1e-3);
        check_device(&|v| v[0].matmul(&v[1]), &shared, DType::BF16, 5e-2);
        let linear = [
            input(&[2, 5, 7], 55, -1.0, 1.0),
            input(&[3, 7], 56, -1.0, 1.0),
        ];
        check_device(
            &|v| v[0].matmul(&v[1].transpose(0, 1)?),
            &linear,
            DType::F32,
            1e-3,
        );
        check_device(
            &|v| v[0].matmul(&v[1].transpose(0, 1)?),
            &linear,
            DType::BF16,
            5e-2,
        );
        let biased = [
            input(&[2, 5, 7], 60, -1.0, 1.0),
            input(&[3, 7], 61, -1.0, 1.0),
            input(&[3], 62, -1.0, 1.0),
        ];
        for dtype in [DType::F32, DType::BF16] {
            let tol = if dtype == DType::F32 { 1e-3 } else { 5e-2 };
            check_device(
                &|v| v[0].matmul_bias(&v[1].transpose(0, 1)?, &v[2]),
                &biased,
                dtype,
                tol,
            );
        }
        check_device(
            &|v| v[0].transpose(1, 2)?.matmul(&v[0]),
            &shared[..1],
            DType::F32,
            1e-3,
        );
    }
}
