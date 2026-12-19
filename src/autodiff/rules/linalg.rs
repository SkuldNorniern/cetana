use super::when;
use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::{Tensor, TensorError, TensorResult};

fn swap_last(t: &Tensor) -> TensorResult<Tensor> {
    t.transpose(t.rank() - 2, t.rank() - 1)
}

fn is_transposed_matrix(b: &Tensor) -> bool {
    b.rank() == 2 && !b.is_contiguous() && b.transpose(0, 1).is_ok_and(|t| t.is_contiguous())
}

fn weight_grad(a: &Tensor, b: &Tensor, g: &Tensor) -> TensorResult<Tensor> {
    let folded = b.rank() == 2 && a.rank() > 2;
    let (rows, grows) = if folded {
        let k = a.dims()[a.rank() - 1];
        let n = g.dims()[g.rank() - 1];
        (
            a.reshape(&[a.numel() / k, k])?,
            g.reshape(&[g.numel() / n, n])?,
        )
    } else {
        (a.clone(), g.clone())
    };
    if is_transposed_matrix(b) && rows.rank() == 2 {
        return swap_last(&grows)?.matmul(&rows)?.transpose(0, 1);
    }
    swap_last(&rows)?.matmul(&grows)
}

/// Gradients of `a.matmul(b)` with respect to both operands.
pub(crate) fn matmul_vjp(
    a: &Tensor,
    b: &Tensor,
    g: &Tensor,
    need: [bool; 2],
) -> TensorResult<Vec<Option<Tensor>>> {
    Ok(vec![
        when(need[0], || g.matmul(&swap_last(b)?))?,
        when(need[1], || weight_grad(a, b, g))?,
    ])
}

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
        check_device(
            &|v| v[0].transpose(1, 2)?.matmul(&v[0]),
            &shared[..1],
            DType::F32,
            1e-3,
        );
    }
}
