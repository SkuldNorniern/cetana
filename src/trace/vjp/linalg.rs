use super::when;
use crate::tensor::{Tensor, TensorResult};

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
pub(super) fn matmul_vjp(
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
