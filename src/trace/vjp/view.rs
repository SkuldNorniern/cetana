use crate::tensor::{Tensor, TensorResult};

/// Gradient of `reshape` for an input of `dims`.
pub(super) fn reshape_vjp(g: &Tensor, dims: &[usize]) -> TensorResult<Tensor> {
    g.reshape(dims)
}

/// Gradient of `permute(perm)`.
pub(super) fn permute_vjp(g: &Tensor, perm: &[usize]) -> TensorResult<Tensor> {
    let mut inverse = vec![0; perm.len()];
    for (at, &axis) in perm.iter().enumerate() {
        inverse[axis] = at;
    }
    g.permute(&inverse)
}

/// Gradient of `slice` for an input of `dims`.
pub(super) fn slice_vjp(
    g: &Tensor,
    dims: &[usize],
    axis: usize,
    start: usize,
    end: usize,
    step: usize,
) -> TensorResult<Tensor> {
    g.scatter_slice(dims, axis, start, end, step)
}

/// Gradient of `gather` for a source of `dims`.
pub(super) fn gather_vjp(
    g: &Tensor,
    axis: usize,
    index: &Tensor,
    dims: &[usize],
) -> TensorResult<Tensor> {
    g.scatter_add(axis, index, dims)
}
