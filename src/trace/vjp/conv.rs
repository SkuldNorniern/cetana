use super::when;
use crate::tensor::{Conv2dSpec, Tensor, TensorResult};

/// Gradients of `x.conv2d(w, spec)` with respect to the input and the weights.
pub(super) fn conv2d_vjp(
    x: &Tensor,
    w: &Tensor,
    g: &Tensor,
    spec: &Conv2dSpec,
    need: [bool; 2],
) -> TensorResult<Vec<Option<Tensor>>> {
    Ok(vec![
        when(need[0], || g.conv2d_backward_input(w, x.dims(), spec))?,
        when(need[1], || g.conv2d_backward_weight(x, w.dims(), spec))?,
    ])
}
