mod activation;
mod conv;
mod elementwise;
mod linalg;
mod pool;
mod reduce;
mod view;

use super::error::AutodiffResult;
use crate::tensor::{Tensor, TensorResult};

pub(super) fn when(
    needed: bool,
    f: impl FnOnce() -> TensorResult<Tensor>,
) -> AutodiffResult<Option<Tensor>> {
    if needed { Ok(Some(f()?)) } else { Ok(None) }
}

pub(super) fn scalar_like(t: &Tensor, value: f64) -> TensorResult<Tensor> {
    Tensor::full(&[1], value, t.dtype(), &t.device())
}
