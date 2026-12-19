pub(crate) mod activation;
pub(crate) mod conv;
pub(crate) mod elementwise;
pub(crate) mod linalg;
pub(crate) mod pool;
pub(crate) mod reduce;
pub(crate) mod view;

use crate::tensor::{Tensor, TensorResult};

pub(crate) fn when(
    needed: bool,
    f: impl FnOnce() -> TensorResult<Tensor>,
) -> TensorResult<Option<Tensor>> {
    if needed { Ok(Some(f()?)) } else { Ok(None) }
}

pub(crate) fn scalar_like(t: &Tensor, value: f64) -> TensorResult<Tensor> {
    Tensor::full(&[1], value, t.dtype(), &t.device())
}
