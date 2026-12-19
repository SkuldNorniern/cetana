mod creation;
mod dense;
mod error;
mod index;
#[cfg(feature = "gpu")]
mod kernel;
mod linalg;
mod ops;
mod reduce;
mod view;

pub use dense::Tensor;
pub use error::{TensorError, TensorResult};
