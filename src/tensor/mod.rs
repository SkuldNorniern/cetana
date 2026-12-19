mod creation;
mod dense;
mod error;
mod host;
mod view;

pub use dense::Tensor;
pub use error::{TensorError, TensorResult};
pub use host::*;
