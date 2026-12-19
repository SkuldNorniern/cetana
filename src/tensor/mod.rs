mod bytes;
mod creation;
mod dense;
mod error;
mod fused;
mod index;
#[cfg(feature = "gpu")]
mod kernel;
mod linalg;
mod ops;
mod reduce;
mod update;
mod view;

pub use dense::Tensor;
pub use error::{TensorError, TensorResult};
pub use fused::{scale_many, sum_of_squares};
pub use update::{AdamTensors, AdamUpdate, SgdUpdate, adam_update_many};
