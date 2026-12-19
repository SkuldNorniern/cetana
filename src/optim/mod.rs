mod adam;
mod error;
mod sgd;

pub use adam::{Adam, AdamConfig, AdamW};
pub use error::{OptimError, OptimResult};
pub use sgd::{Sgd, SgdConfig};

/// Updates parameters from their accumulated gradients.
///
/// State is kept in f32 on each parameter's device and parameters are updated in their
/// own dtype, so bf16 and f16 parameters round after every step and have no master copy.
/// Parameters without a gradient are skipped.
pub trait Optimizer {
    /// Apply one update to every parameter that has a gradient.
    fn step(&mut self) -> OptimResult<()>;

    /// Drop the gradient of every parameter.
    fn zero_grad(&self);

    /// Current learning rate.
    fn lr(&self) -> f64;

    /// Replace the learning rate.
    fn set_lr(&mut self, lr: f64);
}
