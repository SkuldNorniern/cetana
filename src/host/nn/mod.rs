pub mod activation;
pub mod conv;
pub mod dropout;
pub mod embedding;
pub mod layernorm;
pub mod linear;
pub mod pooling;

use crate::{MlResult, tensor::HostTensor};
pub use activation::{Activation, ReLU, Sigmoid, Swish, Tanh};
pub use conv::{Conv2d, PaddingMode};
pub use dropout::Dropout;
pub use layernorm::LayerNorm;
pub use linear::Linear;
pub use pooling::{Pooling, PoolingType};
// use crate::host::optimizer::Parameter;

/// A trait representing a neural network module/layer.
///
/// This trait defines the basic interface that all neural network modules must implement.
/// Each module should be able to perform a forward pass on input data.
// pub trait Module {
//     /// Performs a forward pass through the module.
//     ///
//     /// # Arguments
//     /// * `input` - The input tensor to process
//     ///
//     /// # Returns
//     /// * `MlResult<HostTensor>` - The processed output tensor, or an error if the operation fails
//     fn forward(&self, input: &HostTensor) -> MlResult<HostTensor>;
// }

pub trait Layer {
    /// Performs a forward pass through the layer.
    fn forward(&self, input: &HostTensor) -> MlResult<HostTensor>;

    /// Performs a backward pass through the layer.
    fn backward(
        &mut self,
        input: &HostTensor,
        grad_output: &HostTensor,
        learning_rate: f32,
    ) -> MlResult<HostTensor>;

    // Returns the parameters of the layer.
    // fn parameters(&self) -> Vec<Parameter>;
}
