mod activation;
mod conv;
mod dropout;
mod embedding;
mod error;
mod init;
mod linear;
mod module;
mod norm;
mod pool;
mod sequential;

#[cfg(test)]
use crate::device::Device;

pub use activation::Activation;
pub use conv::{Conv2d, Conv2dConfig};
pub use dropout::Dropout;
pub use embedding::Embedding;
pub use error::{NnError, NnResult};
pub use init::Init;
pub use linear::Linear;
pub use module::Module;
pub use norm::{BatchNorm2d, LayerNorm};
pub use pool::{AdaptiveAvgPool2d, AvgPool2d, Flatten, MaxPool2d};
pub use sequential::Sequential;

#[cfg(test)]
pub(crate) fn gpu_device() -> Option<Device> {
    #[cfg(feature = "gpu")]
    match Device::default_gpu() {
        Ok(device) => return Some(device),
        Err(error) => println!("skipping gpu test: {error}"),
    }
    None
}
