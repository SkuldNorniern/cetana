mod error;
mod init;
mod linear;
mod module;

pub use error::{NnError, NnResult};
pub use init::Init;
pub use linear::Linear;
pub use module::Module;

#[cfg(test)]
pub(crate) fn gpu_device() -> Option<crate::device::Device> {
    #[cfg(feature = "gpu")]
    match crate::device::Device::default_gpu() {
        Ok(device) => return Some(device),
        Err(error) => println!("skipping gpu test: {error}"),
    }
    None
}
