#[cfg(feature = "gpu")]
mod adapter;
#[cfg(feature = "gpu")]
mod buffer;
#[cfg(feature = "gpu")]
mod error;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
mod pipeline;
mod placement;
#[cfg(feature = "gpu")]
mod pool;
#[cfg(feature = "gpu")]
mod profile;

#[cfg(feature = "gpu")]
pub use buffer::DeviceBuffer;
#[cfg(feature = "gpu")]
pub use error::{DeviceError, Result};
#[cfg(feature = "gpu")]
pub use gpu::Gpu;
pub use placement::{Device, DeviceInfo, devices};
#[cfg(feature = "gpu")]
pub use profile::prof_report;

#[cfg(feature = "gpu")]
pub(crate) use buffer::elem_bytes;
#[cfg(feature = "gpu")]
pub(crate) use error::{expect_dtype, expect_len};
#[cfg(feature = "gpu")]
pub(crate) use profile::{DISPATCH_NS, N_DISPATCH, prof};
