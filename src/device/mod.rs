#[cfg(feature = "gpu")]
mod adapter;
#[cfg(feature = "gpu")]
mod buffer;
#[cfg(feature = "gpu")]
mod error;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
mod gpu_time;
#[cfg(feature = "gpu")]
mod inline;
#[cfg(feature = "gpu")]
mod peer;
#[cfg(feature = "gpu")]
mod pipeline;
mod placement;
#[cfg(feature = "gpu")]
mod pool;
#[cfg(feature = "gpu")]
mod profile;
#[cfg(feature = "gpu")]
mod recording;
#[cfg(feature = "gpu")]
mod transfer;

#[cfg(feature = "gpu")]
pub use buffer::DeviceBuffer;
#[cfg(feature = "gpu")]
pub use error::{DeviceError, Result};
#[cfg(feature = "gpu")]
pub use gpu::Gpu;
#[cfg(feature = "gpu")]
pub(crate) use gpu_time::collect_gpu_times;
pub use placement::{Device, DeviceInfo, devices};
#[cfg(feature = "gpu")]
pub use pool::MemoryStats;
#[cfg(feature = "gpu")]
pub use profile::{downloads, launches, prof_report};
#[cfg(feature = "gpu")]
pub use recording::CaptureFault;
#[cfg(feature = "gpu")]
pub use transfer::{HostBytes, PendingDownload, PendingUpload};

#[cfg(feature = "gpu")]
pub(crate) use buffer::{elem_bytes, write_epoch};
#[cfg(feature = "gpu")]
pub(crate) use error::{expect_dtype, expect_len};
#[cfg(feature = "gpu")]
pub(crate) use inline::{Inline, MAX_BINDINGS};
#[cfg(feature = "gpu")]
pub(crate) use peer::copy_lane_enabled;
#[cfg(feature = "gpu")]
pub(crate) use pipeline::Kernel;
#[cfg(feature = "gpu")]
pub(crate) use recording::Recording;
