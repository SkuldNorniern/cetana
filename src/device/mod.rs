use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, Weak};

use numina::DeviceApi;
use zengpu::{BackendPreference, Instance};

mod adapter;
mod buffer;
mod error;
mod pipeline;
mod pool;
mod profile;

use pipeline::CachedPipeline;

pub use buffer::DeviceBuffer;
pub use error::{DeviceError, Result};
pub use profile::prof_report;

pub(crate) use buffer::elem_bytes;
pub(crate) use error::{expect_dtype, expect_len};
pub(crate) use profile::{DISPATCH_NS, N_DISPATCH, prof};

pub struct Gpu {
    pub(crate) device: Arc<zengpu::Device>,
    #[allow(dead_code)]
    instance: Instance,
    pub(crate) backend: BackendPreference,
    api: DeviceApi,
    ordinal: usize,
    me: Weak<Gpu>,
    device_name: String,
    /// Kernel cache keyed by a caller-supplied kernel name. The backend entry-point
    /// name cannot be the key: ZSL emits every HIP kernel as `zsl_kernel`, so keying
    /// on it would silently hand one kernel's pipeline to another. Compiling a shader
    /// goes through hiprtc/naga per call otherwise — orders of magnitude slower than
    /// the kernel itself.
    pipelines: Mutex<HashMap<String, CachedPipeline>>,
    /// Free-list of device buffers keyed by byte size; avoids alloc/free per op and keeps
    /// differently-sized dtype allocations separate.
    pool: Mutex<HashMap<usize, Vec<zengpu::BufferHandle>>>,
}

impl Gpu {
    pub fn device_name(&self) -> String {
        self.device_name.clone()
    }

    pub fn backend(&self) -> BackendPreference {
        self.backend
    }

    pub fn api(&self) -> DeviceApi {
        self.api
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    pub(crate) fn handle(&self) -> Result<Arc<Gpu>> {
        self.me.upgrade().ok_or(DeviceError::Released)
    }

    pub fn device_ref(&self) -> &dyn zengpu::GpuDevice {
        self.device.as_dyn()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let mut destroyed = HashSet::new();
        for bucket in self.pool.lock().unwrap().drain() {
            for buf in bucket.1 {
                if destroyed.insert(buf) {
                    self.device.destroy_buffer(buf);
                }
            }
        }
        for (_, cached) in self.pipelines.lock().unwrap().drain() {
            self.device.destroy_pipeline(cached.pipeline);
            self.device.destroy_shader(cached.shader);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn gpu_is_send_and_sync() {
        assert_send_sync::<Gpu>();
        assert_send_sync::<DeviceBuffer>();
    }

    #[test]
    fn dropped_buffer_returns_to_pool() {
        let Ok(gpu) = Gpu::new() else {
            println!("skipping dropped_buffer_returns_to_pool: no adapter");
            return;
        };
        let first = gpu.alloc_dev(64).unwrap();
        let handle = first.buf;
        drop(first);
        let second = gpu.alloc_dev(64).unwrap();
        assert_eq!(second.buf, handle);
    }
}
