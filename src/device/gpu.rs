use std::collections::{HashMap, HashSet};
use std::mem::take;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use numina::DeviceApi;
use zengpu::{BackendPreference, GpuDevice, Instance};

use super::error::{DeviceError, DeviceResult};
use super::gpu_time::GpuTimes;
use super::inline::FastBuild;
use super::pipeline::{CachedPipeline, Kernel, Queued};
use super::pool::PoolStats;
use super::recording::Held;

pub struct Gpu {
    pub(crate) device: Arc<zengpu::Device>,
    pub(super) _instance: Instance,
    pub(crate) backend: BackendPreference,
    /// SMs or CUs, 0 when the backend does not say. Sizes split-k grids.
    pub(crate) compute_units: u32,
    pub(super) api: DeviceApi,
    pub(super) ordinal: usize,
    pub(super) me: Weak<Gpu>,
    pub(super) device_name: String,
    /// Kernel cache keyed by a caller-supplied kernel name. The backend entry-point
    /// name cannot be the key: ZSL emits every HIP kernel as `zsl_kernel`, so keying
    /// on it would silently hand one kernel's pipeline to another. Compiling a shader
    /// goes through hiprtc/naga per call otherwise — orders of magnitude slower than
    /// the kernel itself.
    pub(super) pipelines: Mutex<HashMap<Kernel, CachedPipeline, FastBuild>>,
    /// Key each pipeline was built for, read by the profiler.
    pub(super) pipeline_keys: Mutex<HashMap<zengpu::PipelineHandle, Kernel, FastBuild>>,
    /// Free-list of device buffers keyed by byte size; avoids alloc/free per op and keeps
    /// differently-sized dtype allocations separate.
    pub(super) pool: Mutex<HashMap<usize, Vec<zengpu::BufferHandle>>>,
    /// Kernel-parameter buffers keyed by content. Training repeats the same shapes every
    /// step, so each distinct walk uploads once.
    pub(super) metas: Mutex<HashMap<Vec<i32>, zengpu::BufferHandle, FastBuild>>,
    /// Zeroed `u32` tile counts of split gemms, made on first use. Each gemm sets the counts it
    /// used back to zero.
    pub(super) split_counts: Mutex<Option<zengpu::BufferHandle>>,
    /// Launches not yet known to be finished. A stream runs them in order, so waiting on
    /// the last one covers all of them.
    pub(super) pending: Mutex<Vec<zengpu::Submission>>,
    /// Host-to-device writes still in flight, each holding its staging memory.
    pub(super) writes: Mutex<Vec<zengpu::Submission>>,
    /// Launches recorded but not yet handed to the device, submitted together.
    pub(super) queue: Mutex<Vec<Queued>>,
    /// Batches the profiler timed on the device, not yet read back.
    pub(super) times: Mutex<GpuTimes>,
    /// Host slots peer copies stage through, kept so repeated copies allocate nothing.
    pub(super) host_slots: Mutex<Vec<Vec<u8>>>,
    /// Idle pinned host allocations keyed by exact byte size, reused by async transfers.
    pub(super) host_pinned: Mutex<HashMap<usize, Vec<zengpu::HostBuffer>>>,
    /// Buffers live recordings bind, by slot index.
    pub(super) holds: Mutex<HashMap<u32, Held, FastBuild>>,
    /// Number of entries in `holds`, read without the lock when buffers are freed.
    pub(super) holding: AtomicUsize,
    pub(super) stats: PoolStats,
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

    pub(crate) fn handle(&self) -> DeviceResult<Arc<Gpu>> {
        self.me.upgrade().ok_or(DeviceError::Released)
    }

    pub(crate) fn device_ref(&self) -> &dyn zengpu::GpuDevice {
        self.device.as_dyn()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.synchronize();
        self.host_pinned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        let times = take(&mut *self.times.lock().unwrap_or_else(PoisonError::into_inner));
        for pool in times.into_pools() {
            self.device.destroy_timestamp_pool(pool);
        }
        let mut destroyed = HashSet::new();
        for (_, buf) in self
            .metas
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain()
        {
            if destroyed.insert(buf) {
                self.device.destroy_buffer(buf);
            }
        }
        let counts = self
            .split_counts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(buf) = counts
            && destroyed.insert(buf)
        {
            self.device.destroy_buffer(buf);
        }
        for bucket in self
            .pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain()
        {
            for buf in bucket.1 {
                if destroyed.insert(buf) {
                    self.device.destroy_buffer(buf);
                }
            }
        }
        for (_, cached) in self
            .pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain()
        {
            self.device.destroy_pipeline(cached.pipeline);
            self.device.destroy_shader(cached.shader);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::DeviceBuffer;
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

    #[test]
    fn pool_keeps_as_many_buffers_as_were_live_at_once() {
        let Ok(gpu) = Gpu::new() else {
            println!("skipping pool_keeps_as_many_buffers_as_were_live_at_once: no adapter");
            return;
        };
        let take = || {
            (0..40)
                .map(|_| gpu.alloc_dev(1 << 20).unwrap())
                .collect::<Vec<_>>()
        };
        drop(take());
        let created = gpu.memory_stats().device_allocation_count;
        drop(take());
        assert_eq!(gpu.memory_stats().device_allocation_count, created);
    }

    #[test]
    fn idle_larger_buffer_serves_a_request_and_returns_to_its_size() {
        let Ok(gpu) = Gpu::new() else {
            println!("skipping idle_larger_buffer_serves_a_request: no adapter");
            return;
        };
        let big = gpu.alloc_dev(3 << 18).unwrap();
        let handle = big.buf;
        drop(big);
        let created = gpu.memory_stats().device_allocation_count;
        let small = gpu.alloc_dev(2 << 18).unwrap();
        assert_eq!(small.buf, handle);
        drop(small);
        let again = gpu.alloc_dev(3 << 18).unwrap();
        assert_eq!(again.buf, handle);
        assert_eq!(gpu.memory_stats().device_allocation_count, created);
    }

    #[test]
    fn memory_stats_track_live_peak_and_reserved() {
        let Ok(gpu) = Gpu::new() else {
            println!("skipping memory_stats_track_live_peak_and_reserved: no adapter");
            return;
        };
        let base = gpu.memory_stats();
        let buf = gpu.alloc_dev(1 << 20).unwrap();
        let held = gpu.memory_stats();
        assert_eq!(held.allocated_bytes, base.allocated_bytes + (4 << 20));
        assert!(held.reserved_bytes >= held.allocated_bytes);
        assert_eq!(held.allocation_count, base.allocation_count + 1);
        drop(buf);
        let freed = gpu.memory_stats();
        assert_eq!(freed.allocated_bytes, base.allocated_bytes);
        assert!(freed.peak_allocated_bytes >= held.allocated_bytes);
        assert_eq!(freed.reserved_bytes, held.reserved_bytes);
        gpu.reset_peak_memory_stats();
        assert_eq!(
            gpu.memory_stats().peak_allocated_bytes,
            freed.allocated_bytes
        );
    }
}
