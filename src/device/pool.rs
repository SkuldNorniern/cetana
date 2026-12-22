use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use zengpu::{BufferDesc, BufferUsage, MemoryUsage};

use super::Gpu;

/// Recycled buffers kept per size bucket: at least this many, or as many as were ever live at
/// once...
const POOL_BUCKET_CAP: usize = 32;
/// ...and more while the bucket holds at most this many idle bytes. A transformer step has more
/// live activations of one shape than the count cap, and each overflow frees and reallocates.
const POOL_BUCKET_BYTES: usize = 64 << 20;

/// Buffers of one size handed out and not yet pooled again, and the most there have been.
#[derive(Default)]
struct SizeUse {
    live: usize,
    most: usize,
}

#[derive(Default)]
pub(super) struct PoolStats {
    live: AtomicU64,
    peak: AtomicU64,
    reserved: AtomicU64,
    allocations: AtomicU64,
    device_allocations: AtomicU64,
    sizes: Mutex<HashMap<usize, SizeUse>>,
}

/// Device memory counters, like `torch.cuda.memory_stats` reduced to what training needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryStats {
    /// Bytes held by buffers handed out and not yet dropped, or bound by a live recording.
    pub allocated_bytes: u64,
    /// Highest `allocated_bytes` since creation or the last peak reset.
    pub peak_allocated_bytes: u64,
    /// Bytes owned by the device, in use or idle in the pool.
    pub reserved_bytes: u64,
    /// Buffers handed out since creation.
    pub allocation_count: u64,
    /// Buffers created on the device because the pool had none to reuse.
    pub device_allocation_count: u64,
}

impl PoolStats {
    fn take(&self, byte_size: usize) {
        let bytes = byte_size as u64;
        let live = self.live.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak.fetch_max(live, Ordering::Relaxed);
        self.allocations.fetch_add(1, Ordering::Relaxed);
        let mut sizes = self.sizes.lock().unwrap_or_else(PoisonError::into_inner);
        let size = sizes.entry(byte_size).or_default();
        size.live += 1;
        size.most = size.most.max(size.live);
    }

    /// Returns the most buffers of `byte_size` live at once so far.
    fn give(&self, byte_size: usize) -> usize {
        self.live.fetch_sub(byte_size as u64, Ordering::Relaxed);
        let mut sizes = self.sizes.lock().unwrap_or_else(PoisonError::into_inner);
        let size = sizes.entry(byte_size).or_default();
        size.live = size.live.saturating_sub(1);
        size.most
    }
}

impl Gpu {
    /// Current memory counters for this device.
    pub fn memory_stats(&self) -> MemoryStats {
        let stats = &self.stats;
        MemoryStats {
            allocated_bytes: stats.live.load(Ordering::Relaxed),
            peak_allocated_bytes: stats.peak.load(Ordering::Relaxed),
            reserved_bytes: stats.reserved.load(Ordering::Relaxed),
            allocation_count: stats.allocations.load(Ordering::Relaxed),
            device_allocation_count: stats.device_allocations.load(Ordering::Relaxed),
        }
    }

    /// Set the peak back to the bytes allocated now.
    pub fn reset_peak_memory_stats(&self) {
        let live = self.stats.live.load(Ordering::Relaxed);
        self.stats.peak.store(live, Ordering::Relaxed);
    }

    /// Take a pooled `byte_size` buffer or create one. Callers must return it
    /// with [`Self::recycle`] instead of destroying it.
    pub(crate) fn alloc(&self, byte_size: usize) -> zengpu::Result<zengpu::BufferHandle> {
        let buf = match self.reuse_held(byte_size) {
            Some(buf) => buf,
            None => {
                let buf = self.take_or_create(byte_size)?;
                self.stats.take(byte_size);
                buf
            }
        };
        self.note_alloc(buf, byte_size);
        Ok(buf)
    }

    fn take_or_create(&self, byte_size: usize) -> zengpu::Result<zengpu::BufferHandle> {
        if let Some(buf) = self
            .pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_mut(&byte_size)
            .and_then(Vec::pop)
        {
            return Ok(buf);
        }
        let result = self.device.create_buffer(BufferDesc {
            size: byte_size as u64,
            usage: BufferUsage::STORAGE
                | BufferUsage::READBACK
                | BufferUsage::TRANSFER_SRC
                | BufferUsage::TRANSFER_DST,
            memory: MemoryUsage::GpuOnly,
        });
        if result.is_ok() {
            self.stats
                .reserved
                .fetch_add(byte_size as u64, Ordering::Relaxed);
            self.stats
                .device_allocations
                .fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    /// Return `buf` to the pool, or keep it aside, still counted as allocated, while a
    /// recording binds it.
    pub(crate) fn recycle(&self, buf: zengpu::BufferHandle, byte_size: usize) {
        if self.keep_held(buf, byte_size) {
            return;
        }
        self.pool_buffer(buf, byte_size);
    }

    pub(super) fn pool_buffer(&self, buf: zengpu::BufferHandle, byte_size: usize) {
        let most = self.stats.give(byte_size);
        let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
        let already_pooled = pool
            .get(&byte_size)
            .is_some_and(|bucket| bucket.contains(&buf));
        debug_assert!(
            !already_pooled,
            "device buffer recycled twice: index={}, generation={}",
            buf.index(),
            buf.generation(),
        );
        // Keep the release-build guard as a last line of defence. Destroying a
        // duplicate here would free the allocation still represented by the
        // first pool entry, so the only safe response is to retain one entry.
        if already_pooled {
            return;
        }
        let bucket = pool.entry(byte_size).or_default();
        if bucket.len() < POOL_BUCKET_CAP.max(most)
            || (bucket.len() + 1) * byte_size <= POOL_BUCKET_BYTES
        {
            bucket.push(buf);
        } else {
            drop(pool);
            let _ = self.flush();
            self.device.destroy_buffer(buf);
            self.stats
                .reserved
                .fetch_sub(byte_size as u64, Ordering::Relaxed);
        }
    }
}
