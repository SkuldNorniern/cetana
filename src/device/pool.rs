use std::sync::PoisonError;
use std::sync::atomic::Ordering;
use std::time::Instant;

use zengpu::{BufferDesc, BufferUsage, MemoryUsage};

use super::Gpu;
use super::profile::{ALLOC_NS, prof};

/// Max recycled buffers kept per size bucket.
const POOL_BUCKET_CAP: usize = 32;

impl Gpu {
    /// Take a pooled `byte_size` buffer or create one. Callers must return it
    /// with [`Self::recycle`] instead of destroying it.
    pub(crate) fn alloc(&self, byte_size: usize) -> zengpu::Result<zengpu::BufferHandle> {
        let buf = match self.reuse_held(byte_size) {
            Some(buf) => buf,
            None => self.take_or_create(byte_size)?,
        };
        self.note_alloc(buf);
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
        let start = prof().then(Instant::now);
        let result = self.device.create_buffer(BufferDesc {
            size: byte_size as u64,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::GpuOnly,
        });
        if let Some(start) = start {
            ALLOC_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        result
    }

    pub(crate) fn recycle(&self, buf: zengpu::BufferHandle, byte_size: usize) {
        if self.keep_held(buf, byte_size) {
            return;
        }
        let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
        let already_pooled = pool.values().any(|bucket| bucket.contains(&buf));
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
        if bucket.len() < POOL_BUCKET_CAP {
            bucket.push(buf);
        } else {
            drop(pool);
            let _ = self.flush();
            self.device.destroy_buffer(buf);
        }
    }
}
