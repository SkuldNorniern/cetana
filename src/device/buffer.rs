#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError};
use std::time::Duration;

use numina::{DType, as_bytes};
use zengpu::SubmissionStatus;

use super::Gpu;
use super::error::{DeviceError, DeviceResult};
use super::recording::CaptureFault;
use crate::profiler::count_download;

const META_CAP: usize = 4096;

/// Host writes kept in flight before the oldest is waited for.
const MAX_WRITES: usize = 64;

#[cfg(test)]
static WRITE_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Stamp that every later in-place write to any buffer will exceed.
#[cfg(test)]
pub(crate) fn write_epoch() -> u64 {
    WRITE_EPOCH.load(Ordering::Acquire)
}

pub(crate) fn elem_bytes(dtype: DType) -> DeviceResult<usize> {
    match dtype {
        DType::F32 | DType::I32 => Ok(4),
        DType::BF16 | DType::F16 => Ok(2),
        DType::I64 | DType::F64 => Ok(8),
        DType::Bool | DType::U8 => Ok(1),
        _ => Err(DeviceError::UnsupportedDType { dtype }),
    }
}

/// An owned device-resident buffer. Dropping it returns the allocation to the pool of
/// the [`Gpu`] it was allocated on.
pub struct DeviceBuffer {
    pub(crate) buf: zengpu::BufferHandle,
    pub(crate) len: usize,
    pub(crate) dtype: DType,
    pub(crate) byte_size: usize,
    pub(crate) gpu: Arc<Gpu>,
    #[cfg(test)]
    modified: AtomicU64,
}

impl DeviceBuffer {
    pub(crate) fn note_write(&self) {
        #[cfg(test)]
        {
            let stamp = WRITE_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
            self.modified.store(stamp, Ordering::Release);
        }
    }

    /// True when an in-place write landed after `epoch` was read from [`write_epoch`].
    #[cfg(test)]
    pub(crate) fn modified_after(&self, epoch: u64) -> bool {
        self.modified.load(Ordering::Acquire) > epoch
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        self.gpu.recycle(self.buf, self.byte_size);
    }
}

impl Gpu {
    /// Copy `bytes` into `buf` for launches recorded later. HIP and CUDA stage them in pinned
    /// memory and queue the copy without a host wait; other backends copy before returning.
    fn write_host(&self, buf: zengpu::BufferHandle, bytes: &[u8]) -> zengpu::Result<()> {
        if !self.orders_host_access() {
            return self.device.write_buffer(buf, 0, bytes);
        }
        let submission = self.device.submit_write_buffer(buf, 0, bytes)?;
        let mut writes = self.writes.lock().unwrap_or_else(PoisonError::into_inner);
        let done = writes
            .iter()
            .take_while(|w| matches!(w.poll(), Ok(SubmissionStatus::Complete)))
            .count();
        writes.drain(..done);
        if writes.len() >= MAX_WRITES {
            writes.remove(0).wait(Duration::MAX)?;
        }
        writes.push(submission);
        Ok(())
    }

    pub(crate) fn upload_dev_bytes(
        &self,
        dtype: DType,
        bytes: &[u8],
    ) -> DeviceResult<DeviceBuffer> {
        let width = elem_bytes(dtype)?;
        match dtype {
            DType::F16 => self.require_half()?,
            DType::F64 => self.require_double()?,
            _ => {}
        }
        if bytes.len() % width != 0 {
            return Err(DeviceError::LengthMismatch {
                op: "upload_dev_bytes",
                expected: bytes.len() / width * width,
                got: bytes.len(),
            });
        }
        let tensor = self.alloc_dev_dtype(bytes.len() / width, dtype)?;
        self.host_barrier()?;
        self.note_host_write(tensor.buf);
        self.write_host(tensor.buf, bytes)?;
        Ok(tensor)
    }

    pub(crate) fn download_dev_bytes(&self, t: &DeviceBuffer) -> DeviceResult<Vec<u8>> {
        let used = t.len * elem_bytes(t.dtype)?;
        count_download();
        self.note_fault(CaptureFault::HostRead);
        Ok(self.host_read(|| self.device.read_buffer(t.buf, 0, used as u64))??)
    }

    /// Read `dst.len()` bytes of `t` starting at `byte_offset` into `dst`.
    pub(crate) fn download_dev_bytes_into(
        &self,
        t: &DeviceBuffer,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> DeviceResult<()> {
        let end = byte_offset.checked_add(dst.len());
        if end.is_none_or(|end| end > t.byte_size) {
            return Err(DeviceError::LengthMismatch {
                op: "download_dev_bytes_into",
                expected: t.byte_size.saturating_sub(byte_offset),
                got: dst.len(),
            });
        }
        count_download();
        self.note_fault(CaptureFault::HostRead);
        Ok(self.host_exclusive(|| self.device.read_buffer_into(t.buf, byte_offset as u64, dst))??)
    }

    /// Device buffer holding `values`, uploaded once per distinct content while the cache
    /// has room. The second item keeps an uncached buffer alive for the dispatch.
    pub(crate) fn meta_buffer(
        &self,
        values: &[i32],
    ) -> DeviceResult<(zengpu::BufferHandle, Option<DeviceBuffer>)> {
        let mut metas = self.metas.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&buf) = metas.get(values) {
            return Ok((buf, None));
        }
        if metas.len() >= META_CAP {
            drop(metas);
            let owned = self.upload_dev_bytes(DType::I32, as_bytes(values))?;
            return Ok((owned.buf, Some(owned)));
        }
        let buf = self.alloc(values.len() * 4)?;
        self.host_barrier()?;
        self.note_host_write(buf);
        let result = self.write_host(buf, as_bytes(values));
        if let Err(error) = result {
            self.recycle(buf, values.len() * 4);
            return Err(error.into());
        }
        metas.insert(values.to_vec(), buf);
        Ok((buf, None))
    }

    /// Tile counts for split gemms, one per block of a split grid: those stay under two blocks
    /// per compute unit.
    pub(crate) fn split_counts(&self) -> DeviceResult<zengpu::BufferHandle> {
        let mut counts = self
            .split_counts
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(buf) = *counts {
            return Ok(buf);
        }
        let zeros = vec![0u32; 2 * self.compute_units.max(1) as usize];
        let buf = self.alloc(zeros.len() * 4)?;
        self.host_barrier()?;
        self.note_host_write(buf);
        if let Err(error) = self.write_host(buf, as_bytes(&zeros)) {
            self.recycle(buf, zeros.len() * 4);
            return Err(error.into());
        }
        *counts = Some(buf);
        Ok(buf)
    }

    pub(crate) fn alloc_dev(&self, len: usize) -> DeviceResult<DeviceBuffer> {
        self.alloc_dev_dtype(len, DType::F32)
    }

    pub(crate) fn alloc_dev_dtype(&self, len: usize, dtype: DType) -> DeviceResult<DeviceBuffer> {
        let byte_size = len
            .checked_mul(elem_bytes(dtype)?)
            .and_then(|bytes| bytes.max(1).checked_next_multiple_of(4))
            .ok_or(DeviceError::SizeOverflow {
                op: "alloc_dev_dtype",
            })?;
        let gpu = self.handle()?;
        let buf = self.alloc(byte_size)?;
        Ok(DeviceBuffer {
            buf,
            len,
            dtype,
            byte_size,
            gpu,
            #[cfg(test)]
            modified: AtomicU64::new(0),
        })
    }
}
