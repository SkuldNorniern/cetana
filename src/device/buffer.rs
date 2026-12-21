use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError};
use std::time::{Duration, Instant};

use numina::{BFloat16, DType, as_bytes};
use zengpu::{BackendPreference, SubmissionStatus};

use super::Gpu;
use super::error::{DeviceError, Result};
use super::profile::{DOWNLOAD_NS, UPLOAD_NS, count_download, prof};
use super::recording::CaptureFault;

const META_CAP: usize = 4096;

/// Host writes kept in flight before the oldest is waited for.
const MAX_WRITES: usize = 64;

static WRITE_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Stamp that every later in-place write to any buffer will exceed.
pub(crate) fn write_epoch() -> u64 {
    WRITE_EPOCH.load(Ordering::Acquire)
}

pub(crate) fn cast_f32(v: &[f32]) -> &[u8] {
    unsafe { slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

pub(crate) fn f32_from_bytes(v: &[u8]) -> Vec<f32> {
    v.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(crate) fn elem_bytes(dtype: DType) -> Result<usize> {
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
    modified: AtomicU64,
}

impl DeviceBuffer {
    pub(crate) fn note_write(&self) {
        let stamp = WRITE_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
        self.modified.store(stamp, Ordering::Release);
    }

    /// True when an in-place write landed after `epoch` was read from [`write_epoch`].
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
    /// Copy `bytes` into `buf` for launches recorded later. HIP stages them in pinned memory
    /// and queues the copy without a host wait; other backends copy before returning.
    fn write_host(&self, buf: zengpu::BufferHandle, bytes: &[u8]) -> zengpu::Result<()> {
        if self.backend != BackendPreference::Hip {
            return self.device.write_buffer(buf, 0, bytes);
        }
        let submission = self.device.submit_write_buffer(0, buf, 0, bytes)?;
        let mut writes = self.writes.lock().unwrap_or_else(PoisonError::into_inner);
        writes.retain(|w| !matches!(w.poll(), Ok(SubmissionStatus::Complete)));
        if writes.len() >= MAX_WRITES {
            writes.remove(0).wait(Duration::MAX)?;
        }
        writes.push(submission);
        Ok(())
    }

    pub(crate) fn upload(&self, data: &[f32]) -> zengpu::Result<zengpu::BufferHandle> {
        let buf = self.alloc(data.len() * 4)?;
        self.host_barrier()?;
        let start = prof().then(Instant::now);
        self.note_host_write(buf);
        let result = self.write_host(buf, cast_f32(data));
        if let Some(start) = start {
            UPLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        result?;
        Ok(buf)
    }

    pub(crate) fn download(&self, buf: zengpu::BufferHandle, n: usize) -> zengpu::Result<Vec<f32>> {
        self.host_barrier()?;
        let start = prof().then(Instant::now);
        count_download();
        self.note_fault(CaptureFault::HostRead);
        let result = self.device.read_buffer(buf, 0, (n * 4) as u64);
        if let Some(start) = start {
            DOWNLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let raw = result?;
        Ok(f32_from_bytes(&raw))
    }

    pub fn upload_dev(&self, data: &[f32]) -> Result<DeviceBuffer> {
        let buf = self.upload(data)?;
        Ok(DeviceBuffer {
            buf,
            len: data.len(),
            dtype: DType::F32,
            byte_size: data.len() * 4,
            gpu: self.handle()?,
            modified: AtomicU64::new(0),
        })
    }

    pub fn upload_dev_bf16(&self, data: &[f32]) -> Result<DeviceBuffer> {
        let converted: Vec<BFloat16> = data.iter().copied().map(BFloat16::from_f32).collect();
        let payload =
            unsafe { slice::from_raw_parts(converted.as_ptr() as *const u8, converted.len() * 2) };
        let tensor = self.alloc_dev_dtype(data.len(), DType::BF16)?;
        self.host_barrier()?;
        let start = prof().then(Instant::now);
        self.note_host_write(tensor.buf);
        let result = self.write_host(tensor.buf, payload);
        if let Some(start) = start {
            UPLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        result?;
        Ok(tensor)
    }

    pub fn upload_dev_bytes(&self, dtype: DType, bytes: &[u8]) -> Result<DeviceBuffer> {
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
        let start = prof().then(Instant::now);
        self.note_host_write(tensor.buf);
        let result = self.write_host(tensor.buf, bytes);
        if let Some(start) = start {
            UPLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        result?;
        Ok(tensor)
    }

    pub fn download_dev_bytes(&self, t: &DeviceBuffer) -> Result<Vec<u8>> {
        let used = t.len * elem_bytes(t.dtype)?;
        let start = prof().then(Instant::now);
        count_download();
        self.note_fault(CaptureFault::HostRead);
        let result = self.host_exclusive(|| self.device.read_buffer(t.buf, 0, used as u64))?;
        if let Some(start) = start {
            DOWNLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Ok(result?)
    }

    /// Read `dst.len()` bytes of `t` starting at `byte_offset` into `dst`.
    pub fn download_dev_bytes_into(
        &self,
        t: &DeviceBuffer,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        let end = byte_offset.checked_add(dst.len());
        if end.is_none_or(|end| end > t.byte_size) {
            return Err(DeviceError::LengthMismatch {
                op: "download_dev_bytes_into",
                expected: t.byte_size.saturating_sub(byte_offset),
                got: dst.len(),
            });
        }
        let start = prof().then(Instant::now);
        count_download();
        self.note_fault(CaptureFault::HostRead);
        let result =
            self.host_exclusive(|| self.device.read_buffer_into(t.buf, byte_offset as u64, dst))?;
        if let Some(start) = start {
            DOWNLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Ok(result?)
    }

    /// Device buffer holding `values`, uploaded once per distinct content while the cache
    /// has room. The second item keeps an uncached buffer alive for the dispatch.
    pub(crate) fn meta_buffer(
        &self,
        values: &[i32],
    ) -> Result<(zengpu::BufferHandle, Option<DeviceBuffer>)> {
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
        let start = prof().then(Instant::now);
        self.note_host_write(buf);
        let result = self.write_host(buf, as_bytes(values));
        if let Some(start) = start {
            UPLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if let Err(error) = result {
            self.recycle(buf, values.len() * 4);
            return Err(error.into());
        }
        metas.insert(values.to_vec(), buf);
        Ok((buf, None))
    }

    pub fn alloc_dev(&self, len: usize) -> Result<DeviceBuffer> {
        self.alloc_dev_dtype(len, DType::F32)
    }

    pub fn alloc_dev_dtype(&self, len: usize, dtype: DType) -> Result<DeviceBuffer> {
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
            modified: AtomicU64::new(0),
        })
    }

    pub fn download_dev(&self, t: &DeviceBuffer) -> Result<Vec<f32>> {
        self.download_dev_f32(t)
    }

    pub fn download_dev_f32(&self, t: &DeviceBuffer) -> Result<Vec<f32>> {
        if t.dtype == DType::F32 {
            return Ok(self.download(t.buf, t.len)?);
        }
        if t.dtype != DType::BF16 {
            return Err(DeviceError::UnsupportedDType { dtype: t.dtype });
        }
        self.host_barrier()?;
        let start = prof().then(Instant::now);
        count_download();
        self.note_fault(CaptureFault::HostRead);
        let result = self.device.read_buffer(t.buf, 0, (t.len * 2) as u64);
        if let Some(start) = start {
            DOWNLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let raw = result?;
        Ok(raw
            .chunks_exact(2)
            .map(|bytes| f32::from_bits((u16::from_le_bytes([bytes[0], bytes[1]]) as u32) << 16))
            .collect())
    }
}
