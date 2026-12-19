use std::time::Instant;
use std::sync::atomic::Ordering;

use numina::{BFloat16, DType};

use super::ZenEngine;
use super::error::{Result, err};
use super::profile::{DOWNLOAD_NS, UPLOAD_NS, prof};

pub(crate) fn cast_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

pub(crate) fn cast_u8(v: &[u8]) -> &[f32] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const f32, v.len() / 4) }
}

pub(crate) fn elem_bytes(dtype: DType) -> Result<usize> {
    match dtype {
        DType::F32 => Ok(4),
        DType::BF16 => Ok(2),
        _ => Err(err(format!("unsupported resident device dtype: {dtype:?}"))),
    }
}

/// An owned device-resident buffer. Free it with [`ZenEngine::free_dev`] (returns it to the
/// pool) — it does NOT free on Drop (no engine handle here).
pub struct DevTensor {
    pub(crate) buf: zengpu::BufferHandle,
    pub(crate) len: usize,
    pub(crate) dtype: DType,
}

impl DevTensor {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

impl ZenEngine {
    pub(crate) fn upload(&self, data: &[f32]) -> zengpu::Result<zengpu::BufferHandle> {
        let buf = self.alloc(data.len() * 4)?;
        let start = prof().then(Instant::now);
        let result = self.device.write_buffer(buf, 0, cast_f32(data));
        if let Some(start) = start {
            UPLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        result?;
        Ok(buf)
    }

    pub(crate) fn download(&self, buf: zengpu::BufferHandle, n: usize) -> zengpu::Result<Vec<f32>> {
        let start = prof().then(Instant::now);
        let result = self.device.read_buffer(buf, 0, (n * 4) as u64);
        if let Some(start) = start {
            DOWNLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let raw = result?;
        Ok(cast_u8(&raw).to_vec())
    }

    pub fn upload_dev(&self, data: &[f32]) -> Result<DevTensor> {
        let buf = self.upload(data).map_err(|e| err(e.to_string()))?;
        Ok(DevTensor {
            buf,
            len: data.len(),
            dtype: DType::F32,
        })
    }

    pub fn upload_dev_bf16(&self, data: &[f32]) -> Result<DevTensor> {
        let converted: Vec<BFloat16> = data.iter().copied().map(BFloat16::from_f32).collect();
        let payload = unsafe {
            std::slice::from_raw_parts(converted.as_ptr() as *const u8, converted.len() * 2)
        };
        let tensor = self.alloc_dev_dtype(data.len(), DType::BF16)?;
        let start = prof().then(Instant::now);
        let result = self.device.write_buffer(tensor.buf, 0, payload);
        if let Some(start) = start {
            UPLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if let Err(error) = result {
            self.free_dev(tensor);
            return Err(err(error.to_string()));
        }
        Ok(tensor)
    }

    pub fn alloc_dev(&self, len: usize) -> Result<DevTensor> {
        self.alloc_dev_dtype(len, DType::F32)
    }

    pub fn alloc_dev_dtype(&self, len: usize, dtype: DType) -> Result<DevTensor> {
        let byte_size = len
            .checked_mul(elem_bytes(dtype)?)
            .ok_or_else(|| err("device allocation size overflow"))?;
        let buf = self.alloc(byte_size).map_err(|e| err(e.to_string()))?;
        Ok(DevTensor { buf, len, dtype })
    }

    pub fn download_dev(&self, t: &DevTensor) -> Result<Vec<f32>> {
        self.download_dev_f32(t)
    }

    pub fn download_dev_f32(&self, t: &DevTensor) -> Result<Vec<f32>> {
        if t.dtype == DType::F32 {
            return self.download(t.buf, t.len).map_err(|e| err(e.to_string()));
        }
        if t.dtype != DType::BF16 {
            return Err(err(format!("unsupported resident device dtype: {:?}", t.dtype)));
        }
        let start = prof().then(Instant::now);
        let result = self.device.read_buffer(t.buf, 0, (t.len * 2) as u64);
        if let Some(start) = start {
            DOWNLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let raw = result.map_err(|e| err(e.to_string()))?;
        Ok(raw
            .chunks_exact(2)
            .map(|bytes| f32::from_bits((u16::from_le_bytes([bytes[0], bytes[1]]) as u32) << 16))
            .collect())
    }

    pub fn free_dev(&self, t: DevTensor) {
        let byte_size = t.len * elem_bytes(t.dtype).expect("DevTensor has supported dtype");
        self.recycle(t.buf, byte_size);
    }
}
