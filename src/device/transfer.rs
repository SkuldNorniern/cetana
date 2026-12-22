use std::ops::{Deref, DerefMut};
use std::sync::{Arc, PoisonError};

use numina::DType;
use zengpu::{HostBuffer, HostTransfer};

use super::buffer::elem_bytes;
use super::error::{DeviceError, DeviceResult};
use super::recording::CaptureFault;
use super::{DeviceBuffer, Gpu};

/// Max idle pinned buffers kept per exact byte size.
const HOST_BUCKET_CAP: usize = 8;

/// Pinned (where the backend has it) host memory leased from a [`Gpu`]; dropping it returns
/// the allocation to that device's pool.
pub struct HostBytes {
    buf: Option<HostBuffer>,
    gpu: Arc<Gpu>,
}

impl Deref for HostBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.buf.as_ref().map_or(&[], |buf| buf.as_bytes())
    }
}

impl DerefMut for HostBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.buf.as_mut().map_or(&mut [], |buf| buf.as_bytes_mut())
    }
}

impl Drop for HostBytes {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.gpu.release_host(buf);
        }
    }
}

/// A device-to-host copy in flight on the copy queue.
pub struct PendingDownload {
    transfer: HostTransfer,
    gpu: Arc<Gpu>,
}

impl PendingDownload {
    /// Block until the bytes arrived and take them.
    pub fn wait(self) -> DeviceResult<HostBytes> {
        let Self { transfer, gpu } = self;
        let buf = transfer.into_host()?;
        Ok(HostBytes {
            buf: Some(buf),
            gpu,
        })
    }
}

/// A host-to-device copy in flight on the copy queue.
pub struct PendingUpload {
    transfer: HostTransfer,
    gpu: Arc<Gpu>,
    target: DeviceBuffer,
}

impl PendingUpload {
    /// Block until the copy finished and take the filled device buffer.
    pub fn wait(self) -> DeviceResult<DeviceBuffer> {
        let Self {
            transfer,
            gpu,
            target,
        } = self;
        let buf = transfer.into_host()?;
        gpu.release_host(buf);
        Ok(target)
    }
}

impl Gpu {
    /// Lease `len` bytes of pinned host memory, reusing a returned allocation of that size.
    pub(crate) fn host_bytes(&self, len: usize) -> DeviceResult<HostBytes> {
        let reused = self
            .host_pinned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_mut(&len)
            .and_then(Vec::pop);
        let buf = match reused {
            Some(buf) => buf,
            None => self.device.allocate_host_buffer(len)?,
        };
        Ok(HostBytes {
            buf: Some(buf),
            gpu: self.handle()?,
        })
    }

    fn release_host(&self, buf: HostBuffer) {
        let len = buf.as_bytes().len();
        let mut pool = self
            .host_pinned
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let bucket = pool.entry(len).or_default();
        if bucket.len() < HOST_BUCKET_CAP {
            bucket.push(buf);
        }
    }

    /// Start copying `len` bytes of `t` from `byte_offset` into pinned host memory. The copy
    /// runs after every launch recorded so far and overlaps launches recorded later.
    pub(crate) fn start_download(
        &self,
        t: &DeviceBuffer,
        byte_offset: usize,
        len: usize,
    ) -> DeviceResult<PendingDownload> {
        let end = byte_offset.checked_add(len);
        if end.is_none_or(|end| end > t.byte_size) {
            return Err(DeviceError::LengthMismatch {
                op: "start_download",
                expected: t.byte_size.saturating_sub(byte_offset),
                got: len,
            });
        }
        let mut host = self.host_bytes(len)?;
        let buf = host.buf.take().ok_or(DeviceError::Released)?;
        self.host_barrier()?;
        self.note_fault(CaptureFault::HostRead);
        let transfer = self.device.download(0, t.buf, byte_offset as u64, buf)?;
        Ok(PendingDownload {
            transfer,
            gpu: self.handle()?,
        })
    }

    /// Start copying `bytes` into a new device buffer of `dtype`. Launches recorded later that
    /// read the buffer wait for the copy.
    pub(crate) fn start_upload(
        &self,
        dtype: DType,
        bytes: HostBytes,
    ) -> DeviceResult<PendingUpload> {
        let width = elem_bytes(dtype)?;
        if bytes.len() % width != 0 {
            return Err(DeviceError::LengthMismatch {
                op: "start_upload",
                expected: bytes.len() / width * width,
                got: bytes.len(),
            });
        }
        let target = self.alloc_dev_dtype(bytes.len() / width, dtype)?;
        let mut bytes = bytes;
        let buf = bytes.buf.take().ok_or(DeviceError::Released)?;
        self.host_barrier()?;
        self.note_host_write(target.buf);
        let transfer = self.device.upload(0, target.buf, 0, buf)?;
        Ok(PendingUpload {
            transfer,
            gpu: self.handle()?,
            target,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn download_then_upload_round_trips_a_view() {
        let Ok(gpu) = Gpu::new() else {
            println!("skipping download_then_upload_round_trips_a_view: no adapter");
            return;
        };
        let data: Vec<f32> = (0..1000).map(|i| i as f32 * 0.5).collect();
        let src = gpu
            .upload_dev_bytes(DType::F32, numina::as_bytes(&data))
            .unwrap();
        let bytes = gpu.start_download(&src, 400, 1200).unwrap().wait().unwrap();
        let want: Vec<u8> = data[100..400]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(&*bytes, want.as_slice());
        let dst = gpu.start_upload(DType::F32, bytes).unwrap().wait().unwrap();
        assert_eq!(gpu.download_dev_bytes(&dst).unwrap(), want);
        assert!(gpu.start_download(&src, 3000, 2000).is_err());
    }
}
