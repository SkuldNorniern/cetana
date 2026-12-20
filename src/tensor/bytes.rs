use std::ops::{Deref, DerefMut};

use numina::{Array, DType, NdArray, Shape};

#[cfg(feature = "gpu")]
use crate::device::{HostBytes, PendingDownload, PendingUpload};
#[cfg(feature = "gpu")]
use crate::storage::Storage;

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::device::Device;

/// Host bytes of a tensor: plain memory, or pinned memory leased from the GPU that produced them.
pub enum StagedBytes {
    Host(Vec<u8>),
    #[cfg(feature = "gpu")]
    Pinned(HostBytes),
}

impl Deref for StagedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Host(bytes) => bytes,
            #[cfg(feature = "gpu")]
            Self::Pinned(bytes) => bytes,
        }
    }
}

impl DerefMut for StagedBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Host(bytes) => bytes,
            #[cfg(feature = "gpu")]
            Self::Pinned(bytes) => bytes,
        }
    }
}

/// A tensor's bytes on their way to the host; see [`Tensor::begin_read`].
pub enum PendingRead {
    Ready(Vec<u8>),
    #[cfg(feature = "gpu")]
    Device {
        download: PendingDownload,
        /// Keeps the source allocation out of the pool until the copy finished.
        source: Tensor,
    },
}

impl PendingRead {
    pub fn wait(self) -> TensorResult<StagedBytes> {
        match self {
            Self::Ready(bytes) => Ok(StagedBytes::Host(bytes)),
            #[cfg(feature = "gpu")]
            Self::Device { download, source } => {
                let bytes = download.wait()?;
                drop(source);
                Ok(StagedBytes::Pinned(bytes))
            }
        }
    }
}

/// A tensor being built from host bytes; see [`Tensor::begin_from_staged`].
pub enum PendingTensor {
    Ready(Tensor),
    #[cfg(feature = "gpu")]
    Device {
        upload: PendingUpload,
        dims: Vec<usize>,
    },
}

impl PendingTensor {
    pub fn wait(self) -> TensorResult<Tensor> {
        match self {
            Self::Ready(tensor) => Ok(tensor),
            #[cfg(feature = "gpu")]
            Self::Device { upload, dims } => super::gpu::wrap(upload.wait()?, &dims),
        }
    }
}

impl Tensor {
    /// Start moving the elements to host memory without waiting. On a GPU the copy runs on the
    /// copy queue after every launch recorded so far, so later launches overlap it; the
    /// tensor's contents must not change before [`PendingRead::wait`] returns.
    pub fn begin_read(&self) -> TensorResult<PendingRead> {
        if !self.is_contiguous() {
            return self.contiguous()?.begin_read();
        }
        #[cfg(feature = "gpu")]
        if let Storage::Device { buf, .. } = &*self.storage {
            let width = self.dtype.byte_len(1)?;
            let len = self.dtype.byte_len(self.numel())?;
            if len > 0 {
                let download = buf
                    .gpu()
                    .start_download(buf, self.layout.offset() * width, len)?;
                return Ok(PendingRead::Device {
                    download,
                    source: self.clone(),
                });
            }
        }
        Ok(PendingRead::Ready(self.to_bytes()?))
    }

    /// `len` bytes of host memory to stage tensors of `device` through: pinned on a GPU, so
    /// the copy to the device can overlap later launches. The contents are unspecified.
    pub fn staged_bytes(len: usize, device: &Device) -> TensorResult<StagedBytes> {
        #[cfg(feature = "gpu")]
        if let Device::Gpu(gpu) = device
            && len > 0
        {
            return Ok(StagedBytes::Pinned(gpu.host_bytes(len)?));
        }
        let _ = device;
        Ok(StagedBytes::Host(vec![0; len]))
    }

    /// Start building a tensor on `device` from `bytes`; a GPU upload of pinned bytes does not
    /// block until [`PendingTensor::wait`].
    pub fn begin_from_staged(
        dtype: DType,
        shape: &[usize],
        bytes: StagedBytes,
        device: &Device,
    ) -> TensorResult<PendingTensor> {
        #[cfg(feature = "gpu")]
        let bytes = match (bytes, device) {
            (StagedBytes::Pinned(host), Device::Gpu(gpu))
                if !host.is_empty()
                    && Shape::try_from(shape)
                        .and_then(|shape| dtype.byte_len(shape.numel()))
                        .is_ok_and(|len| len == host.len())
                    && matches!(
                        dtype,
                        DType::F32
                            | DType::BF16
                            | DType::I32
                            | DType::I64
                            | DType::U8
                            | DType::Bool
                    ) =>
            {
                let upload = gpu.start_upload(dtype, host)?;
                return Ok(PendingTensor::Device {
                    upload,
                    dims: shape.to_vec(),
                });
            }
            (bytes, _) => bytes,
        };
        Ok(PendingTensor::Ready(Tensor::from_bytes(
            dtype, shape, &bytes, device,
        )?))
    }

    /// Copy little-endian row-major `bytes` into a tensor of `dtype` and `shape` on `device`.
    pub fn from_bytes(
        dtype: DType,
        shape: &[usize],
        bytes: &[u8],
        device: &Device,
    ) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if let Device::Gpu(gpu) = device {
            let shape = Shape::try_from(shape)?;
            let device_dtype = matches!(
                dtype,
                DType::F32 | DType::BF16 | DType::I32 | DType::I64 | DType::U8 | DType::Bool
            );
            if device_dtype && dtype.byte_len(shape.numel())? == bytes.len() {
                let buf = gpu.upload_dev_bytes(dtype, bytes)?;
                return super::gpu::wrap(buf, shape.dims());
            }
        }
        let array = Array::from_bytes(dtype, Shape::try_from(shape)?, bytes)?;
        Tensor::from_array(array).to(device)
    }

    /// Write the elements as little-endian row-major bytes into `dst`, which must be exactly
    /// as long as the data; reuses the caller's buffer instead of allocating.
    pub fn read_into(&self, dst: &mut [u8]) -> TensorResult<()> {
        let len = self.dtype.byte_len(self.numel())?;
        if dst.len() != len {
            return Err(TensorError::ByteLength {
                expected: len,
                got: dst.len(),
            });
        }
        if !self.is_contiguous() {
            return self.contiguous()?.read_into(dst);
        }
        let start = self.layout.offset() * self.dtype.byte_len(1)?;
        if let Some(bytes) = self.storage.host_bytes() {
            let slice = bytes
                .get(start..start + len)
                .ok_or(TensorError::NotHostAccessible)?;
            dst.copy_from_slice(slice);
            return Ok(());
        }
        #[cfg(feature = "gpu")]
        if let Storage::Device { buf, .. } = &*self.storage {
            buf.gpu().download_dev_bytes_into(buf, start, dst)?;
            return Ok(());
        }
        Err(TensorError::NotHostAccessible)
    }

    /// Elements as little-endian row-major bytes, copied to the host when needed.
    pub fn to_bytes(&self) -> TensorResult<Vec<u8>> {
        if self.is_contiguous() {
            if let Some(bytes) = self.storage.host_bytes() {
                let width = self.dtype.byte_len(1)?;
                let start = self.layout.offset() * width;
                let len = self.dtype.byte_len(self.numel())?;
                if let Some(slice) = bytes.get(start..start + len) {
                    return Ok(slice.to_vec());
                }
            }
        }
        let host = self.to_host_array()?;
        let len = host.dtype().byte_len(host.numel())?;
        let bytes = host.host_bytes().ok_or(TensorError::NotHostAccessible)?;
        let start = host.layout().offset() * host.dtype().byte_len(1)?;
        bytes
            .get(start..start + len)
            .map(<[u8]>::to_vec)
            .ok_or(TensorError::NotHostAccessible)
    }
}

#[cfg(test)]
mod tests {
    use std::iter::once;

    use super::*;
    #[cfg(feature = "gpu")]
    use crate::device::devices;

    #[test]
    fn bytes_round_trip_through_a_strided_view() {
        let cpu = Device::cpu();
        let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &cpu).unwrap();
        let view = t.transpose(0, 1).unwrap();
        let bytes = view.to_bytes().unwrap();
        let back = Tensor::from_bytes(DType::F32, &[3, 2], &bytes, &cpu).unwrap();
        assert_eq!(
            back.to_vec::<f32>().unwrap(),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
        assert!(Tensor::from_bytes(DType::F32, &[3], &bytes, &cpu).is_err());
    }

    #[test]
    fn read_into_fills_a_reused_buffer_and_checks_its_length() {
        let cpu = Device::cpu();
        let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &cpu).unwrap();
        let view = t.narrow(1, 1, 2).unwrap();
        let mut buf = vec![0u8; 16];
        view.read_into(&mut buf).unwrap();
        assert_eq!(buf, view.to_bytes().unwrap());
        assert!(matches!(
            t.read_into(&mut buf),
            Err(TensorError::ByteLength {
                expected: 24,
                got: 16
            })
        ));
    }

    #[test]
    fn staged_read_and_rebuild_round_trip_a_view() {
        #[cfg(feature = "gpu")]
        let gpu = devices()
            .into_iter()
            .next()
            .and_then(|info| Device::gpu(info.ordinal).ok());
        #[cfg(not(feature = "gpu"))]
        let gpu: Option<Device> = None;
        for device in once(Device::cpu()).chain(gpu) {
            let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.25).collect();
            let t = Tensor::from_vec(data, &[4, 6], &device).unwrap();
            let view = t.narrow(0, 1, 2).unwrap();
            let bytes = view.begin_read().unwrap().wait().unwrap();
            assert_eq!(&*bytes, view.to_bytes().unwrap().as_slice());
            let back = Tensor::begin_from_staged(DType::F32, &[2, 6], bytes, &device)
                .unwrap()
                .wait()
                .unwrap();
            assert_eq!(back.to_vec::<f32>().unwrap(), view.to_vec::<f32>().unwrap());
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn device_bytes_round_trip_without_a_host_tensor() {
        use crate::device::devices;
        let Some(info) = devices().into_iter().next() else {
            println!("skipping: no adapter");
            return;
        };
        let Ok(gpu) = Device::gpu(info.ordinal) else {
            return;
        };
        let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.25).collect();
        let t = Tensor::from_vec(data.clone(), &[4, 6], &gpu).unwrap();
        let view = t.narrow(0, 1, 2).unwrap();
        let mut buf = vec![0u8; 48];
        view.read_into(&mut buf).unwrap();
        let back = Tensor::from_bytes(DType::F32, &[2, 6], &buf, &gpu).unwrap();
        assert_eq!(back.device(), gpu);
        assert_eq!(back.to_vec::<f32>().unwrap(), data[6..18]);
        assert!(Tensor::from_bytes(DType::F32, &[2, 5], &buf, &gpu).is_err());
    }
}
