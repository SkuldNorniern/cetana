use numina::{Array, DType, NdArray, Shape};

#[cfg(feature = "gpu")]
use crate::storage::Storage;

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::device::Device;

impl Tensor {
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
                return super::kernel::wrap(buf, shape.dims());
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
    use super::*;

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
