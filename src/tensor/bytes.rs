use numina::{Array, DType, NdArray, Shape};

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
        let array = Array::from_bytes(dtype, Shape::try_from(shape)?, bytes)?;
        Tensor::from_array(array).to(device)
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
}
