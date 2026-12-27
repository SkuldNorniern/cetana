#[cfg(feature = "gpu")]
use std::sync::Arc;

use numina::{Array, DType, Layout, Location, NdArray};
#[cfg(feature = "gpu")]
use numina::{ArrayView, BFloat16, Float16, as_bytes};

use super::error::TensorResult as Result;
use crate::device::Device;
#[cfg(all(test, feature = "gpu"))]
use crate::device::write_epoch;
#[cfg(feature = "gpu")]
use crate::device::{DeviceBuffer, DeviceError, Gpu};

pub(crate) enum Storage {
    Host(Array),
    #[cfg(feature = "gpu")]
    Device {
        buf: DeviceBuffer,
        layout: Layout,
        dtype: DType,
    },
}

impl Storage {
    /// Stamp for [`modified_after`](Storage::modified_after); later in-place writes exceed it.
    #[cfg(test)]
    pub(crate) fn write_epoch() -> u64 {
        #[cfg(feature = "gpu")]
        {
            write_epoch()
        }
        #[cfg(not(feature = "gpu"))]
        {
            0
        }
    }

    /// True when an in-place write landed after `epoch` came from [`write_epoch`](Storage::write_epoch).
    #[cfg(test)]
    pub(crate) fn modified_after(&self, epoch: u64) -> bool {
        match self {
            Storage::Host(_) => {
                let _ = epoch;
                false
            }
            #[cfg(feature = "gpu")]
            Storage::Device { buf, .. } => buf.modified_after(epoch),
        }
    }

    pub(crate) fn to_device(&self, device: &Device) -> Result<Storage> {
        match (self, device) {
            (Storage::Host(array), Device::Cpu) => Ok(Storage::Host(array.clone())),
            #[cfg(feature = "gpu")]
            (Storage::Host(array), Device::Gpu(gpu)) => upload(gpu, array),
            #[cfg(feature = "gpu")]
            (Storage::Device { .. }, Device::Cpu) => Ok(Storage::Host(self.to_host()?)),
            #[cfg(feature = "gpu")]
            (Storage::Device { .. }, Device::Gpu(gpu)) => upload(gpu, &self.to_host()?),
        }
    }

    pub(crate) fn to_host(&self) -> Result<Array> {
        match self {
            Storage::Host(array) => Ok(array.clone()),
            #[cfg(feature = "gpu")]
            Storage::Device { buf, layout, dtype } => {
                let raw = buf.gpu().download_dev_bytes(buf)?;
                Ok(ArrayView::new(*dtype, layout.clone(), &raw)?.to_owned()?)
            }
        }
    }
}

#[cfg(feature = "gpu")]
fn upload(gpu: &Arc<Gpu>, array: &Array) -> Result<Storage> {
    let dtype = array.dtype();
    let buf = match dtype {
        DType::BF16 => gpu.upload_dev_bytes(dtype, as_bytes(&array.to_vec::<BFloat16>()?))?,
        DType::F16 => gpu.upload_dev_bytes(dtype, as_bytes(&array.to_vec::<Float16>()?))?,
        DType::F32 => gpu.upload_dev_bytes(dtype, as_bytes(&array.to_vec::<f32>()?))?,
        DType::F64 => gpu.upload_dev_bytes(dtype, as_bytes(&array.to_vec::<f64>()?))?,
        DType::I32 => gpu.upload_dev_bytes(dtype, as_bytes(&array.to_vec::<i32>()?))?,
        DType::I64 => gpu.upload_dev_bytes(dtype, as_bytes(&array.to_vec::<i64>()?))?,
        DType::U8 => gpu.upload_dev_bytes(dtype, as_bytes(&array.to_vec::<u8>()?))?,
        DType::Bool => gpu.upload_dev_bytes(dtype, as_bytes(&array.to_vec::<bool>()?))?,
        dtype => return Err(DeviceError::UnsupportedDType { dtype }.into()),
    };
    let layout = Layout::contiguous(array.shape().clone())?;
    Ok(Storage::Device { buf, layout, dtype })
}

impl NdArray for Storage {
    fn dtype(&self) -> DType {
        match self {
            Storage::Host(array) => array.dtype(),
            #[cfg(feature = "gpu")]
            Storage::Device { dtype, .. } => *dtype,
        }
    }

    fn layout(&self) -> &Layout {
        match self {
            Storage::Host(array) => array.layout(),
            #[cfg(feature = "gpu")]
            Storage::Device { layout, .. } => layout,
        }
    }

    fn location(&self) -> Location {
        match self {
            Storage::Host(_) => Location::Host,
            #[cfg(feature = "gpu")]
            Storage::Device { buf, .. } => Location::Device {
                api: buf.gpu().api(),
                ordinal: buf.gpu().ordinal() as u32,
            },
        }
    }

    fn host_bytes(&self) -> Option<&[u8]> {
        match self {
            Storage::Host(array) => array.host_bytes(),
            #[cfg(feature = "gpu")]
            Storage::Device { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gpu")]
    use crate::tensor::TensorError;
    use numina::Shape;

    use super::*;

    fn shape<const N: usize>(dims: [usize; N]) -> Shape {
        Shape::try_from(dims).unwrap()
    }

    #[test]
    fn host_storage_is_ndarray() {
        let array = Array::from_slice(shape([2, 2]), &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let storage = Storage::Host(array);
        assert_eq!(storage.location(), Location::Host);
        assert_eq!(storage.dtype(), DType::F32);
        assert_eq!(storage.numel(), 4);
        assert_eq!(storage.host_bytes().map(<[u8]>::len), Some(16));
        let same = storage.to_device(&Device::cpu()).unwrap();
        assert_eq!(
            same.to_host().unwrap().to_vec::<f32>().unwrap(),
            [1.0, 2.0, 3.0, 4.0]
        );
    }

    #[cfg(feature = "gpu")]
    fn gpu() -> Option<Device> {
        match Device::default_gpu() {
            Ok(device) => Some(device),
            Err(error) => {
                println!("skipping storage gpu test: {error}");
                None
            }
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn f32_round_trip_through_device() {
        let Some(device) = gpu() else { return };
        let data: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
        let host = Storage::Host(Array::from_slice(shape([3, 4]), &data).unwrap());
        let resident = host.to_device(&device).unwrap();
        assert_eq!(resident.location(), device.location());
        assert!(resident.host_bytes().is_none());
        assert_eq!(resident.shape().dims(), [3, 4]);
        assert_eq!(resident.to_host().unwrap().to_vec::<f32>().unwrap(), data);
        let back = resident.to_device(&Device::cpu()).unwrap();
        assert_eq!(back.location(), Location::Host);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn bf16_round_trip_through_device() {
        let Some(device) = gpu() else { return };
        let data: Vec<BFloat16> = [1.0f32, -2.5, 0.0, 65280.0, 0.125, 3.0]
            .iter()
            .map(|&v| BFloat16::from_f32(v))
            .collect();
        let host = Storage::Host(Array::from_slice(shape([2, 3]), &data).unwrap());
        let resident = host.to_device(&device).unwrap();
        assert_eq!(resident.dtype(), DType::BF16);
        assert_eq!(
            resident.to_host().unwrap().to_vec::<BFloat16>().unwrap(),
            data
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn strided_host_view_uploads_row_major() {
        let Some(device) = gpu() else { return };
        let data: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let base = Array::from_slice(shape([2, 3]), &data).unwrap();
        let transposed = Storage::Host(base.transpose(0, 1).unwrap());
        let resident = transposed.to_device(&device).unwrap();
        assert!(resident.is_contiguous());
        assert_eq!(
            resident.to_host().unwrap().to_vec::<f32>().unwrap(),
            [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        );
        let sliced = Storage::Host(base.slice(1, 1, 3, 1).unwrap());
        let resident = sliced.to_device(&device).unwrap();
        assert_eq!(
            resident.to_host().unwrap().to_vec::<f32>().unwrap(),
            [1.0, 2.0, 4.0, 5.0]
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn unsupported_dtype_is_rejected() {
        let Some(device) = gpu() else { return };
        let host = Storage::Host(Array::from_slice(shape([2]), &[1u32, 2]).unwrap());
        assert!(matches!(
            host.to_device(&device),
            Err(TensorError::Device(DeviceError::UnsupportedDType { .. }))
        ));
    }
}
