use numina::NuminaError;

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use crate::trace::forbid;

impl Tensor {
    /// Copy `values` into this tensor in place, over the `values.dims()[axis]` entries
    /// from `start` along `axis`. Storage is shared with clones and views of this tensor.
    /// Only device tensors are written in place.
    pub fn write_slice_(&self, values: &Tensor, axis: usize, start: usize) -> TensorResult<()> {
        #[cfg(feature = "gpu")]
        forbid("write_slice_")?;
        self.same_device(values)?;
        self.same_dtype("write_slice_", values)?;
        let len =
            *values
                .dims()
                .get(axis)
                .ok_or(TensorError::Numina(NuminaError::InvalidOperand {
                    op: "write_slice_",
                }))?;
        let window = self
            .layout
            .slice(axis, start, start.saturating_add(len), 1)?;
        if window.shape().dims() != values.dims() {
            return Err(NuminaError::ShapeMismatch {
                expected: window.shape().dims().to_vec(),
                got: values.dims().to_vec(),
            }
            .into());
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::write_slice(self, values, &window);
        }
        Err(TensorError::NotDeviceResident)
    }
}
