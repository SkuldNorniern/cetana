use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use crate::trace::forbid;
use crate::trace::{Op, record};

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

    /// Like [`write_slice_`](Tensor::write_slice_) with `start` read on the device from the
    /// single `I32` element of `index`, so a recorded launch can write a different place on
    /// each replay. Nothing is written when the slice would not fit at that start.
    pub fn write_slice_at_(
        &self,
        values: &Tensor,
        axis: usize,
        index: &Tensor,
    ) -> TensorResult<()> {
        #[cfg(feature = "gpu")]
        forbid("write_slice_at_")?;
        self.same_device(values)?;
        self.same_device(index)?;
        self.same_dtype("write_slice_at_", values)?;
        let invalid = TensorError::Numina(NuminaError::InvalidOperand {
            op: "write_slice_at_",
        });
        if index.dtype() != DType::I32 || index.numel() != 1 {
            return Err(invalid);
        }
        let len = *values.dims().get(axis).ok_or(invalid)?;
        let window = self.layout.slice(axis, 0, len, 1)?;
        if window.shape().dims() != values.dims() {
            return Err(NuminaError::ShapeMismatch {
                expected: window.shape().dims().to_vec(),
                got: values.dims().to_vec(),
            }
            .into());
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let index = index.contiguous()?;
            return super::gpu::write_slice_at(self, values, &window, axis, &index);
        }
        Err(TensorError::NotDeviceResident)
    }
}

impl Tensor {
    /// This tensor with `values` written over the `values.dims()[axis]` entries along
    /// `axis` from the start held in the single `I32` element of `index`, or unchanged when
    /// they would not fit there. On a device the write happens in place, as in
    /// [`write_slice_at_`](Tensor::write_slice_at_), and the result shares this tensor's
    /// storage; on the host the result is a new tensor.
    ///
    /// Traces record the write, so a jitted function that takes a buffer, writes it this
    /// way and returns the result updates whatever buffer each call passes, with no copy.
    /// Code after the write must read the result, not this tensor.
    pub fn write_slice_at(
        &self,
        values: &Tensor,
        axis: usize,
        index: &Tensor,
    ) -> TensorResult<Tensor> {
        record(
            || Op::WriteSliceAt { axis },
            &[self, values, index],
            || self.write_slice_at_run(values, axis, index),
        )
    }

    fn write_slice_at_run(
        &self,
        values: &Tensor,
        axis: usize,
        index: &Tensor,
    ) -> TensorResult<Tensor> {
        if !self.device().is_cpu() {
            self.write_slice_at_(values, axis, index)?;
            return Ok(self.clone());
        }
        let invalid = TensorError::Numina(NuminaError::InvalidOperand {
            op: "write_slice_at",
        });
        self.same_device(values)?;
        self.same_device(index)?;
        self.same_dtype("write_slice_at", values)?;
        if index.dtype() != DType::I32 || index.numel() != 1 || values.rank() != self.rank() {
            return Err(invalid);
        }
        let (len, size) = match (values.dims().get(axis), self.dims().get(axis)) {
            (Some(&len), Some(&size)) if len <= size => (len, size),
            _ => return Err(invalid),
        };
        let same_rest = (0..self.rank()).all(|a| a == axis || self.dims()[a] == values.dims()[a]);
        if !same_rest {
            return Err(NuminaError::ShapeMismatch {
                expected: self.dims().to_vec(),
                got: values.dims().to_vec(),
            }
            .into());
        }
        let start = index.contiguous()?.to_vec::<i32>()?[0];
        let Some(start) = usize::try_from(start).ok().filter(|&s| s + len <= size) else {
            return self.copy();
        };
        let parts: Vec<Tensor> = [
            self.narrow(axis, 0, start)?,
            values.clone(),
            self.narrow(axis, start + len, size - start - len)?,
        ]
        .into_iter()
        .filter(|part| part.dims()[axis] > 0)
        .collect();
        Tensor::cat(&parts, axis)
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::device::Device;

    #[test]
    fn indexed_write_matches_write_at_a_host_start() {
        let Ok(device) = Device::default_gpu() else {
            println!("skipping indexed_write_matches_write_at_a_host_start: no gpu");
            return;
        };
        for dtype in [DType::F32, DType::BF16] {
            let base: Vec<f32> = (0..2 * 6 * 3).map(|i| i as f32 * 0.25).collect();
            let fresh = || {
                Tensor::from_vec(base.clone(), &[2, 6, 3], &device)
                    .and_then(|t| t.to_dtype(dtype))
                    .unwrap()
            };
            let values = Tensor::from_vec(vec![-1.0f32; 2 * 2 * 3], &[2, 2, 3], &device)
                .and_then(|t| t.to_dtype(dtype))
                .unwrap();
            for start in [0, 3, 4, 5, -1] {
                let index = Tensor::from_vec(vec![start], &[1], &device).unwrap();
                let got = fresh();
                got.write_slice_at_(&values, 1, &index).unwrap();
                let want = fresh();
                if (0..=4).contains(&start) {
                    want.write_slice_(&values, 1, start as usize).unwrap();
                }
                let host = |t: &Tensor| t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
                assert_eq!(host(&got), host(&want), "{dtype:?} at {start}");
            }
        }
    }
}
