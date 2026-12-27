use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use crate::trace::forbid;
use crate::trace::{Op, record};

impl Tensor {
    /// Copy `values` into this tensor in place, over the `values.dims()[axis]` entries
    /// from `start` along `axis`. On a device the storage is shared with clones and views of
    /// this tensor and they see the write; on the host this tensor gets new storage and
    /// other holders keep the old values.
    pub fn write_slice_(&mut self, values: &Tensor, start: usize, axis: usize) -> TensorResult<()> {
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
        *self = self.host_write_slice(values, axis, start)?;
        Ok(())
    }

    /// Like [`write_slice_`](Tensor::write_slice_) with `start` read on the device from the
    /// single `I32` element of `index`, so a recorded launch can write a different place on
    /// each replay. Nothing is written when the slice would not fit at that start.
    pub fn write_slice_at_(
        &mut self,
        values: &Tensor,
        index: &Tensor,
        axis: usize,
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
        let start = index.contiguous()?.to_vec::<i32>()?[0];
        let size = self.dims()[axis];
        if let Some(start) = usize::try_from(start).ok().filter(|&s| s + len <= size) {
            *self = self.host_write_slice(values, axis, start)?;
        }
        Ok(())
    }

    fn host_write_slice(&self, values: &Tensor, axis: usize, start: usize) -> TensorResult<Tensor> {
        let len = values.dims()[axis];
        let size = self.dims()[axis];
        let parts: Vec<Tensor> = [
            self.narrow(0, start, axis)?,
            values.clone(),
            self.narrow(start + len, size - start - len, axis)?,
        ]
        .into_iter()
        .filter(|part| part.dims()[axis] > 0)
        .collect();
        Tensor::cat(&parts, axis)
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
        index: &Tensor,
        axis: usize,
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
            let mut out = self.clone();
            out.write_slice_at_(values, index, axis)?;
            return Ok(out);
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
        self.host_write_slice(values, axis, start)
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::device::Device;

    #[test]
    fn device_writes_match_host_writes() {
        let Ok(gpu) = Device::default_gpu() else {
            println!("skipping device_writes_match_host_writes: no gpu");
            return;
        };
        let cpu = Device::cpu();
        let base: Vec<f32> = (0..2 * 6 * 3).map(|i| i as f32 * 0.25).collect();
        let host = |t: &Tensor| t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        for dtype in [DType::F32, DType::BF16] {
            let fresh = |device: &Device| {
                Tensor::from_vec(base.clone(), &[2, 6, 3], device)
                    .and_then(|t| t.to_dtype(dtype))
                    .unwrap()
            };
            let values = |device: &Device| {
                Tensor::from_vec(vec![-1.0f32; 2 * 2 * 3], &[2, 2, 3], device)
                    .and_then(|t| t.to_dtype(dtype))
                    .unwrap()
            };
            for start in [0, 3, 4, 5, -1] {
                let at = [&cpu, &gpu].map(|device| {
                    let index = Tensor::from_vec(vec![start], &[1], device).unwrap();
                    let mut t = fresh(device);
                    t.write_slice_at_(&values(device), &index, 1).unwrap();
                    host(&t)
                });
                let plain = [&cpu, &gpu].map(|device| {
                    let mut t = fresh(device);
                    if (0..=4).contains(&start) {
                        t.write_slice_(&values(device), start as usize, 1).unwrap();
                    }
                    host(&t)
                });
                for got in [&at[1], &plain[0], &plain[1]] {
                    assert_eq!(&at[0], got, "{dtype:?} at {start}");
                }
            }
        }
    }
}
