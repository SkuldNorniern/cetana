use numina::{DType, NuminaError};

use super::composite::Composite;
use super::dense::Tensor;
use super::error::{TensorError, TensorResult};

/// Above this the `f32` accumulator can no longer count by one.
const EXACT: usize = 1 << 24;

/// The bin of each element of `x` as `I32`, and a mask of the elements inside `0..len`;
/// the others are sent to bin 0 and must be weighted zero.
fn bins(x: &Tensor, len: usize) -> TensorResult<(Tensor, Tensor)> {
    if x.rank() != 1 {
        return Err(NuminaError::RankMismatch {
            expected: 1,
            got: x.rank(),
        }
        .into());
    }
    if !matches!(x.dtype(), DType::I32 | DType::I64 | DType::U32) {
        return Err(TensorError::IndexDType {
            op: "bincount",
            dtype: x.dtype(),
        });
    }
    if len > EXACT {
        return Err(NuminaError::InvalidOperand { op: "bincount" }.into());
    }
    let value = x.to_dtype(DType::F32)?;
    let full = |v: f64| Tensor::full(&[1], v, DType::F32, &x.device());
    let zero = full(0.0)?;
    let below = value.lt(&full(len as f64)?)?;
    let inside = value
        .ge(&zero)?
        .select(&below.select(&full(1.0)?, &zero)?, &zero)?
        .gt(&zero)?;
    let index = inside.select(&value, &zero)?.to_dtype(DType::I32)?;
    Ok((index, inside))
}

pub(crate) fn weighted_bincount<T: Composite>(
    x: &Tensor,
    len: usize,
    weights: &T,
) -> Result<T, T::Error> {
    let (index, inside) = bins(x, len)?;
    if weights.extents() != x.dims() {
        return Err(TensorError::from(NuminaError::ShapeMismatch {
            expected: x.dims().to_vec(),
            got: weights.extents(),
        })
        .into());
    }
    let zero = Tensor::full(&[1], 0.0, weights.dtype_of(), &weights.device_of())?;
    if len == 0 {
        return Ok(T::lift(zero.narrow(0, 0, 0)?));
    }
    T::choose(&inside, weights, &T::lift(zero))?.scatter_add(0, &index, &[len])
}

impl Tensor {
    /// How often each of `0..len` occurs in this rank-1 integer tensor, as `I32`, or the
    /// sum of `weights` over those occurrences in their dtype. Values outside `0..len` are
    /// ignored, so the output length never depends on the data.
    pub fn bincount(&self, len: usize, weights: Option<&Tensor>) -> TensorResult<Tensor> {
        if let Some(weights) = weights {
            return weighted_bincount(self, len, weights);
        }
        if self.numel() > EXACT {
            return Err(NuminaError::InvalidOperand { op: "bincount" }.into());
        }
        let ones = Tensor::full(&[1], 1.0, DType::F32, &self.device())?;
        let ones = ones.broadcast_to(self.dims())?;
        weighted_bincount(self, len, &ones)?.to_dtype(DType::I32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, gpu, input};
    use crate::device::Device;

    #[test]
    fn bincount_drops_values_outside_the_length() {
        let check = |device: &Device| {
            let x = Tensor::from_slice(&[0i32, 2, 2, 5, -1, 3, 2], &[7], device).unwrap();
            let count = x.bincount(4, None).unwrap();
            assert_eq!(count.to_vec::<i32>().unwrap(), [1, 0, 3, 1]);
            let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
            let w = Tensor::from_slice(&w, &[7], device).unwrap();
            let sums = x.bincount(4, Some(&w)).unwrap();
            assert_eq!(sums.to_vec::<f32>().unwrap(), [1.0, 0.0, 12.0, 6.0]);
            assert_eq!(x.bincount(0, None).unwrap().dims(), [0]);
        };
        check(&Device::cpu());
        if let Some(device) = gpu() {
            check(&device);
        }
    }

    #[test]
    fn bincount_weights_match_finite_differences() {
        let w = [input(&[9], 143, -1.0, 1.0)];
        let op = |v: &[Var]| {
            let x = [1i32, 0, 1, 7, 3, 3, 3, -2, 1];
            let x = Tensor::from_slice(&x, &[9], &v[0].device())?;
            Var::bincount(&x, 4, &v[0])?.exp()
        };
        check_numeric(&op, &w, 1e-6);
        check_device(&op, &w, DType::F32, 1e-4);
    }
}
