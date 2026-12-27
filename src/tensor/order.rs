use numina::{DType, NuminaError};

use super::composite::Composite;
use super::dense::Tensor;
use super::error::{TensorError, TensorResult};

fn extent<T: Composite>(x: &T, axis: usize) -> TensorResult<usize> {
    let dims = x.extents();
    match dims.get(axis) {
        Some(0) => Err(NuminaError::InvalidOperand {
            op: "order statistic",
        }
        .into()),
        Some(&n) => Ok(n),
        None => Err(NuminaError::AxisOutOfRange {
            axis,
            rank: dims.len(),
        }
        .into()),
    }
}

fn drop_axis<T: Composite>(x: T, axis: usize, keepdim: bool) -> Result<T, T::Error> {
    if keepdim {
        return Ok(x);
    }
    let mut dims = x.extents();
    dims.remove(axis);
    x.contiguous()?.reshape(&dims)
}

fn position(index: &Tensor, axis: usize, at: usize) -> TensorResult<Tensor> {
    index.narrow(axis, at, 1)?.contiguous()
}

pub(crate) fn kthvalue<T: Composite>(
    x: &T,
    k: usize,
    axis: usize,
    keepdim: bool,
) -> Result<(T, Tensor), T::Error> {
    let n = extent(x, axis)?;
    if k == 0 || k > n {
        return Err(TensorError::from(NuminaError::IndexOutOfRange {
            index: vec![k],
            shape: vec![n],
        })
        .into());
    }
    let (sorted, index) = x.sort(axis)?;
    let value = drop_axis(sorted.narrow(axis, k - 1, 1)?, axis, keepdim)?;
    let index = drop_axis(position(&index, axis, k - 1)?, axis, keepdim)?;
    Ok((value, index))
}

pub(crate) fn median<T: Composite>(
    x: &T,
    axis: usize,
    keepdim: bool,
) -> Result<(T, Tensor), T::Error> {
    let n = extent(x, axis)?;
    let middle = (n - 1) / 2;
    let (sorted, index) = x.sort(axis)?;
    // NaN sorts last, so the last element tells whether the axis holds one.
    let last = sorted.narrow(axis, n - 1, 1)?;
    let values = last.values();
    let nan = values.ne(&values)?;
    let value = T::choose(&nan, &last, &sorted.narrow(axis, middle, 1)?)?;
    let float = |at: usize| position(&index, axis, at)?.to_dtype(DType::F32);
    let index = nan
        .select(&float(n - 1)?, &float(middle)?)?
        .to_dtype(DType::I32)?;
    Ok((
        drop_axis(value, axis, keepdim)?,
        drop_axis(index, axis, keepdim)?,
    ))
}

pub(crate) fn quantile<T: Composite>(
    x: &T,
    q: f64,
    axis: usize,
    keepdim: bool,
) -> Result<T, T::Error> {
    let n = extent(x, axis)?;
    if !(0.0..=1.0).contains(&q) {
        return Err(TensorError::from(NuminaError::InvalidOperand { op: "quantile" }).into());
    }
    let at = q * (n - 1) as f64;
    let low = (at.floor() as usize).min(n - 1);
    let weight = at - low as f64;
    let (sorted, _) = x.sort(axis)?;
    let mut value = sorted.narrow(axis, low, 1)?;
    if weight > 0.0 {
        let step = sorted
            .narrow(axis, low + 1, 1)?
            .add(&value.mul(&T::lift(Tensor::full(
                &[1],
                -1.0,
                x.dtype_of(),
                &x.device_of(),
            )?))?)?;
        let weight = Tensor::full(&[1], weight, x.dtype_of(), &x.device_of())?;
        value = value.add(&step.mul(&T::lift(weight))?)?;
    }
    let last = sorted.narrow(axis, n - 1, 1)?;
    let values = last.values();
    let value = T::choose(&values.ne(&values)?, &last, &value)?;
    drop_axis(value, axis, keepdim)
}

impl Tensor {
    /// The `k`-th smallest value along `axis`, `k` counted from 1, and its `I32`
    /// position. NaN counts as the largest value.
    pub fn kthvalue(&self, k: usize, axis: usize, keepdim: bool) -> TensorResult<(Tensor, Tensor)> {
        kthvalue(self, k, axis, keepdim)
    }

    /// The lower median along `axis` and its `I32` position; NaN if the axis holds one.
    pub fn median(&self, axis: usize, keepdim: bool) -> TensorResult<(Tensor, Tensor)> {
        median(self, axis, keepdim)
    }

    /// The `q`-quantile along `axis` with linear interpolation between the two nearest
    /// ranks; NaN if the axis holds one.
    pub fn quantile(&self, q: f64, axis: usize, keepdim: bool) -> TensorResult<Tensor> {
        quantile(self, q, axis, keepdim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, gpu, input};
    use crate::device::Device;

    #[test]
    fn order_statistics_match_torch_values() {
        let check = |device: &Device| {
            let x = Tensor::from_slice(
                &[4.0f32, 1.0, 3.0, 2.0, 5.0, f32::NAN, 0.0, 1.0],
                &[2, 4],
                device,
            )
            .unwrap();
            let floats = |t: Tensor| t.to_vec::<f32>().unwrap();
            let (value, index) = x.median(1, false).unwrap();
            assert_eq!(value.dims(), [2]);
            assert_eq!(floats(value)[0], 2.0);
            assert_eq!(index.to_vec::<i32>().unwrap(), [3, 1]);
            assert!(floats(x.median(1, false).unwrap().0)[1].is_nan());
            let (value, index) = x.kthvalue(3, 1, true).unwrap();
            assert_eq!(value.dims(), [2, 1]);
            assert_eq!(floats(value), [3.0, 5.0]);
            assert_eq!(index.to_vec::<i32>().unwrap(), [2, 0]);
            let quantile = floats(x.quantile(0.5, 1, false).unwrap());
            assert_eq!(quantile[0], 2.5);
            assert!(quantile[1].is_nan());
            assert_eq!(floats(x.quantile(1.0, 1, false).unwrap())[0], 4.0);
            assert!(x.kthvalue(0, 1, false).is_err());
            assert!(x.kthvalue(5, 1, false).is_err());
            assert!(x.quantile(1.5, 1, false).is_err());
            assert!(x.median(2, false).is_err());
        };
        check(&Device::cpu());
        if let Some(device) = gpu() {
            check(&device);
        }
    }

    #[test]
    fn order_statistics_match_finite_differences() {
        let x = [input(&[3, 6, 2], 142, -1.0, 1.0)];
        let op = |v: &[Var]| {
            let (kth, _) = v[0].kthvalue(2, 1, false)?;
            let (mid, _) = v[0].median(1, false)?;
            let between = v[0].quantile(0.33, 1, false)?;
            kth.mul(&mid)?.add(&between.exp()?)
        };
        check_numeric(&op, &x, 1e-6);
        check_device(&op, &x, DType::F32, 1e-4);
    }
}
