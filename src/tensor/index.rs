use std::mem::take;

use numina::{Array, DType, Layout, NdArray, NuminaError, Shape, cpu};

use super::bytes::PendingTensor;
use super::dense::Tensor;
#[cfg(feature = "gpu")]
use super::deterministic::is_deterministic;
use super::error::{TensorError, TensorResult};
use crate::device::Device;
#[cfg(feature = "gpu")]
use crate::trace::unrecorded;
use crate::trace::{Op, forbid, record};

fn check_index(op: &'static str, dims: &[usize], axis: usize, index: &Tensor) -> TensorResult<()> {
    let rank = dims.len();
    if axis >= rank {
        return Err(NuminaError::AxisOutOfRange { axis, rank }.into());
    }
    if index.rank() != rank {
        return Err(NuminaError::RankMismatch {
            expected: rank,
            got: index.rank(),
        }
        .into());
    }
    if !matches!(index.dtype(), DType::I32 | DType::I64 | DType::U32) {
        return Err(TensorError::IndexDType {
            op,
            dtype: index.dtype(),
        });
    }
    let fits = (0..rank).all(|d| d == axis || index.dims()[d] <= dims[d]);
    if fits {
        Ok(())
    } else {
        Err(NuminaError::ShapeMismatch {
            expected: dims.to_vec(),
            got: index.dims().to_vec(),
        }
        .into())
    }
}

fn index_values(index: &Tensor) -> TensorResult<Vec<i64>> {
    Ok(match index.dtype() {
        DType::I32 => index.to_vec::<i32>()?.into_iter().map(i64::from).collect(),
        DType::U32 => index.to_vec::<u32>()?.into_iter().map(i64::from).collect(),
        _ => index.to_vec::<i64>()?,
    })
}

pub(super) fn float_values(op: &'static str, t: &Tensor) -> TensorResult<Vec<f64>> {
    if !t.is_float() {
        return Err(TensorError::UnsupportedOnDevice {
            op,
            dtype: t.dtype(),
        });
    }
    Ok(cpu::cast(t, DType::F64)?.to_vec::<f64>()?)
}

pub(super) fn from_values(values: Vec<f64>, dims: &[usize], dtype: DType) -> TensorResult<Tensor> {
    let array = Array::from_vec(Shape::try_from(dims)?, values)?.to_dtype(dtype)?;
    Ok(Tensor::from_array(array))
}

fn axis_offsets(
    dims: &[usize],
    axis: usize,
    index_dims: &[usize],
) -> TensorResult<(Layout, isize, usize)> {
    let full = Layout::contiguous(Shape::try_from(dims)?)?;
    let mut strides = full.strides().to_vec();
    let step = take(&mut strides[axis]);
    let base = Layout::from_parts(Shape::try_from(index_dims)?, strides, 0)?;
    Ok((base, step, dims[axis]))
}

fn resolve(
    j: i64,
    len: usize,
    position: usize,
    index_dims: &[usize],
    axis: usize,
) -> TensorResult<usize> {
    usize::try_from(j).ok().filter(|&j| j < len).ok_or_else(|| {
        let mut at = vec![0; index_dims.len()];
        let mut rest = position;
        for d in (0..index_dims.len()).rev() {
            at[d] = rest % index_dims[d].max(1);
            rest /= index_dims[d].max(1);
        }
        at[axis] = j.unsigned_abs() as usize;
        NuminaError::IndexOutOfRange {
            index: at,
            shape: index_dims.to_vec(),
        }
        .into()
    })
}

impl Tensor {
    /// Rows `rows` of this `[count, dim]` host tensor as one `[rows.len(), dim]` tensor on
    /// `device`, copying only those rows. Eager only.
    pub(crate) fn host_rows(&self, rows: &[i32], device: &Device) -> TensorResult<Tensor> {
        self.begin_host_rows(rows, device)?.wait()
    }

    /// Start building `[rows.len(), dim]` on `device` from rows `rows` of this `[count,
    /// dim]` host tensor. The rows are copied straight into pinned host memory, and on a GPU
    /// the upload runs on the copy queue until [`PendingTensor::wait`], so launches recorded
    /// meanwhile overlap it. A row outside the table is an error. Eager only.
    pub fn begin_host_rows(&self, rows: &[i32], device: &Device) -> TensorResult<PendingTensor> {
        forbid("host_rows")?;
        let &[count, dim] = self.dims() else {
            return Err(NuminaError::RankMismatch {
                expected: 2,
                got: self.rank(),
            }
            .into());
        };
        if !self.is_contiguous() {
            return self.contiguous()?.begin_host_rows(rows, device);
        }
        let width = self.dtype.byte_len(dim)?;
        let start = self.layout.offset() * self.dtype.byte_len(1)?;
        let bytes = self
            .storage
            .host_bytes()
            .and_then(|bytes| bytes.get(start..start.checked_add(width.checked_mul(count)?)?))
            .ok_or(TensorError::NotHostAccessible)?;
        let total = width
            .checked_mul(rows.len())
            .ok_or(NuminaError::InvalidOperand { op: "host_rows" })?;
        let mut out = Tensor::staged_bytes(total, device)?;
        for (at, &row) in rows.iter().enumerate() {
            let row = usize::try_from(row)
                .ok()
                .filter(|&row| row < count)
                .ok_or_else(|| NuminaError::IndexOutOfRange {
                    index: vec![at],
                    shape: vec![rows.len()],
                })?;
            out[at * width..(at + 1) * width]
                .copy_from_slice(&bytes[row * width..(row + 1) * width]);
        }
        Tensor::begin_from_staged(self.dtype, &[rows.len(), dim], out, device)
    }
}

impl Tensor {
    /// Elements `self[.., index[i, ..], ..]` along `axis` with the shape of `index`.
    ///
    /// `index` has the rank of `self` and extents no larger than `self` off `axis`. On
    /// the host an index outside the axis is an error; on a device it reads zero. Device
    /// tensors need `I32` indices.
    pub fn gather(&self, index: &Tensor, axis: usize) -> TensorResult<Tensor> {
        record(
            || Op::Gather(axis),
            &[self, index],
            || self.gather_run(axis, index),
        )
    }

    fn gather_run(&self, axis: usize, index: &Tensor) -> TensorResult<Tensor> {
        self.same_device(index)?;
        check_index("gather", self.dims(), axis, index)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::gather(self, axis, index);
        }
        if let Some(out) = self.gather_host_bytes(axis, index)? {
            return Ok(out);
        }
        let values = float_values("gather", self)?;
        let indices = index_values(index)?;
        let (base, step, len) = axis_offsets(self.dims(), axis, index.dims())?;
        let mut out = Vec::with_capacity(indices.len());
        for (position, (offset, &j)) in base.offsets().zip(&indices).enumerate() {
            let j = resolve(j, len, position, index.dims(), axis)?;
            out.push(values[offset + j * step as usize]);
        }
        from_values(out, index.dims(), self.dtype())
    }

    /// [`gather`](Tensor::gather) of a row-major host tensor copying only the picked
    /// elements' bytes, so a large table is never read whole.
    fn gather_host_bytes(&self, axis: usize, index: &Tensor) -> TensorResult<Option<Tensor>> {
        let Some(bytes) = self.storage.host_bytes() else {
            return Ok(None);
        };
        if !self.is_contiguous() {
            return Ok(None);
        }
        let width = self.dtype.byte_len(1)?;
        let start = self.layout.offset() * width;
        let indices = index_values(index)?;
        let (base, step, len) = axis_offsets(self.dims(), axis, index.dims())?;
        let mut out = vec![0u8; indices.len() * width];
        for (position, (offset, &j)) in base.offsets().zip(&indices).enumerate() {
            let j = resolve(j, len, position, index.dims(), axis)?;
            let at = start + (offset + j * step as usize) * width;
            let src = bytes
                .get(at..at + width)
                .ok_or(TensorError::NotHostAccessible)?;
            out[position * width..(position + 1) * width].copy_from_slice(src);
        }
        Ok(Some(Tensor::from_bytes(
            self.dtype,
            index.dims(),
            &out,
            &Device::cpu(),
        )?))
    }

    /// Zero tensor of `dims` with each element of `self` added at `index` along `axis`.
    ///
    /// The inverse of [`gather`](Tensor::gather): `self` has the shape of `index`.
    /// Index handling and dtypes follow `gather`; on a device the sum is accumulated in
    /// `f32` with unspecified order.
    pub fn scatter_add(&self, index: &Tensor, dims: &[usize], axis: usize) -> TensorResult<Tensor> {
        record(
            || Op::ScatterAdd {
                axis,
                dims: dims.to_vec(),
            },
            &[self, index],
            || self.scatter_add_run(axis, index, dims),
        )
    }

    fn scatter_add_run(&self, axis: usize, index: &Tensor, dims: &[usize]) -> TensorResult<Tensor> {
        self.same_device(index)?;
        check_index("scatter_add", dims, axis, index)?;
        if self.dims() != index.dims() {
            return Err(NuminaError::ShapeMismatch {
                expected: index.dims().to_vec(),
                got: self.dims().to_vec(),
            }
            .into());
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            if is_deterministic() {
                return self.scatter_add_on_host(axis, index, dims);
            }
            return super::gpu::scatter_add(self, axis, index, dims);
        }
        let values = float_values("scatter_add", self)?;
        let indices = index_values(index)?;
        let (base, step, len) = axis_offsets(dims, axis, index.dims())?;
        let mut out = vec![0.0; dims.iter().product()];
        for (position, (offset, &j)) in base.offsets().zip(&indices).enumerate() {
            let j = resolve(j, len, position, index.dims(), axis)?;
            out[offset + j * step as usize] += values[position];
        }
        from_values(out, dims, self.dtype())
    }
}

impl Tensor {
    #[cfg(feature = "gpu")]
    fn scatter_add_on_host(
        &self,
        axis: usize,
        index: &Tensor,
        dims: &[usize],
    ) -> TensorResult<Tensor> {
        let cpu = Device::cpu();
        unrecorded(|| {
            self.to(&cpu)?
                .scatter_add_run(axis, &index.to(&cpu)?, dims)?
                .to(&self.device())
        })
    }
}

/// Shape of `index` spread to `dims` along every axis but `axis`.
pub(crate) fn along_axis_dims(
    dims: &[usize],
    axis: usize,
    index: &Tensor,
) -> TensorResult<Vec<usize>> {
    let rank = dims.len();
    if axis >= rank {
        return Err(NuminaError::AxisOutOfRange { axis, rank }.into());
    }
    let mut target = dims.to_vec();
    target[axis] = index.dims().get(axis).copied().unwrap_or(0);
    Ok(target)
}

/// The rank-1 `index` shaped to pick along `axis` of a tensor of `dims`.
pub(crate) fn select_index(dims: &[usize], axis: usize, index: &Tensor) -> TensorResult<Tensor> {
    let rank = dims.len();
    if axis >= rank {
        return Err(NuminaError::AxisOutOfRange { axis, rank }.into());
    }
    if index.rank() != 1 {
        return Err(NuminaError::RankMismatch {
            expected: 1,
            got: index.rank(),
        }
        .into());
    }
    let mut lifted = vec![1; rank];
    lifted[axis] = index.numel();
    let mut target = dims.to_vec();
    target[axis] = index.numel();
    index.reshape(&lifted)?.broadcast_to(&target)
}

impl Tensor {
    /// Slices of `self` along `axis` at the positions in the rank-1 `index`.
    pub fn index_select(&self, index: &Tensor, axis: usize) -> TensorResult<Tensor> {
        self.gather(&select_index(self.dims(), axis, index)?, axis)
    }

    /// [`gather`](Tensor::gather) with `index` broadcast over every axis but `axis`.
    pub fn take_along_axis(&self, index: &Tensor, axis: usize) -> TensorResult<Tensor> {
        let target = along_axis_dims(self.dims(), axis, index)?;
        self.gather(&index.broadcast_to(&target)?, axis)
    }

    /// `self` with the elements of `src` written at `index` along `axis`; `src` has the
    /// shape of `index`. A position named more than once gets the sum of its sources.
    pub fn scatter(&self, index: &Tensor, src: &Tensor, axis: usize) -> TensorResult<Tensor> {
        let dims = self.dims();
        let ones = Tensor::full(&[1], 1.0, src.dtype(), &src.device())?.broadcast_to(src.dims())?;
        let hit = ones.scatter_add(index, dims, axis)?.gt(&Tensor::full(
            &[1],
            0.5,
            src.dtype(),
            &src.device(),
        )?)?;
        hit.select(&src.scatter_add(index, dims, axis)?, self)
    }

    /// `self` plus the slices of `src` added along `axis` at the positions in the rank-1
    /// `index`; `src` is shaped like `self` but with `index.numel()` slices along `axis`.
    /// A position named more than once gets every slice added.
    pub fn index_add(&self, index: &Tensor, src: &Tensor, axis: usize) -> TensorResult<Tensor> {
        let spread = select_index(src.dims(), axis, index)?;
        self.add(&src.scatter_add(&spread, self.dims(), axis)?)
    }

    /// `1` at each class in the integer tensor `self` along a new last axis of `classes`.
    pub fn one_hot(&self, classes: usize, dtype: DType) -> TensorResult<Tensor> {
        let last = self.rank();
        let mut dims = self.dims().to_vec();
        dims.push(classes);
        let index = self.unsqueeze(last)?;
        Tensor::full(&[1], 1.0, dtype, &self.device())?
            .broadcast_to(index.dims())?
            .scatter_add(&index, &dims, last)
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;
    use crate::autodiff::check::gpu;
    use crate::device::Device;
    use crate::tensor::{deterministic_guard, is_deterministic, require_deterministic};

    fn iota(dims: &[usize]) -> Tensor {
        let n: usize = dims.iter().product();
        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        Tensor::from_vec(data, dims, &Device::cpu()).unwrap()
    }

    #[test]
    fn host_gather_copies_picked_elements_of_any_dtype() {
        let cpu = Device::cpu();
        let ids: Vec<i64> = (0..12).map(|i| i * 1_000_000_007).collect();
        let table = Tensor::from_vec(ids.clone(), &[4, 3], &cpu).unwrap();
        let picks = Tensor::from_slice(&[3i32, 0, 3], &[3], &cpu).unwrap();
        let got = table
            .index_select(&picks, 0)
            .unwrap()
            .to_vec::<i64>()
            .unwrap();
        let want: Vec<i64> = [3, 0, 3]
            .iter()
            .flat_map(|&r| ids[r * 3..r * 3 + 3].to_vec())
            .collect();
        assert_eq!(got, want);
        let half = iota(&[4, 3]).to_dtype(DType::BF16).unwrap();
        let cols = half.index_select(&picks.narrow(0, 2, 0).unwrap(), 1);
        assert!(cols.is_err());
        let cols = half
            .index_select(&Tensor::from_slice(&[2i32, 0], &[2], &cpu).unwrap(), 1)
            .unwrap();
        assert_eq!(
            cols.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap(),
            [2.0, 0.0, 5.0, 3.0, 8.0, 6.0, 11.0, 9.0]
        );
    }

    #[test]
    fn host_rows_stage_only_picked_rows() {
        let table = iota(&[1000, 48]).to_dtype(DType::BF16).unwrap();
        let rows = [999, 0, 517, 517, 3];
        let picks = Tensor::from_slice(&rows, &[5], &Device::cpu()).unwrap();
        let want = table.index_select(&picks, 0).unwrap().to_bytes().unwrap();
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu());
        for device in devices {
            let got = table
                .begin_host_rows(&rows, &device)
                .unwrap()
                .wait()
                .unwrap();
            assert_eq!(got.dims(), [5, 48]);
            assert_eq!(got.to_bytes().unwrap(), want);
            assert!(table.begin_host_rows(&[1000], &device).is_err());
            assert!(table.begin_host_rows(&[-1], &device).is_err());
        }
    }

    #[test]
    fn gather_picks_along_axis() {
        let cpu = Device::cpu();
        let t = iota(&[3, 4]);
        let rows = Tensor::from_slice(&[2i32, 0, 2, 1, 1, 1], &[3, 2], &cpu).unwrap();
        let by_col = t.gather(&rows, 1).unwrap();
        assert_eq!(by_col.dims(), [3, 2]);
        assert_eq!(
            by_col.to_vec::<f32>().unwrap(),
            [2.0, 0.0, 6.0, 5.0, 9.0, 9.0]
        );
        let down = Tensor::from_slice(&[2i64, 0, 1, 1], &[2, 2], &cpu).unwrap();
        let by_row = t.gather(&down, 0).unwrap();
        assert_eq!(by_row.to_vec::<f32>().unwrap(), [8.0, 1.0, 4.0, 5.0]);
        let view = t.transpose(0, 1).unwrap();
        let picked = view.gather(&Tensor::from_slice(&[1i32, 3], &[1, 2], &cpu).unwrap(), 0);
        assert_eq!(picked.unwrap().to_vec::<f32>().unwrap(), [1.0, 7.0]);
    }

    #[test]
    fn gather_rejects_bad_indices() {
        let cpu = Device::cpu();
        let t = iota(&[2, 3]);
        let bad = Tensor::from_slice(&[0i32, 3], &[1, 2], &cpu).unwrap();
        assert!(matches!(
            t.gather(&bad, 1),
            Err(TensorError::Numina(NuminaError::IndexOutOfRange { .. }))
        ));
        let negative = Tensor::from_slice(&[-1i32, 0], &[1, 2], &cpu).unwrap();
        assert!(t.gather(&negative, 1).is_err());
        let floats = Tensor::from_slice(&[0.0f32, 1.0], &[1, 2], &cpu).unwrap();
        assert!(matches!(
            t.gather(&floats, 1),
            Err(TensorError::IndexDType { .. })
        ));
        let wide = Tensor::from_slice(&[0i32; 6], &[3, 2], &cpu).unwrap();
        assert!(t.gather(&wide, 1).is_err());
        assert!(t.gather(&bad, 2).is_err());
    }

    #[test]
    fn deterministic_mode_fixes_scatter_add_order_and_guards_custom_ops() {
        let _guard = deterministic_guard();
        assert!(matches!(
            require_deterministic("custom"),
            Err(TensorError::NonDeterministic { op: "custom" })
        ));
        assert!(!thread::spawn(is_deterministic).join().unwrap());
        #[cfg(feature = "gpu")]
        device_scatter_add_matches_host_bits();
    }

    #[cfg(feature = "gpu")]
    fn device_scatter_add_matches_host_bits() {
        let Some(gpu) = gpu() else {
            return;
        };
        let cpu = Device::cpu();
        let values: Vec<f32> = (0..4096)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
            .collect();
        let indices: Vec<i32> = (0..4096).map(|i| i * 7 % 5).collect();
        let on = |device: &Device| {
            (
                Tensor::from_slice(&values, &[4096], device).unwrap(),
                Tensor::from_slice(&indices, &[4096], device).unwrap(),
            )
        };
        let (cv, ci) = on(&cpu);
        let expected = cv
            .scatter_add(&ci, &[5], 0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let (gv, gi) = on(&gpu);
        for _ in 0..3 {
            let got = gv.scatter_add(&gi, &[5], 0).unwrap();
            assert_eq!(got.to_vec::<f32>().unwrap(), expected);
        }
    }

    #[test]
    fn scatter_add_inverts_gather_and_accumulates() {
        let cpu = Device::cpu();
        let src = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &cpu).unwrap();
        let index = Tensor::from_slice(&[0i32, 2, 0, 1, 1, 1], &[2, 3], &cpu).unwrap();
        let out = src.scatter_add(&index, &[2, 4], 1).unwrap();
        assert_eq!(
            out.to_vec::<f32>().unwrap(),
            [4.0, 0.0, 2.0, 0.0, 0.0, 15.0, 0.0, 0.0]
        );
        let rows = Tensor::from_slice(&[1i32, 1], &[2, 1], &cpu).unwrap();
        let column = Tensor::from_slice(&[1.0f32, 2.0], &[2, 1], &cpu).unwrap();
        let out = column.scatter_add(&rows, &[3, 1], 0).unwrap();
        assert_eq!(out.to_vec::<f32>().unwrap(), [0.0, 3.0, 0.0]);
        assert!(src.scatter_add(&index, &[2, 2], 1).is_err());
        assert!(column.scatter_add(&index, &[2, 4], 1).is_err());
    }
}
