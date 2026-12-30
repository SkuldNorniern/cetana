use std::mem::take;
use std::sync::Arc;
use std::thread;

use numina::{ArrayView, BFloat16, DType, Element, Float16, NdArray, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use super::random::philox4x32_10;
use crate::device::Device;
use crate::tensor::Storage;
use crate::trace::forbid;

/// One row-wise Adagrad step over a row list for [`Tensor::row_adagrad_`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RowAdagradStep {
    pub lr: f64,
    pub eps: f64,
    pub weight_decay: f64,
    /// Philox seed and offset of stochastic rounding for `bf16` weights; `None` rounds to
    /// nearest.
    pub rounding: Option<(u64, u64)>,
}

/// Runs of equal rows below this many go to one host thread.
const RUNS_PER_THREAD: usize = 256;

impl Tensor {
    /// Elements of this host tensor as a mutable slice. Storage shared with another tensor
    /// or viewed through a strided layout is copied first, so other holders keep the old
    /// values.
    pub(crate) fn host_slice_mut<T: Element>(&mut self) -> TensorResult<&mut [T]> {
        if !matches!(*self.storage, Storage::Host(_)) {
            return Err(TensorError::NotHostAccessible);
        }
        if !self.host_in_place() || Arc::get_mut(&mut self.storage).is_none() {
            *self = Tensor::from_array(self.to_host_array()?);
        }
        match Arc::get_mut(&mut self.storage) {
            Some(Storage::Host(array)) => Ok(array.as_mut_slice::<T>()?),
            _ => Err(TensorError::NotHostAccessible),
        }
    }

    /// Elements of this contiguous host tensor as a slice, without copying.
    pub(crate) fn host_slice<T: Element>(&self) -> TensorResult<&[T]> {
        let bytes = self
            .storage
            .host_bytes()
            .ok_or(TensorError::NotHostAccessible)?;
        Ok(ArrayView::new(self.dtype, self.layout.clone(), bytes)?.as_slice::<T>()?)
    }

    /// True when [`host_slice_mut`](Tensor::host_slice_mut) writes this tensor's own
    /// storage rather than a copy.
    pub(crate) fn host_in_place(&self) -> bool {
        matches!(*self.storage, Storage::Host(_))
            && self.is_contiguous()
            && self.layout.offset() == 0
            && self.storage.layout().is_contiguous()
            && self.storage.layout().offset() == 0
            && self.storage.numel() == self.numel()
    }

    /// Row-wise Adagrad on the rows of this `[rows, ..]` weight named by the `I32` `rows`,
    /// in place: entries of one row are summed into `g` with their `F32` `values` rows,
    /// then `acc[row] += mean(g^2)` and `w[row] -= lr * g / (sqrt(acc[row]) + eps)`, with
    /// L2 `weight_decay` added to `g`. Rows not named and rows outside the table are left
    /// alone. All tensors share the weight's device; on the host the work is spread over
    /// threads and touches only the named rows. Eager only.
    pub(crate) fn row_adagrad_(
        &mut self,
        acc: &mut Tensor,
        rows: &Tensor,
        values: &Tensor,
        step: &RowAdagradStep,
    ) -> TensorResult<()> {
        forbid("row_adagrad")?;
        let table = self.dims().first().copied().unwrap_or(0);
        let dim = self.numel().checked_div(table).unwrap_or(0);
        let n = rows.numel();
        for (tensor, dtype) in [(&*acc, DType::F32), (values, DType::F32)] {
            if tensor.dtype() != dtype {
                return Err(TensorError::DTypeMismatch {
                    op: "row_adagrad",
                    left: dtype,
                    right: tensor.dtype(),
                });
            }
        }
        if rows.dtype() != DType::I32 {
            return Err(TensorError::IndexDType {
                op: "row_adagrad",
                dtype: rows.dtype(),
            });
        }
        if acc.dims() != [table] || values.numel() != n * dim {
            return Err(NuminaError::ShapeMismatch {
                expected: vec![n, dim],
                got: values.dims().to_vec(),
            }
            .into());
        }
        for other in [&*acc, rows, values] {
            self.same_device(other)?;
        }
        if n == 0 || dim == 0 {
            return Ok(());
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::row_adagrad(self, acc, rows, values, dim, step);
        }
        host_row_adagrad(self, acc, rows, values, dim, step)
    }
}

/// The `I32 [n]` row list `rows` with its `F32 [n, dim]` `values` merged per row, still `n`
/// entries long so the size never has to be read back: rows ascend, the first entry of
/// each run of equal non-negative rows holds the run's sum, summed in the original order,
/// and every other entry is row `-1` with zeros. Eager only.
pub(crate) fn coalesce_rows(rows: &Tensor, values: &Tensor) -> TensorResult<(Tensor, Tensor)> {
    forbid("coalesce_rows")?;
    let n = rows.numel();
    let dim = values.dims().get(1).copied().unwrap_or(0);
    if rows.dtype() != DType::I32 {
        return Err(TensorError::IndexDType {
            op: "coalesce_rows",
            dtype: rows.dtype(),
        });
    }
    if values.dtype() != DType::F32 || values.dims() != [n, dim] {
        return Err(NuminaError::ShapeMismatch {
            expected: vec![n, dim],
            got: values.dims().to_vec(),
        }
        .into());
    }
    rows.same_device(values)?;
    #[cfg(feature = "gpu")]
    if rows.on_gpu() && n > 0 {
        return super::gpu::coalesce_rows(rows, values, dim);
    }
    let ids = rows.to_vec::<i32>()?;
    let src = values.to_vec::<f32>()?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| ids[i]);
    let mut merged = vec![-1i32; n];
    let mut sums = vec![0.0f32; n * dim];
    let mut at = 0;
    while at < n {
        let row = ids[order[at]];
        let end = at + order[at..].iter().take_while(|&&i| ids[i] == row).count();
        if row >= 0 {
            merged[at] = row;
            let out = &mut sums[at * dim..(at + 1) * dim];
            for &entry in &order[at..end] {
                let part = &src[entry * dim..(entry + 1) * dim];
                out.iter_mut().zip(part).for_each(|(a, &b)| *a += b);
            }
        }
        at = end;
    }
    let device = rows.device();
    Ok((
        Tensor::from_vec(merged, &[n], &Device::cpu())?.to(&device)?,
        Tensor::from_vec(sums, &[n, dim], &Device::cpu())?.to(&device)?,
    ))
}

/// One run of equal rows: the row and the range of the sorted order it covers.
struct Run {
    row: usize,
    start: usize,
    end: usize,
}

struct RowJob<'a> {
    dim: usize,
    order: &'a [usize],
    values: &'a [f32],
    step: &'a RowAdagradStep,
}

impl RowJob<'_> {
    /// Updates the runs of one thread. `w` and `acc` start at row `first`.
    fn apply<T>(
        &self,
        runs: &[Run],
        first: usize,
        w: &mut [T],
        acc: &mut [f32],
        load: impl Fn(T) -> f32,
        store: impl Fn(f32, usize) -> T,
    ) where
        T: Copy,
    {
        let dim = self.dim;
        let (lr, eps, l2) = (
            self.step.lr as f32,
            self.step.eps as f32,
            self.step.weight_decay as f32,
        );
        let mut g = vec![0.0f32; dim];
        for run in runs {
            let local = run.row - first;
            let row = &mut w[local * dim..(local + 1) * dim];
            g.fill(0.0);
            for &entry in &self.order[run.start..run.end] {
                let src = &self.values[entry * dim..(entry + 1) * dim];
                g.iter_mut().zip(src).for_each(|(a, &b)| *a += b);
            }
            let mut q = 0.0f32;
            for (gv, &wv) in g.iter_mut().zip(row.iter()) {
                *gv += l2 * load(wv);
                q += *gv * *gv;
            }
            let total = acc[local] + q * (1.0 / dim as f32);
            acc[local] = total;
            let den = total.sqrt() + eps;
            let base = run.row * dim;
            for (c, (wv, &gv)) in row.iter_mut().zip(&g).enumerate() {
                *wv = store(load(*wv) - gv / den * lr, base + c);
            }
        }
    }
}

fn dither(seed: u64, offset: u64) -> impl Fn(f32, usize) -> BFloat16 {
    let key = [seed as u32, (seed >> 32) as u32];
    move |x, at| {
        let words = philox4x32_10(
            [(at / 4) as u32, 0, offset as u32, (offset >> 32) as u32],
            key,
        );
        let word = words[at % 4];
        BFloat16::from_f32(f32::from_bits(
            x.to_bits().wrapping_add(word & 0xFFFF) & 0xFFFF_0000,
        ))
    }
}

fn host_row_adagrad(
    w: &mut Tensor,
    acc: &mut Tensor,
    rows: &Tensor,
    values: &Tensor,
    dim: usize,
    step: &RowAdagradStep,
) -> TensorResult<()> {
    let table = acc.numel();
    let ids = rows.to_vec::<i32>()?;
    let values = values.to_vec::<f32>()?;
    let mut order: Vec<usize> = (0..ids.len())
        .filter(|&i| usize::try_from(ids[i]).is_ok_and(|row| row < table))
        .collect();
    order.sort_by_key(|&i| ids[i]);
    let mut runs: Vec<Run> = Vec::new();
    for (at, &entry) in order.iter().enumerate() {
        let row = ids[entry] as usize;
        match runs.last_mut() {
            Some(run) if run.row == row => run.end = at + 1,
            _ => runs.push(Run {
                row,
                start: at,
                end: at + 1,
            }),
        }
    }
    let job = RowJob {
        dim,
        order: &order,
        values: &values,
        step,
    };
    let acc = acc.host_slice_mut::<f32>()?;
    match w.dtype() {
        DType::F32 => spread(
            &job,
            &runs,
            w.host_slice_mut::<f32>()?,
            acc,
            |v| v,
            |v, _| v,
        ),
        DType::BF16 => match step.rounding {
            Some((seed, offset)) => spread(
                &job,
                &runs,
                w.host_slice_mut::<BFloat16>()?,
                acc,
                BFloat16::to_f32,
                dither(seed, offset),
            ),
            None => spread(
                &job,
                &runs,
                w.host_slice_mut::<BFloat16>()?,
                acc,
                BFloat16::to_f32,
                |v, _| BFloat16::from_f32(v),
            ),
        },
        DType::F16 => spread(
            &job,
            &runs,
            w.host_slice_mut::<Float16>()?,
            acc,
            Float16::to_f32,
            |v, _| Float16::from_f32(v),
        ),
        dtype => {
            return Err(TensorError::UnsupportedOnDevice {
                op: "row_adagrad",
                dtype,
            });
        }
    }
    Ok(())
}

/// Splits `runs`, which ascend by row, over threads, each owning the rows of its runs.
fn spread<T: Copy + Send>(
    job: &RowJob<'_>,
    runs: &[Run],
    w: &mut [T],
    acc: &mut [f32],
    load: impl Fn(T) -> f32 + Sync,
    store: impl Fn(f32, usize) -> T + Sync,
) {
    let threads = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(runs.len().div_ceil(RUNS_PER_THREAD))
        .max(1);
    let per = runs.len().div_ceil(threads).max(1);
    let (load, store) = (&load, &store);
    let dim = job.dim;
    thread::scope(|scope| {
        let (mut w_rest, mut acc_rest, mut base) = (w, acc, 0);
        for chunk in runs.chunks(per) {
            let end = chunk.last().map_or(base, |run| run.row + 1);
            let (w_part, w_next) = take(&mut w_rest).split_at_mut((end - base) * dim);
            let (acc_part, acc_next) = take(&mut acc_rest).split_at_mut(end - base);
            (w_rest, acc_rest) = (w_next, acc_next);
            let first = base;
            base = end;
            scope.spawn(move || job.apply(chunk, first, w_part, acc_part, load, store));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::gpu_device;

    fn table(device: &Device, dtype: DType) -> (Tensor, Tensor, Tensor, Tensor) {
        let rows = 7;
        let dim = 5;
        let cpu = Device::cpu();
        let w: Vec<f32> = (0..rows * dim).map(|i| (i as f32 * 0.37).sin()).collect();
        let ids = [4i32, 1, 4, 6, 1, 4, -1, 9, 0];
        let values: Vec<f32> = (0..ids.len() * dim)
            .map(|i| (i as f32 * 0.61).cos() * 0.5)
            .collect();
        let acc: Vec<f32> = (0..rows).map(|i| i as f32 * 0.1).collect();
        let make = |t: Tensor| t.to(device).unwrap();
        (
            make(
                Tensor::from_vec(w, &[rows, dim], &cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap(),
            ),
            make(Tensor::from_vec(acc, &[rows], &cpu).unwrap()),
            make(Tensor::from_slice(&ids, &[ids.len()], &cpu).unwrap()),
            make(Tensor::from_vec(values, &[ids.len(), dim], &cpu).unwrap()),
        )
    }

    fn read(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
    }

    #[test]
    fn device_coalescing_matches_the_host_reference() {
        let Some(gpu) = gpu_device() else {
            return;
        };
        let (_, _, rows, values) = table(&Device::cpu(), DType::F32);
        let (hr, hv) = coalesce_rows(&rows, &values).unwrap();
        assert_eq!(hr.to_vec::<i32>().unwrap(), [-1, 0, 1, -1, 4, -1, -1, 6, 9]);
        let (dr, dv) = coalesce_rows(&rows.to(&gpu).unwrap(), &values.to(&gpu).unwrap()).unwrap();
        assert_eq!(dr.to_vec::<i32>().unwrap(), hr.to_vec::<i32>().unwrap());
        assert_eq!(dv.to_vec::<f32>().unwrap(), hv.to_vec::<f32>().unwrap());
    }

    #[test]
    fn device_rows_match_the_host_reference() {
        let Some(gpu) = gpu_device() else {
            return;
        };
        let cases = [
            (DType::F32, None, 1e-5),
            (DType::BF16, Some((11, 3 << 32 | 2)), 1e-2),
        ];
        for (dtype, rounding, tol) in cases {
            let step = RowAdagradStep {
                lr: 0.3,
                eps: 1e-8,
                weight_decay: 0.05,
                rounding,
            };
            let (mut hw, mut hacc, rows, values) = table(&Device::cpu(), dtype);
            let before = read(&hw);
            hw.row_adagrad_(&mut hacc, &rows, &values, &step).unwrap();
            let (mut dw, mut dacc, drows, dvalues) = table(&gpu, dtype);
            dw.row_adagrad_(&mut dacc, &drows, &dvalues, &step).unwrap();
            let (host, device) = (read(&hw), read(&dw.to(&Device::cpu()).unwrap()));
            let mut off = 0;
            for (i, (a, b)) in host.iter().zip(&device).enumerate() {
                assert!((a - b).abs() <= tol, "{dtype:?} at {i}: {a} vs {b}");
                off += usize::from(a != b);
                if [2, 3, 5].contains(&(i / 5)) {
                    assert_eq!(*a, before[i]);
                }
            }
            for row in [0, 1, 4, 6] {
                assert_ne!(host[row * 5..row * 5 + 5], before[row * 5..row * 5 + 5]);
            }
            if rounding.is_some() {
                assert!(off <= 1, "{dtype:?}: {off} elements differ");
            }
            for (a, b) in read(&hacc)
                .iter()
                .zip(read(&dacc.to(&Device::cpu()).unwrap()))
            {
                assert!((a - b).abs() <= 1e-6);
            }
        }
    }
}
