use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::TensorResult;
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
use super::index::{float_values, from_values};
#[cfg(feature = "gpu")]
use crate::kernels::GroupedWeight;
use crate::trace::{Op, record};

fn invalid(op: &'static str) -> super::error::TensorError {
    NuminaError::InvalidOperand { op }.into()
}

/// `[m, k, n, groups]` of a grouped product of `x` by `w` over `offsets`.
fn extent(op: &'static str, x: &Tensor, w: &Tensor, offsets: &Tensor) -> TensorResult<[usize; 4]> {
    let (&[m, k], &[groups, wk, n]) = (x.dims(), w.dims()) else {
        return Err(invalid(op));
    };
    if wk != k || offsets.dtype() != DType::I32 || offsets.dims() != [groups + 1] {
        return Err(invalid(op));
    }
    x.same_device(w)?;
    x.same_device(offsets)?;
    x.same_dtype(op, w)?;
    Ok([m, k, n, groups])
}

/// Host offsets, checked to rise from zero to at most `m`.
fn host_offsets(op: &'static str, offsets: &Tensor, m: usize) -> TensorResult<Vec<usize>> {
    let raw = offsets.to_vec::<i32>()?;
    let mut out = Vec::with_capacity(raw.len());
    let mut last = 0;
    for v in raw {
        let v = usize::try_from(v).map_err(|_| invalid(op))?;
        if v < last || v > m {
            return Err(invalid(op));
        }
        out.push(v);
        last = v;
    }
    Ok(out)
}

impl Tensor {
    /// Row `r` of the `[m, k]` `self` times `w[g]`, for `offsets[g] <= r < offsets[g + 1]`:
    /// the grouped product of a mixture of experts, with rows sorted by expert and one
    /// launch for every expert. `w` is `[groups, k, n]` and `offsets` an `I32`
    /// `[groups + 1]` rising from 0 to at most `m`; rows past the last group come out
    /// zero. On a device the offsets are read there, clamped into range, and never
    /// copied to the host.
    pub fn grouped_matmul(&self, w: &Tensor, offsets: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::GroupedMatmul,
            &[self, w, offsets],
            || self.grouped_matmul_run(w, offsets),
        )
    }

    fn grouped_matmul_run(&self, w: &Tensor, offsets: &Tensor) -> TensorResult<Tensor> {
        let op = "grouped_matmul";
        let [m, k, n, groups] = extent(op, self, w, offsets)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let x = dense(self)?;
            let usable = w.layout.strides().iter().all(|&s| s >= 0);
            let w = if usable { w.clone() } else { dense(w)? };
            let stride = |i: usize| usize::try_from(w.layout.strides()[i]).map_err(|_| invalid(op));
            let weight = GroupedWeight {
                buf: buffer(&w)?,
                offset: w.layout.offset(),
                strides: [stride(0)?, stride(1)?, stride(2)?],
            };
            let offsets = dense(offsets)?;
            let out = buffer(&x)?.gpu().grouped_matmul_dev(
                buffer(&x)?,
                &weight,
                buffer(&offsets)?,
                [m, k, n],
            )?;
            return wrap(out, &[m, n]);
        }
        let at = host_offsets(op, offsets, m)?;
        let (x, w) = (float_values(op, self)?, float_values(op, &w.contiguous()?)?);
        let mut out = vec![0.0; m * n];
        for g in 0..groups {
            for r in at[g]..at[g + 1] {
                for c in 0..k {
                    let a = x[r * k + c];
                    let row = &w[(g * k + c) * n..(g * k + c + 1) * n];
                    for (o, b) in out[r * n..(r + 1) * n].iter_mut().zip(row) {
                        *o += a * b;
                    }
                }
            }
        }
        from_values(out, &[m, n], self.dtype())
    }

    /// Gradient of [`grouped_matmul`](Tensor::grouped_matmul) with respect to its weight,
    /// `[groups, k, n]`: `self[rows of g]^T @ dy[rows of g]` for each group.
    pub(crate) fn grouped_matmul_weight(
        &self,
        dy: &Tensor,
        offsets: &Tensor,
    ) -> TensorResult<Tensor> {
        record(
            || Op::GroupedMatmulWeight,
            &[self, dy, offsets],
            || self.grouped_matmul_weight_run(dy, offsets),
        )
    }

    fn grouped_matmul_weight_run(&self, dy: &Tensor, offsets: &Tensor) -> TensorResult<Tensor> {
        let op = "grouped_matmul_weight";
        let (&[m, k], &[dm, n]) = (self.dims(), dy.dims()) else {
            return Err(invalid(op));
        };
        if dm != m || offsets.dtype() != DType::I32 || offsets.rank() != 1 || offsets.numel() == 0 {
            return Err(invalid(op));
        }
        self.same_device(dy)?;
        self.same_device(offsets)?;
        self.same_dtype(op, dy)?;
        let groups = offsets.numel() - 1;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let (x, dy, offsets) = (dense(self)?, dense(dy)?, dense(offsets)?);
            let dw = buffer(&x)?.gpu().grouped_matmul_weight_dev(
                buffer(&x)?,
                buffer(&dy)?,
                buffer(&offsets)?,
                [m, k, n],
            )?;
            return wrap(dw, &[groups, k, n]);
        }
        let at = host_offsets(op, offsets, m)?;
        let (x, dy) = (float_values(op, self)?, float_values(op, dy)?);
        let mut dw = vec![0.0; groups * k * n];
        for g in 0..groups {
            for r in at[g]..at[g + 1] {
                let grad = &dy[r * n..(r + 1) * n];
                for c in 0..k {
                    let a = x[r * k + c];
                    let row = &mut dw[(g * k + c) * n..(g * k + c + 1) * n];
                    for (o, b) in row.iter_mut().zip(grad) {
                        *o += a * b;
                    }
                }
            }
        }
        from_values(dw, &[groups, k, n], self.dtype())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::nn::check::{check_device, check_numeric, gpu, input, tensor};

    fn offsets(cuts: &[i32], device: &Device) -> Tensor {
        Tensor::from_slice(cuts, &[cuts.len()], device).unwrap()
    }

    #[test]
    fn grouped_matmul_matches_slices_differences_and_device() {
        let cpu = Device::cpu();
        let cuts = [0, 3, 3, 7, 9];
        let x = tensor(&input(&[10, 5], 1, -1.0, 1.0), DType::F32, &cpu);
        let w = tensor(&input(&[4, 5, 6], 2, -1.0, 1.0), DType::F32, &cpu);
        let got = x.grouped_matmul(&w, &offsets(&cuts, &cpu)).unwrap();
        let mut want = Vec::new();
        for g in 0..4 {
            let (lo, hi) = (cuts[g] as usize, cuts[g + 1] as usize);
            let part = x.narrow(0, lo, hi - lo).unwrap();
            let wg = w.narrow(0, g, 1).unwrap().squeeze(0).unwrap();
            want.extend(part.matmul(&wg).unwrap().to_vec::<f32>().unwrap());
        }
        want.extend([0.0; 6]);
        for (a, b) in got.to_vec::<f32>().unwrap().iter().zip(&want) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!(
            x.grouped_matmul(&w, &offsets(&[0, 4, 3, 7, 9], &cpu))
                .is_err()
        );
        let op = |v: &[Tensor]| {
            let at = offsets(&cuts, &v[0].device());
            let w = v[1].transpose(1, 2)?;
            Ok(v[0].grouped_matmul(&w, &at)?.tanh()?)
        };
        let small = [
            input(&[10, 5], 3, -1.0, 1.0),
            input(&[4, 6, 5], 4, -1.0, 1.0),
        ];
        check_numeric(&op, &small, 1e-6);
        check_device(&op, &small, DType::F32, 1e-4);
        let cuts = [0, 70, 70, 133, 260, 300];
        let wide = |v: &[Tensor]| {
            let at = offsets(&cuts, &v[0].device());
            Ok(v[0].grouped_matmul(&v[1], &at)?)
        };
        let large = [
            input(&[310, 72], 5, -1.0, 1.0),
            input(&[5, 72, 90], 6, -1.0, 1.0),
        ];
        check_device(&wide, &large, DType::F32, 1e-4);
        check_device(&wide, &large, DType::BF16, 2e-1);
        let Some(device) = gpu() else { return };
        let run = |device: &Device| {
            let ts: Vec<Tensor> = large
                .iter()
                .map(|i| tensor(i, DType::F32, device))
                .collect();
            wide(&ts)
                .unwrap()
                .to(&cpu)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        };
        for (a, b) in run(&cpu).iter().zip(&run(&device)) {
            assert!((a - b).abs() < 1e-3 * (1.0 + a.abs()), "{a} {b}");
        }
    }
}
