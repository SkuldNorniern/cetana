use numina::{DType, NuminaError, cpu};

use super::dense::Tensor;
use super::error::TensorResult;
use super::window::host_compute;
use crate::device::Device;
use crate::trace::{Op, ReduceOp, record};

/// Running combination along one axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ScanOp {
    Sum,
    Prod,
}

impl ScanOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            ScanOp::Sum => "cumsum",
            ScanOp::Prod => "cumprod",
        }
    }
}

/// `t` with `axis` moved last, and the permutation that moves it back.
pub(super) fn axis_last(t: &Tensor, axis: usize) -> TensorResult<(Tensor, Vec<usize>)> {
    let rank = t.rank();
    if axis >= rank {
        return Err(NuminaError::AxisOutOfRange { axis, rank }.into());
    }
    let perm: Vec<usize> = (0..rank).filter(|&i| i != axis).chain([axis]).collect();
    let mut inverse = vec![0; rank];
    for (at, &i) in perm.iter().enumerate() {
        inverse[i] = at;
    }
    Ok((t.permute(&perm)?, inverse))
}

fn host_scan<T: Copy>(values: &mut [T], n: usize, f: impl Fn(T, T) -> T) {
    if n == 0 {
        return;
    }
    for row in values.chunks_mut(n) {
        for j in 1..row.len() {
            row[j] = f(row[j - 1], row[j]);
        }
    }
}

impl Tensor {
    /// Running `kind` along `axis`.
    pub fn scan(&self, kind: ScanOp, axis: usize) -> TensorResult<Tensor> {
        record(
            || Op::Scan { kind, axis },
            &[self],
            || self.scan_run(kind, axis),
        )
    }

    fn scan_run(&self, kind: ScanOp, axis: usize) -> TensorResult<Tensor> {
        let (moved, inverse) = axis_last(self, axis)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::scan(kind, &moved)?
                .permute(&inverse)?
                .contiguous();
        }
        if let Some(wide) = host_compute(kind.name(), self)? {
            return self
                .to_dtype(wide)?
                .scan(kind, axis)?
                .to_dtype(self.dtype());
        }
        let n = self.dims()[axis];
        let dims = moved.dims().to_vec();
        let cpu = Device::cpu();
        let out = match self.dtype() {
            DType::F64 => {
                let mut v = moved.to_vec::<f64>()?;
                match kind {
                    ScanOp::Sum => host_scan(&mut v, n, |a, b| a + b),
                    ScanOp::Prod => host_scan(&mut v, n, |a, b| a * b),
                }
                Tensor::from_vec(v, &dims, &cpu)?
            }
            _ => {
                let mut v = moved.to_vec::<f32>()?;
                match kind {
                    ScanOp::Sum => host_scan(&mut v, n, |a, b| a + b),
                    ScanOp::Prod => host_scan(&mut v, n, |a, b| a * b),
                }
                Tensor::from_vec(v, &dims, &cpu)?
            }
        };
        out.permute(&inverse)?.contiguous()
    }

    /// Running sum along `axis`.
    pub fn cumsum(&self, axis: usize) -> TensorResult<Tensor> {
        self.scan(ScanOp::Sum, axis)
    }

    /// Running product along `axis`.
    pub fn cumprod(&self, axis: usize) -> TensorResult<Tensor> {
        self.scan(ScanOp::Prod, axis)
    }

    /// Product over `axes`; an empty reduction gives one.
    pub fn prod(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        record(
            || Op::Reduce {
                kind: ReduceOp::Prod,
                axes: axes.to_vec(),
                keepdim,
            },
            &[self],
            || self.prod_run(axes, keepdim),
        )
    }

    fn prod_run(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::prod(self, axes, keepdim);
        }
        Ok(Tensor::from_array(cpu::prod(self, axes, keepdim)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::{gpu, values};

    fn host(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu())
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    }

    fn close(got: &Tensor, want: &Tensor, tol: f32) {
        assert_eq!(got.dims(), want.dims());
        for (i, (a, b)) in host(got).iter().zip(host(want)).enumerate() {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "element {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn scans_and_products_match_host() {
        let cpu = Device::cpu();
        let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2], &cpu).unwrap();
        assert_eq!(
            t.cumsum(1).unwrap().to_vec::<f32>().unwrap(),
            [1.0, 3.0, 3.0, 7.0]
        );
        assert_eq!(
            t.cumprod(0).unwrap().to_vec::<f32>().unwrap(),
            [1.0, 2.0, 3.0, 8.0]
        );
        let Some(dev) = gpu() else { return };
        let data: Vec<f32> = values(3 * 1000, 41, 0.99, 1.01)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let c = Tensor::from_slice(&data, &[3, 1000], &cpu).unwrap();
        let g = c.to(&dev).unwrap();
        close(&g.cumsum(1).unwrap(), &c.cumsum(1).unwrap(), 1e-5);
        close(&g.cumsum(0).unwrap(), &c.cumsum(0).unwrap(), 1e-6);
        close(&g.cumprod(1).unwrap(), &c.cumprod(1).unwrap(), 1e-4);
        close(
            &g.prod(&[1], false).unwrap(),
            &c.prod(&[1], false).unwrap(),
            1e-4,
        );
        close(
            &g.prod(&[0], true).unwrap(),
            &c.prod(&[0], true).unwrap(),
            1e-6,
        );
        let (cb, gb) = (
            c.to_dtype(DType::BF16).unwrap(),
            g.to_dtype(DType::BF16).unwrap(),
        );
        close(&gb.cumsum(1).unwrap(), &cb.cumsum(1).unwrap(), 2e-2);
        let flags = c
            .sub_scalar(1.0)
            .unwrap()
            .gt(&Tensor::zeros(&[1], DType::F32, &cpu).unwrap())
            .unwrap();
        let on_dev = flags.to(&dev).unwrap();
        for keepdim in [false, true] {
            for axes in [&[1][..], &[0, 1]] {
                let want = flags.any(axes, keepdim).unwrap().to_vec::<bool>().unwrap();
                let got = on_dev.any(axes, keepdim).unwrap().to_vec::<bool>().unwrap();
                assert_eq!(got, want);
                let want = flags.all(axes, keepdim).unwrap().to_vec::<bool>().unwrap();
                let got = on_dev.all(axes, keepdim).unwrap().to_vec::<bool>().unwrap();
                assert_eq!(got, want);
            }
        }
        assert!(
            g.all(&[1], false)
                .unwrap()
                .to_vec::<bool>()
                .unwrap()
                .iter()
                .all(|&b| b)
        );
        let empty = Tensor::zeros(&[2, 0], DType::F32, &dev).unwrap();
        assert_eq!(
            empty.prod(&[1], false).unwrap().to_vec::<f32>().unwrap(),
            [1.0, 1.0]
        );
        assert_eq!(
            empty.any(&[1], false).unwrap().to_vec::<bool>().unwrap(),
            [false; 2]
        );
    }
}
