use std::cmp::Ordering;

use numina::DType;

use super::dense::Tensor;
use super::error::TensorResult;
use super::scan::axis_last;
use super::window::host_compute;
use crate::device::Device;
use crate::trace::{Op, pair, record_many};

/// Order with NaN above every number and equal to itself.
fn nan_last(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

fn host_sort(values: &[f64], n: usize, descending: bool) -> (Vec<f64>, Vec<i32>) {
    let mut sorted = Vec::with_capacity(values.len());
    let mut order = Vec::with_capacity(values.len());
    for row in values.chunks(n.max(1)) {
        let mut at: Vec<usize> = (0..row.len()).collect();
        if descending {
            at.sort_by(|&a, &b| nan_last(row[b], row[a]));
        } else {
            at.sort_by(|&a, &b| nan_last(row[a], row[b]));
        }
        sorted.extend(at.iter().map(|&i| row[i]));
        order.extend(at.iter().map(|&i| i as i32));
    }
    (sorted, order)
}

impl Tensor {
    /// Values along `axis` in order and the `I32` position each came from. The sort is
    /// stable and NaN counts as the largest value, so it ends an ascending sort and
    /// starts a descending one.
    pub fn sort(&self, axis: usize, descending: bool) -> TensorResult<(Tensor, Tensor)> {
        let outs = record_many(
            || Op::Sort { axis, descending },
            &[self],
            || {
                let (values, index) = self.sort_run(axis, descending)?;
                Ok(vec![values, index])
            },
        )?;
        pair(outs)
    }

    fn sort_run(&self, axis: usize, descending: bool) -> TensorResult<(Tensor, Tensor)> {
        let (moved, inverse) = axis_last(self, axis)?;
        let dims = moved.dims().to_vec();
        let n = self.dims()[axis];
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let (values, index) = super::gpu::sort(&moved, descending)?;
            return Ok((
                values.permute(&inverse)?.contiguous()?,
                index.permute(&inverse)?.contiguous()?,
            ));
        }
        if let Some(wide) = host_compute("sort", self)? {
            let (values, index) = self.to_dtype(wide)?.sort(axis, descending)?;
            return Ok((values.to_dtype(self.dtype())?, index));
        }
        let flat = match self.dtype() {
            DType::F64 => moved.to_vec::<f64>()?,
            _ => moved.to_vec::<f32>()?.into_iter().map(f64::from).collect(),
        };
        let (sorted, order) = host_sort(&flat, n, descending);
        let cpu = Device::cpu();
        let values = match self.dtype() {
            DType::F64 => Tensor::from_vec(sorted, &dims, &cpu)?,
            _ => Tensor::from_vec(
                sorted.into_iter().map(|v| v as f32).collect::<Vec<f32>>(),
                &dims,
                &cpu,
            )?,
        };
        let index = Tensor::from_vec(order, &dims, &cpu)?;
        Ok((
            values.permute(&inverse)?.contiguous()?,
            index.permute(&inverse)?.contiguous()?,
        ))
    }

    /// Positions that sort `axis`; see [`sort`](Tensor::sort).
    pub fn argsort(&self, axis: usize, descending: bool) -> TensorResult<Tensor> {
        Ok(self.sort(axis, descending)?.1)
    }

    /// The `k` largest values along `axis`, or the smallest unless `largest`, in order,
    /// with their `I32` positions.
    pub fn topk(&self, k: usize, axis: usize, largest: bool) -> TensorResult<(Tensor, Tensor)> {
        let (values, index) = self.sort(axis, largest)?;
        Ok((values.narrow(axis, 0, k)?, index.narrow(axis, 0, k)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::{gpu, values};

    #[test]
    fn sort_places_nan_and_keeps_ties_like_torch() {
        let cpu = Device::cpu();
        let x = Tensor::from_slice(
            &[2.0f32, f32::NAN, 1.0, 2.0, -0.0, 0.0, f32::INFINITY],
            &[7],
            &cpu,
        )
        .unwrap();
        let (up, at) = x.sort(0, false).unwrap();
        assert_eq!(at.to_vec::<i32>().unwrap(), [4, 5, 2, 0, 3, 6, 1]);
        assert!(up.to_vec::<f32>().unwrap()[6].is_nan());
        let (_, down) = x.sort(0, true).unwrap();
        assert_eq!(down.to_vec::<i32>().unwrap(), [1, 6, 0, 3, 2, 4, 5]);
        let (top, top_at) = x.topk(2, 0, true).unwrap();
        assert!(top.to_vec::<f32>().unwrap()[0].is_nan());
        assert_eq!(top_at.to_vec::<i32>().unwrap(), [1, 6]);
        let Some(dev) = gpu() else { return };
        let g = x.to(&dev).unwrap();
        for descending in [false, true] {
            let want = x.sort(0, descending).unwrap().1.to_vec::<i32>().unwrap();
            let got = g.sort(0, descending).unwrap().1.to_vec::<i32>().unwrap();
            assert_eq!(got, want);
        }
        let mut data: Vec<f32> = values(3 * 1000, 61, -3.0, 3.0)
            .into_iter()
            .map(|v| (v * 4.0).round() as f32 / 4.0)
            .collect();
        data[17] = f32::NAN;
        data[1500] = f32::NAN;
        let c = Tensor::from_slice(&data, &[3, 1000], &cpu).unwrap();
        let g = c.to(&dev).unwrap();
        for (axis, descending) in [(1, false), (1, true), (0, true)] {
            let (cv, ci) = c.sort(axis, descending).unwrap();
            let (gv, gi) = g.sort(axis, descending).unwrap();
            assert_eq!(gi.to_vec::<i32>().unwrap(), ci.to_vec::<i32>().unwrap());
            let (gv, cv) = (gv.to_vec::<f32>().unwrap(), cv.to_vec::<f32>().unwrap());
            assert!(
                gv.iter()
                    .zip(&cv)
                    .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
            );
        }
        let b = c.to_dtype(DType::BF16).unwrap();
        let want = b.sort(1, false).unwrap().1.to_vec::<i32>().unwrap();
        let got = b.to(&dev).unwrap().sort(1, false).unwrap().1;
        assert_eq!(got.to_vec::<i32>().unwrap(), want);
    }
}
