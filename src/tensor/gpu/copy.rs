use numina::DType;

use super::{buffer, unsupported, wrap};
use crate::device::Gpu;
use crate::kernels::{PLACE_SLOTS, Span};
use crate::tensor::{Tensor, TensorError, TensorResult};

/// A tensor of `dims` filled with `value` on `gpu`, or `None` when the dtype has no fill.
pub(in crate::tensor) fn full(
    gpu: &Gpu,
    dims: &[usize],
    value: f64,
    dtype: DType,
) -> TensorResult<Option<Tensor>> {
    if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16 | DType::F64) {
        return Ok(None);
    }
    let len = dims.iter().product();
    wrap(gpu.fill_value_dev(len, value, dtype)?, dims).map(Some)
}

pub(in crate::tensor) fn contiguous(t: &Tensor) -> TensorResult<Tensor> {
    if t.numel() == 0 {
        return Ok(t.clone());
    }
    materialize(t)
}

pub(in crate::tensor) fn copy(t: &Tensor) -> TensorResult<Tensor> {
    if t.numel() == 0 {
        return Ok(t.clone());
    }
    materialize(t)
}

pub(super) fn materialize(t: &Tensor) -> TensorResult<Tensor> {
    let buf = buffer(t)?;
    let offset =
        isize::try_from(t.layout.offset()).map_err(|_| unsupported("contiguous", t.dtype))?;
    let out = buf
        .gpu()
        .strided_copy_dev(buf, t.dims(), t.layout.strides(), offset)?;
    wrap(out, t.dims())
}

pub(in crate::tensor) fn cat0(parts: &[Tensor], dims: &[usize]) -> TensorResult<Tensor> {
    let first = parts.first().ok_or(TensorError::EmptyConcat)?;
    let gpu = buffer(first)?.gpu().clone();
    let total: usize = dims.iter().product();
    let out = gpu.alloc_dev_dtype(total, first.dtype)?;
    let mut held = Vec::new();
    for part in parts.iter().filter(|part| part.numel() > 0) {
        held.push(match part.is_contiguous() {
            true => part.clone(),
            false => materialize(part)?,
        });
    }
    let mut at = 0;
    for group in held.chunks(PLACE_SLOTS) {
        let spans = group
            .iter()
            .map(|part| {
                Ok(Span {
                    buf: buffer(part)?,
                    at: part.layout.offset(),
                    len: part.numel(),
                })
            })
            .collect::<TensorResult<Vec<_>>>()?;
        gpu.place_many_dev(&out, at, &spans)?;
        at += group.iter().map(Tensor::numel).sum::<usize>();
    }
    wrap(out, dims)
}

#[cfg(test)]
mod tests {

    use numina::{Layout, Shape};

    use super::*;
    use crate::device::Device;

    use crate::tensor::gpu::support::{assert_same, close, data, gpu, pair, view_layouts};
    use numina::DType;

    #[test]
    fn full_and_zeros_are_filled_on_device() {
        let Some(dev) = gpu() else { return };
        let cpu = Device::cpu();
        for dtype in [DType::F32, DType::BF16] {
            for dims in [&[3usize, 5][..], &[1], &[0, 4]] {
                let want = Tensor::full(dims, -1.25, dtype, &cpu).unwrap();
                let got = Tensor::full(dims, -1.25, dtype, &dev).unwrap();
                assert_eq!(got.device(), dev);
                close(&got, &want, 0.0);
                close(
                    &Tensor::zeros(dims, dtype, &dev).unwrap(),
                    &Tensor::zeros(dims, dtype, &cpu).unwrap(),
                    0.0,
                );
            }
        }
        let ids = Tensor::ones(&[4], DType::I32, &dev).unwrap();
        assert_eq!(ids.to_vec::<i32>().unwrap(), [1, 1, 1, 1]);
    }

    #[test]
    fn strided_copy_matches_cpu_for_every_view() {
        let Some(dev) = gpu() else { return };
        for dims in [[4usize, 5, 6], [3, 1, 7], [2, 3, 1]] {
            let n: usize = dims.iter().product();
            let floats = data(n, 20);
            let (cf, gf) = pair(&floats, &dims, &dev);
            let ints: Vec<i64> = (0..n as i64).map(|i| i * 7 - 40).collect();
            let ci = Tensor::from_slice(&ints, &dims, &Device::cpu()).unwrap();
            let gi = ci.to(&dev).unwrap();
            let flags: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
            let cb = Tensor::from_slice(&flags, &dims, &Device::cpu()).unwrap();
            let gb = cb.to(&dev).unwrap();
            for layout in view_layouts(&dims) {
                let (view_c, view_g) = (cf.view_of(layout.clone()), gf.view_of(layout.clone()));
                let out = view_g.contiguous().unwrap();
                assert!(out.is_contiguous());
                assert_same::<f32>(&out, &view_c);
                let bf = view_g.to_dtype(DType::BF16).unwrap();
                let bf_g = gf.to_dtype(DType::BF16).unwrap().view_of(layout.clone());
                assert_same::<numina::BFloat16>(
                    &bf_g.contiguous().unwrap(),
                    &view_c.to_dtype(DType::BF16).unwrap(),
                );
                assert_eq!(bf.dims(), view_c.dims());
                assert_same::<i64>(
                    &gi.view_of(layout.clone()).contiguous().unwrap(),
                    &ci.view_of(layout.clone()),
                );
                assert_same::<bool>(
                    &gb.view_of(layout.clone()).contiguous().unwrap(),
                    &cb.view_of(layout),
                );
            }
        }
        let (_, g) = pair(&data(12, 21), &[3, 4], &dev);
        let empty = g.narrow(0, 1, 0).unwrap();
        assert_eq!(empty.contiguous().unwrap().numel(), 0);
        let wild = g.view_of(
            Layout::from_parts(Shape::try_from([4usize, 4]).unwrap(), vec![1, 4], 5).unwrap(),
        );
        assert!(wild.contiguous().is_err());
    }
}
