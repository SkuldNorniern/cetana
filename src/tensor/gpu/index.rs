use std::mem::take;

use numina::{DType, Layout, Shape};

use super::{float_dtype, operand, wrap};
use crate::tensor::{Tensor, TensorResult};

pub(in crate::tensor) fn gather(src: &Tensor, axis: usize, index: &Tensor) -> TensorResult<Tensor> {
    float_dtype("gather", src.dtype)?;
    let mut strides = src.layout.strides().to_vec();
    let step = take(&mut strides[axis]);
    let base = Layout::from_parts(src.shape().clone(), strides, src.layout.offset())?;
    let (oi, os) = (operand(index, &index.layout)?, operand(src, &base)?);
    let out = oi
        .buf
        .gpu()
        .gather_dev(index.dims(), oi.clone(), os, step, src.dims()[axis])?;
    wrap(out, index.dims())
}

pub(in crate::tensor) fn scatter_add(
    values: &Tensor,
    axis: usize,
    index: &Tensor,
    dims: &[usize],
) -> TensorResult<Tensor> {
    float_dtype("scatter_add", values.dtype)?;
    let wide = values.to_dtype(DType::F32)?;
    let out_layout = Layout::contiguous(Shape::try_from(dims)?)?;
    let mut strides = out_layout.strides().to_vec();
    let step = take(&mut strides[axis]);
    let base = Layout::from_parts(Shape::try_from(dims)?, strides, 0)?;
    let oi = operand(index, &index.layout)?;
    let gpu = oi.buf.gpu();
    let out = wrap(gpu.zeros_dev(base.numel())?, dims)?;
    let (ov, oo) = (operand(&wide, &wide.layout)?, operand(&out, &base)?);
    gpu.scatter_add_dev(index.dims(), oi.clone(), ov, oo, step, dims[axis])?;
    out.to_dtype(values.dtype)
}

pub(in crate::tensor) fn scatter_slice(
    values: &Tensor,
    dims: &[usize],
    target: &Layout,
) -> TensorResult<Tensor> {
    float_dtype("scatter_slice", values.dtype)?;
    let ov = operand(values, &values.layout)?;
    let gpu = ov.buf.gpu();
    let numel = dims.iter().product();
    let out = wrap(gpu.fill_dev(numel, 0.0, values.dtype)?, dims)?;
    gpu.copy_into_dev(values.dims(), ov.clone(), operand(&out, target)?)?;
    Ok(out)
}

pub(in crate::tensor) fn scatter_slices(
    parts: &[Tensor],
    dims: &[usize],
    targets: &[Layout],
) -> TensorResult<Tensor> {
    let dtype = parts[0].dtype;
    float_dtype("scatter_slices", dtype)?;
    let first = operand(&parts[0], &parts[0].layout)?;
    let gpu = first.buf.gpu();
    let out = wrap(gpu.fill_dev(dims.iter().product(), 0.0, dtype)?, dims)?;
    for (part, target) in parts.iter().zip(targets) {
        gpu.copy_into_dev(
            part.dims(),
            operand(part, &part.layout)?,
            operand(&out, target)?,
        )?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::device::Device;

    use crate::tensor::gpu::support::{close, data, gpu, pair};
    use numina::DType;

    #[test]
    fn gather_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let (ct, gt) = pair(&data(5 * 7, 10), &[5, 7], &dev);
        let idx: Vec<i32> = (0..5 * 3).map(|i| i * 5 % 7).collect();
        let ci = Tensor::from_slice(&idx, &[5, 3], &Device::cpu()).unwrap();
        let gi = Tensor::from_slice(&idx, &[5, 3], &dev).unwrap();
        close(
            &gt.gather(1, &gi).unwrap(),
            &ct.gather(1, &ci).unwrap(),
            0.0,
        );
        let rows: Vec<i32> = (0..2 * 7).map(|i| i * 3 % 5).collect();
        let cr = Tensor::from_slice(&rows, &[2, 7], &Device::cpu()).unwrap();
        let gr = Tensor::from_slice(&rows, &[2, 7], &dev).unwrap();
        close(
            &gt.gather(0, &gr).unwrap(),
            &ct.gather(0, &cr).unwrap(),
            0.0,
        );
        let view = gt.transpose(0, 1).unwrap();
        let cview = ct.transpose(0, 1).unwrap();
        close(
            &view.gather(1, &gr.transpose(0, 1).unwrap()).unwrap(),
            &cview.gather(1, &cr.transpose(0, 1).unwrap()).unwrap(),
            0.0,
        );
        let bf = gt.to_dtype(DType::BF16).unwrap();
        let cbf = bf.gather(1, &gi).unwrap().to_dtype(DType::F32).unwrap();
        let expect = gt.gather(1, &gi).unwrap().to_dtype(DType::BF16).unwrap();
        close(&cbf, &expect.to_dtype(DType::F32).unwrap(), 0.0);
        let stray = Tensor::from_slice(&[9i32, -1], &[1, 2], &dev).unwrap();
        let zero = gt.gather(1, &stray).unwrap();
        assert_eq!(zero.to_vec::<f32>().unwrap(), [0.0, 0.0]);
    }

    #[test]
    fn scatter_add_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let (cv, gv) = pair(&data(6 * 5, 11), &[6, 5], &dev);
        let idx: Vec<i32> = (0..6 * 5).map(|i| i * 7 % 4).collect();
        let ci = Tensor::from_slice(&idx, &[6, 5], &Device::cpu()).unwrap();
        let gi = Tensor::from_slice(&idx, &[6, 5], &dev).unwrap();
        close(
            &gv.scatter_add(0, &gi, &[4, 5]).unwrap(),
            &cv.scatter_add(0, &ci, &[4, 5]).unwrap(),
            1e-5,
        );
        close(
            &gv.scatter_add(1, &gi, &[6, 4]).unwrap(),
            &cv.scatter_add(1, &ci, &[6, 4]).unwrap(),
            1e-5,
        );
        let view = gv.transpose(0, 1).unwrap();
        let cview = cv.transpose(0, 1).unwrap();
        let gt = gi.transpose(0, 1).unwrap();
        let ct = ci.transpose(0, 1).unwrap();
        close(
            &view.scatter_add(0, &gt, &[4, 6]).unwrap(),
            &cview.scatter_add(0, &ct, &[4, 6]).unwrap(),
            1e-5,
        );
        let bf = gv.to_dtype(DType::BF16).unwrap();
        let wide = bf.to_dtype(DType::F32).unwrap();
        let sum = bf.scatter_add(0, &gi, &[4, 5]).unwrap();
        assert_eq!(sum.dtype(), DType::BF16);
        close(
            &sum.to_dtype(DType::F32).unwrap(),
            &wide.scatter_add(0, &gi, &[4, 5]).unwrap(),
            1e-2,
        );
    }

    #[test]
    fn scatter_slices_match_cpu() {
        let Some(dev) = gpu() else { return };
        let (cv, gv) = pair(&data(2 * 3 * 4, 13), &[2, 3, 4], &dev);
        for dtype in [DType::F32, DType::BF16] {
            let join = |t: &Tensor| {
                let t = t.to_dtype(dtype).unwrap();
                let parts = [
                    t.narrow(1, 0, 1).unwrap(),
                    t.narrow(1, 1, 2).unwrap(),
                    t.narrow(1, 0, 2).unwrap(),
                ];
                let wide = [parts[0].clone(), parts[1].clone()];
                let disjoint =
                    Tensor::scatter_slices(&wide, &[2, 4, 4], 1, &[(0, 1), (2, 4)]).unwrap();
                let overlap = Tensor::scatter_slices(
                    &[parts[1].clone(), parts[2].clone()],
                    &[2, 4, 4],
                    1,
                    &[(1, 3), (2, 4)],
                )
                .unwrap();
                (disjoint, overlap)
            };
            let (gd, go) = join(&gv);
            let (cd, co) = join(&cv);
            assert_eq!(gd.dtype(), dtype);
            close(&gd, &cd, 0.0);
            close(&go, &co, if dtype == DType::F32 { 0.0 } else { 1e-2 });
        }
    }

    #[test]
    fn scatter_slice_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let (cv, gv) = pair(&data(2 * 3 * 4, 12), &[2, 3, 4], &dev);
        close(
            &gv.slice(2, 1, 4, 2)
                .unwrap()
                .scatter_slice(&[2, 3, 4], 2, 1, 4, 2)
                .unwrap(),
            &cv.slice(2, 1, 4, 2)
                .unwrap()
                .scatter_slice(&[2, 3, 4], 2, 1, 4, 2)
                .unwrap(),
            0.0,
        );
        let part = gv.narrow(1, 1, 2).unwrap();
        let cpart = cv.narrow(1, 1, 2).unwrap();
        close(
            &part.scatter_slice(&[2, 5, 4], 1, 3, 5, 1).unwrap(),
            &cpart.scatter_slice(&[2, 5, 4], 1, 3, 5, 1).unwrap(),
            0.0,
        );
        let bf = part
            .to_dtype(DType::BF16)
            .unwrap()
            .scatter_slice(&[2, 5, 4], 1, 0, 2, 1)
            .unwrap();
        assert_eq!(bf.dtype(), DType::BF16);
        close(
            &bf.to_dtype(DType::F32).unwrap(),
            &cpart.scatter_slice(&[2, 5, 4], 1, 0, 2, 1).unwrap(),
            1e-2,
        );
    }
}
