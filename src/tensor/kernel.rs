use numina::cpu::{BinaryOp, UnaryOp};
use numina::{DType, NdArray};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::device::{DeviceBuffer, Gpu, Result as DeviceResult};
use crate::storage::Storage;

type BinaryKernel = fn(&Gpu, &DeviceBuffer, &DeviceBuffer) -> DeviceResult<DeviceBuffer>;

pub(super) fn unsupported(op: &'static str, dtype: DType) -> TensorError {
    TensorError::UnsupportedOnDevice { op, dtype }
}

fn buffer(t: &Tensor) -> TensorResult<&DeviceBuffer> {
    match &*t.storage {
        Storage::Device { buf, .. } => Ok(buf),
        Storage::Host(_) => Err(TensorError::NotDeviceResident),
    }
}

fn wrap(buf: DeviceBuffer, dims: &[usize]) -> TensorResult<Tensor> {
    let layout = numina::Layout::contiguous(numina::Shape::try_from(dims)?)?;
    let dtype = buf.dtype();
    Ok(Tensor::from_storage(Storage::Device { buf, layout, dtype }))
}

fn is_dense(t: &Tensor, buf: &DeviceBuffer) -> bool {
    t.layout.is_contiguous() && t.layout.offset() == 0 && t.numel() == buf.len()
}

fn dense(t: &Tensor) -> TensorResult<Tensor> {
    if is_dense(t, buffer(t)?) {
        Ok(t.clone())
    } else {
        materialize(t)
    }
}

pub(super) fn contiguous(t: &Tensor) -> TensorResult<Tensor> {
    if t.numel() == 0 {
        return Ok(t.clone());
    }
    materialize(t)
}

fn materialize(t: &Tensor) -> TensorResult<Tensor> {
    let buf = buffer(t)?;
    let op = "contiguous";
    if t.dtype != DType::F32 {
        return Err(unsupported(op, t.dtype));
    }
    let base = t.storage.layout();
    let rank = t.rank();
    let gpu = buf.gpu();
    if rank >= 2
        && base.rank() == rank
        && base.transpose(rank - 2, rank - 1).ok().as_ref() == Some(&t.layout)
    {
        let dims = base.shape().dims();
        let batch: usize = dims[..rank - 2].iter().product();
        let out = gpu.transpose_last2_dev(buf, batch, dims[rank - 2], dims[rank - 1])?;
        return wrap(out, t.dims());
    }
    if let ([rows, cols], [len_r, len]) = (base.shape().dims(), t.dims())
        && rank == 2
        && t.layout.strides() == [*cols as isize, 1]
        && len_r == rows
        && t.layout.offset() + len <= *cols
    {
        let out = gpu.slice_cols_dev(buf, *rows, *cols, *len, t.layout.offset())?;
        return wrap(out, t.dims());
    }
    Err(unsupported(op, t.dtype))
}

fn binary_name(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "add",
        BinaryOp::Sub => "sub",
        BinaryOp::Mul => "mul",
        BinaryOp::Div => "div",
        BinaryOp::Maximum => "maximum",
        BinaryOp::Minimum => "minimum",
        BinaryOp::Pow => "pow",
    }
}

pub(super) fn binary(op: BinaryOp, a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
    let name = binary_name(op);
    let kernel: BinaryKernel = match op {
        BinaryOp::Add => Gpu::add_dev,
        BinaryOp::Sub => Gpu::sub_dev,
        BinaryOp::Mul => Gpu::mul_dev,
        BinaryOp::Div => Gpu::div_dev,
        _ => return Err(unsupported(name, a.dtype)),
    };
    if a.dtype != DType::F32 {
        return Err(unsupported(name, a.dtype));
    }
    let same = a.dims() == b.dims();
    let bias = op == BinaryOp::Add
        && b.rank() == 1
        && a.dims().last() == b.dims().first()
        && a.numel() != 0;
    if !same && !bias {
        return Err(unsupported(name, a.dtype));
    }
    let (a_dense, b_dense) = (dense(a)?, dense(b)?);
    let (ba, bb) = (buffer(&a_dense)?, buffer(&b_dense)?);
    let out = if same {
        kernel(ba.gpu(), ba, bb)?
    } else {
        ba.gpu().bias_add_dev(ba, bb, b.numel())?
    };
    wrap(out, a.dims())
}

fn scale(a: &Tensor, factor: f32) -> TensorResult<Tensor> {
    let a_dense = dense(a)?;
    let buf = buffer(&a_dense)?;
    wrap(buf.gpu().scale_dev(buf, factor)?, a.dims())
}

pub(super) fn binary_scalar(op: BinaryOp, a: &Tensor, s: f64) -> TensorResult<Tensor> {
    if a.dtype != DType::F32 {
        return Err(unsupported(binary_name(op), a.dtype));
    }
    match op {
        BinaryOp::Mul => scale(a, s as f32),
        BinaryOp::Div if s != 0.0 => scale(a, (1.0 / s) as f32),
        _ => Err(unsupported(binary_name(op), a.dtype)),
    }
}

pub(super) fn unary(op: UnaryOp, a: &Tensor) -> TensorResult<Tensor> {
    if a.dtype != DType::F32 {
        return Err(unsupported("unary", a.dtype));
    }
    match op {
        UnaryOp::Neg => scale(a, -1.0),
        UnaryOp::Gelu => {
            let a_dense = dense(a)?;
            let buf = buffer(&a_dense)?;
            wrap(buf.gpu().gelu_dev(buf, a.numel())?, a.dims())
        }
        _ => Err(unsupported("unary", a.dtype)),
    }
}

pub(super) fn softmax(a: &Tensor, axis: usize) -> TensorResult<Tensor> {
    let last = a.rank().checked_sub(1);
    if a.dtype != DType::F32 || Some(axis) != last || a.numel() == 0 {
        return Err(unsupported("softmax", a.dtype));
    }
    let a_dense = dense(a)?;
    let buf = buffer(&a_dense)?;
    let d = a.dims()[axis];
    wrap(buf.gpu().softmax_dev(buf, a.numel() / d, d)?, a.dims())
}

pub(super) fn cast(a: &Tensor, to: DType) -> TensorResult<Tensor> {
    match (a.dtype, to) {
        (DType::F32, DType::BF16) | (DType::BF16, DType::F32) => {}
        _ => return Err(unsupported("to_dtype", to)),
    }
    let a_dense = dense(a)?;
    let buf = buffer(&a_dense)?;
    wrap(buf.gpu().cast_dev(buf, to)?, a.dims())
}

pub(super) fn matmul(a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
    let dtype = a.dtype;
    let (ra, rb) = (a.rank(), b.rank());
    if !matches!(dtype, DType::F32 | DType::BF16) || ra < 2 || rb < 2 || a.numel() * b.numel() == 0
    {
        return Err(unsupported("matmul", dtype));
    }
    let (m, k) = (a.dims()[ra - 2], a.dims()[ra - 1]);
    let (k2, n) = (b.dims()[rb - 2], b.dims()[rb - 1]);
    if k != k2 {
        return Err(TensorError::MatmulShape {
            left: a.dims().to_vec(),
            right: b.dims().to_vec(),
        });
    }
    let (batch_a, batch_b) = (&a.dims()[..ra - 2], &b.dims()[..rb - 2]);
    let folded = rb == 2;
    if !folded && batch_a != batch_b {
        return Err(unsupported("matmul", dtype));
    }
    let batch: usize = batch_a.iter().product();
    let (a_dense, b_dense) = (dense(a)?, dense(b)?);
    let (ba, bb) = (buffer(&a_dense)?, buffer(&b_dense)?);
    let gpu = ba.gpu();
    let out = match (folded, dtype) {
        (true, DType::F32) => gpu.matmul_dev(ba, bb, batch * m, n, k)?,
        (true, _) => gpu.matmul_bf16_dev(ba, bb, batch * m, n, k)?,
        (false, DType::F32) => gpu.matmul_batched_dev(ba, bb, batch, m, n, k)?,
        (false, _) => gpu.matmul_batched_bf16_dev(ba, bb, batch, m, n, k)?,
    };
    let mut dims = batch_a.to_vec();
    dims.extend([m, n]);
    wrap(out, &dims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    fn gpu() -> Option<Device> {
        match Device::default_gpu() {
            Ok(device) => Some(device),
            Err(error) => {
                println!("skipping tensor gpu test: {error}");
                None
            }
        }
    }

    fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    fn close(gpu: &Tensor, cpu: &Tensor, tol: f32) {
        assert_eq!(gpu.dims(), cpu.dims());
        let g = gpu.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let c = cpu.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        for (i, (x, y)) in g.iter().zip(&c).enumerate() {
            assert!(
                (x - y).abs() <= tol * (1.0 + y.abs()),
                "element {i}: gpu {x} cpu {y}"
            );
        }
    }

    fn pair(values: &[f32], dims: &[usize], device: &Device) -> (Tensor, Tensor) {
        (
            Tensor::from_slice(values, dims, &Device::cpu()).unwrap(),
            Tensor::from_slice(values, dims, device).unwrap(),
        )
    }

    #[test]
    fn elementwise_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(24, 1), &[4, 6], &dev);
        let (cb, gb) = pair(&data(24, 2), &[4, 6], &dev);
        close(&ga.add(&gb).unwrap(), &ca.add(&cb).unwrap(), 1e-6);
        close(&ga.sub(&gb).unwrap(), &ca.sub(&cb).unwrap(), 1e-6);
        close(&ga.mul(&gb).unwrap(), &ca.mul(&cb).unwrap(), 1e-6);
        close(&ga.div(&gb).unwrap(), &ca.div(&cb).unwrap(), 1e-4);
        close(&ga.neg().unwrap(), &ca.neg().unwrap(), 0.0);
        close(
            &ga.mul_scalar(0.5).unwrap(),
            &ca.mul_scalar(0.5).unwrap(),
            1e-6,
        );
        close(
            &ga.div_scalar(4.0).unwrap(),
            &ca.div_scalar(4.0).unwrap(),
            1e-6,
        );
        close(&ga.gelu().unwrap(), &ca.gelu().unwrap(), 1e-4);
        close(&ga.softmax(1).unwrap(), &ca.softmax(1).unwrap(), 1e-5);
        let (cbias, gbias) = pair(&data(6, 3), &[6], &dev);
        close(&ga.add(&gbias).unwrap(), &ca.add(&cbias).unwrap(), 1e-6);
    }

    #[test]
    fn matmul_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(2 * 5 * 7, 4), &[2, 5, 7], &dev);
        let (cb, gb) = pair(&data(2 * 7 * 3, 5), &[2, 7, 3], &dev);
        close(&ga.matmul(&gb).unwrap(), &ca.matmul(&cb).unwrap(), 1e-4);
        let (cw, gw) = pair(&data(7 * 3, 6), &[7, 3], &dev);
        close(&ga.matmul(&gw).unwrap(), &ca.matmul(&cw).unwrap(), 1e-4);
        let (cm, gm) = pair(&data(35, 7), &[5, 7], &dev);
        close(&gm.matmul(&gw).unwrap(), &cm.matmul(&cw).unwrap(), 1e-4);
    }

    #[test]
    fn transposed_operands_use_transpose_kernel() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(5 * 7, 8), &[5, 7], &dev);
        let (cw, gw) = pair(&data(3 * 7, 9), &[3, 7], &dev);
        let gt = gw.transpose(0, 1).unwrap();
        assert!(!gt.is_contiguous());
        close(
            &gt.contiguous().unwrap(),
            &cw.transpose(0, 1).unwrap().contiguous().unwrap(),
            0.0,
        );
        close(
            &ga.matmul(&gt).unwrap(),
            &ca.matmul(&cw.transpose(0, 1).unwrap()).unwrap(),
            1e-4,
        );
        let cols = ga.narrow(1, 2, 3).unwrap();
        close(
            &cols.contiguous().unwrap(),
            &ca.narrow(1, 2, 3).unwrap().contiguous().unwrap(),
            0.0,
        );
        assert!(matches!(
            ga.narrow(0, 1, 2).unwrap().neg().map(|t| t.numel()),
            Err(TensorError::UnsupportedOnDevice { .. })
        ));
    }

    #[test]
    fn bf16_casts_and_matmul_match_cpu() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(4 * 8, 10), &[4, 8], &dev);
        let (cb, gb) = pair(&data(8 * 4, 11), &[8, 4], &dev);
        let ga16 = ga.to_dtype(DType::BF16).unwrap();
        assert_eq!(ga16.dtype(), DType::BF16);
        assert_eq!(
            ga16.to_vec::<numina::BFloat16>().unwrap(),
            ca.to_dtype(DType::BF16)
                .unwrap()
                .to_vec::<numina::BFloat16>()
                .unwrap()
        );
        let out = ga16.matmul(&gb.to_dtype(DType::BF16).unwrap());
        match out {
            Ok(out) => close(&out, &ca.matmul(&cb).unwrap(), 5e-2),
            Err(TensorError::Device(_)) => println!("skipping bf16 matmul: backend lacks kernel"),
            Err(error) => panic!("{error}"),
        }
    }

    #[test]
    fn missing_kernels_and_mixed_devices_are_typed_errors() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(6, 12), &[2, 3], &dev);
        assert!(matches!(
            ga.sum(&[0], false),
            Err(TensorError::UnsupportedOnDevice {
                op: "sum",
                dtype: DType::F32
            })
        ));
        assert!(matches!(
            ga.maximum(&ga),
            Err(TensorError::UnsupportedOnDevice { op: "maximum", .. })
        ));
        assert!(matches!(
            ga.add(&ca),
            Err(TensorError::DeviceMismatch { .. })
        ));
        let back = ga.to(&Device::cpu()).unwrap();
        assert_eq!(back.to_vec::<f32>().unwrap(), ca.to_vec::<f32>().unwrap());
        let ints = Tensor::from_slice(&[1i32, 2], &[2], &dev);
        assert!(ints.is_err());
    }
}
