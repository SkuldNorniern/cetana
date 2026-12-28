mod cache;
mod copy;
mod elementwise;
mod index;
mod matmul;
mod pool;
mod random;
mod reduce;
mod rows;
mod window;

use numina::{DType, Layout};

use crate::device::DeviceBuffer;
use crate::kernels::Operand;
use crate::tensor::Storage;
use crate::tensor::{Tensor, TensorError, TensorResult};

pub(super) use cache::{write_slice, write_slice_at};
pub(super) use copy::{cat0, contiguous, copy, full};
pub(super) use elementwise::{
    atan2, binary, binary_scalar, cast, classify, compare, fused, math, select, unary,
};
pub(super) use index::{gather, scatter_add, scatter_slice, scatter_slices};
pub(super) use matmul::{matmul, matmul_bias, matmul_epilogue};
pub(super) use pool::{
    adaptive_pool, adaptive_pool_backward, avg_pool, avg_pool_backward, max_pool, max_pool_backward,
};
pub(super) use random::{fold_in, random, random_seeded, stochastic_round_bf16};
pub(super) use reduce::{arg_reduce, prod, reduce, scan, softmax, sort};
pub(super) use rows::{coalesce_rows, row_adagrad};
pub(super) use window::{col2im, im2col};

pub(super) fn unsupported(op: &'static str, dtype: DType) -> TensorError {
    TensorError::UnsupportedOnDevice { op, dtype }
}

pub(super) fn buffer(t: &Tensor) -> TensorResult<&DeviceBuffer> {
    match &*t.storage {
        Storage::Device { buf, .. } => Ok(buf),
        Storage::Host(_) => Err(TensorError::NotDeviceResident),
    }
}

pub(super) fn wrap(buf: DeviceBuffer, dims: &[usize]) -> TensorResult<Tensor> {
    let layout = numina::Layout::contiguous(numina::Shape::try_from(dims)?)?;
    let dtype = buf.dtype();
    Ok(Tensor::from_storage(Storage::Device { buf, layout, dtype }))
}

pub(super) fn is_dense(t: &Tensor, buf: &DeviceBuffer) -> bool {
    t.layout.is_contiguous() && t.layout.offset() == 0 && t.numel() == buf.len()
}

pub(super) fn dense(t: &Tensor) -> TensorResult<Tensor> {
    if is_dense(t, buffer(t)?) {
        Ok(t.clone())
    } else {
        copy::materialize(t)
    }
}

fn operand<'a>(t: &'a Tensor, layout: &'a Layout) -> TensorResult<Operand<'a>> {
    let offset = isize::try_from(layout.offset()).map_err(|_| unsupported("view", t.dtype))?;
    Ok(Operand {
        buf: buffer(t)?,
        strides: layout.strides(),
        offset,
    })
}

impl Tensor {
    /// The device buffer holding this tensor's elements.
    pub(crate) fn device_buffer(&self) -> Option<&DeviceBuffer> {
        buffer(self).ok()
    }

    /// This tensor laid over `buf` instead of its own device storage.
    pub(crate) fn rebound(&self, buf: DeviceBuffer) -> Option<Tensor> {
        let Storage::Device { layout, dtype, .. } = &*self.storage else {
            return None;
        };
        let storage = Storage::Device {
            buf,
            layout: layout.clone(),
            dtype: *dtype,
        };
        Some(Tensor::from_storage(storage).view_of(self.layout.clone()))
    }

    /// A view of this tensor's storage with the layout of `other`.
    pub(crate) fn view_like(&self, other: &Tensor) -> Tensor {
        self.view_of(other.layout.clone())
    }
}

fn float_dtype(op: &'static str, dtype: DType) -> TensorResult<()> {
    match dtype {
        DType::F32 | DType::BF16 | DType::F16 => Ok(()),
        _ => Err(unsupported(op, dtype)),
    }
}

/// Like [`float_dtype`] for ops that also have an `f64` kernel.
fn wide_dtype(op: &'static str, dtype: DType) -> TensorResult<()> {
    match dtype {
        DType::F64 => Ok(()),
        other => float_dtype(op, other),
    }
}

#[cfg(test)]
mod support {
    use std::fmt::Debug;

    use numina::cpu::BinaryOp;
    use numina::{DType, Element, Layout, Shape};

    use crate::device::Device;
    use crate::tensor::Tensor;

    pub(super) fn gpu() -> Option<Device> {
        match Device::default_gpu() {
            Ok(device) => Some(device),
            Err(error) => {
                println!("skipping tensor gpu test: {error}");
                None
            }
        }
    }

    pub(super) fn data(n: usize, seed: u64) -> Vec<f32> {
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

    pub(super) fn close(gpu: &Tensor, cpu: &Tensor, tol: f32) {
        assert_eq!(gpu.dims(), cpu.dims());
        let g = gpu.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let c = cpu.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        for (i, (x, y)) in g.iter().zip(&c).enumerate() {
            let both_nan = x.is_nan() && y.is_nan();
            assert!(
                x == y || both_nan || (x - y).abs() <= tol * (1.0 + y.abs()),
                "element {i}: gpu {x} cpu {y}"
            );
        }
    }

    pub(super) fn pair(values: &[f32], dims: &[usize], device: &Device) -> (Tensor, Tensor) {
        (
            Tensor::from_slice(values, dims, &Device::cpu()).unwrap(),
            Tensor::from_slice(values, dims, device).unwrap(),
        )
    }

    pub(super) fn float_pair(
        values: &[f32],
        dims: &[usize],
        dtype: DType,
        dev: &Device,
    ) -> (Tensor, Tensor) {
        let (c, g) = pair(values, dims, dev);
        (c.to_dtype(dtype).unwrap(), g.to_dtype(dtype).unwrap())
    }

    pub(super) fn tol(dtype: DType, f32_tol: f32) -> f32 {
        if dtype == DType::BF16 { 1e-2 } else { f32_tol }
    }

    pub(super) const BINARY_OPS: [BinaryOp; 7] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Maximum,
        BinaryOp::Minimum,
        BinaryOp::Pow,
    ];

    pub(super) fn positive(values: &[f32]) -> Vec<f32> {
        values.iter().map(|v| v.abs() + 0.25).collect()
    }

    pub(super) fn view_layouts(dims: &[usize; 3]) -> Vec<Layout> {
        let [a, b, c] = *dims;
        let base = Layout::contiguous(Shape::try_from(&dims[..]).unwrap()).unwrap();
        let (sa, sb) = ((b * c) as isize, c as isize);
        let part = |shape: &[usize], strides: &[isize], offset: usize| {
            Layout::from_parts(Shape::try_from(shape).unwrap(), strides.to_vec(), offset).unwrap()
        };
        vec![
            base.clone(),
            base.permute(&[2, 0, 1]).unwrap(),
            base.transpose(0, 1).unwrap(),
            base.slice(1, 1, b, 2).unwrap(),
            base.slice(2, 1, c, 1).unwrap().transpose(0, 2).unwrap(),
            part(&[a, b, c], &[-sa, -sb, -1], a * b * c - 1),
            part(&[a, b, c], &[sa, -sb, 1], (b - 1) * c),
            part(&[a, b, c], &[0, sb, 0], 0),
            part(&[b, c], &[0, 1], c),
            part(&[2, 2], &[-1, 2], 3),
            part(&[], &[], 3),
        ]
    }

    pub(super) fn assert_same<T: Element + PartialEq + Debug>(gpu: &Tensor, cpu: &Tensor) {
        assert_eq!(gpu.dims(), cpu.dims());
        assert_eq!(gpu.to_vec::<T>().unwrap(), cpu.to_vec::<T>().unwrap());
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use support::{data, gpu, pair};

    #[test]
    fn missing_kernels_and_mixed_devices_are_typed_errors() {
        let Some(dev) = gpu() else { return };
        let (ca, ga) = pair(&data(6, 12), &[2, 3], &dev);
        assert!(matches!(
            Tensor::from_slice(&[1i32, 2], &[2], &dev)
                .unwrap()
                .sum(&[0], false),
            Err(TensorError::UnsupportedOnDevice {
                op: "sum",
                dtype: DType::I32
            })
        ));
        let ints = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6], &[2, 3], &dev).unwrap();
        assert!(matches!(
            ints.maximum(&ints),
            Err(TensorError::UnsupportedOnDevice { op: "maximum", .. })
        ));
        assert!(matches!(
            ga.add(&ca),
            Err(TensorError::DeviceMismatch { .. })
        ));
        let back = ga.to(&Device::cpu()).unwrap();
        assert_eq!(back.to_vec::<f32>().unwrap(), ca.to_vec::<f32>().unwrap());
        let wide = Tensor::from_slice(&[1u32, 2], &[2], &dev);
        assert!(wide.is_err());
    }

    #[test]
    fn half_precision_matches_f32_on_rounded_inputs() {
        let Some(dev) = gpu() else { return };
        let half = |t: &Tensor| {
            t.to_dtype(DType::F16)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
        };
        let (ca, _) = pair(&data(48, 31), &[6, 8], &dev);
        let (cb, _) = pair(&data(8, 32), &[8], &dev);
        let (ca, cb) = (half(&ca), half(&cb));
        let on = |t: &Tensor| t.to_dtype(DType::F16).unwrap().to(&dev).unwrap();
        let (ga, gb) = (on(&ca), on(&cb));
        assert_eq!(ga.dtype(), DType::F16);
        let check = |got: TensorResult<Tensor>, want: TensorResult<Tensor>| {
            let got = got.unwrap();
            assert_eq!(got.dtype(), DType::F16);
            support::close(&got, &want.unwrap(), 2e-3);
        };
        check(ga.add(&gb), ca.add(&cb));
        check(ga.mul(&gb), ca.mul(&cb));
        check(ga.exp(), ca.exp());
        check(ga.erf(), ca.erf());
        check(ga.sum(&[1], false), ca.sum(&[1], false));
        check(ga.max(&[0], true), ca.max(&[0], true));
        check(ga.softmax(1), ca.softmax(1));
        check(ga.cumsum(1), ca.cumsum(1));
        check(
            ga.transpose(0, 1).unwrap().contiguous(),
            ca.transpose(0, 1).unwrap().contiguous(),
        );
        check(
            ga.matmul(&ga.transpose(0, 1).unwrap()),
            ca.matmul(&ca.transpose(0, 1).unwrap()),
        );
        check(
            Ok(ga.sort(1, false).unwrap().0),
            Ok(ca.sort(1, false).unwrap().0),
        );
        let back = ga.to_dtype(DType::F32).unwrap();
        assert_eq!(back.to_vec::<f32>().unwrap(), ca.to_vec::<f32>().unwrap());
    }

    fn doubles(values: &[f64], dims: &[usize], dev: &Device) -> (Tensor, Tensor) {
        let cpu = Tensor::from_vec(values.to_vec(), dims, &Device::cpu()).unwrap();
        let gpu = cpu.to(dev).unwrap();
        assert_eq!(gpu.dtype(), DType::F64);
        (cpu, gpu)
    }

    fn agree(got: TensorResult<Tensor>, want: TensorResult<Tensor>, tol: f64) {
        let (got, want) = (got.unwrap(), want.unwrap());
        assert_eq!(got.dtype(), DType::F64);
        assert_eq!(got.dims(), want.dims());
        let (g, w) = (got.to_vec::<f64>().unwrap(), want.to_vec::<f64>().unwrap());
        for (i, (x, y)) in g.iter().zip(&w).enumerate() {
            let same = x == y || (x.is_nan() && y.is_nan());
            assert!(
                same || (x - y).abs() <= tol * (1.0 + y.abs()),
                "element {i}: gpu {x} cpu {y}"
            );
        }
    }

    fn spread(n: usize, seed: u64) -> Vec<f64> {
        data(n, seed)
            .iter()
            .enumerate()
            .map(|(i, &v)| f64::from(v) + 1e-9 * (i as f64 + 1.0) / 7.0)
            .collect()
    }

    #[test]
    fn f64_kernels_match_cpu_at_double_tolerance() {
        let Some(dev) = gpu() else { return };
        let tol = 1e-12;
        let (ca, ga) = doubles(&spread(24, 71), &[4, 6], &dev);
        let (cb, gb) = doubles(&spread(24, 72), &[4, 6], &dev);
        let (cp, gp) = doubles(
            &spread(24, 73)
                .iter()
                .map(|v| v.abs() + 0.25)
                .collect::<Vec<_>>(),
            &[4, 6],
            &dev,
        );
        agree(ga.add(&gb), ca.add(&cb), tol);
        agree(ga.sub(&gb), ca.sub(&cb), tol);
        agree(ga.mul(&gb), ca.mul(&cb), tol);
        agree(ga.div(&gb), ca.div(&cb), tol);
        agree(ga.maximum(&gb), ca.maximum(&cb), 0.0);
        agree(ga.minimum(&gb), ca.minimum(&cb), 0.0);
        agree(gp.pow(&ga), cp.pow(&ca), tol);
        agree(ga.mul_scalar(0.1), ca.mul_scalar(0.1), tol);
        agree(ga.add_scalar(0.5), ca.add_scalar(0.5), tol);
        agree(ga.neg(), ca.neg(), 0.0);
        agree(ga.abs(), ca.abs(), 0.0);
        agree(ga.exp(), ca.exp(), tol);
        agree(gp.log(), cp.log(), tol);
        agree(gp.sqrt(), cp.sqrt(), tol);
        agree(ga.tanh(), ca.tanh(), tol);
        agree(ga.sigmoid(), ca.sigmoid(), tol);
        agree(ga.relu(), ca.relu(), 0.0);
        agree(ga.gelu(), ca.gelu(), tol);
        agree(ga.silu(), ca.silu(), tol);
        agree(ga.log1p(), ca.log1p(), tol);
        agree(ga.expm1(), ca.expm1(), tol);
        agree(ga.floor(), ca.floor(), 0.0);
        agree(ga.softmax(1), ca.softmax(1), tol);
        agree(ga.log_softmax(0), ca.log_softmax(0), tol);
        let mask = ga.gt(&gb).unwrap();
        assert_eq!(
            mask.to_vec::<bool>().unwrap(),
            ca.gt(&cb).unwrap().to_vec::<bool>().unwrap()
        );
        agree(
            mask.select(&ga, &gb),
            ca.gt(&cb).unwrap().select(&ca, &cb),
            0.0,
        );
        for axes in [&[0usize][..], &[1], &[0, 1]] {
            agree(ga.sum(axes, false), ca.sum(axes, false), tol);
            agree(ga.mean(axes, true), ca.mean(axes, true), tol);
            agree(ga.max(axes, false), ca.max(axes, false), 0.0);
            agree(ga.min(axes, false), ca.min(axes, false), 0.0);
        }
        let (cl, gl) = doubles(&spread(3 * 5000, 74), &[3, 5000], &dev);
        agree(gl.sum(&[1], false), cl.sum(&[1], false), tol);
        agree(gl.mean(&[0], false), cl.mean(&[0], false), tol);
        let (cv, gv) = doubles(&spread(70000, 75), &[70000], &dev);
        agree(gv.sum(&[0], false), cv.sum(&[0], false), tol);
        agree(gv.max(&[0], false), cv.max(&[0], false), 0.0);
        let (cm, gm) = doubles(&spread(6 * 7, 76), &[6, 7], &dev);
        agree(ga.matmul(&gm), ca.matmul(&cm), tol);
        let (cw, gw) = doubles(&spread(2 * 4 * 6, 77), &[2, 4, 6], &dev);
        agree(
            gw.matmul(&ga.transpose(0, 1).unwrap()),
            cw.matmul(&ca.transpose(0, 1).unwrap()),
            tol,
        );
        agree(
            gw.transpose(1, 2).unwrap().contiguous(),
            cw.transpose(1, 2).unwrap().contiguous(),
            0.0,
        );
        agree(
            Tensor::cat(&[ga.clone(), gb.clone()], 0),
            Tensor::cat(&[ca.clone(), cb.clone()], 0),
            0.0,
        );
        agree(
            Tensor::full(&[3, 5], 0.1, DType::F64, &dev),
            Tensor::full(&[3, 5], 0.1, DType::F64, &Device::cpu()),
            0.0,
        );
        agree(
            Tensor::zeros(&[2, 3], DType::F64, &dev),
            Tensor::zeros(&[2, 3], DType::F64, &Device::cpu()),
            0.0,
        );
    }

    #[test]
    fn f64_casts_keep_full_width_and_unsupported_ops_are_typed_errors() {
        let Some(dev) = gpu() else { return };
        let values = [0.1f64 + 1e-12, -2.5, 1.0 / 3.0, 1e300];
        let (_, g) = doubles(&values, &[4], &dev);
        let narrow = g.to_dtype(DType::F32).unwrap();
        assert_eq!(narrow.dtype(), DType::F32);
        assert_eq!(
            narrow.to_vec::<f32>().unwrap(),
            values.iter().map(|&v| v as f32).collect::<Vec<_>>()
        );
        let wide = narrow.to_dtype(DType::F64).unwrap();
        assert_eq!(
            wide.to_vec::<f64>().unwrap(),
            values
                .iter()
                .map(|&v| f64::from(v as f32))
                .collect::<Vec<_>>()
        );
        assert_eq!(g.to_vec::<f64>().unwrap(), values);
        assert!(matches!(
            g.erf(),
            Err(TensorError::UnsupportedOnDevice {
                dtype: DType::F64,
                ..
            })
        ));
        assert!(matches!(
            g.sort(0, false),
            Err(TensorError::UnsupportedOnDevice {
                dtype: DType::F64,
                ..
            })
        ));
        assert!(matches!(
            g.cumsum(0),
            Err(TensorError::UnsupportedOnDevice {
                dtype: DType::F64,
                ..
            })
        ));
    }
}
