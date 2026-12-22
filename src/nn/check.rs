use numina::DType;

pub(crate) use crate::autodiff::check::{Input, gpu, input, tensor, values};
use crate::device::Device;
use crate::nn::NnResult;
use crate::tensor::Tensor;
use crate::trace::{grad, unrecorded};

pub(crate) type Op<'a> = &'a dyn Fn(&[Tensor]) -> NnResult<Tensor>;

pub(crate) fn weighted(op: Op<'_>, ts: &[Tensor]) -> NnResult<Tensor> {
    let out = op(ts)?;
    let w = tensor(&input(out.dims(), 99, 0.5, 1.5), out.dtype(), &out.device());
    let axes: Vec<usize> = (0..out.rank()).collect();
    Ok(out.mul(&w)?.sum(&axes, false)?)
}

fn loss_at(op: Op<'_>, inputs: &[Input], dtype: DType, device: &Device) -> f64 {
    let ts: Vec<Tensor> = inputs.iter().map(|i| tensor(i, dtype, device)).collect();
    unrecorded(|| weighted(op, &ts))
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .item::<f64>()
        .unwrap()
}

pub(crate) fn grads(op: Op<'_>, inputs: &[Input], dtype: DType, device: &Device) -> Vec<Vec<f64>> {
    let ts: Vec<Tensor> = inputs.iter().map(|i| tensor(i, dtype, device)).collect();
    let found = grad(|v: &Vec<Tensor>, (): &()| weighted(op, v))(&ts, &()).unwrap();
    found
        .iter()
        .zip(&ts)
        .map(|(g, t)| {
            assert_eq!(g.dims(), t.dims());
            g.to(&Device::cpu())
                .unwrap()
                .to_dtype(DType::F64)
                .unwrap()
                .to_vec::<f64>()
                .unwrap()
        })
        .collect()
}

/// Central differences in `f64` on the host against the traced backward pass.
pub(crate) fn check_numeric(op: Op<'_>, inputs: &[Input], tol: f64) {
    check_numeric_on(op, inputs, tol, &Device::cpu());
}

/// [`check_numeric`] run on the device in `f64`, with the device gradients held to the host
/// ones.
pub(crate) fn check_numeric_device(op: Op<'_>, inputs: &[Input], tol: f64) {
    let Some(device) = gpu() else { return };
    check_numeric_on(op, inputs, tol, &device);
    let host = grads(op, inputs, DType::F64, &Device::cpu());
    let dev = grads(op, inputs, DType::F64, &device);
    compare(&host, &dev, 1e-11);
}

fn compare(host: &[Vec<f64>], dev: &[Vec<f64>], tol: f64) {
    for (k, (h, d)) in host.iter().zip(dev).enumerate() {
        for (e, (x, y)) in h.iter().zip(d).enumerate() {
            assert!(
                (x - y).abs() <= tol * (1.0 + x.abs()),
                "input {k} element {e}: host {x} device {y}"
            );
        }
    }
}

fn check_numeric_on(op: Op<'_>, inputs: &[Input], tol: f64, device: &Device) {
    let analytic = grads(op, inputs, DType::F64, device);
    let eps = 1e-6;
    for (k, grad) in analytic.iter().enumerate() {
        for e in 0..inputs[k].values.len() {
            let mut shifted = inputs.to_vec();
            shifted[k].values[e] += eps;
            let up = loss_at(op, &shifted, DType::F64, device);
            shifted[k].values[e] -= 2.0 * eps;
            let down = loss_at(op, &shifted, DType::F64, device);
            let numeric = (up - down) / (2.0 * eps);
            assert!(
                (numeric - grad[e]).abs() <= tol * (1.0 + numeric.abs()),
                "input {k} element {e}: analytic {} numeric {numeric}",
                grad[e]
            );
        }
    }
}

/// Gradients on the device in `dtype` against `f32` gradients on the host.
pub(crate) fn check_device(op: Op<'_>, inputs: &[Input], dtype: DType, tol: f64) {
    let Some(device) = gpu() else { return };
    let host = grads(op, inputs, DType::F32, &Device::cpu());
    let dev = grads(op, inputs, dtype, &device);
    compare(&host, &dev, tol);
}
