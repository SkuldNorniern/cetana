use numina::DType;

use super::error::AutodiffResult;
use super::var::{Var, with_no_grad};
use crate::device::Device;
use crate::tensor::Tensor;

pub(crate) type Op<'a> = &'a dyn Fn(&[Var]) -> AutodiffResult<Var>;

#[derive(Clone)]
pub(crate) struct Input {
    pub values: Vec<f64>,
    pub dims: Vec<usize>,
}

pub(crate) fn values(n: usize, seed: u64, low: f64, high: f64) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            low + (high - low) * ((state >> 11) as f64 / (1u64 << 53) as f64)
        })
        .collect()
}

pub(crate) fn input(dims: &[usize], seed: u64, low: f64, high: f64) -> Input {
    let n = dims.iter().product();
    Input {
        values: values(n, seed, low, high),
        dims: dims.to_vec(),
    }
}

pub(crate) fn tensor(input: &Input, dtype: DType, device: &Device) -> Tensor {
    Tensor::from_vec(input.values.clone(), &input.dims, &Device::cpu())
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .to(device)
        .unwrap()
}

#[cfg(feature = "gpu")]
pub(crate) fn gpu() -> Option<Device> {
    match Device::default_gpu() {
        Ok(device) => Some(device),
        Err(error) => {
            println!("skipping autodiff gpu test: {error}");
            None
        }
    }
}

#[cfg(not(feature = "gpu"))]
pub(crate) fn gpu() -> Option<Device> {
    None
}

pub(crate) fn weighted(op: Op<'_>, vars: &[Var]) -> AutodiffResult<Var> {
    let out = op(vars)?;
    let w = input(&out.dims(), 99, 0.5, 1.5);
    let w = Var::new(tensor(&w, out.dtype(), &out.device()));
    out.mul(&w)?.sum_all()
}

fn loss_at(op: Op<'_>, inputs: &[Input], dtype: DType, device: &Device) -> f64 {
    with_no_grad(|| {
        let vars: Vec<Var> = inputs
            .iter()
            .map(|i| Var::new(tensor(i, dtype, device)))
            .collect();
        let loss = weighted(op, &vars).unwrap();
        loss.value()
            .to_dtype(DType::F64)
            .unwrap()
            .item::<f64>()
            .unwrap()
    })
}

pub(crate) fn grads(
    op: Op<'_>,
    inputs: &[Input],
    dtype: DType,
    device: &Device,
    wanted: &[bool],
) -> Vec<Option<Vec<f64>>> {
    let vars: Vec<Var> = inputs
        .iter()
        .zip(wanted)
        .map(|(i, &w)| Var::leaf(tensor(i, dtype, device), w))
        .collect();
    weighted(op, &vars).unwrap().backward().unwrap();
    vars.iter()
        .map(|v| {
            v.grad().map(|g| {
                assert_eq!(g.dims(), v.dims());
                g.to(&Device::cpu())
                    .unwrap()
                    .to_dtype(DType::F64)
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap()
            })
        })
        .collect()
}

/// Central differences in `f64` on the host against the recorded backward pass.
pub(crate) fn check_numeric(op: Op<'_>, inputs: &[Input], tol: f64) {
    check_numeric_on(op, inputs, tol, &Device::cpu());
}

/// [`check_numeric`] with the forward and backward passes run on the device in `f64`, and
/// the device gradients held to the host `f64` gradients.
pub(crate) fn check_numeric_device(op: Op<'_>, inputs: &[Input], tol: f64) {
    let Some(device) = gpu() else { return };
    check_numeric_on(op, inputs, tol, &device);
    let wanted = vec![true; inputs.len()];
    let host = grads(op, inputs, DType::F64, &Device::cpu(), &wanted);
    let dev = grads(op, inputs, DType::F64, &device, &wanted);
    for (k, (h, d)) in host.iter().zip(&dev).enumerate() {
        let (h, d) = (h.as_ref().unwrap(), d.as_ref().unwrap());
        for (e, (x, y)) in h.iter().zip(d).enumerate() {
            assert!(
                (x - y).abs() <= 1e-11 * (1.0 + x.abs()),
                "input {k} element {e}: host {x} device {y}"
            );
        }
    }
}

fn check_numeric_on(op: Op<'_>, inputs: &[Input], tol: f64, cpu: &Device) {
    let wanted = vec![true; inputs.len()];
    let analytic = grads(op, inputs, DType::F64, cpu, &wanted);
    let eps = 1e-6;
    for (k, grad) in analytic.iter().enumerate() {
        let grad = grad.as_ref().expect("gradient missing");
        for e in 0..inputs[k].values.len() {
            let mut shifted: Vec<Input> = inputs
                .iter()
                .map(|i| Input {
                    values: i.values.clone(),
                    dims: i.dims.clone(),
                })
                .collect();
            shifted[k].values[e] += eps;
            let up = loss_at(op, &shifted, DType::F64, cpu);
            shifted[k].values[e] -= 2.0 * eps;
            let down = loss_at(op, &shifted, DType::F64, cpu);
            let numeric = (up - down) / (2.0 * eps);
            assert!(
                (numeric - grad[e]).abs() <= tol * (1.0 + numeric.abs()),
                "input {k} element {e}: analytic {} numeric {numeric}",
                grad[e]
            );
        }
    }
}

/// `f32` gradients on the device against `f32` gradients on the host.
pub(crate) fn check_device(op: Op<'_>, inputs: &[Input], dtype: DType, tol: f64) {
    let Some(device) = gpu() else { return };
    let wanted = vec![true; inputs.len()];
    let host = grads(op, inputs, DType::F32, &Device::cpu(), &wanted);
    let dev = grads(op, inputs, dtype, &device, &wanted);
    for (k, (h, d)) in host.iter().zip(&dev).enumerate() {
        let (h, d) = (h.as_ref().unwrap(), d.as_ref().unwrap());
        for (e, (x, y)) in h.iter().zip(d).enumerate() {
            assert!(
                (x - y).abs() <= tol * (1.0 + x.abs()),
                "input {k} element {e}: host {x} device {y}"
            );
        }
    }
}
