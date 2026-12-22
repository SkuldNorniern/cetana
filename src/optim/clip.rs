use numina::DType;

use super::error::OptimResult;
use crate::autodiff::{RowGrad, Var};
use crate::device::Device;
use crate::tensor::{Tensor, clip_factor, scale_many_by, sum_of_squares_tensor};

/// Where one gradient tensor of [`Grads`] came from.
enum Owner {
    Dense(usize),
    Rows(usize, RowGrad),
}

/// The gradient tensors of some parameters: dense gradients first, then the values of
/// row-list gradients.
pub(super) struct Grads {
    pub(super) tensors: Vec<Tensor>,
    owners: Vec<Owner>,
}

impl Grads {
    /// Gradients of `params`; with `coalesce`, row-list gradients are merged per row first,
    /// so their values hold what the dense gradient they stand for would.
    pub(super) fn of(params: &[Var], coalesce: bool) -> OptimResult<Grads> {
        let mut tensors = Vec::new();
        let mut owners = Vec::new();
        for (index, param) in params.iter().enumerate() {
            if let Some(grad) = param.grad() {
                tensors.push(grad);
                owners.push(Owner::Dense(index));
            }
        }
        for (index, param) in params.iter().enumerate() {
            if let Some(rows) = param.row_grad() {
                let rows = if coalesce { rows.coalesce()? } else { rows };
                tensors.push(rows.values().clone());
                owners.push(Owner::Rows(index, rows));
            }
        }
        Ok(Grads { tensors, owners })
    }

    /// Hand `tensors`, one per gradient in order, back to the parameters.
    pub(super) fn store(self, params: &[Var], tensors: Vec<Tensor>) -> OptimResult<()> {
        for (owner, tensor) in self.owners.into_iter().zip(tensors) {
            match owner {
                Owner::Dense(index) => params[index].set_grad(Some(tensor)),
                Owner::Rows(index, rows) => {
                    params[index].set_row_grad(Some(rows.with_values(tensor)?));
                }
            }
        }
        Ok(())
    }
}

/// Indices of `tensors` per device, in order of first appearance.
fn by_device(tensors: &[Tensor]) -> Vec<(Device, Vec<usize>)> {
    let mut groups: Vec<(Device, Vec<usize>)> = Vec::new();
    for (index, tensor) in tensors.iter().enumerate() {
        let device = tensor.device();
        match groups.iter_mut().find(|(d, _)| *d == device) {
            Some((_, members)) => members.push(index),
            None => groups.push((device, vec![index])),
        }
    }
    groups
}

/// Sum of squares of every element of `tensors`, as one `f32` on `device`. Each device
/// reduces its own tensors; only the per-device totals move.
pub(super) fn joint_sum_of_squares(tensors: &[Tensor], device: &Device) -> OptimResult<Tensor> {
    let mut total: Option<Tensor> = None;
    for (_, members) in by_device(tensors) {
        let part: Vec<Tensor> = members.iter().map(|&i| tensors[i].clone()).collect();
        let sum = sum_of_squares_tensor(&part)?.to(device)?;
        total = Some(match total {
            Some(total) => total.add(&sum)?,
            None => sum,
        });
    }
    match total {
        Some(total) => Ok(total),
        None => Ok(Tensor::zeros(&[1], DType::F32, device)?),
    }
}

/// Every tensor times the one-element `scale`, which is copied to each device that needs
/// it.
pub(super) fn scale_all(tensors: &[Tensor], scale: &Tensor) -> OptimResult<Vec<Tensor>> {
    let mut out: Vec<Option<Tensor>> = vec![None; tensors.len()];
    for (device, members) in by_device(tensors) {
        let part: Vec<Tensor> = members.iter().map(|&i| tensors[i].clone()).collect();
        let scaled = scale_many_by(&part, &scale.to(&device)?)?;
        for (i, tensor) in members.into_iter().zip(scaled) {
            out[i] = Some(tensor);
        }
    }
    Ok(out.into_iter().flatten().collect())
}

/// Scale all gradients so their joint L2 norm is at most `max_norm`. Returns the norm
/// before scaling as a one-element `f32` tensor on the device of the first gradient.
///
/// On a device the norm, the scale factor `min(1, max_norm / (norm + 1e-6))` and the
/// scaling all run as kernels and nothing is copied to the host, so it is safe inside a
/// training step; call `.item::<f32>()` on the result only when the number is wanted.
/// Gradients are left alone when the norm is not finite. Without gradients the norm is a
/// zero tensor on the host.
///
/// Row-list gradients are coalesced first, so they count, and are scaled, as the dense
/// gradients they stand for. A row-list gradient on another device than the first
/// gradient, as from a host-resident table, receives the factor by a copy, which reads it
/// back from the device.
pub fn clip_grad_norm(params: &[Var], max_norm: f64) -> OptimResult<Tensor> {
    let grads = Grads::of(params, true)?;
    let Some(first) = grads.tensors.first() else {
        return Ok(Tensor::zeros(&[1], DType::F32, &Device::cpu())?);
    };
    let total = joint_sum_of_squares(&grads.tensors, &first.device())?;
    let (norm, scale) = clip_factor(&total, max_norm, 1e-6)?;
    let scaled = scale_all(&grads.tensors, &scale)?;
    grads.store(params, scaled)?;
    Ok(norm)
}

/// Clamp every gradient element to `[-limit, limit]`. Row-list gradients are coalesced
/// first, so the clamp acts on each row's summed gradient as it would on a dense one.
pub fn clip_grad_value(params: &[Var], limit: f64) -> OptimResult<()> {
    let grads = Grads::of(params, true)?;
    let clamped = grads
        .tensors
        .iter()
        .map(|grad| Ok(grad.minimum_scalar(limit)?.maximum_scalar(-limit)?))
        .collect::<OptimResult<Vec<_>>>()?;
    grads.store(params, clamped)
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use numina::DType;

    use super::*;
    use crate::nn::gpu_device;
    #[cfg(feature = "gpu")]
    use crate::profiler::downloads;

    fn param(grad: &[f32]) -> Var {
        let cpu = Device::cpu();
        let var = Var::parameter(Tensor::zeros(&[grad.len()], DType::F32, &cpu).unwrap());
        var.set_grad(Some(Tensor::from_slice(grad, &[grad.len()], &cpu).unwrap()));
        var
    }

    fn grad(var: &Var) -> Vec<f32> {
        var.grad().unwrap().to_vec::<f32>().unwrap()
    }

    #[test]
    fn norm_clip_scales_jointly_and_leaves_small_norms() {
        let a = param(&[3.0]);
        let b = param(&[4.0]);
        let norm = clip_grad_norm(&[a.clone(), b.clone()], 1.0).unwrap();
        assert!((norm.item::<f32>().unwrap() - 5.0).abs() < 1e-6);
        assert!((grad(&a)[0] - 0.6).abs() < 1e-5 && (grad(&b)[0] - 0.8).abs() < 1e-5);
        let small = param(&[0.3, 0.4]);
        clip_grad_norm(from_ref(&small), 1.0).unwrap();
        assert_eq!(grad(&small), vec![0.3, 0.4]);
        let none = Var::parameter(Tensor::zeros(&[2], DType::F32, &Device::cpu()).unwrap());
        assert_eq!(
            clip_grad_norm(&[none], 1.0).unwrap().item::<f32>().unwrap(),
            0.0
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn device_clip_matches_cpu_without_host_reads() {
        let Some(gpu) = gpu_device() else {
            return;
        };
        let data: Vec<Vec<f32>> = (0..13)
            .map(|k| {
                let n = [1, 37, 4096, 300][k % 4];
                (0..n)
                    .map(|i| ((i * 7 + k * 3) % 11) as f32 - 5.0)
                    .collect()
            })
            .collect();
        let make = |device: &Device| -> Vec<Var> {
            data.iter()
                .map(|g| {
                    let var =
                        Var::parameter(Tensor::zeros(&[g.len()], DType::F32, device).unwrap());
                    var.set_grad(Some(Tensor::from_slice(g, &[g.len()], device).unwrap()));
                    var
                })
                .collect()
        };
        for max_norm in [1.0, 1e9] {
            let cpu = make(&Device::cpu());
            let dev = make(&gpu);
            let want = clip_grad_norm(&cpu, max_norm)
                .unwrap()
                .item::<f32>()
                .unwrap();
            let before = downloads();
            let norm = clip_grad_norm(&dev, max_norm).unwrap();
            assert_eq!(downloads(), before);
            let got = norm.item::<f32>().unwrap();
            assert!((got - want).abs() <= 1e-4 * want, "{got} vs {want}");
            for (c, d) in cpu.iter().zip(&dev) {
                let (c, d) = (grad(c), grad(d));
                for (c, d) in c.iter().zip(&d) {
                    assert!((c - d).abs() <= 1e-5 * c.abs().max(1.0));
                }
            }
            if max_norm > 1e8 {
                assert_eq!(grad(&dev[1]), data[1]);
            }
        }
    }

    #[test]
    fn row_grads_clip_as_their_dense_gradients() {
        let cpu = Device::cpu();
        let rows = [2i32, 0, 2, -1, 2];
        let values: Vec<f32> = (0..10).map(|i| (i as f32 * 0.9).sin() * 2.0).collect();
        let mut dense = vec![0.0f32; 8];
        for (i, &r) in rows.iter().enumerate() {
            if r >= 0 {
                dense[r as usize * 2] += values[i * 2];
                dense[r as usize * 2 + 1] += values[i * 2 + 1];
            }
        }
        let scatter = |grad: &RowGrad| {
            let (rows, values) = (
                grad.rows().to_vec::<i32>().unwrap(),
                grad.values().to(&cpu).unwrap().to_vec::<f32>().unwrap(),
            );
            let mut out = vec![0.0f32; 8];
            for (i, &r) in rows.iter().enumerate() {
                if r >= 0 {
                    out[r as usize * 2] += values[i * 2];
                    out[r as usize * 2 + 1] += values[i * 2 + 1];
                }
            }
            out
        };
        let mut devices = vec![cpu.clone()];
        devices.extend(gpu_device());
        for device in devices {
            let make = |as_rows: bool| {
                let a = Var::parameter(Tensor::zeros(&[2], DType::F32, &device).unwrap());
                let g = Tensor::from_slice(&[1.5f32, -2.5], &[2], &cpu).unwrap();
                a.set_grad(Some(g.to(&device).unwrap()));
                let b = Var::parameter(Tensor::zeros(&[4, 2], DType::F32, &cpu).unwrap());
                if as_rows {
                    let grad = RowGrad::new(
                        Tensor::from_slice(&rows, &[5], &cpu).unwrap(),
                        Tensor::from_slice(&values, &[5, 2], &cpu).unwrap(),
                    )
                    .unwrap();
                    b.set_row_grad(Some(grad));
                } else {
                    b.set_grad(Some(Tensor::from_slice(&dense, &[4, 2], &cpu).unwrap()));
                }
                vec![a, b]
            };
            let (sparse, plain) = (make(true), make(false));
            let got = clip_grad_norm(&sparse, 1.0).unwrap().item::<f32>().unwrap();
            let want = clip_grad_norm(&plain, 1.0).unwrap().item::<f32>().unwrap();
            assert!((got - want).abs() <= 1e-5 * want, "{got} vs {want}");
            assert!(sparse[1].grad().is_none());
            let (s, p) = (scatter(&sparse[1].row_grad().unwrap()), grad(&plain[1]));
            for (a, b) in s.iter().zip(&p) {
                assert!((a - b).abs() <= 1e-6, "{s:?} vs {p:?}");
            }
            let (sparse, plain) = (make(true), make(false));
            clip_grad_value(&sparse, 1.0).unwrap();
            clip_grad_value(&plain, 1.0).unwrap();
            assert_eq!(scatter(&sparse[1].row_grad().unwrap()), grad(&plain[1]));
        }
    }

    #[test]
    fn value_clip_clamps_both_sides() {
        let p = param(&[-3.0, 0.5, 2.0]);
        clip_grad_value(from_ref(&p), 1.0).unwrap();
        assert_eq!(grad(&p), vec![-1.0, 0.5, 1.0]);
    }
}
