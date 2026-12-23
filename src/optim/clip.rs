use numina::DType;

use super::error::OptimResult;
use crate::autodiff::RowGrad;
use crate::device::Device;
use crate::tensor::{Tensor, clip_factor, scale_many_by, sum_of_squares_tensor};
use crate::trace::{TraceResult, host_op, recording};
use crate::tree::{self, Tree, TreeError};

/// Added to the norm before `max_norm` is divided by it.
pub(super) const CLIP_EPS: f64 = 1e-6;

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

/// The device of `tensors` when it is one accelerator for all of them, so a trace can run
/// their multi-tensor kernels as one node.
fn traced_on(tensors: &[Tensor]) -> Option<Device> {
    let device = tensors.first()?.device();
    (!device.is_cpu() && tensors.iter().all(|t| t.device() == device)).then_some(device)
}

/// Sum of squares of every element of `tensors`, as one `f32` on `device`. Each device
/// reduces its own tensors; only the per-device totals move. Inside a trace it is one node
/// when every tensor is on `device`, else composed of tensor ops.
pub(crate) fn joint_sum_of_squares(tensors: &[Tensor], device: &Device) -> OptimResult<Tensor> {
    if recording() && traced_on(tensors).as_ref() == Some(device) {
        let count = tensors.len();
        let forward =
            |v: &[Tensor]| -> TraceResult<Vec<Tensor>> { Ok(vec![sum_of_squares_tensor(v)?]) };
        let mut out = host_op("sum_of_squares", tensors, forward, move |_, _, _| {
            Ok(vec![None; count])
        })?;
        return Ok(out.pop().ok_or(TreeError::TooFewLeaves)?);
    }
    if recording() {
        let mut total = Tensor::zeros(&[1], DType::F32, device)?;
        for t in tensors {
            let t = t.to_dtype(DType::F32)?;
            let part = t.mul(&t)?.sum_all()?.reshape(&[1])?.to(device)?;
            total = total.add(&part)?;
        }
        return Ok(total);
    }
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
pub(crate) fn scale_all(tensors: &[Tensor], scale: &Tensor) -> OptimResult<Vec<Tensor>> {
    if recording()
        && let Some(device) = traced_on(tensors)
    {
        let count = tensors.len();
        let mut inputs = tensors.to_vec();
        inputs.push(scale.reshape(&[1])?.to_dtype(DType::F32)?.to(&device)?);
        let forward = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let (scale, tensors) = v.split_last().ok_or(TreeError::TooFewLeaves)?;
            Ok(scale_many_by(tensors, scale)?)
        };
        return Ok(host_op("scale_all", &inputs, forward, move |_, _, _| {
            Ok(vec![None; count + 1])
        })?);
    }
    if recording() {
        return tensors
            .iter()
            .map(|t| Ok(t.mul(&scale.to(&t.device())?.to_dtype(t.dtype())?)?))
            .collect();
    }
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

/// The norm `sqrt(total)` and the factor `min(1, max_norm / (norm + eps))`, 1 when the norm
/// is not finite, as one-element `f32` tensors on the device of `total`.
pub(crate) fn clip_scale(total: &Tensor, max_norm: f64, eps: f64) -> OptimResult<(Tensor, Tensor)> {
    if !recording() {
        return Ok(clip_factor(total, max_norm, eps)?);
    }
    let device = total.device();
    let one = Tensor::ones(&[1], DType::F32, &device)?;
    let norm = total.sqrt()?;
    let ratio = Tensor::full(&[1], max_norm, DType::F32, &device)?.div(&norm.add_scalar(eps)?)?;
    let below = ratio.lt(&one)?.where_(&ratio, &one)?;
    let scale = norm.isfinite()?.where_(&below, &one)?;
    Ok((norm, scale))
}

/// `grads` scaled so their joint L2 norm is at most `max_norm`, and the norm before scaling
/// as a one-element `f32` on the device of the first leaf (a host zero without leaves).
///
/// On a device the norm, the factor `min(1, max_norm / (norm + 1e-6))` and the scaling run
/// as kernels with nothing copied to the host, and inside a trace as one node of them when
/// every leaf is on that device. Gradients are left alone when the norm is not finite.
pub fn clip_grad_norm<P: Tree>(grads: &P, max_norm: f64) -> OptimResult<(P, Tensor)> {
    clip_grad_norm_with_rows(grads, &mut [], max_norm)
}

/// Like [`clip_grad_norm`] with the row-list gradients `rows` counted in the joint norm and
/// scaled in place. Rows are coalesced first, so they count as the dense gradients they
/// stand for; that runs eagerly. A row list on another device than the first gradient
/// receives the factor by a copy.
pub fn clip_grad_norm_with_rows<P: Tree>(
    grads: &P,
    rows: &mut [RowGrad],
    max_norm: f64,
) -> OptimResult<(P, Tensor)> {
    let mut tensors = tree::leaves(grads);
    let dense = tensors.len();
    for row in rows.iter_mut() {
        *row = row.coalesce()?;
        tensors.push(row.values().clone());
    }
    let Some(first) = tensors.first() else {
        let zero = Tensor::zeros(&[1], DType::F32, &Device::cpu())?;
        return Ok((tree::from_leaves(grads, Vec::new())?, zero));
    };
    let device = first.device();
    if recording() && rows.is_empty() && traced_on(&tensors).is_some() {
        let count = tensors.len();
        let forward = move |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let total = sum_of_squares_tensor(v)?;
            let (norm, scale) = clip_factor(&total, max_norm, CLIP_EPS)?;
            let mut outs = scale_many_by(v, &scale)?;
            outs.push(norm);
            Ok(outs)
        };
        let mut outs = host_op("clip_grad_norm", &tensors, forward, move |_, _, _| {
            Ok(vec![None; count])
        })?;
        let norm = outs.pop().ok_or(TreeError::TooFewLeaves)?;
        return Ok((tree::from_leaves(grads, outs)?, norm));
    }
    let total = joint_sum_of_squares(&tensors, &device)?;
    let (norm, scale) = clip_scale(&total, max_norm, CLIP_EPS)?;
    let mut scaled = scale_all(&tensors, &scale)?;
    for (row, values) in rows.iter_mut().zip(scaled.split_off(dense)) {
        *row = row.with_values(values)?;
    }
    Ok((tree::from_leaves(grads, scaled)?, norm))
}

/// `grads` with every element clamped to `[-limit, limit]`.
pub fn clip_grad_value<P: Tree>(grads: &P, limit: f64) -> OptimResult<P> {
    tree::map(grads, |g| -> OptimResult<Tensor> {
        Ok(g.minimum_scalar(limit)?.maximum_scalar(-limit)?)
    })
}

/// Clamp row-list gradients like [`clip_grad_value`], coalesced first so the clamp acts
/// on each row's summed gradient as it would on a dense one.
pub fn clip_row_grad_value(rows: &mut [RowGrad], limit: f64) -> OptimResult<()> {
    for row in rows.iter_mut() {
        let summed = row.coalesce()?;
        let clamped = summed
            .values()
            .minimum_scalar(limit)?
            .maximum_scalar(-limit)?;
        *row = summed.with_values(clamped)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::gpu_device;
    #[cfg(feature = "gpu")]
    use crate::profiler::downloads;
    use crate::trace::jit;

    fn vector(values: &[f32], device: &Device) -> Tensor {
        Tensor::from_slice(values, &[values.len()], &Device::cpu())
            .unwrap()
            .to(device)
            .unwrap()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap()
    }

    #[test]
    fn norm_clip_scales_jointly_and_leaves_small_norms() {
        let cpu = Device::cpu();
        let grads = vec![vector(&[3.0], &cpu), vector(&[4.0], &cpu)];
        let (clipped, norm) = clip_grad_norm(&grads, 1.0).unwrap();
        assert!((norm.item::<f32>().unwrap() - 5.0).abs() < 1e-6);
        assert!((host(&clipped[0])[0] - 0.6).abs() < 1e-5);
        assert!((host(&clipped[1])[0] - 0.8).abs() < 1e-5);
        let small = vector(&[0.3, 0.4], &cpu);
        let (kept, _) = clip_grad_norm(&small, 1.0).unwrap();
        assert_eq!(host(&kept), vec![0.3, 0.4]);
        let (_, none) = clip_grad_norm(&Vec::<Tensor>::new(), 1.0).unwrap();
        assert_eq!(none.item::<f32>().unwrap(), 0.0);
    }

    #[test]
    fn traced_clip_matches_eager() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        for device in devices {
            for max_norm in [1.0, 1e9] {
                let grads = vec![vector(&[3.0, -1.0], &device), vector(&[4.0], &device)];
                let (want, want_norm) = clip_grad_norm(&grads, max_norm).unwrap();
                let compiled = jit(move |g: &Vec<Tensor>| clip_grad_norm(g, max_norm));
                for _ in 0..3 {
                    let (got, got_norm) = compiled.call(&grads).unwrap();
                    assert!((host(&got_norm)[0] - host(&want_norm)[0]).abs() < 1e-5);
                    for (g, w) in got.iter().zip(&want) {
                        for (a, b) in host(g).iter().zip(host(w)) {
                            assert!((a - b).abs() < 1e-6, "{device:?} {a} vs {b}");
                        }
                    }
                }
            }
        }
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
        let make =
            |device: &Device| -> Vec<Tensor> { data.iter().map(|g| vector(g, device)).collect() };
        let packed = Tensor::cat0(&make(&gpu)).unwrap();
        let mut at = 0;
        let views: Vec<Tensor> = data
            .iter()
            .map(|g| {
                at += g.len();
                packed.narrow(0, at - g.len(), g.len()).unwrap()
            })
            .collect();
        for (max_norm, grads) in [(1.0, make(&gpu)), (1e9, make(&gpu)), (1.0, views)] {
            let (cpu, want) = clip_grad_norm(&make(&Device::cpu()), max_norm).unwrap();
            let want = want.item::<f32>().unwrap();
            let before = downloads();
            let (dev, norm) = clip_grad_norm(&grads, max_norm).unwrap();
            assert_eq!(downloads(), before);
            let got = norm.item::<f32>().unwrap();
            assert!((got - want).abs() <= 1e-4 * want, "{got} vs {want}");
            for (c, d) in cpu.iter().zip(&dev) {
                for (c, d) in host(c).iter().zip(host(d)) {
                    assert!((c - d).abs() <= 1e-5 * c.abs().max(1.0));
                }
            }
            if max_norm > 1e8 {
                assert_eq!(host(&dev[1]), data[1]);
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
            let (rows, values) = (grad.rows().to_vec::<i32>().unwrap(), host(grad.values()));
            let mut out = vec![0.0f32; 8];
            for (i, &r) in rows.iter().enumerate() {
                if r >= 0 {
                    out[r as usize * 2] += values[i * 2];
                    out[r as usize * 2 + 1] += values[i * 2 + 1];
                }
            }
            out
        };
        let row_grad = || {
            RowGrad::new(
                Tensor::from_slice(&rows, &[5], &cpu).unwrap(),
                Tensor::from_slice(&values, &[5, 2], &cpu).unwrap(),
            )
            .unwrap()
        };
        let mut devices = vec![cpu.clone()];
        devices.extend(gpu_device());
        for device in devices {
            let a = vector(&[1.5, -2.5], &device);
            let table = Tensor::from_slice(&dense, &[4, 2], &cpu).unwrap();
            let mut sparse = [row_grad()];
            let (_, got) = clip_grad_norm_with_rows(&a, &mut sparse, 1.0).unwrap();
            let (plain, want) = clip_grad_norm(&(a.clone(), table.clone()), 1.0).unwrap();
            let (got, want) = (host(&got)[0], host(&want)[0]);
            assert!((got - want).abs() <= 1e-5 * want, "{got} vs {want}");
            let (s, p) = (scatter(&sparse[0]), host(&plain.1));
            for (a, b) in s.iter().zip(&p) {
                assert!((a - b).abs() <= 1e-6, "{s:?} vs {p:?}");
            }
            let mut sparse = [row_grad()];
            clip_row_grad_value(&mut sparse, 1.0).unwrap();
            let plain = clip_grad_value(&table, 1.0).unwrap();
            assert_eq!(scatter(&sparse[0]), host(&plain));
        }
    }

    #[test]
    fn value_clip_clamps_both_sides() {
        let g = vector(&[-3.0, 0.5, 2.0], &Device::cpu());
        assert_eq!(
            host(&clip_grad_value(&g, 1.0).unwrap()),
            vec![-1.0, 0.5, 1.0]
        );
    }
}
