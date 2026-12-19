use super::error::OptimResult;
use crate::autodiff::Var;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tensor::{clip_factor, scale_many_by, sum_of_squares_tensor};
use numina::DType;

/// Scale all gradients so their joint L2 norm is at most `max_norm`. Returns the norm
/// before scaling as a one-element `f32` tensor on the gradients' device.
///
/// On a device the norm, the scale factor `min(1, max_norm / (norm + 1e-6))` and the
/// scaling all run as kernels and nothing is copied to the host, so it is safe inside a
/// training step; call `.item::<f32>()` on the result only when the number is wanted.
/// Gradients are left alone when the norm is not finite. Without gradients the norm is a
/// zero tensor on the host.
pub fn clip_grad_norm(params: &[Var], max_norm: f64) -> OptimResult<Tensor> {
    let grads: Vec<Tensor> = params.iter().filter_map(Var::grad).collect();
    if grads.is_empty() {
        return Ok(Tensor::zeros(&[1], DType::F32, &Device::cpu())?);
    }
    let total = sum_of_squares_tensor(&grads)?;
    let (norm, scale) = clip_factor(&total, max_norm, 1e-6)?;
    let scaled = scale_many_by(&grads, &scale)?;
    let owners = params.iter().filter(|param| param.grad().is_some());
    for (param, grad) in owners.zip(scaled) {
        param.set_grad(Some(grad));
    }
    Ok(norm)
}

/// Clamp every gradient element to `[-limit, limit]`.
pub fn clip_grad_value(params: &[Var], limit: f64) -> OptimResult<()> {
    for param in params {
        if let Some(grad) = param.grad() {
            let clamped = grad.minimum_scalar(limit)?.maximum_scalar(-limit)?;
            param.set_grad(Some(clamped));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::tensor::Tensor;
    #[cfg(feature = "gpu")]
    use crate::{device::downloads, nn::gpu_device};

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
    fn value_clip_clamps_both_sides() {
        let p = param(&[-3.0, 0.5, 2.0]);
        clip_grad_value(from_ref(&p), 1.0).unwrap();
        assert_eq!(grad(&p), vec![-1.0, 0.5, 1.0]);
    }
}
