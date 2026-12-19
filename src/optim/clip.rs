use numina::DType;

use super::error::OptimResult;
use crate::autodiff::Var;

/// Scale all gradients so their joint L2 norm is at most `max_norm`. Returns the norm
/// before scaling. Gradients are left alone when the norm is not finite.
pub fn clip_grad_norm(params: &[Var], max_norm: f64) -> OptimResult<f64> {
    let mut total = 0.0f64;
    for param in params {
        if let Some(grad) = param.grad() {
            let g = grad.to_dtype(DType::F32)?;
            let axes: Vec<usize> = (0..g.rank()).collect();
            total += f64::from(g.mul(&g)?.sum(&axes, false)?.item::<f32>()?);
        }
    }
    let norm = total.sqrt();
    let scale = max_norm / (norm + 1e-6);
    if norm.is_finite() && scale < 1.0 {
        for param in params {
            if let Some(grad) = param.grad() {
                param.set_grad(Some(grad.mul_scalar(scale)?));
            }
        }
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

    use super::*;
    use crate::device::Device;
    use crate::tensor::Tensor;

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
        assert!((norm - 5.0).abs() < 1e-6);
        assert!((grad(&a)[0] - 0.6).abs() < 1e-5 && (grad(&b)[0] - 0.8).abs() < 1e-5);
        let small = param(&[0.3, 0.4]);
        clip_grad_norm(from_ref(&small), 1.0).unwrap();
        assert_eq!(grad(&small), vec![0.3, 0.4]);
    }

    #[test]
    fn value_clip_clamps_both_sides() {
        let p = param(&[-3.0, 0.5, 2.0]);
        clip_grad_value(from_ref(&p), 1.0).unwrap();
        assert_eq!(grad(&p), vec![-1.0, 0.5, 1.0]);
    }
}
