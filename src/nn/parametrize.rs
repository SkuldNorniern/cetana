//! Reparametrizations of weights as plain functions: compute the weight to use from the
//! tensors that train, then call the layer with it.

use std::slice::from_ref;

use super::error::{NnError, NnResult};
use crate::tensor::Tensor;
use crate::trace::host_op;

/// `g * v / ||v||` with one magnitude in `g` per slice of `v` along `axis` and the norm
/// taken over every other axis.
pub fn weight_norm(v: &Tensor, g: &Tensor, axis: usize) -> NnResult<Tensor> {
    let dims = v.dims();
    if dims.get(axis) != Some(&g.numel()) {
        return Err(NnError::InvalidInput {
            module: "weight_norm",
            dims: g.dims().to_vec(),
        });
    }
    let others: Vec<usize> = (0..dims.len()).filter(|&a| a != axis).collect();
    let norm = v.mul(v)?.sum(&others, true)?.sqrt()?;
    let mut shape = vec![1; dims.len()];
    shape[axis] = dims[axis];
    Ok(v.mul(&g.reshape(&shape)?.div(&norm)?)?)
}

/// `weight` over its largest singular value, estimated by `iterations` power iterations
/// from `u`, and the advanced `u` to pass to the next call.
///
/// `weight` is read as the matrix `[dims[0], rest]` and `u` has shape `[dims[0]]` in its
/// dtype; start from any non-zero vector, such as a normal draw. No gradient flows through
/// the singular vectors. Zero iterations leave `u` as it is, for evaluation. `eps` floors
/// the length each vector is divided by.
pub fn spectral_norm(
    weight: &Tensor,
    u: &Tensor,
    iterations: usize,
    eps: f64,
) -> NnResult<(Tensor, Tensor)> {
    let dims = weight.dims();
    if dims.len() < 2 || u.dims() != &dims[..1] {
        return Err(NnError::InvalidInput {
            module: "spectral_norm",
            dims: u.dims().to_vec(),
        });
    }
    let rows = dims[0];
    let matrix = weight.reshape(&[rows, dims[1..].iter().product()])?;
    let fixed = stop_gradient(&matrix)?;
    let transposed = fixed.transpose(0, 1)?;
    let unit = |x: Tensor| -> NnResult<Tensor> {
        let norm = x.mul(&x)?.sum(&[0, 1], true)?.sqrt()?;
        Ok(x.div(&norm.maximum_scalar(eps)?)?)
    };
    let mut u = unit(stop_gradient(u)?.reshape(&[rows, 1])?)?;
    let mut v = unit(transposed.matmul(&u)?)?;
    for step in 0..iterations {
        if step > 0 {
            v = unit(transposed.matmul(&u)?)?;
        }
        u = unit(fixed.matmul(&v)?)?;
    }
    let sigma = u.mul(&matrix.matmul(&v)?)?.sum(&[0, 1], false)?;
    Ok((weight.div(&sigma)?, u.reshape(&[rows])?))
}

/// `x` with no gradient; a traced function computes it anew on every call.
pub(super) fn stop_gradient(x: &Tensor) -> NnResult<Tensor> {
    let outs = host_op(
        "stop_gradient",
        from_ref(x),
        |v| Ok(vec![v[0].clone()]),
        |_, _, _| Ok(vec![None]),
    )?;
    Ok(outs.into_iter().next().unwrap_or_else(|| x.clone()))
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::nn::check::{check_device, check_numeric, input};
    use crate::trace::jit;

    #[test]
    fn weight_norm_sets_slice_lengths_and_matches_finite_differences() {
        let cpu = Device::cpu();
        let v = Tensor::from_slice(&[3.0f32, 4.0, 0.0, 2.0], &[2, 2], &cpu).unwrap();
        let g = Tensor::from_slice(&[10.0f32, 1.0], &[2], &cpu).unwrap();
        let w = weight_norm(&v, &g, 0).unwrap();
        assert_eq!(w.to_vec::<f32>().unwrap(), [6.0, 8.0, 0.0, 1.0]);
        for axis in [0, 2] {
            let inputs = [
                input(&[3, 2, 4], 1, -1.0, 1.0),
                input(&[[3, 2, 4][axis]], 2, 0.5, 1.5),
            ];
            let op = |t: &[Tensor]| weight_norm(&t[0], &t[1], axis);
            check_numeric(&op, &inputs, 1e-5);
            check_device(&op, &inputs, DType::F32, 1e-4);
        }
    }

    #[test]
    fn spectral_norm_reaches_unit_singular_value() {
        let cpu = Device::cpu();
        let w = Tensor::from_slice(&[3.0f32, 0.0, 0.0, 0.0, 1.0, 0.0], &[2, 3], &cpu).unwrap();
        let u = Tensor::from_slice(&[1.0f32, 1.0], &[2], &cpu).unwrap();
        let (normalised, u) = spectral_norm(&w, &u, 20, 1e-12).unwrap();
        let got = normalised.to_vec::<f32>().unwrap();
        assert!((got[0] - 1.0).abs() < 1e-6 && (got[4] - 1.0 / 3.0).abs() < 1e-6);
        let (again, _) = spectral_norm(&w, &u, 0, 1e-12).unwrap();
        assert_eq!(again.to_vec::<f32>().unwrap(), got);
    }

    #[test]
    fn spectral_norm_gradient_matches_finite_differences_and_jit() {
        let cpu = Device::cpu();
        let w = input(&[3, 4], 3, -1.0, 1.0);
        let u = Tensor::from_slice(&[0.4f64, -0.5, 0.7], &[3], &cpu).unwrap();
        let at_fixed_point = |t: &[Tensor]| {
            let u = u.to(&t[0].device())?.to_dtype(t[0].dtype())?;
            Ok(spectral_norm(&t[0], &u, 60, 1e-12)?.0)
        };
        check_numeric(&at_fixed_point, std::slice::from_ref(&w), 1e-5);
        check_device(&at_fixed_point, std::slice::from_ref(&w), DType::F32, 1e-3);
        let compiled = jit(|(w, u): &(Tensor, Tensor)| spectral_norm(w, u, 1, 1e-12));
        let w = crate::nn::check::tensor(&w, DType::F64, &cpu);
        for scale in [1.0, 2.0] {
            let w = w.mul_scalar(scale).unwrap();
            let u = u.mul_scalar(scale - 1.5).unwrap();
            let (got, _) = compiled.call(&(w.clone(), u.clone())).unwrap();
            let (want, _) = spectral_norm(&w, &u, 1, 1e-12).unwrap();
            assert_eq!(got.to_vec::<f64>().unwrap(), want.to_vec::<f64>().unwrap());
        }
        assert_eq!(compiled.compiles(), 1);
    }
}
