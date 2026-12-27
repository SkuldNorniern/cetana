use std::slice::from_ref;

use super::error::{TraceError, TraceResult};
use super::forward::flat_jvp;
use super::grad::flat_vjp;
use super::vmap::flat_vmap;
use crate::device::Device;
use crate::tensor::Tensor;

/// `n` unit vectors of `like`'s shape stacked along a new leading axis.
fn basis(n: usize, like: &Tensor) -> TraceResult<Tensor> {
    let mut eye = vec![0.0f64; n * n];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }
    let mut dims = vec![n];
    dims.extend_from_slice(like.dims());
    let host = Tensor::from_vec(eye, &dims, &Device::cpu())?;
    Ok(host.to_dtype(like.dtype())?.to(&like.device())?)
}

fn check_argnum(argnum: usize, inputs: &[Tensor]) -> TraceResult<()> {
    if argnum >= inputs.len() {
        return Err(TraceError::ArgNumOutOfRange {
            argnum,
            inputs: inputs.len(),
        });
    }
    Ok(())
}

fn with_arg(inputs: &[Tensor], argnum: usize, x: &Tensor) -> Vec<Tensor> {
    let mut all = inputs.to_vec();
    all[argnum] = x.clone();
    all
}

/// Function giving the Jacobian of every output of `f` with respect to input `argnum`,
/// shaped as the output's dimensions followed by the input's, by forward mode: one
/// Jacobian-vector product per input element, batched with [`vmap`].
pub fn jacfwd<E: From<TraceError>>(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    argnum: usize,
) -> impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E> {
    move |inputs| {
        check_argnum(argnum, inputs)?;
        let x = &inputs[argnum];
        let along = |t: &[Tensor]| -> Result<Vec<Tensor>, E> {
            let at = |xs: &[Tensor]| f(&with_arg(inputs, argnum, &xs[0]));
            Ok(flat_jvp(at, from_ref(x), t)?.1)
        };
        let n = x.numel();
        let probe = f(inputs)?;
        let columns = flat_vmap(along, &[Some(0)], &vec![0; probe.len()])(&[basis(n, x)?])?;
        Ok(columns
            .iter()
            .zip(&probe)
            .map(|(c, out)| -> TraceResult<Tensor> {
                let rank = out.rank();
                let mut perm: Vec<usize> = (1..=rank).collect();
                perm.push(0);
                let mut dims = out.dims().to_vec();
                dims.extend_from_slice(x.dims());
                Ok(c.permute(&perm)?.contiguous()?.reshape(&dims)?)
            })
            .collect::<TraceResult<Vec<_>>>()?)
    }
}

/// Like [`jacfwd`] by reverse mode: one vector-Jacobian product per output element,
/// batched with [`vmap`]; cheaper when outputs are smaller than the input.
pub fn jacrev<E: From<TraceError>>(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    argnum: usize,
) -> impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E> {
    move |inputs| {
        check_argnum(argnum, inputs)?;
        let x = &inputs[argnum];
        let probe = f(inputs)?;
        let mut jacobians = Vec::with_capacity(probe.len());
        for (k, out) in probe.iter().enumerate() {
            let row = |u: &[Tensor]| -> Result<Vec<Tensor>, E> {
                let at = |xs: &[Tensor]| f(&with_arg(inputs, argnum, &xs[0]));
                let mut cotangents = Vec::with_capacity(probe.len());
                for (j, other) in probe.iter().enumerate() {
                    cotangents.push(if j == k {
                        u[0].clone()
                    } else {
                        Tensor::zeros(other.dims(), other.dtype(), &other.device())
                            .map_err(TraceError::from)?
                    });
                }
                Ok(flat_vjp(at, from_ref(x), &cotangents)?.1)
            };
            let rows = flat_vmap(row, &[Some(0)], &[0])(&[basis(out.numel(), out)?])?;
            let mut dims = out.dims().to_vec();
            dims.extend_from_slice(x.dims());
            jacobians.push(rows[0].reshape(&dims).map_err(TraceError::from)?);
        }
        Ok(jacobians)
    }
}
