use std::slice::from_ref;

use super::error::{TraceError, TraceResult};
use super::flatten::rebuild;
use super::forward::flat_jvp;
use super::grad::flat_vjp;
use super::vmap::flat_vmap;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{self, Tree};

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

/// Function giving the Jacobian of `f` with respect to every leaf of its first argument,
/// which must be floating point, by forward mode: one Jacobian-vector product per input
/// element, batched with [`vmap`](super::vmap). The second argument is not
/// differentiated.
///
/// The result holds one tree shaped like the first argument per leaf of the output;
/// each of its leaves is shaped as that output leaf's dimensions followed by its own.
pub fn jacfwd<P: Tree, A: Tree, O: Tree, E: From<TraceError>>(
    f: impl Fn(&P, &A) -> Result<O, E>,
) -> impl Fn(&P, &A) -> Result<Vec<P>, E> {
    move |params, args| {
        jacobians(&f, params, args, |g, argnum, inputs| {
            flat_jacfwd(g, argnum)(inputs)
        })
    }
}

/// Like [`jacfwd`] by reverse mode: one vector-Jacobian product per output element,
/// batched with [`vmap`](super::vmap); cheaper when outputs are smaller than the input.
pub fn jacrev<P: Tree, A: Tree, O: Tree, E: From<TraceError>>(
    f: impl Fn(&P, &A) -> Result<O, E>,
) -> impl Fn(&P, &A) -> Result<Vec<P>, E> {
    move |params, args| {
        jacobians(&f, params, args, |g, argnum, inputs| {
            flat_jacrev(g, argnum)(inputs)
        })
    }
}

type FlatFn<'a, E> = dyn Fn(&[Tensor]) -> Result<Vec<Tensor>, E> + 'a;

/// The Jacobians of `f` at `params` and `args` with respect to each leaf of `params`,
/// from `jacobian`, which gives those of a flat function with respect to one input.
fn jacobians<P: Tree, A: Tree, O: Tree, E: From<TraceError>>(
    f: &impl Fn(&P, &A) -> Result<O, E>,
    params: &P,
    args: &A,
    jacobian: impl Fn(&FlatFn<'_, E>, usize, &[Tensor]) -> Result<Vec<Tensor>, E>,
) -> Result<Vec<P>, E> {
    let mut inputs = tree::leaves(params);
    let n = inputs.len();
    inputs.extend(tree::leaves(args));
    let flat = |v: &[Tensor]| -> Result<Vec<Tensor>, E> {
        let out = f(&rebuild(params, &v[..n])?, &rebuild(args, &v[n..])?)?;
        Ok(tree::leaves(&out))
    };
    let columns = (0..n)
        .map(|argnum| jacobian(&flat, argnum, &inputs))
        .collect::<Result<Vec<_>, E>>()?;
    let outputs = match columns.first() {
        Some(column) => column.len(),
        None => flat(&inputs)?.len(),
    };
    (0..outputs)
        .map(|k| {
            let row = columns.iter().map(|c| c[k].clone()).collect::<Vec<_>>();
            Ok(rebuild(params, &row)?)
        })
        .collect()
}

/// [`jacfwd`] over a flat list: the Jacobian of every output with respect to input
/// `argnum`.
fn flat_jacfwd<E: From<TraceError>>(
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

/// [`jacrev`] over a flat list.
fn flat_jacrev<E: From<TraceError>>(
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
