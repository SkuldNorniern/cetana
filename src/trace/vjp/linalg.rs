use super::{scalar_like, when};
use crate::device::Device;
use crate::tensor::{Tensor, TensorError, TensorResult};

fn swap_last(t: &Tensor) -> TensorResult<Tensor> {
    t.transpose(t.rank() - 2, t.rank() - 1)
}

fn is_transposed_matrix(b: &Tensor) -> bool {
    b.rank() == 2 && !b.is_contiguous() && b.transpose(0, 1).is_ok_and(|t| t.is_contiguous())
}

fn weight_grad(a: &Tensor, b: &Tensor, g: &Tensor) -> TensorResult<Tensor> {
    let folded = b.rank() == 2 && a.rank() > 2;
    let (rows, grows) = if folded {
        let k = a.dims()[a.rank() - 1];
        let n = g.dims()[g.rank() - 1];
        (
            a.reshape(&[a.numel() / k, k])?,
            g.reshape(&[g.numel() / n, n])?,
        )
    } else {
        (a.clone(), g.clone())
    };
    if is_transposed_matrix(b) && rows.rank() == 2 {
        return swap_last(&grows)?.matmul(&rows)?.transpose(0, 1);
    }
    swap_last(&rows)?.matmul(&grows)
}

/// Gradients of `a.matmul(b)` with respect to both operands.
pub(super) fn matmul_vjp(
    a: &Tensor,
    b: &Tensor,
    g: &Tensor,
    need: [bool; 2],
) -> TensorResult<Vec<Option<Tensor>>> {
    Ok(vec![
        when(need[0], || g.matmul(&swap_last(b)?))?,
        when(need[1], || weight_grad(a, b, g))?,
    ])
}

fn last(t: &Tensor) -> usize {
    t.rank() - 1
}

/// `[n, n]` identity in the dtype and on the device of `like`.
fn eye(n: usize, like: &Tensor) -> TensorResult<Tensor> {
    let values: Vec<f64> = (0..n * n)
        .map(|i| if i / n == i % n { 1.0 } else { 0.0 })
        .collect();
    Tensor::from_vec(values, &[n, n], &Device::cpu())?
        .to_dtype(like.dtype())?
        .to(&like.device())
}

/// Diagonal of each matrix in the last two axes.
pub(crate) fn diagonal(m: &Tensor) -> TensorResult<Tensor> {
    let n = m.dims()[last(m)];
    m.mul(&eye(n, m)?)?.sum(&[last(m)], false)
}

/// Diagonal matrices from vectors in the last axis.
pub(crate) fn diag_embed(v: &Tensor) -> TensorResult<Tensor> {
    let n = v.dims()[last(v)];
    v.unsqueeze(v.rank())?.mul(&eye(n, v)?)
}

pub(crate) fn symmetric(x: &Tensor) -> TensorResult<Tensor> {
    x.add(&swap_last(x)?)?.mul_scalar(0.5)
}

/// `1 / (d_j - d_i)` off the diagonal and zero on it, from vectors `d` in the last axis.
pub(crate) fn gaps(d: &Tensor) -> TensorResult<Tensor> {
    let n = d.dims()[last(d)];
    let id = eye(n, d)?;
    let diff = d.unsqueeze(d.rank() - 1)?.sub(&d.unsqueeze(d.rank())?)?;
    let off = id.neg()?.add_scalar(1.0)?;
    scalar_like(d, 1.0)?.div(&diff.add(&id)?)?.mul(&off)
}

fn zeros_like(t: &Tensor) -> TensorResult<Tensor> {
    Tensor::zeros(t.dims(), t.dtype(), &t.device())
}

/// Gradient of `cholesky(a) = l`: the symmetric part of `l^-T phi(l^T g) l^-1`, with
/// `phi` the lower triangle with its diagonal halved.
pub(super) fn cholesky_vjp(l: &Tensor, g: &Tensor) -> TensorResult<Tensor> {
    let p = swap_last(l)?.matmul(g)?;
    let p = p
        .tril(0)?
        .sub(&diag_embed(&diagonal(&p)?)?.mul_scalar(0.5)?)?;
    let x = l.triangular_solve(&p, true, true, false)?;
    let s = swap_last(&l.triangular_solve(&swap_last(&x)?, true, true, false)?)?;
    symmetric(&s)
}

/// Gradients of `x = op(a)^-1 b`.
pub(super) fn triangular_solve_vjp(
    a: &Tensor,
    x: &Tensor,
    g: &Tensor,
    [lower, transpose, unit]: [bool; 3],
    need: [bool; 2],
) -> TensorResult<Vec<Option<Tensor>>> {
    let gb = a.triangular_solve(g, lower, !transpose, unit)?;
    let ga = when(need[0], || {
        let full = if transpose {
            x.matmul(&swap_last(&gb)?)?
        } else {
            gb.matmul(&swap_last(x)?)?
        };
        let edge = isize::from(unit);
        let part = if lower {
            full.tril(-edge)?
        } else {
            full.triu(edge)?
        };
        part.neg()
    })?;
    Ok(vec![ga, need[1].then_some(gb)])
}

/// Gradients of `x = a^-1 b`.
pub(super) fn solve_vjp(
    a: &Tensor,
    x: &Tensor,
    g: &Tensor,
    need: [bool; 2],
) -> TensorResult<Vec<Option<Tensor>>> {
    let gb = swap_last(a)?.solve(g)?;
    let ga = when(need[0], || gb.matmul(&swap_last(x)?)?.neg())?;
    Ok(vec![ga, need[1].then_some(gb)])
}

/// Gradient of the log absolute determinant: `g a^-T`.
pub(super) fn slogdet_vjp(a: &Tensor, g: &Tensor) -> TensorResult<Tensor> {
    let rank = g.rank();
    let scale = g.unsqueeze(rank)?.unsqueeze(rank + 1)?;
    swap_last(&a.inverse()?)?.mul(&scale)
}

/// Gradient of the reduced QR of a matrix with at least as many rows as columns.
pub(super) fn qr_vjp(
    a: &Tensor,
    q: &Tensor,
    r: &Tensor,
    gq: Option<&Tensor>,
    gr: Option<&Tensor>,
) -> TensorResult<Tensor> {
    let d = a.dims();
    if d[a.rank() - 2] < d[a.rank() - 1] {
        return Err(TensorError::NotDifferentiable {
            op: "qr of a wide matrix",
        });
    }
    let gq = gq.cloned().map_or_else(|| zeros_like(q), Ok)?;
    let gr = gr.cloned().map_or_else(|| zeros_like(r), Ok)?;
    let behind =
        |x: &Tensor| swap_last(&r.triangular_solve(&swap_last(x)?, false, false, false)?);
    let qdq = swap_last(q)?.matmul(&gq)?;
    let rdr = r.matmul(&swap_last(&gr)?)?;
    let skew = qdq
        .sub(&swap_last(&qdq)?)?
        .add(&rdr.sub(&swap_last(&rdr)?)?)?;
    let inner = q.matmul(&gr.add(&behind(&skew.tril(0)?)?)?)?;
    inner.add(&behind(&gq.sub(&q.matmul(&qdq)?)?)?)
}

/// Gradient of `eigh(a) = (w, v)`, symmetric. Repeated eigenvalues make it infinite.
pub(super) fn eigh_vjp(
    w: &Tensor,
    v: &Tensor,
    gw: Option<&Tensor>,
    gv: Option<&Tensor>,
) -> TensorResult<Tensor> {
    let mut inner = match gw {
        Some(gw) => diag_embed(gw)?,
        None => zeros_like(v)?,
    };
    if let Some(gv) = gv {
        inner = inner.add(&gaps(w)?.mul(&swap_last(v)?.matmul(gv)?)?)?;
    }
    symmetric(&v.matmul(&inner)?.matmul(&swap_last(v)?)?)
}

/// Gradient of `svd(a) = (u, s, vh)`. Repeated or zero singular values make it infinite.
pub(super) fn svd_vjp(
    outs: [&Tensor; 3],
    gu: Option<&Tensor>,
    gs: Option<&Tensor>,
    gvh: Option<&Tensor>,
) -> TensorResult<Tensor> {
    let [u, s, vh] = outs;
    let v = swap_last(vh)?;
    let (rank, k) = (s.rank(), s.dims()[last(s)]);
    let (cols, rows) = (s.unsqueeze(rank - 1)?, s.unsqueeze(rank)?);
    let f = gaps(&s.mul(s)?)?;
    let mut inner = match gs {
        Some(gs) => diag_embed(gs)?,
        None => Tensor::zeros(&[k, k], s.dtype(), &s.device())?,
    };
    let mut outer: Option<Tensor> = None;
    if let Some(gu) = gu {
        let utg = swap_last(u)?.matmul(gu)?;
        let j = f.mul(&utg.sub(&swap_last(&utg)?)?)?;
        inner = inner.add(&j.mul(&cols)?)?;
        let rest = gu.sub(&u.matmul(&utg)?)?.div(&cols)?.matmul(vh)?;
        outer = Some(rest);
    }
    if let Some(gvh) = gvh {
        let gv = swap_last(gvh)?;
        let vtg = vh.matmul(&gv)?;
        let kk = f.mul(&vtg.sub(&swap_last(&vtg)?)?)?;
        inner = inner.add(&kk.mul(&rows)?)?;
        let rest = gv.sub(&v.matmul(&vtg)?)?;
        let term = u.matmul(&swap_last(&rest)?.div(&rows)?)?;
        outer = Some(match outer {
            Some(o) => o.add(&term)?,
            None => term,
        });
    }
    let core = u.matmul(&inner)?.matmul(vh)?;
    match outer {
        Some(o) => core.add(&o),
        None => Ok(core),
    }
}
