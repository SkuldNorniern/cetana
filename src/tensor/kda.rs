use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::device::Device;
use crate::trace::forbid;

const OP: &str = "kda";

/// Steps between the states the backward pass keeps; it recomputes the rest one chunk at a
/// time.
pub(crate) const CHUNK: usize = 64;

fn invalid() -> TensorError {
    TensorError::Numina(NuminaError::InvalidOperand { op: OP })
}

/// Extents of one call: `tokens` counts every token of the batch, `spans` holds the
/// `seqs + 1` token offsets where each sequence starts and the last one ends.
#[derive(Debug, Clone)]
pub(crate) struct Extent {
    pub tokens: usize,
    pub heads: usize,
    pub k: usize,
    pub v: usize,
    pub spans: Vec<usize>,
}

impl Extent {
    pub(crate) fn seqs(&self) -> usize {
        self.spans.len() - 1
    }

    fn state_len(&self) -> usize {
        self.seqs() * self.heads * self.k * self.v
    }

    fn state_dims(&self) -> [usize; 4] {
        [self.seqs(), self.heads, self.k, self.v]
    }
}

/// `f32`, or `f64` for `f64` inputs.
pub(crate) fn state_dtype(dtype: DType) -> DType {
    if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

fn extent(
    x: [&Tensor; 5],
    state: Option<&Tensor>,
    cu_seqlens: Option<&Tensor>,
) -> TensorResult<Extent> {
    let [q, k, v, g, beta] = x;
    let &[batch, time, heads, kd] = q.dims() else {
        return Err(invalid());
    };
    let vd = v.dims().get(3).copied().unwrap_or(0);
    if k.dims() != q.dims()
        || g.dims() != q.dims()
        || v.dims() != [batch, time, heads, vd]
        || beta.dims() != [batch, time, heads]
    {
        return Err(invalid());
    }
    for other in [k, v, g, beta] {
        q.same_device(other)?;
        q.same_dtype(OP, other)?;
    }
    if !matches!(q.dtype(), DType::F32 | DType::BF16 | DType::F64) {
        return Err(TensorError::UnsupportedOnDevice {
            op: OP,
            dtype: q.dtype(),
        });
    }
    let tokens = batch * time;
    let spans = match cu_seqlens {
        Some(cu) => seq_spans(cu, batch, tokens)?,
        None => (0..=batch).map(|b| b * time).collect(),
    };
    let e = Extent {
        tokens,
        heads,
        k: kd,
        v: vd,
        spans,
    };
    if let Some(state) = state {
        if state.dims() != e.state_dims() {
            return Err(invalid());
        }
        q.same_device(state)?;
        expect(state, state_dtype(q.dtype()))?;
    }
    Ok(e)
}

fn expect(t: &Tensor, dtype: DType) -> TensorResult<()> {
    if t.dtype() == dtype {
        Ok(())
    } else {
        Err(TensorError::DTypeMismatch {
            op: OP,
            left: dtype,
            right: t.dtype(),
        })
    }
}

fn seq_spans(cu: &Tensor, batch: usize, tokens: usize) -> TensorResult<Vec<usize>> {
    if cu.dtype() != DType::I32 {
        return Err(TensorError::IndexDType {
            op: OP,
            dtype: cu.dtype(),
        });
    }
    if batch != 1 || cu.dims().len() != 1 || cu.numel() < 2 {
        return Err(invalid());
    }
    let values = cu.to_vec::<i32>()?;
    let last = values.len() - 1;
    let mut spans = Vec::with_capacity(values.len());
    let mut prev = 0;
    for (index, &value) in values.iter().enumerate() {
        let at = usize::try_from(value).ok().filter(|&at| {
            at >= prev && at <= tokens && (index > 0 || at == 0) && (index < last || at == tokens)
        });
        let Some(at) = at else {
            return Err(TensorError::SeqLens {
                index,
                value: i64::from(value),
                tokens,
            });
        };
        spans.push(at);
        prev = at;
    }
    Ok(spans)
}

fn scale_of(e: &Extent, scale: Option<f64>) -> f64 {
    scale.unwrap_or(1.0 / (e.k as f64).sqrt())
}

fn host(t: &Tensor) -> TensorResult<Vec<f64>> {
    t.to_dtype(DType::F64)?.to_vec::<f64>()
}

fn tensor(data: Vec<f64>, dims: &[usize], dtype: DType) -> TensorResult<Tensor> {
    Tensor::from_vec(data, dims, &Device::cpu())?.to_dtype(dtype)
}

/// Kimi delta attention, the gated delta rule with a decay per key channel, over packed
/// sequences; see [`kda`](crate::autodiff::functional::kda). Gives the output and the
/// final state.
pub(crate) fn kda(
    x: [&Tensor; 5],
    state: Option<&Tensor>,
    cu_seqlens: Option<&Tensor>,
    scale: Option<f64>,
) -> TensorResult<(Tensor, Tensor)> {
    forbid(OP)?;
    let e = extent(x, state, cu_seqlens)?;
    let scale = scale_of(&e, scale);
    let [q, _, v, ..] = x;
    let dtype = q.dtype();
    #[cfg(feature = "gpu")]
    if q.on_gpu() {
        return Err(TensorError::UnsupportedOnDevice { op: OP, dtype });
    }
    let inputs = Host::read(x)?;
    let h0 = state.map(host).transpose()?;
    let (o, ht) = inputs.forward(&e, h0.as_deref(), scale);
    Ok((
        tensor(o, v.dims(), dtype)?,
        tensor(ht, &e.state_dims(), state_dtype(dtype))?,
    ))
}

/// Gradients of [`kda`] for the inputs and the initial state, given the gradient of the
/// output and, when it has one, of the final state.
pub(crate) fn kda_backward(
    x: [&Tensor; 5],
    state: Option<&Tensor>,
    cu_seqlens: Option<&Tensor>,
    scale: Option<f64>,
    (dout, dstate): (&Tensor, Option<&Tensor>),
) -> TensorResult<([Tensor; 5], Option<Tensor>)> {
    forbid(OP)?;
    let e = extent(x, state, cu_seqlens)?;
    let scale = scale_of(&e, scale);
    let [q, _, v, _, beta] = x;
    let dtype = q.dtype();
    if dout.dims() != v.dims() || dstate.is_some_and(|d| d.dims() != e.state_dims()) {
        return Err(invalid());
    }
    q.same_device(dout)?;
    expect(dout, dtype)?;
    if let Some(dstate) = dstate {
        q.same_device(dstate)?;
        expect(dstate, state_dtype(dtype))?;
    }
    #[cfg(feature = "gpu")]
    if q.on_gpu() {
        return Err(TensorError::UnsupportedOnDevice { op: OP, dtype });
    }
    let inputs = Host::read(x)?;
    let h0 = state.map(host).transpose()?;
    let dht = dstate.map(host).transpose()?;
    let g = inputs.backward(&e, h0.as_deref(), scale, &host(dout)?, dht.as_deref());
    let dh0 = match state {
        Some(_) => Some(tensor(g.dh0, &e.state_dims(), state_dtype(dtype))?),
        None => None,
    };
    let [dq, dk, dv, dg, db] = [g.dq, g.dk, g.dv, g.dg, g.dbeta];
    Ok((
        [
            tensor(dq, q.dims(), dtype)?,
            tensor(dk, q.dims(), dtype)?,
            tensor(dv, v.dims(), dtype)?,
            tensor(dg, q.dims(), dtype)?,
            tensor(db, beta.dims(), dtype)?,
        ],
        dh0,
    ))
}

/// The inputs in `f64` on the host, for the reference recurrence.
struct Host {
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    g: Vec<f64>,
    beta: Vec<f64>,
}

struct HostGrads {
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
    dg: Vec<f64>,
    dbeta: Vec<f64>,
    dh0: Vec<f64>,
}

impl Host {
    fn read([q, k, v, g, beta]: [&Tensor; 5]) -> TensorResult<Host> {
        Ok(Host {
            q: host(q)?,
            k: host(k)?,
            v: host(v)?,
            g: host(g)?,
            beta: host(beta)?,
        })
    }

    /// Decays the `[k, v]` state `s` by token `t` of head `h` and applies its delta update.
    /// Gives the residual `u = v - s^T k` the update used.
    fn step(&self, e: &Extent, t: usize, h: usize, s: &mut [f64]) -> Vec<f64> {
        let (kd, vd) = (e.k, e.v);
        let tk = (t * e.heads + h) * kd;
        let tv = (t * e.heads + h) * vd;
        for r in 0..kd {
            let a = self.g[tk + r].exp();
            s[r * vd..][..vd].iter_mut().for_each(|x| *x *= a);
        }
        let beta = self.beta[t * e.heads + h];
        let mut u = self.v[tv..][..vd].to_vec();
        for r in 0..kd {
            for c in 0..vd {
                u[c] -= s[r * vd + c] * self.k[tk + r];
            }
        }
        for r in 0..kd {
            let kb = beta * self.k[tk + r];
            for c in 0..vd {
                s[r * vd + c] += kb * u[c];
            }
        }
        u
    }

    fn forward(&self, e: &Extent, h0: Option<&[f64]>, scale: f64) -> (Vec<f64>, Vec<f64>) {
        let (kd, vd) = (e.k, e.v);
        let mut o = vec![0.0; e.tokens * e.heads * vd];
        let mut ht = h0.map_or_else(|| vec![0.0; e.state_len()], <[f64]>::to_vec);
        for n in 0..e.seqs() {
            for h in 0..e.heads {
                let s = &mut ht[(n * e.heads + h) * kd * vd..][..kd * vd];
                for t in e.spans[n]..e.spans[n + 1] {
                    self.step(e, t, h, s);
                    let tk = (t * e.heads + h) * kd;
                    let out = &mut o[(t * e.heads + h) * vd..][..vd];
                    for r in 0..kd {
                        let qr = scale * self.q[tk + r];
                        for c in 0..vd {
                            out[c] += qr * s[r * vd + c];
                        }
                    }
                }
            }
        }
        (o, ht)
    }

    fn backward(
        &self,
        e: &Extent,
        h0: Option<&[f64]>,
        scale: f64,
        dout: &[f64],
        dht: Option<&[f64]>,
    ) -> HostGrads {
        let (kd, vd) = (e.k, e.v);
        let qlen = e.tokens * e.heads * kd;
        let mut grads = HostGrads {
            dq: vec![0.0; qlen],
            dk: vec![0.0; qlen],
            dv: vec![0.0; e.tokens * e.heads * vd],
            dg: vec![0.0; qlen],
            dbeta: vec![0.0; e.tokens * e.heads],
            dh0: dht.map_or_else(|| vec![0.0; e.state_len()], <[f64]>::to_vec),
        };
        let kv = kd * vd;
        for n in 0..e.seqs() {
            let (start, end) = (e.spans[n], e.spans[n + 1]);
            let chunks = (end - start).div_ceil(CHUNK);
            for h in 0..e.heads {
                let at = (n * e.heads + h) * kv;
                let mut s = h0.map_or_else(|| vec![0.0; kv], |h0| h0[at..][..kv].to_vec());
                let mut kept = Vec::with_capacity(chunks * kv);
                for c in 0..chunks {
                    kept.extend_from_slice(&s);
                    for t in start + c * CHUNK..end.min(start + (c + 1) * CHUNK) {
                        self.step(e, t, h, &mut s);
                    }
                }
                let mut ds = grads.dh0[at..][..kv].to_vec();
                let mut states = Vec::with_capacity(CHUNK * kv);
                for c in (0..chunks).rev() {
                    let mut s = kept[c * kv..][..kv].to_vec();
                    let first = start + c * CHUNK;
                    let last = end.min(first + CHUNK);
                    states.clear();
                    for t in first..last {
                        states.extend_from_slice(&s);
                        self.step(e, t, h, &mut s);
                    }
                    for t in (first..last).rev() {
                        let prev = &states[(t - first) * kv..][..kv];
                        self.step_back(e, (t, h), prev, scale, dout, &mut ds, &mut grads);
                    }
                }
                grads.dh0[at..][..kv].copy_from_slice(&ds);
            }
        }
        grads
    }

    /// Takes the gradient `ds` of the state after token `t` of head `h` to the state
    /// before it, `prev`, writing the token's input gradients.
    #[allow(clippy::too_many_arguments)]
    fn step_back(
        &self,
        e: &Extent,
        (t, h): (usize, usize),
        prev: &[f64],
        scale: f64,
        dout: &[f64],
        ds: &mut [f64],
        grads: &mut HostGrads,
    ) {
        let (kd, vd) = (e.k, e.v);
        let tk = (t * e.heads + h) * kd;
        let tv = (t * e.heads + h) * vd;
        let mut a = prev.to_vec();
        let u = self.step(e, t, h, &mut a);
        let beta = self.beta[t * e.heads + h];
        for r in 0..kd {
            let decay = self.g[tk + r].exp();
            a[r * vd..][..vd]
                .iter_mut()
                .zip(&prev[r * vd..][..vd])
                .for_each(|(x, p)| *x = decay * p);
        }
        let k = &self.k[tk..][..kd];
        let q = &self.q[tk..][..kd];
        let dov = &dout[tv..][..vd];
        let mut kdot = vec![0.0; vd];
        for r in 0..kd {
            let mut dq = 0.0;
            for c in 0..vd {
                let st = a[r * vd + c] + beta * k[r] * u[c];
                dq += st * dov[c];
                ds[r * vd + c] += scale * q[r] * dov[c];
                kdot[c] += ds[r * vd + c] * k[r];
            }
            grads.dq[tk + r] = scale * dq;
        }
        let du: Vec<f64> = kdot.iter().map(|x| beta * x).collect();
        grads.dv[tv..][..vd].copy_from_slice(&du);
        grads.dbeta[t * e.heads + h] = u.iter().zip(&kdot).map(|(u, x)| u * x).sum();
        for r in 0..kd {
            let (mut dk, mut dg) = (0.0, 0.0);
            let decay = self.g[tk + r].exp();
            for c in 0..vd {
                let i = r * vd + c;
                dk += beta * ds[i] * u[c] - a[i] * du[c];
                let da = ds[i] - k[r] * du[c];
                dg += da * a[i];
                ds[i] = decay * da;
            }
            grads.dk[tk + r] = dk;
            grads.dg[tk + r] = dg;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_seqlens_are_rejected() {
        let cpu = Device::cpu();
        let x: Vec<Tensor> = [[1, 6, 1, 2], [1, 6, 1, 2], [1, 6, 1, 2], [1, 6, 1, 2]]
            .iter()
            .map(|d| Tensor::zeros(d, DType::F32, &cpu).unwrap())
            .chain([Tensor::zeros(&[1, 6, 1], DType::F32, &cpu).unwrap()])
            .collect();
        let refs = [&x[0], &x[1], &x[2], &x[3], &x[4]];
        let run = |cu: &[i32]| {
            let cu = Tensor::from_slice(cu, &[cu.len()], &cpu).unwrap();
            kda(refs, None, Some(&cu), None)
        };
        for (cu, index) in [
            (&[1, 6][..], 0),
            (&[0, 4, 3, 6], 2),
            (&[0, -1, 6], 1),
            (&[0, 3, 5], 2),
            (&[0, 7], 1),
        ] {
            assert!(
                matches!(run(cu), Err(TensorError::SeqLens { index: i, .. }) if i == index),
                "{cu:?}"
            );
        }
        assert!(run(&[0]).is_err());
        assert!(run(&[0, 2, 2, 6]).is_ok());
        let wide = Tensor::from_slice(&[0.0f32, 6.0], &[2], &cpu).unwrap();
        assert!(kda(refs, None, Some(&wide), None).is_err());
    }
}
