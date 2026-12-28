use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
use crate::device::Device;
#[cfg(feature = "gpu")]
use crate::device::{DeviceBuffer, DeviceError};
#[cfg(feature = "gpu")]
use crate::kernels::{KDA_MAX_DIM, KdaShape};
use crate::trace::{Op, forbid, pair, record_many};

mod chunked;

const OP: &str = "kda";

/// Steps between the states the backward pass keeps; it recomputes the rest one chunk at a
/// time.
pub(crate) const CHUNK: usize = 64;

/// The shortest sequence that makes a call run in chunks.
const CHUNKED_FROM: usize = CHUNK;

fn invalid() -> TensorError {
    TensorError::Numina(NuminaError::InvalidOperand { op: OP })
}

/// The recorded form of a [`kda`] call: its scale, whether an initial state follows the
/// five inputs, and the sequence offsets, held on the host.
#[derive(Debug, Clone)]
pub(crate) struct KdaSpec {
    pub scale: Option<f64>,
    pub state: bool,
    pub cu_seqlens: Option<Tensor>,
}

type Split<'a> = ([&'a Tensor; 5], Option<&'a Tensor>, &'a [&'a Tensor]);

impl KdaSpec {
    /// The five inputs, the initial state and the inputs after them.
    fn split<'a>(&self, ins: &'a [&'a Tensor]) -> TensorResult<Split<'a>> {
        let fixed = 5 + usize::from(self.state);
        let (&[q, k, v, g, beta], rest) = ins.split_at_checked(5).ok_or(invalid())? else {
            return Err(invalid());
        };
        let state = self.state.then(|| rest.first().copied()).flatten();
        if self.state && state.is_none() {
            return Err(invalid());
        }
        Ok(([q, k, v, g, beta], state, &ins[fixed.min(ins.len())..]))
    }
}

/// [`kda`] over `ins`, the five inputs and the initial state when `spec` has one,
/// recorded as one node whose launches a jitted step replays.
pub(crate) fn kda_recorded(ins: &[&Tensor], spec: &KdaSpec) -> TensorResult<(Tensor, Tensor)> {
    let outs = record_many(
        || Op::Kda(spec.clone()),
        ins,
        || {
            let (x, state, _) = spec.split(ins)?;
            let (o, s) = kda(x, state, spec.cu_seqlens.as_ref(), spec.scale)?;
            Ok(vec![o, s])
        },
    )?;
    pair(outs)
}

/// [`kda_backward`] over the inputs of [`kda_recorded`] followed by the output gradient
/// and, with `dstate`, the final state gradient, recorded as one node. Gives the input
/// gradients and, when `spec` has an initial state, its gradient.
pub(crate) fn kda_backward_recorded(
    ins: &[&Tensor],
    spec: &KdaSpec,
    dstate: bool,
) -> TensorResult<Vec<Tensor>> {
    record_many(
        || Op::KdaBackward {
            spec: spec.clone(),
            dstate,
        },
        ins,
        || {
            let (x, state, rest) = spec.split(ins)?;
            let (&dout, ds) = match rest {
                [dout] if !dstate => (dout, None),
                [dout, ds] if dstate => (dout, Some(*ds)),
                _ => return Err(invalid()),
            };
            let (grads, dh0) =
                kda_backward(x, state, spec.cu_seqlens.as_ref(), spec.scale, (dout, ds))?;
            let mut out = grads.to_vec();
            out.extend(dh0);
            Ok(out)
        },
    )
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

    /// Whether a sequence is long enough for the chunked form to pay off; decode-sized
    /// calls keep the token-by-token recurrence.
    pub(crate) fn chunked(&self) -> bool {
        self.spans.windows(2).any(|w| w[1] - w[0] >= CHUNKED_FROM)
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
/// sequences; see [`kda`](crate::nn::functional::kda). Gives the output and the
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
        let shape = device_shape(&e, dtype, scale)?;
        let (x, meta) = (dense_all(x)?, meta(&e, &q.device())?);
        let h0 = state.map(dense).transpose()?;
        let gpu = buffer(&x[0])?.gpu();
        let args = (buffers(&x)?, h0.as_ref().map(buffer).transpose()?);
        let (o, ht) = if e.chunked() {
            gpu.kda_chunked_dev(args.0, args.1, buffer(&meta)?, &shape)?
        } else {
            gpu.kda_dev(args.0, args.1, buffer(&meta)?, &shape)?
        };
        return Ok((wrap(o, v.dims())?, wrap(ht, &e.state_dims())?));
    }
    let inputs = Host::read(x)?;
    let h0 = state.map(host).transpose()?;
    let (o, ht) = if e.chunked() {
        inputs.forward_chunked(&e, h0.as_deref(), scale)
    } else {
        inputs.forward(&e, h0.as_deref(), scale)
    };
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
        return device_backward(x, state, &e, scale, (dout, dstate));
    }
    let inputs = Host::read(x)?;
    let h0 = state.map(host).transpose()?;
    let dht = dstate.map(host).transpose()?;
    let dout = host(dout)?;
    let g = if e.chunked() {
        inputs.backward_chunked(&e, h0.as_deref(), scale, &dout, dht.as_deref())
    } else {
        inputs.backward(&e, h0.as_deref(), scale, &dout, dht.as_deref())
    };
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

#[cfg(feature = "gpu")]
fn device_shape(e: &Extent, dtype: DType, scale: f64) -> TensorResult<KdaShape> {
    if !matches!(dtype, DType::F32 | DType::BF16) || e.k > KDA_MAX_DIM {
        return Err(TensorError::UnsupportedOnDevice { op: OP, dtype });
    }
    let chunks = (0..e.seqs())
        .map(|n| (e.spans[n + 1] - e.spans[n]).div_ceil(CHUNK))
        .sum();
    Ok(KdaShape {
        tokens: e.tokens,
        heads: e.heads,
        seqs: e.seqs(),
        chunks,
        k: e.k,
        v: e.v,
        scale: scale as f32,
    })
}

/// The sequence offsets, the index of each sequence's first chunk, then each chunk's first
/// token and each chunk's length, as `I32` on `device`.
#[cfg(feature = "gpu")]
fn meta(e: &Extent, device: &Device) -> TensorResult<Tensor> {
    let mut words = e.spans.clone();
    let mut chunks = Vec::new();
    for n in 0..e.seqs() {
        words.push(chunks.len());
        let end = e.spans[n + 1];
        chunks.extend(
            (e.spans[n]..end)
                .step_by(CHUNK)
                .map(|t| (t, CHUNK.min(end - t))),
        );
    }
    words.extend(chunks.iter().map(|c| c.0));
    words.extend(chunks.iter().map(|c| c.1));
    let words = words
        .into_iter()
        .map(i32::try_from)
        .collect::<Result<Vec<i32>, _>>()
        .map_err(|_| DeviceError::SizeOverflow { op: OP })?;
    let len = words.len();
    Tensor::from_vec(words, &[len], device)
}

#[cfg(feature = "gpu")]
fn dense_all(x: [&Tensor; 5]) -> TensorResult<[Tensor; 5]> {
    let [q, k, v, g, b] = x;
    Ok([dense(q)?, dense(k)?, dense(v)?, dense(g)?, dense(b)?])
}

#[cfg(feature = "gpu")]
fn buffers(x: &[Tensor; 5]) -> TensorResult<[&DeviceBuffer; 5]> {
    let [q, k, v, g, b] = x;
    Ok([buffer(q)?, buffer(k)?, buffer(v)?, buffer(g)?, buffer(b)?])
}

#[cfg(feature = "gpu")]
fn device_backward(
    x: [&Tensor; 5],
    state: Option<&Tensor>,
    e: &Extent,
    scale: f64,
    (dout, dstate): (&Tensor, Option<&Tensor>),
) -> TensorResult<([Tensor; 5], Option<Tensor>)> {
    let [q, _, v, _, beta] = x;
    let dtype = q.dtype();
    let shape = device_shape(e, dtype, scale)?;
    let (x, meta) = (dense_all(x)?, meta(e, &q.device())?);
    let h0 = state.map(dense).transpose()?;
    let dout = dense(dout)?;
    let dht = dstate.map(dense).transpose()?;
    if e.chunked() {
        let (grads, dh0) = buffer(&x[0])?.gpu().kda_chunked_backward_dev(
            buffers(&x)?,
            h0.as_ref().map(buffer).transpose()?,
            buffer(&meta)?,
            (buffer(&dout)?, dht.as_ref().map(buffer).transpose()?),
            &shape,
        )?;
        let [dq, dk, dv, dg, db] = grads;
        let dh0 = match state {
            Some(_) => Some(wrap(dh0, &e.state_dims())?),
            None => None,
        };
        return Ok((
            [
                wrap(dq, q.dims())?,
                wrap(dk, q.dims())?,
                wrap(dv, v.dims())?,
                wrap(dg, q.dims())?,
                wrap(db, beta.dims())?,
            ],
            dh0,
        ));
    }
    let (dv, part, dh0, blocks) = buffer(&x[0])?.gpu().kda_backward_dev(
        buffers(&x)?,
        h0.as_ref().map(buffer).transpose()?,
        buffer(&meta)?,
        (buffer(&dout)?, dht.as_ref().map(buffer).transpose()?),
        &shape,
    )?;
    let rows = e.tokens * e.heads;
    let sums = wrap(part, &[blocks, rows, 3 * e.k + 1])?.sum(&[0], false)?;
    let pick = |at: usize, len: usize, dims: &[usize]| {
        sums.narrow(at, len, 1)?
            .contiguous()?
            .reshape(dims)?
            .to_dtype(dtype)
    };
    let dh0 = match state {
        Some(_) => Some(wrap(dh0, &e.state_dims())?),
        None => None,
    };
    Ok((
        [
            pick(0, e.k, q.dims())?,
            pick(e.k, e.k, q.dims())?,
            wrap(dv, v.dims())?,
            pick(2 * e.k, e.k, q.dims())?,
            pick(3 * e.k, 1, beta.dims())?,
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
    #[cfg(feature = "gpu")]
    use crate::autodiff::check::{gpu, values};

    #[cfg(feature = "gpu")]
    fn close(want: &Tensor, got: &Tensor, tol: f64, what: &str) {
        let read = |t: &Tensor| host(&t.to(&Device::cpu()).unwrap()).unwrap();
        let (a, b) = (read(want), read(got));
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(
                (x - y).abs() <= tol * (1.0 + x.abs()),
                "{what} {i}: {x} {y}"
            );
        }
    }

    #[cfg(feature = "gpu")]
    fn compare(
        [time, heads, k, v]: [usize; 4],
        cu: Option<&[i32]>,
        with_state: bool,
        dtype: DType,
    ) {
        let Some(device) = gpu() else { return };
        let cpu = Device::cpu();
        let seqs = cu.map_or(2, |cu| cu.len() - 1);
        let batch = if cu.is_some() { 1 } else { 2 };
        let make = |dims: &[usize], seed, low: f64, high: f64, dtype| {
            let n = dims.iter().product();
            Tensor::from_vec(values(n, seed, low, high), dims, &cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        let kr = 1.0 / (k as f64).sqrt();
        let qd = [batch, time, heads, k];
        let vd = [batch, time, heads, v];
        let sd = [seqs, heads, k, v];
        let x = [
            make(&qd, 1, -1.0, 1.0, dtype),
            make(&qd, 2, -kr, kr, dtype),
            make(&vd, 3, -1.0, 1.0, dtype),
            make(&qd, 4, -0.3, -0.01, dtype),
            make(&[batch, time, heads], 5, 0.2, 1.8, dtype),
        ];
        let h0 = with_state.then(|| make(&sd, 6, -1.0, 1.0, DType::F32));
        let dout = make(&vd, 7, -1.0, 1.0, dtype);
        let dht = with_state.then(|| make(&sd, 8, -1.0, 1.0, DType::F32));
        let cu = cu.map(|cu| Tensor::from_slice(cu, &[cu.len()], &cpu).unwrap());
        let run = |on: &Device| {
            let x: Vec<Tensor> = x.iter().map(|t| t.to(on).unwrap()).collect();
            let x = [&x[0], &x[1], &x[2], &x[3], &x[4]];
            let h0 = h0.as_ref().map(|t| t.to(on).unwrap());
            let dout = dout.to(on).unwrap();
            let dht = dht.as_ref().map(|t| t.to(on).unwrap());
            let (o, ht) = kda(x, h0.as_ref(), cu.as_ref(), None).unwrap();
            let (grads, dh0) =
                kda_backward(x, h0.as_ref(), cu.as_ref(), None, (&dout, dht.as_ref())).unwrap();
            (o, ht, grads, dh0)
        };
        let (want, got) = (run(&cpu), run(&device));
        let tol = if dtype == DType::BF16 { 3e-2 } else { 1e-4 };
        close(&want.0, &got.0, tol, "o");
        close(&want.1, &got.1, 1e-4, "final state");
        for (name, (a, b)) in ["dq", "dk", "dv", "dg", "dbeta"]
            .iter()
            .zip(want.2.iter().zip(&got.2))
        {
            assert_eq!(a.dtype(), b.dtype());
            close(a, b, tol, name);
        }
        assert_eq!(want.3.is_some(), got.3.is_some());
        if let (Some(a), Some(b)) = (&want.3, &got.3) {
            close(a, b, 1e-4, "dh0");
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn device_kda_matches_the_host_reference() {
        compare(
            [150, 2, 128, 128],
            Some(&[0, 3, 3, 70, 150]),
            true,
            DType::F32,
        );
        compare([70, 2, 64, 48], None, false, DType::F32);
        compare([40, 1, 20, 70], Some(&[0, 40]), true, DType::F32);
        compare([66, 1, 97, 9], None, true, DType::F32);
        compare([90, 2, 64, 64], Some(&[0, 20, 90]), true, DType::BF16);
    }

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
