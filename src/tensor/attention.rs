use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
#[cfg(feature = "gpu")]
use crate::kernels::{AttentionShape, AttentionView, MAX_HEAD_DIM};
use crate::trace::{Op, pair, record_many, triple};

const MASKED: f64 = -1e30;

fn invalid(op: &'static str) -> TensorError {
    TensorError::Numina(NuminaError::InvalidOperand { op })
}

/// Extents of attention over `[batch, heads, time, dim]` operands.
#[derive(Debug, Clone, Copy)]
struct Extent {
    batch: usize,
    heads: usize,
    tq: usize,
    tk: usize,
    dim: usize,
}

fn extent(op: &'static str, q: &Tensor, k: &Tensor, v: &Tensor) -> TensorResult<Extent> {
    let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
    if qd.len() != 4
        || kd.len() != 4
        || vd != kd
        || qd[0] != kd[0]
        || qd[1] != kd[1]
        || qd[3] != kd[3]
    {
        return Err(invalid(op));
    }
    q.same_device(k)?;
    q.same_device(v)?;
    q.same_dtype(op, k)?;
    q.same_dtype(op, v)?;
    Ok(Extent {
        batch: qd[0],
        heads: qd[1],
        tq: qd[2],
        tk: kd[2],
        dim: qd[3],
    })
}

fn check_mask(
    op: &'static str,
    q: &Tensor,
    mask: Option<&Tensor>,
    e: Extent,
    causal: bool,
) -> TensorResult<()> {
    if causal && e.tk < e.tq {
        return Err(invalid(op));
    }
    if let Some(mask) = mask {
        if mask.dims() != [e.tq, e.tk] {
            return Err(invalid(op));
        }
        q.same_device(mask)?;
        q.same_dtype(op, mask)?;
    }
    Ok(())
}

/// Attention scores `q k^T * scale` with the mask added and future keys filled.
fn scores(
    q: &Tensor,
    k: &Tensor,
    mask: Option<&Tensor>,
    causal: bool,
    scale: f64,
    e: Extent,
) -> TensorResult<Tensor> {
    let mut s = q.matmul(&k.transpose(2, 3)?)?.mul_scalar(scale)?;
    if let Some(mask) = mask {
        s = s.add(mask)?;
    }
    if causal {
        let future =
            Tensor::triangle_mask(e.tq, e.tk, (e.tk - e.tq) as isize + 1, false, &q.device())?;
        s = future.masked_fill(&s, MASKED)?;
    }
    Ok(s)
}

impl Tensor {
    /// Scaled dot-product attention of `self`, the queries, over `k` and `v`, all shaped
    /// `[batch, heads, time, dim]`. `causal` lets query `i` see keys up to `i + tk - tq`;
    /// `mask`, shaped `[tq, tk]`, is added to the scores. Gives the output and each row's
    /// log-sum-exp in `f32`, which [`attention_backward`](Tensor::attention_backward)
    /// reads. Scores are never stored whole on a device.
    pub fn attention(
        &self,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        causal: bool,
        scale: f64,
    ) -> TensorResult<(Tensor, Tensor)> {
        let mut inputs = vec![self, k, v];
        inputs.extend(mask);
        let outs = record_many(
            || Op::Attention { causal, scale },
            &inputs,
            || {
                let (out, lse) = self.attention_run(k, v, mask, causal, scale)?;
                Ok(vec![out, lse])
            },
        )?;
        pair(outs)
    }

    fn attention_run(
        &self,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        causal: bool,
        scale: f64,
    ) -> TensorResult<(Tensor, Tensor)> {
        let e = extent("attention", self, k, v)?;
        check_mask("attention", self, mask, e, causal)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() && device_supported(self.dtype(), e) {
            let (q, k, v) = (strided(self)?, strided(k)?, strided(v)?);
            let mask = mask.map(dense).transpose()?;
            let (qv, kv, vv) = (view(&q)?, view(&k)?, view(&v)?);
            let shape = shape_of(e, causal, scale);
            let mask_buf = mask.as_ref().map(buffer).transpose()?;
            let (out, lse) = qv
                .buf
                .gpu()
                .attention_dev([&qv, &kv, &vv], mask_buf, &shape)?;
            return Ok((
                wrap(out, &[e.batch, e.heads, e.tq, e.dim])?,
                wrap(lse, &[e.batch, e.heads, e.tq])?,
            ));
        }
        let s = scores(self, k, mask, causal, scale, e)?;
        let top = s.max(&[3], true)?;
        let shifted = s.sub(&top)?.exp()?;
        let total = shifted.sum(&[3], true)?;
        let out = shifted.div(&total)?.matmul(v)?;
        let lse = top.add(&total.log()?)?.to_dtype(DType::F32)?;
        Ok((out, lse.reshape(&[e.batch, e.heads, e.tq])?))
    }

    /// Gradients of [`attention`](Tensor::attention) with respect to the queries, keys
    /// and values, given its output `out`, log-sum-exp `lse` and the output gradient
    /// `dout`; the scores are recomputed rather than saved.
    pub fn attention_backward(
        &self,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        saved: [&Tensor; 3],
        causal: bool,
        scale: f64,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let [out, lse, dout] = saved;
        let mut inputs = vec![self, k, v, out, lse, dout];
        inputs.extend(mask);
        let outs = record_many(
            || Op::AttentionBackward { causal, scale },
            &inputs,
            || {
                let (dq, dk, dv) = self.attention_backward_run(k, v, mask, saved, causal, scale)?;
                Ok(vec![dq, dk, dv])
            },
        )?;
        triple(outs)
    }

    fn attention_backward_run(
        &self,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        saved: [&Tensor; 3],
        causal: bool,
        scale: f64,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let [out, lse, dout] = saved;
        let e = extent("attention_backward", self, k, v)?;
        check_mask("attention_backward", self, mask, e, causal)?;
        let rows = [e.batch, e.heads, e.tq];
        if out.dims() != [e.batch, e.heads, e.tq, e.dim]
            || dout.dims() != out.dims()
            || lse.dims() != rows
            || lse.dtype() != DType::F32
        {
            return Err(invalid("attention_backward"));
        }
        self.same_device(out)?;
        self.same_device(lse)?;
        self.same_device(dout)?;
        self.same_dtype("attention_backward", out)?;
        self.same_dtype("attention_backward", dout)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() && device_supported(self.dtype(), e) {
            let (q, k, v) = (strided(self)?, strided(k)?, strided(v)?);
            let mask = mask.map(dense).transpose()?;
            let (out, lse, dout) = (dense(out)?, dense(lse)?, dense(dout)?);
            let (qv, kv, vv) = (view(&q)?, view(&k)?, view(&v)?);
            let shape = shape_of(e, causal, scale);
            let mask_buf = mask.as_ref().map(buffer).transpose()?;
            let (dq, dk, dv) = qv.buf.gpu().attention_backward_dev(
                [&qv, &kv, &vv],
                mask_buf,
                [buffer(&out)?, buffer(&lse)?, buffer(&dout)?],
                &shape,
            )?;
            let kdims = [e.batch, e.heads, e.tk, e.dim];
            return Ok((
                wrap(dq, &[e.batch, e.heads, e.tq, e.dim])?,
                wrap(dk, &kdims)?,
                wrap(dv, &kdims)?,
            ));
        }
        let s = scores(self, k, mask, causal, scale, e)?;
        let lse = lse.to_dtype(self.dtype())?.unsqueeze(3)?;
        let p = s.sub(&lse)?.exp()?;
        let dv = p.transpose(2, 3)?.matmul(dout)?;
        let dp = dout.matmul(&v.transpose(2, 3)?)?;
        let delta = dout.mul(out)?.sum(&[3], true)?;
        let ds = p.mul(&dp.sub(&delta)?)?;
        let dq = ds.matmul(k)?.mul_scalar(scale)?;
        let dk = ds.transpose(2, 3)?.matmul(self)?.mul_scalar(scale)?;
        Ok((dq, dk, dv))
    }
}

#[cfg(feature = "gpu")]
fn device_supported(dtype: DType, e: Extent) -> bool {
    matches!(dtype, DType::F32 | DType::BF16)
        && e.dim <= MAX_HEAD_DIM
        && e.dim % 8 == 0
        && e.batch * e.heads <= 65535
}

#[cfg(feature = "gpu")]
fn shape_of(e: Extent, causal: bool, scale: f64) -> AttentionShape {
    AttentionShape {
        batch: e.batch,
        heads: e.heads,
        tq: e.tq,
        tk: e.tk,
        dim: e.dim,
        causal,
        scale: scale as f32,
    }
}

#[cfg(feature = "gpu")]
fn strided(t: &Tensor) -> TensorResult<Tensor> {
    let strides = t.layout.strides();
    let usable = strides.iter().all(|&s| s >= 0)
        && strides.last().is_none_or(|&s| s == 1 || t.dims()[3] == 1);
    if usable { Ok(t.clone()) } else { dense(t) }
}

#[cfg(feature = "gpu")]
fn view(t: &Tensor) -> TensorResult<AttentionView<'_>> {
    let strides = t.layout.strides();
    let at = |i: usize| usize::try_from(strides[i]).map_err(|_| invalid("attention"));
    Ok(AttentionView {
        buf: buffer(t)?,
        offset: t.layout.offset(),
        strides: [at(0)?, at(1)?, at(2)?],
    })
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gpu")]
    use super::*;
    #[cfg(feature = "gpu")]
    use crate::autodiff::check::values;
    #[cfg(feature = "gpu")]
    use crate::device::Device;

    #[cfg(feature = "gpu")]
    fn random(dims: &[usize], seed: u64, device: &Device) -> Tensor {
        let n = dims.iter().product();
        let data: Vec<f32> = values(n, seed, -1.0, 1.0)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        Tensor::from_vec(data, dims, device).unwrap()
    }

    #[cfg(feature = "gpu")]
    fn close(a: &Tensor, b: &Tensor, tol: f32) {
        let a = a.to(&Device::cpu()).unwrap().to_dtype(DType::F32).unwrap();
        let b = b.to(&Device::cpu()).unwrap().to_dtype(DType::F32).unwrap();
        let (a, b) = (a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap());
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(
                (x - y).abs() <= tol * (1.0 + x.abs()),
                "element {i}: {x} {y}"
            );
        }
    }

    #[cfg(feature = "gpu")]
    fn compare(dim: usize, tq: usize, tk: usize, causal: bool, masked: bool, dtype: DType) {
        let Ok(gpu) = Device::default_gpu() else {
            return;
        };
        let cpu = Device::cpu();
        let dims = |t| [2, 3, t, dim];
        let make = |t, seed, device: &Device| {
            random(&dims(t), seed, &Device::cpu())
                .to_dtype(dtype)
                .unwrap()
                .to(device)
                .unwrap()
        };
        let mask = |device: &Device| {
            random(&[tq, tk], 9, &Device::cpu())
                .to_dtype(dtype)
                .unwrap()
                .to(device)
                .unwrap()
        };
        let scale = 1.0 / (dim as f64).sqrt();
        let tol = if dtype == DType::BF16 { 5e-2 } else { 2e-4 };
        let run = |device: &Device| {
            let (q, k, v) = (
                make(tq, 1, device),
                make(tk, 2, device),
                make(tk, 3, device),
            );
            let mask = masked.then(|| mask(device));
            let dout = make(tq, 4, device);
            let (out, lse) = q.attention(&k, &v, mask.as_ref(), causal, scale).unwrap();
            let grads = q
                .attention_backward(&k, &v, mask.as_ref(), [&out, &lse, &dout], causal, scale)
                .unwrap();
            (out, lse, grads)
        };
        let (want, got) = (run(&cpu), run(&gpu));
        close(&want.0, &got.0, tol);
        close(&want.1, &got.1, tol);
        close(&want.2.0, &got.2.0, tol);
        close(&want.2.1, &got.2.1, tol);
        close(&want.2.2, &got.2.2, tol);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn device_attention_matches_the_composed_reference() {
        compare(64, 70, 70, true, false, DType::F32);
        compare(64, 33, 33, false, true, DType::F32);
        compare(64, 5, 77, true, false, DType::F32);
        compare(128, 40, 40, true, true, DType::F32);
        compare(32, 70, 70, true, false, DType::BF16);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn device_attention_reads_strided_views() {
        let Ok(gpu) = Device::default_gpu() else {
            return;
        };
        let packed = random(&[2, 9, 3, 2, 16], 5, &gpu);
        let part = |i: usize| {
            packed
                .narrow(2, i, 1)
                .unwrap()
                .squeeze(2)
                .unwrap()
                .permute(&[0, 2, 1, 3])
                .unwrap()
        };
        let (q, k, v) = (part(0), part(1), part(2));
        let (got, _) = q.attention(&k, &v, None, true, 0.25).unwrap();
        let (qc, kc, vc) = (
            q.contiguous().unwrap(),
            k.contiguous().unwrap(),
            v.contiguous().unwrap(),
        );
        let (want, _) = qc.attention(&kc, &vc, None, true, 0.25).unwrap();
        close(&want, &got, 1e-6);
    }
}
