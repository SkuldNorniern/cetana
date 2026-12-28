use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
#[cfg(feature = "gpu")]
use crate::kernels::{AttentionGrads, AttentionShape, AttentionView, MAX_HEAD_DIM, MaskLayout};
use crate::trace::{Op, pair, record_many, triple};

pub(super) const MASKED: f64 = -1e30;
fn fused(causal: bool, scale: f64) -> RunOptions {
    RunOptions {
        causal,
        scale,
        fused: true,
    }
}

pub(super) fn invalid(op: &'static str) -> TensorError {
    TensorError::Numina(NuminaError::InvalidOperand { op })
}

/// How one attention call runs: `fused` lets operands on a device run the fused kernels
/// where [`device_supported`] accepts them; otherwise the reference composition runs.
#[derive(Debug, Clone, Copy)]
pub(super) struct RunOptions {
    pub causal: bool,
    pub scale: f64,
    pub fused: bool,
}

/// Extents of attention over `[batch, heads, time, dim]` operands.
#[derive(Debug, Clone, Copy)]
pub(super) struct Extent {
    pub batch: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub tq: usize,
    pub tk: usize,
    pub dim: usize,
}

pub(super) fn extent(op: &'static str, q: &Tensor, k: &Tensor, v: &Tensor) -> TensorResult<Extent> {
    let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
    if qd.len() != 4
        || kd.len() != 4
        || vd != kd
        || qd[0] != kd[0]
        || kd[1] == 0
        || qd[1] % kd[1] != 0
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
        kv_heads: kd[1],
        tq: qd[2],
        tk: kd[2],
        dim: qd[3],
    })
}

pub(super) fn check_mask(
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
        if mask.dims() != [e.tq, e.tk]
            && mask.dims() != [e.batch, e.tq, e.tk]
            && mask.dims() != [e.batch, e.heads, e.tq, e.tk]
        {
            return Err(invalid(op));
        }
        q.same_device(mask)?;
        q.same_dtype(op, mask)?;
    }
    Ok(())
}

/// Keys or values of `[batch, kv_heads, time, dim]` repeated to one per query head.
pub(super) fn repeat_kv(x: &Tensor, e: Extent) -> TensorResult<Tensor> {
    if e.kv_heads == e.heads {
        return Ok(x.clone());
    }
    x.repeat_interleave(e.heads / e.kv_heads, 1)
}

/// Gradients `[batch, heads, time, dim]` of repeated keys or values summed back to one
/// per key head.
pub(super) fn fold_kv(x: Tensor, e: Extent) -> TensorResult<Tensor> {
    if e.kv_heads == e.heads {
        return Ok(x);
    }
    let group = e.heads / e.kv_heads;
    let [b, t, d] = [e.batch, x.dims()[2], e.dim];
    x.reshape(&[b, e.kv_heads, group, t, d])?.sum(&[2], false)
}

/// A `[batch, tq, tk]` mask shaped to broadcast over heads; others as they are.
pub(super) fn batch_mask(mask: &Tensor) -> TensorResult<Tensor> {
    if mask.dims().len() == 3 {
        mask.unsqueeze(1)
    } else {
        Ok(mask.clone())
    }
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
    let mut s = q
        .matmul(&repeat_kv(k, e)?.transpose(2, 3)?)?
        .mul_scalar(scale)?;
    if let Some(mask) = mask {
        s = s.add(&batch_mask(mask)?)?;
    }
    if causal {
        let future =
            Tensor::triangle_mask(e.tq, e.tk, (e.tk - e.tq) as isize + 1, false, &q.device())?;
        s = s.masked_fill(&future, MASKED)?;
    }
    Ok(s)
}

impl Tensor {
    /// Scaled dot-product attention of `self`, the queries, over `k` and `v`, all shaped
    /// `[batch, heads, time, dim]`. `causal` lets query `i` see keys up to `i + tk - tq`;
    /// `mask`, shaped as in [`AttentionConfig`], is added to the scores. Gives the output and each row's
    /// log-sum-exp in `f32`, which [`attention_backward`](Tensor::attention_backward)
    /// reads. On a device the fused kernels run where [`device_supported`] accepts the
    /// dtype and shape, and the scores are never stored whole.
    pub(crate) fn attention(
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
                let (out, lse) = self.attention_run(k, v, mask, fused(causal, scale))?;
                Ok(vec![out, lse])
            },
        )?;
        pair(outs)
    }

    pub(super) fn attention_run(
        &self,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        options: RunOptions,
    ) -> TensorResult<(Tensor, Tensor)> {
        let RunOptions {
            causal,
            scale,
            fused,
        } = options;
        #[cfg(not(feature = "gpu"))]
        let _ = fused;
        let e = extent("attention", self, k, v)?;
        check_mask("attention", self, mask, e, causal)?;
        #[cfg(feature = "gpu")]
        if fused && self.on_gpu() && supported_or_log(self.dtype(), e) {
            let (q, k, v) = (strided(self)?, strided(k)?, strided(v)?);
            let mask = mask.map(dense).transpose()?;
            let (qv, kv, vv) = (view(&q)?, view(&k)?, view(&v)?);
            let shape = shape_of(e, causal, scale, mask.as_ref());
            let mask_buf = mask.as_ref().map(buffer).transpose()?;
            let (out, lse) = qv
                .buf
                .gpu()
                .attention_dev([&qv, &kv, &vv], mask_buf, &shape)?;
            return Ok((
                wrap(out, &[e.batch, e.tq, e.heads, e.dim])?.permute(&[0, 2, 1, 3])?,
                wrap(lse, &[e.batch, e.heads, e.tq])?,
            ));
        }
        let s = scores(self, k, mask, causal, scale, e)?;
        let top = s.max(&[3], true)?;
        let shifted = s.sub(&top)?.exp()?;
        let total = shifted.sum(&[3], true)?;
        let out = shifted.div(&total)?.matmul(&repeat_kv(v, e)?)?;
        let lse = top.add(&total.log()?)?.to_dtype(DType::F32)?;
        Ok((out, lse.reshape(&[e.batch, e.heads, e.tq])?))
    }

    /// Gradients of [`attention`](Tensor::attention) with respect to the queries, keys
    /// and values, given its output `out`, log-sum-exp `lse` and the output gradient
    /// `dout`; the scores are recomputed rather than saved.
    pub(crate) fn attention_backward(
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
                let (dq, dk, dv) =
                    self.attention_backward_run(k, v, mask, saved, fused(causal, scale))?;
                Ok(vec![dq, dk, dv])
            },
        )?;
        triple(outs)
    }

    pub(super) fn attention_backward_run(
        &self,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        saved: [&Tensor; 3],
        options: RunOptions,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let RunOptions {
            causal,
            scale,
            fused,
        } = options;
        #[cfg(not(feature = "gpu"))]
        let _ = fused;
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
        if fused && self.on_gpu() && supported_or_log(self.dtype(), e) {
            let (q, k, v) = (strided(self)?, strided(k)?, strided(v)?);
            let mask = mask.map(dense).transpose()?;
            let (out, dout, lse) = (interleaved(out)?, interleaved(dout)?, dense(lse)?);
            let (qv, kv, vv) = (view(&q)?, view(&k)?, view(&v)?);
            let shape = shape_of(e, causal, scale, mask.as_ref());
            let mask_buf = mask.as_ref().map(buffer).transpose()?;
            let grads = qv.buf.gpu().attention_backward_dev(
                [&qv, &kv, &vv],
                mask_buf,
                [buffer(&out)?, buffer(&lse)?, buffer(&dout)?],
                &shape,
            )?;
            let kdims = [e.batch, e.heads, e.tk, e.dim];
            return match grads {
                AttentionGrads::Packed(all) => {
                    let all = wrap(all, &[e.batch, e.tq, 3, e.heads, e.dim])?;
                    let part = |i: usize| -> TensorResult<Tensor> {
                        all.narrow(i, 1, 2)?.squeeze(2)?.permute(&[0, 2, 1, 3])
                    };
                    Ok((part(0)?, part(1)?, part(2)?))
                }
                AttentionGrads::Split(dq, dk, dv) => Ok((
                    wrap(dq, &[e.batch, e.heads, e.tq, e.dim])?,
                    fold_kv(wrap(dk, &kdims)?, e)?,
                    fold_kv(wrap(dv, &kdims)?, e)?,
                )),
            };
        }
        let s = scores(self, k, mask, causal, scale, e)?;
        let lse = lse.to_dtype(self.dtype())?.unsqueeze(3)?;
        let p = s.sub(&lse)?.exp()?;
        let dv = p.transpose(2, 3)?.matmul(dout)?;
        let dp = dout.matmul(&repeat_kv(v, e)?.transpose(2, 3)?)?;
        let delta = dout.mul(out)?.sum(&[3], true)?;
        let ds = p.mul(&dp.sub(&delta)?)?;
        let dq = ds.matmul(&repeat_kv(k, e)?)?.mul_scalar(scale)?;
        let dk = ds.transpose(2, 3)?.matmul(self)?.mul_scalar(scale)?;
        Ok((dq, fold_kv(dk, e)?, fold_kv(dv, e)?))
    }
}

/// Attention over `ins` (`q, k, v[, mask]`, or with `backward` `q, k, v, out, lse, dout[,
/// mask]`) computed from differentiable primitives, matching the fused op's results.
pub(crate) fn attention_composed(
    ins: &[Tensor],
    causal: bool,
    scale: f64,
    backward: bool,
) -> TensorResult<Vec<Tensor>> {
    let options = RunOptions {
        causal,
        scale,
        fused: false,
    };
    let fixed = if backward { 6 } else { 3 };
    if ins.len() < fixed {
        return Err(invalid("attention"));
    }
    let (q, k, v, mask) = (&ins[0], &ins[1], &ins[2], ins.get(fixed));
    if backward {
        let saved = [&ins[3], &ins[4], &ins[5]];
        let (dq, dk, dv) = q.attention_backward_run(k, v, mask, saved, options)?;
        return Ok(vec![dq, dk, dv]);
    }
    let (out, lse) = q.attention_run(k, v, mask, options)?;
    Ok(vec![out, lse])
}

/// Whether the fused device kernels take operands of `dtype` and extents `e`: `F32` or
/// `BF16`, a head dim that is a multiple of 8 up to [`MAX_HEAD_DIM`], and at most 65535
/// batch-head pairs. The rule reads only the dtype and shape, never the problem size.
#[cfg(feature = "gpu")]
pub(super) fn device_supported(dtype: DType, e: Extent) -> bool {
    matches!(dtype, DType::F32 | DType::BF16)
        && e.dim <= MAX_HEAD_DIM
        && e.dim % 8 == 0
        && e.batch * e.heads <= 65535
}

/// [`device_supported`], logging when the reference composition runs instead.
#[cfg(feature = "gpu")]
pub(super) fn supported_or_log(dtype: DType, e: Extent) -> bool {
    let ok = device_supported(dtype, e);
    if !ok {
        log::debug!(
            "attention on {dtype:?} with head dim {} runs the composed reference",
            e.dim
        );
    }
    ok
}

#[cfg(feature = "gpu")]
pub(super) fn shape_of(
    e: Extent,
    causal: bool,
    scale: f64,
    mask: Option<&Tensor>,
) -> AttentionShape {
    AttentionShape {
        batch: e.batch,
        heads: e.heads,
        kv_heads: e.kv_heads,
        tq: e.tq,
        tk: e.tk,
        dim: e.dim,
        causal,
        scale: scale as f32,
        mask: match mask.map(|m| m.dims().len()) {
            Some(3) => MaskLayout::Batch,
            Some(4) => MaskLayout::Head,
            _ => MaskLayout::Shared,
        },
    }
}

#[cfg(feature = "gpu")]
pub(super) fn strided(t: &Tensor) -> TensorResult<Tensor> {
    let strides = t.layout.strides();
    let usable = strides.iter().all(|&s| s >= 0)
        && strides.last().is_none_or(|&s| s == 1 || t.dims()[3] == 1);
    if usable { Ok(t.clone()) } else { dense(t) }
}

/// `t`, `[batch, heads, time, dim]`, as a view of a `[batch, time, heads, dim]` buffer it
/// fills, copied into one when it is not already.
#[cfg(feature = "gpu")]
fn interleaved(t: &Tensor) -> TensorResult<Tensor> {
    let swapped = t.permute(&[0, 2, 1, 3])?;
    let whole = t.layout.offset() == 0 && t.numel() == buffer(t)?.len();
    if whole && swapped.is_contiguous() {
        return Ok(t.clone());
    }
    swapped.contiguous()?.permute(&[0, 2, 1, 3])
}

#[cfg(feature = "gpu")]
pub(super) fn view(t: &Tensor) -> TensorResult<AttentionView<'_>> {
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
    use crate::device::with_cuda_kernels;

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
    #[derive(Clone, Copy)]
    struct Case {
        dim: usize,
        tq: usize,
        tk: usize,
        causal: bool,
        mask: usize,
        kv_heads: usize,
        dtype: DType,
    }

    #[cfg(feature = "gpu")]
    fn case(dim: usize, tq: usize, tk: usize, causal: bool, masked: bool, dtype: DType) -> Case {
        Case {
            dim,
            tq,
            tk,
            causal,
            mask: usize::from(masked) * 2,
            kv_heads: 3,
            dtype,
        }
    }

    #[cfg(feature = "gpu")]
    fn compare(c: Case) {
        let Ok(gpu) = Device::default_gpu() else {
            return;
        };
        let cpu = Device::cpu();
        let Case {
            dim,
            tq,
            tk,
            causal,
            dtype,
            ..
        } = c;
        let make = |dims: &[usize], seed, device: &Device| {
            random(dims, seed, &Device::cpu())
                .to_dtype(dtype)
                .unwrap()
                .to(device)
                .unwrap()
        };
        let mask_dims: Vec<usize> = match c.mask {
            1 => vec![2, tq, tk],
            _ => vec![tq, tk],
        };
        let scale = 1.0 / (dim as f64).sqrt();
        let tol = if dtype == DType::BF16 { 4e-2 } else { 2e-4 };
        let run = |device: &Device| {
            let (q, k, v) = (
                make(&[2, 6, tq, dim], 1, device),
                make(&[2, c.kv_heads, tk, dim], 2, device),
                make(&[2, c.kv_heads, tk, dim], 3, device),
            );
            let mask = (c.mask > 0).then(|| make(&mask_dims, 9, device));
            let dout = make(&[2, 6, tq, dim], 4, device);
            let options = RunOptions {
                causal,
                scale,
                fused: *device != Device::cpu(),
            };
            let (out, lse) = q.attention_run(&k, &v, mask.as_ref(), options).unwrap();
            let grads = q
                .attention_backward_run(&k, &v, mask.as_ref(), [&out, &lse, &dout], options)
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
        compare(case(64, 70, 70, true, false, DType::F32));
        compare(case(64, 33, 33, false, true, DType::F32));
        compare(case(64, 5, 77, true, false, DType::F32));
        compare(case(128, 40, 40, true, true, DType::F32));
        compare(case(32, 70, 70, true, false, DType::BF16));
        compare(case(64, 150, 150, true, false, DType::BF16));
        compare(case(64, 33, 101, false, true, DType::BF16));
        compare(case(64, 7, 77, true, false, DType::BF16));
        compare(case(128, 70, 70, true, true, DType::BF16));
        compare(case(64, 1, 300, true, false, DType::F32));
        compare(Case {
            kv_heads: 2,
            mask: 1,
            ..case(128, 1, 517, true, false, DType::BF16)
        });
        for dtype in [DType::F32, DType::BF16] {
            let grouped = Case {
                kv_heads: 2,
                mask: 1,
                ..case(64, 9, 40, true, false, dtype)
            };
            compare(grouped);
            compare(Case {
                kv_heads: 1,
                ..case(128, 33, 33, false, true, dtype)
            });
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn fragment_attention_matches_the_composed_reference() {
        with_cuda_kernels(|| {
            for dim in [16, 32, 48, 64, 80, 96, 112, 128] {
                compare(case(dim, 70, 70, true, false, DType::BF16));
            }
            compare(case(64, 150, 150, true, false, DType::BF16));
            compare(case(64, 33, 101, false, true, DType::BF16));
            compare(case(64, 7, 77, true, false, DType::BF16));
            compare(case(128, 70, 70, true, true, DType::BF16));
            compare(Case {
                kv_heads: 2,
                mask: 1,
                ..case(64, 9, 40, true, false, DType::BF16)
            });
            // As many key heads as query heads, for the packed gradients.
            for dim in [16, 64, 128] {
                compare(Case {
                    kv_heads: 6,
                    ..case(dim, 70, 70, true, true, DType::BF16)
                });
            }
        });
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
                .narrow(i, 1, 2)
                .unwrap()
                .squeeze(2)
                .unwrap()
                .permute(&[0, 2, 1, 3])
                .unwrap()
        };
        let (q, k, v) = (part(0), part(1), part(2));
        let (got, _) = q
            .attention_run(
                &k,
                &v,
                None,
                RunOptions {
                    causal: true,
                    scale: 0.25,
                    fused: true,
                },
            )
            .unwrap();
        let (qc, kc, vc) = (
            q.contiguous().unwrap(),
            k.contiguous().unwrap(),
            v.contiguous().unwrap(),
        );
        let (want, _) = qc
            .attention_run(
                &kc,
                &vc,
                None,
                RunOptions {
                    causal: true,
                    scale: 0.25,
                    fused: false,
                },
            )
            .unwrap();
        close(&want, &got, 1e-6);
    }
}
