use numina::DType;

use super::attention::{
    Extent, MASKED, batch_mask, check_mask, extent, fold_kv, invalid, repeat_kv,
};
#[cfg(feature = "gpu")]
use super::attention::{device_supported, shape_of, strided, supported_or_log, view};
use super::dense::Tensor;
use super::error::TensorResult;
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
#[cfg(feature = "gpu")]
use crate::device::Gpu;
#[cfg(feature = "gpu")]
use crate::kernels::{AttentionVariant, DecodeInputs, DecodeVariant, PageTable, VariantInputs};
use crate::trace::{Op, pair, record_many, triple};

/// Which computation [`attention`](crate::nn::functional::attention) runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AttentionPath {
    /// One recorded attention op with its own backward. On a device it runs the fused
    /// kernels when the dtype and head dim allow, and its reference composition
    /// otherwise; the choice depends on dtype and shape only and is logged at debug level.
    #[default]
    Fused,
    /// Matrix products and a softmax of differentiable primitives, the scores stored
    /// whole, on every device.
    Composed,
}

/// Options of [`attention`](crate::nn::functional::attention).
///
/// - `causal` lets query `i` see keys up to `i + tk - tq`.
/// - `scale` multiplies the scores; `None` is `1 / sqrt(dim)`.
/// - `mask`, `[tq, tk]`, `[batch, tq, tk]` or `[batch, heads, tq, tk]` in the query dtype,
///   is added to the scores.
/// - `window` keeps the keys fewer than `window` positions before each query (with
///   `causal`), or within `window` positions either side of it (without).
/// - `softcap` maps each scaled score `s` to `softcap * tanh(s / softcap)` before the mask.
/// - `alibi`, `[heads]` slopes, adds `slope * (key - query)` to the scores, with
///   positions aligned as for `causal`.
/// - `cu_seqlens`, an `I32` `[n + 1]` of offsets rising from 0 to `time`, splits the time
///   axis into `n` packed sequences that see only themselves. It needs `batch == 1` and
///   as many queries as keys, and stays on the device.
/// - `lengths`, an `I32` `[batch]` or `[1]` read on the device, lets sequence `b` see only
///   its first `lengths[b]` keys (at most `tk`, at least `tq`), with its queries the last
///   `tq` of those positions; causal masks, windows and ALiBi count from there. One query
///   per head over a preallocated key-value cache runs as a split-key decode kernel, so a
///   recorded step serves every length.
/// - `starts`, an `I32` `[batch]` or `[1]` read on the device, hides the keys before
///   `starts[b]` from sequence `b`, so a row can hold several documents with only the
///   last one seen. It does not move query positions.
/// - `pages`, `(indices, size)`, lets each query see only the keys of its selected pages
///   of `size` keys: page `p` holds keys `p * size .. (p + 1) * size`. `indices` is `I32`
///   `[batch, kv_heads or 1, tq, n]` of distinct page numbers; negative entries are
///   padding. It composes with every other option, and one query per head runs the
///   split-key decode kernel over the selected pages only.
#[derive(Debug, Clone, Copy, Default)]
pub struct AttentionConfig<'a> {
    pub causal: bool,
    pub scale: Option<f64>,
    pub mask: Option<&'a Tensor>,
    pub window: Option<usize>,
    pub softcap: Option<f64>,
    pub alibi: Option<&'a Tensor>,
    pub cu_seqlens: Option<&'a Tensor>,
    pub lengths: Option<&'a Tensor>,
    pub starts: Option<&'a Tensor>,
    pub pages: Option<(&'a Tensor, usize)>,
    pub path: AttentionPath,
}

fn scale(c: &AttentionConfig<'_>, e: Extent) -> f64 {
    c.scale.unwrap_or(1.0 / (e.dim as f64).sqrt())
}

/// The recorded form of an [`AttentionConfig`]: its options, and which of its tensors
/// follow the queries, keys and values as inputs, in the order mask, alibi, cu_seqlens,
/// lengths, starts, pages.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AttentionSpec {
    pub causal: bool,
    pub scale: f64,
    pub window: Option<usize>,
    pub softcap: Option<f64>,
    pub mask: bool,
    pub alibi: bool,
    pub packed: bool,
    pub lengths: bool,
    pub starts: bool,
    pub pages: Option<usize>,
}

impl AttentionConfig<'_> {
    /// Whether only `causal`, `scale` and `mask` are set.
    pub(crate) fn is_plain(&self) -> bool {
        self.window.is_none()
            && self.softcap.is_none()
            && self.alibi.is_none()
            && self.cu_seqlens.is_none()
            && self.lengths.is_none()
            && self.starts.is_none()
            && self.pages.is_none()
    }

    /// Whether the visible keys are read on the device: lengths, starts or pages.
    #[cfg(feature = "gpu")]
    fn bounded(&self) -> bool {
        self.lengths.is_some() || self.starts.is_some() || self.pages.is_some()
    }

    fn spec(&self, q: &Tensor) -> AttentionSpec {
        let dim = q.dims().last().copied().unwrap_or(1);
        AttentionSpec {
            causal: self.causal,
            scale: self.scale.unwrap_or(1.0 / (dim as f64).sqrt()),
            window: self.window,
            softcap: self.softcap,
            mask: self.mask.is_some(),
            alibi: self.alibi.is_some(),
            packed: self.cu_seqlens.is_some(),
            lengths: self.lengths.is_some(),
            starts: self.starts.is_some(),
            pages: self.pages.map(|(_, size)| size),
        }
    }

    fn extras(&self) -> impl Iterator<Item = &Tensor> {
        self.mask
            .into_iter()
            .chain(self.alibi)
            .chain(self.cu_seqlens)
            .chain(self.lengths)
            .chain(self.starts)
            .chain(self.pages.map(|(t, _)| t))
    }
}

impl AttentionSpec {
    /// The config this spec was recorded from, given its tensors in input order.
    pub(crate) fn config<'a>(&self, extras: &[&'a Tensor]) -> TensorResult<AttentionConfig<'a>> {
        let mut rest = extras.iter().copied();
        let mut take = |present: bool| -> TensorResult<Option<&'a Tensor>> {
            if !present {
                return Ok(None);
            }
            rest.next().map(Some).ok_or(invalid("attention_with"))
        };
        Ok(AttentionConfig {
            causal: self.causal,
            scale: Some(self.scale),
            window: self.window,
            softcap: self.softcap,
            mask: take(self.mask)?,
            alibi: take(self.alibi)?,
            cu_seqlens: take(self.packed)?,
            lengths: take(self.lengths)?,
            starts: take(self.starts)?,
            pages: take(self.pages.is_some())?.zip(self.pages),
            path: AttentionPath::Fused,
        })
    }
}

fn check(op: &'static str, q: &Tensor, c: &AttentionConfig<'_>, e: Extent) -> TensorResult<()> {
    check_mask(op, q, c.mask, e, c.causal)?;
    if c.window == Some(0) || c.softcap.is_some_and(|cap| !(cap > 0.0 && cap.is_finite())) {
        return Err(invalid(op));
    }
    if let Some(slopes) = c.alibi {
        q.same_device(slopes)?;
        if slopes.dims() != [e.heads] || !slopes.is_float() || e.tk < e.tq {
            return Err(invalid(op));
        }
    }
    if let Some(cu) = c.cu_seqlens {
        q.same_device(cu)?;
        if cu.dtype() != DType::I32 || cu.rank() != 1 || cu.numel() < 2 {
            return Err(invalid(op));
        }
        if e.batch != 1 || e.tq != e.tk {
            return Err(invalid(op));
        }
    }
    if e.tk < e.tq && c.window.is_some() {
        return Err(invalid(op));
    }
    if let Some(lengths) = c.lengths {
        q.same_device(lengths)?;
        let rows = lengths.numel();
        if lengths.dtype() != DType::I32 || (rows != 1 && rows != e.batch) || c.cu_seqlens.is_some()
        {
            return Err(invalid(op));
        }
    }
    if let Some(starts) = c.starts {
        q.same_device(starts)?;
        let rows = starts.numel();
        if starts.dtype() != DType::I32 || (rows != 1 && rows != e.batch) || c.cu_seqlens.is_some()
        {
            return Err(invalid(op));
        }
    }
    if let Some((pages, size)) = c.pages {
        q.same_device(pages)?;
        let d = pages.dims();
        if pages.dtype() != DType::I32
            || d.len() != 4
            || d[0] != e.batch
            || (d[1] != 1 && d[1] != e.kv_heads)
            || d[2] != e.tq
            || size == 0
            || c.cu_seqlens.is_some()
        {
            return Err(invalid(op));
        }
    }
    Ok(())
}

/// `F32` query position minus key position, `[tq, tk]`, or `[rows, 1, tq, tk]` with
/// `lengths`; and with `lengths` a bool mask of the keys past each sequence's length.
fn offsets(
    c: &AttentionConfig<'_>,
    e: Extent,
    q: &Tensor,
) -> TensorResult<(Tensor, Option<Tensor>)> {
    let device = q.device();
    let cols = Tensor::arange(0.0, e.tk as f64, 1.0, DType::F32, &device)?.reshape(&[1, e.tk])?;
    let Some(lengths) = c.lengths else {
        let shift = e.tk.saturating_sub(e.tq) as f64;
        let rows = Tensor::arange(shift, shift + e.tq as f64, 1.0, DType::F32, &device)?
            .reshape(&[e.tq, 1])?;
        return Ok((rows.sub(&cols)?, None));
    };
    let n = lengths.numel();
    let len = lengths
        .to_dtype(DType::F32)?
        .maximum_scalar(0.0)?
        .minimum_scalar(e.tk as f64)?
        .reshape(&[n, 1, 1, 1])?;
    let rows = Tensor::arange(-(e.tq as f64), 0.0, 1.0, DType::F32, &device)?
        .reshape(&[1, 1, e.tq, 1])?
        .add(&len)?;
    let cols = cols.reshape(&[1, 1, 1, e.tk])?;
    Ok((rows.sub(&cols)?, Some(cols.ge(&len)?)))
}

/// Bool `[tq, tk]` masks, true where a query does not see a key.
fn hidden(c: &AttentionConfig<'_>, e: Extent, q: &Tensor) -> TensorResult<Vec<Tensor>> {
    let device = q.device();
    let (ahead, beyond) = offsets(c, e, q)?;
    let zero = Tensor::full(&[1], 0.0, DType::F32, &device)?;
    let mut masks: Vec<Tensor> = beyond.into_iter().collect();
    if c.causal {
        masks.push(ahead.lt(&zero)?);
    }
    if let Some(window) = c.window {
        let w = Tensor::full(&[1], window as f64, DType::F32, &device)?;
        masks.push(ahead.ge(&w)?);
        if !c.causal {
            masks.push(ahead.le(&w.neg()?)?);
        }
    }
    if let Some(cu) = c.cu_seqlens {
        let n = cu.numel() - 1;
        let starts = cu.narrow(1, n, 0)?.to_dtype(DType::F32)?.reshape(&[1, n])?;
        let pos =
            Tensor::arange(0.0, e.tk as f64, 1.0, DType::F32, &device)?.reshape(&[e.tk, 1])?;
        let one = Tensor::full(&[1], 1.0, DType::F32, &device)?;
        let doc = pos.ge(&starts)?.select(&one, &zero)?.sum(&[1], false)?;
        masks.push(doc.reshape(&[e.tq, 1])?.ne(&doc.reshape(&[1, e.tk])?)?);
    }
    if let Some(starts) = c.starts {
        let n = starts.numel();
        let first = starts.to_dtype(DType::F32)?.reshape(&[n, 1, 1, 1])?;
        let cols = Tensor::arange(0.0, e.tk as f64, 1.0, DType::F32, &device)?
            .reshape(&[1, 1, 1, e.tk])?;
        masks.push(cols.lt(&first)?);
    }
    if let Some((pages, size)) = c.pages {
        masks.push(unselected(pages, size, e)?);
    }
    Ok(masks)
}

/// Bool `[batch, heads or 1, tq, tk]`, true where a key lies on no page selected for its
/// query.
fn unselected(pages: &Tensor, size: usize, e: Extent) -> TensorResult<Tensor> {
    let device = pages.device();
    let d = pages.dims();
    let page = Tensor::arange(0.0, e.tk as f64, 1.0, DType::F32, &device)?
        .div_scalar(size as f64)?
        .floor()?
        .reshape(&[1, 1, 1, 1, e.tk])?;
    let chosen = pages.to_dtype(DType::F32)?.unsqueeze(4)?.eq(&page)?;
    let one = Tensor::full(&[1], 1.0, DType::F32, &device)?;
    let zero = Tensor::full(&[1], 0.0, DType::F32, &device)?;
    let mut hits = chosen.select(&one, &zero)?.sum(&[3], false)?;
    if d[1] > 1 && d[1] < e.heads {
        hits = hits.repeat_interleave(e.heads / d[1], 1)?;
    }
    hits.le(&zero)
}

/// Final scores and, with a softcap, the `tanh` it applied.
fn scores(
    q: &Tensor,
    k: &Tensor,
    c: &AttentionConfig<'_>,
    e: Extent,
) -> TensorResult<(Tensor, Option<Tensor>)> {
    let mut s = q
        .matmul(&repeat_kv(k, e)?.transpose(2, 3)?)?
        .mul_scalar(scale(c, e))?;
    let mut capped = None;
    if let Some(cap) = c.softcap {
        let t = s.div_scalar(cap)?.tanh()?;
        s = t.mul_scalar(cap)?;
        capped = Some(t);
    }
    if let Some(mask) = c.mask {
        s = s.add(&batch_mask(mask)?)?;
    }
    if let Some(slopes) = c.alibi {
        let (ahead, _) = offsets(c, e, q)?;
        let bias = slopes
            .to_dtype(DType::F32)?
            .reshape(&[1, e.heads, 1, 1])?
            .mul(&ahead.neg()?)?
            .to_dtype(q.dtype())?;
        s = s.add(&bias)?;
    }
    for mask in hidden(c, e, q)? {
        s = s.masked_fill(&mask, MASKED)?;
    }
    Ok((s, capped))
}

impl Tensor {
    /// [`attention`](Tensor::attention) with the masks and score changes of `config`.
    /// Gives the output and each row's log-sum-exp in `f32`. Keys and values may have
    /// fewer heads than the queries, a divisor of them; they are read in place.
    pub(crate) fn attention_with(
        &self,
        k: &Tensor,
        v: &Tensor,
        config: &AttentionConfig<'_>,
    ) -> TensorResult<(Tensor, Tensor)> {
        let mut inputs = vec![self, k, v];
        inputs.extend(config.extras());
        let outs = record_many(
            || Op::AttentionWith(config.spec(self)),
            &inputs,
            || {
                let (out, lse) = self.attention_with_run(k, v, config)?;
                Ok(vec![out, lse])
            },
        )?;
        pair(outs)
    }

    fn attention_with_run(
        &self,
        k: &Tensor,
        v: &Tensor,
        c: &AttentionConfig<'_>,
    ) -> TensorResult<(Tensor, Tensor)> {
        let e = extent("attention_with", self, k, v)?;
        check("attention_with", self, c, e)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu()
            && device_supported(self.dtype(), e)
            && e.tq == 1
            && c.cu_seqlens.is_none()
            && Gpu::decode_fits(e.dim, e.heads / e.kv_heads)
        {
            log::debug!("attention_with of one query runs the split-key decode kernel");
            let (q, k, v) = (strided(self)?, strided(k)?, strided(v)?);
            let (mask, slopes, _) = device_extras(c)?;
            let lengths = c.lengths.map(dense).transpose()?;
            let starts = c.starts.map(dense).transpose()?;
            let pages = c.pages.map(|(t, _)| dense(t)).transpose()?;
            let (qv, kv, vv) = (view(&q)?, view(&k)?, view(&v)?);
            let shape = shape_of(e, c.causal, scale(c, e), mask.as_ref());
            let table = match (&pages, c.pages) {
                (Some(t), Some((_, size))) => Some(PageTable {
                    buf: buffer(t)?,
                    heads: t.dims()[1],
                    count: t.dims()[3],
                    size,
                }),
                _ => None,
            };
            let inputs = DecodeInputs {
                lengths: lengths.as_ref().map(buffer).transpose()?,
                starts: starts.as_ref().map(buffer).transpose()?,
                mask: mask.as_ref().map(buffer).transpose()?,
                slopes: slopes.as_ref().map(buffer).transpose()?,
                pages: table,
            };
            let var = DecodeVariant {
                lengths: c.lengths.is_some(),
                starts: c.starts.is_some(),
                mask: c.mask.is_some(),
                mask_heads: heads_mask(c),
                window: c.window.unwrap_or(0),
                softcap: c.softcap.unwrap_or(0.0) as f32,
                alibi: c.alibi.is_some(),
                paged: c.pages.is_some(),
            };
            let (out, lse) =
                qv.buf
                    .gpu()
                    .attention_decode_dev([&qv, &kv, &vv], inputs, &shape, &var)?;
            return Ok((
                wrap(out, &[e.batch, e.heads, e.tq, e.dim])?,
                wrap(lse, &[e.batch, e.heads, e.tq])?,
            ));
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() && !c.bounded() && supported_or_log(self.dtype(), e) {
            let (q, k, v) = (strided(self)?, strided(k)?, strided(v)?);
            let (mask, slopes, cu) = device_extras(c)?;
            let (qv, kv, vv) = (view(&q)?, view(&k)?, view(&v)?);
            let shape = shape_of(e, c.causal, scale(c, e), mask.as_ref());
            let inputs = VariantInputs {
                mask: mask.as_ref().map(buffer).transpose()?,
                slopes: slopes.as_ref().map(buffer).transpose()?,
                cu_seqlens: cu.as_ref().map(buffer).transpose()?,
            };
            let (out, lse) =
                qv.buf
                    .gpu()
                    .attention_variant_dev([&qv, &kv, &vv], inputs, &shape, &variant(c))?;
            return Ok((
                wrap(out, &[e.batch, e.heads, e.tq, e.dim])?,
                wrap(lse, &[e.batch, e.heads, e.tq])?,
            ));
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() && c.bounded() {
            log::debug!("attention_with with lengths, starts or pages runs the composed reference");
        }
        let (s, _) = scores(self, k, c, e)?;
        let top = s.max(&[3], true)?;
        let shifted = s.sub(&top)?.exp()?;
        let total = shifted.sum(&[3], true)?;
        let out = shifted.div(&total)?.matmul(&repeat_kv(v, e)?)?;
        let lse = top.add(&total.log()?)?.to_dtype(DType::F32)?;
        Ok((out, lse.reshape(&[e.batch, e.heads, e.tq])?))
    }

    /// Gradients of [`attention_with`](Tensor::attention_with) with respect to the
    /// queries, keys and values, given its output `out`, log-sum-exp `lse` and the output
    /// gradient `dout`.
    pub(crate) fn attention_with_backward(
        &self,
        k: &Tensor,
        v: &Tensor,
        saved: [&Tensor; 3],
        config: &AttentionConfig<'_>,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let [out, lse, dout] = saved;
        let mut inputs = vec![self, k, v, out, lse, dout];
        inputs.extend(config.extras());
        let outs = record_many(
            || Op::AttentionWithBackward(config.spec(self)),
            &inputs,
            || {
                let (dq, dk, dv) = self.attention_with_backward_run(k, v, saved, config)?;
                Ok(vec![dq, dk, dv])
            },
        )?;
        triple(outs)
    }

    fn attention_with_backward_run(
        &self,
        k: &Tensor,
        v: &Tensor,
        saved: [&Tensor; 3],
        c: &AttentionConfig<'_>,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let [out, lse, dout] = saved;
        let e = extent("attention_with_backward", self, k, v)?;
        check("attention_with_backward", self, c, e)?;
        if out.dims() != [e.batch, e.heads, e.tq, e.dim]
            || dout.dims() != out.dims()
            || lse.dims() != [e.batch, e.heads, e.tq]
            || lse.dtype() != DType::F32
        {
            return Err(invalid("attention_with_backward"));
        }
        for t in [out, lse, dout] {
            self.same_device(t)?;
        }
        self.same_dtype("attention_with_backward", out)?;
        self.same_dtype("attention_with_backward", dout)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() && !c.bounded() && supported_or_log(self.dtype(), e) {
            let (q, k, v) = (strided(self)?, strided(k)?, strided(v)?);
            let (mask, slopes, cu) = device_extras(c)?;
            let (out, lse, dout) = (dense(out)?, dense(lse)?, dense(dout)?);
            let (qv, kv, vv) = (view(&q)?, view(&k)?, view(&v)?);
            let shape = shape_of(e, c.causal, scale(c, e), mask.as_ref());
            let inputs = VariantInputs {
                mask: mask.as_ref().map(buffer).transpose()?,
                slopes: slopes.as_ref().map(buffer).transpose()?,
                cu_seqlens: cu.as_ref().map(buffer).transpose()?,
            };
            let (dq, dk, dv) = qv.buf.gpu().attention_variant_backward_dev(
                [&qv, &kv, &vv],
                inputs,
                [buffer(&out)?, buffer(&lse)?, buffer(&dout)?],
                &shape,
                &variant(c),
            )?;
            let kdims = [e.batch, e.heads, e.tk, e.dim];
            return Ok((
                wrap(dq, &[e.batch, e.heads, e.tq, e.dim])?,
                fold_kv(wrap(dk, &kdims)?, e)?,
                fold_kv(wrap(dv, &kdims)?, e)?,
            ));
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() && c.bounded() {
            log::debug!("attention_with with lengths, starts or pages runs the composed reference");
        }
        let (s, capped) = scores(self, k, c, e)?;
        let lse = lse.to_dtype(self.dtype())?.unsqueeze(3)?;
        let p = s.sub(&lse)?.exp()?;
        let dv = p.transpose(2, 3)?.matmul(dout)?;
        let dp = dout.matmul(&repeat_kv(v, e)?.transpose(2, 3)?)?;
        let delta = dout.mul(out)?.sum(&[3], true)?;
        let mut ds = p.mul(&dp.sub(&delta)?)?;
        if let Some(t) = capped {
            ds = ds.mul(&t.mul(&t)?.neg()?.add_scalar(1.0)?)?;
        }
        let dq = ds.matmul(&repeat_kv(k, e)?)?.mul_scalar(scale(c, e))?;
        let dk = ds.transpose(2, 3)?.matmul(self)?.mul_scalar(scale(c, e))?;
        Ok((dq, fold_kv(dk, e)?, fold_kv(dv, e)?))
    }
}

impl Tensor {
    /// [`attention_with`](Tensor::attention_with) as matrix products and a softmax of
    /// differentiable primitives, without the log-sum-exp.
    pub(crate) fn attention_composed(
        &self,
        k: &Tensor,
        v: &Tensor,
        c: &AttentionConfig<'_>,
    ) -> TensorResult<Tensor> {
        let e = extent("attention", self, k, v)?;
        check("attention", self, c, e)?;
        let (s, _) = scores(self, k, c, e)?;
        s.softmax(3)?.matmul(&repeat_kv(v, e)?)
    }
}

/// [`attention_with`](Tensor::attention_with) and its backward written out as
/// differentiable primitives, over the inputs of their recorded nodes.
pub(crate) fn attention_with_composed(
    spec: &AttentionSpec,
    ins: &[Tensor],
    backward: bool,
) -> TensorResult<Vec<Tensor>> {
    let fixed = if backward { 6 } else { 3 };
    if ins.len() < fixed {
        return Err(invalid("attention_with"));
    }
    let extras: Vec<&Tensor> = ins[fixed..].iter().collect();
    let c = spec.config(&extras)?;
    let (q, k, v) = (&ins[0], &ins[1], &ins[2]);
    let e = extent("attention_with", q, k, v)?;
    let (s, capped) = scores(q, k, &c, e)?;
    if !backward {
        let top = s.max(&[3], true)?;
        let shifted = s.sub(&top)?.exp()?;
        let total = shifted.sum(&[3], true)?;
        let out = shifted.div(&total)?.matmul(&repeat_kv(v, e)?)?;
        let lse = top.add(&total.log()?)?.squeeze(3)?.to_dtype(DType::F32)?;
        return Ok(vec![out, lse]);
    }
    let (out, lse, dout) = (&ins[3], &ins[4], &ins[5]);
    let p = s.sub(&lse.to_dtype(q.dtype())?.unsqueeze(3)?)?.exp()?;
    let dv = p.transpose(2, 3)?.matmul(dout)?;
    let dp = dout.matmul(&repeat_kv(v, e)?.transpose(2, 3)?)?;
    let delta = dout.mul(out)?.sum(&[3], true)?;
    let mut ds = p.mul(&dp.sub(&delta)?)?;
    if let Some(t) = capped {
        ds = ds.mul(&t.mul(&t)?.neg()?.add_scalar(1.0)?)?;
    }
    let dq = ds.matmul(&repeat_kv(k, e)?)?.mul_scalar(scale(&c, e))?;
    let dk = ds.transpose(2, 3)?.matmul(q)?.mul_scalar(scale(&c, e))?;
    Ok(vec![dq, fold_kv(dk, e)?, fold_kv(dv, e)?])
}

#[cfg(feature = "gpu")]
type Extras = (Option<Tensor>, Option<Tensor>, Option<Tensor>);

#[cfg(feature = "gpu")]
fn device_extras(c: &AttentionConfig<'_>) -> TensorResult<Extras> {
    Ok((
        c.mask.map(dense).transpose()?,
        c.alibi
            .map(|s| dense(&s.to_dtype(DType::F32)?))
            .transpose()?,
        c.cu_seqlens.map(dense).transpose()?,
    ))
}

#[cfg(feature = "gpu")]
fn heads_mask(c: &AttentionConfig<'_>) -> bool {
    c.mask.is_some_and(|m| m.rank() == 4)
}

#[cfg(feature = "gpu")]
fn variant(c: &AttentionConfig<'_>) -> AttentionVariant {
    AttentionVariant {
        causal: c.causal,
        mask: c.mask.is_some(),
        mask_heads: heads_mask(c),
        window: c.window.unwrap_or(0),
        softcap: c.softcap.unwrap_or(0.0) as f32,
        alibi: c.alibi.is_some(),
        packed: c.cu_seqlens.is_some(),
    }
}
