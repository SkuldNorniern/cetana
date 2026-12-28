use zengpu::hal::Scalar;

use super::attention::{AttentionShape, AttentionView, MAX_GROUPS_Y, MAX_HEAD_DIM, NEG, fits};
use super::launch::count;
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};

/// Keys one workgroup of the split pass reads; also its thread count.
const CHUNK: usize = 128;
/// Most query heads sharing one key head that the decode kernels take.
pub(crate) const MAX_DECODE_GROUP: usize = 16;

/// What a decode kernel is compiled for, besides the head width and the query heads per
/// key head: the number of visible keys held on the device per sequence, an additive mask
/// row, a sliding window, a softcap, ALiBi slopes and a table of selected key pages.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DecodeVariant {
    pub lengths: bool,
    pub starts: bool,
    pub mask: bool,
    pub window: usize,
    pub softcap: f32,
    pub alibi: bool,
    pub paged: bool,
}

impl DecodeVariant {
    fn flags(&self) -> u64 {
        u64::from(self.lengths)
            | u64::from(self.mask) << 1
            | u64::from(self.window > 0) << 2
            | u64::from(self.softcap > 0.0) << 3
            | u64::from(self.alibi) << 4
            | u64::from(self.paged) << 5
            | u64::from(self.starts) << 6
    }
}

/// `I32` page numbers, `[batch, heads, 1, count]` with `heads` 1 or the key heads, each
/// naming the keys `p * size .. (p + 1) * size`; negative entries are padding.
#[derive(Clone, Copy)]
pub(crate) struct PageTable<'a> {
    pub buf: &'a DeviceBuffer,
    pub heads: usize,
    pub count: usize,
    pub size: usize,
}

/// Buffers a decode kernel reads besides the queries, keys and values.
#[derive(Clone, Copy, Default)]
pub(crate) struct DecodeInputs<'a> {
    pub lengths: Option<&'a DeviceBuffer>,
    pub starts: Option<&'a DeviceBuffer>,
    pub mask: Option<&'a DeviceBuffer>,
    pub slopes: Option<&'a DeviceBuffer>,
    pub pages: Option<PageTable<'a>>,
}

fn push(var: &DecodeVariant, split: bool) -> String {
    let mut s = String::from("push P { heads: u32, kv_heads: u32, tk: u32, len_sb: u32");
    if split {
        s.push_str(", scale: f32, q_off: u32, q_sb: u32, q_sh: u32, k_off: u32, k_sb: u32, k_sh: u32, k_st: u32, v_off: u32, v_sb: u32, v_sh: u32, v_st: u32, m_sb: u32");
    }
    s.push_str(", chunks: u32");
    if var.window > 0 {
        s.push_str(", window: u32");
    }
    if var.starts {
        s.push_str(", st_sb: u32");
    }
    if var.softcap > 0.0 && split {
        s.push_str(", softcap: f32");
    }
    if var.paged && split {
        s.push_str(", npages: u32, page: u32, p_sb: u32, p_sh: u32");
    }
    s.push_str(" }");
    s
}

fn lengths_param(var: &DecodeVariant) -> String {
    let mut s = String::new();
    if var.lengths {
        s.push_str("lens: device buffer<i32>, ");
    }
    if var.starts {
        s.push_str("starts: device buffer<i32>, ");
    }
    s
}

/// Code giving `n`, the visible keys of sequence `b`, and `start`, the first of them.
fn visible(var: &DecodeVariant) -> String {
    let mut s = if var.lengths {
        "let raw = lens[b * p.len_sb]
let n = min(select(raw < i32(0u32), 0u32, u32(raw)), p.tk)
"
        .to_string()
    } else {
        "let n = p.tk\n".to_string()
    };
    if var.window > 0 {
        s.push_str("let start: u32 = select(n > p.window, n - p.window, 0u32)\n");
    } else {
        s.push_str("let start: u32 = 0u32\n");
    }
    if var.starts {
        s.push_str("let first_key = starts[b * p.st_sb]\nstart = max(start, select(first_key < i32(0u32), 0u32, u32(first_key)))\n");
    }
    s
}

/// Code giving `key`, the key thread `tid` reads, and `ok`, whether it is visible, and
/// filling `keys` with each thread's key or `p.tk` when hidden.
fn key_of(var: &DecodeVariant) -> String {
    if !var.paged {
        return "let key = first + tid
let ok = key < n && key >= start
"
        .to_string();
    }
    "let vi = first + tid
let slot = min(vi / p.page, p.npages - 1u32)
let pg = pages[b * p.p_sb + kh * p.p_sh + slot]
let held = vi < vt && pg >= i32(0u32) && u32(max(pg, i32(0u32))) < (p.tk + p.page - 1u32) / p.page
let key = select(held, u32(max(pg, i32(0u32))) * p.page + vi - slot * p.page, p.tk)
let ok = held && key < n && key >= start
"
    .to_string()
}

fn split_source(ty: &str, d: usize, group: usize, var: &DecodeVariant) -> String {
    let mut params = String::new();
    if var.paged {
        params.push_str("pages: device buffer<i32>, ");
    }
    if var.mask {
        params.push_str(&format!("mask: device buffer<{ty}>, "));
    }
    if var.alibi {
        params.push_str("slopes: device buffer<f32>, ");
    }
    let mut score = String::new();
    if var.softcap > 0.0 {
        score.push_str("s = p.softcap * tanh(s / p.softcap)\n");
    }
    if var.mask {
        score.push_str("s = s + mask[b * p.m_sb + kr]\n");
    }
    if var.alibi {
        score.push_str("s = s + slopes[kh * {group}u32 + g] * (f32(key) - f32(n - 1u32))\n");
    }
    let score = score.replace("{group}", &group.to_string());
    let qn = group * d;
    format!(
        "{push}
@workgroup_size({CHUNK})
kernel attn_decode(q: device buffer<{ty}>, k: device buffer<{ty}>, v: device buffer<{ty}>, {lens}{params}part: device mut buffer<f32>, stats: device mut buffer<f32>, p: P, id: global_id) {{
shared qs: array<f32, {qn}>
shared ps: array<f32, {pn}>
shared keys: array<u32, {CHUNK}>
let tid = local_id().x
let c = group_id().x
let bk = group_id().y
let b = bk / p.kv_heads
let kh = bk - b * p.kv_heads
{visible}let first = c * {CHUNK}u32
{live} {{
let qb = p.q_off + b * p.q_sb + kh * {group}u32 * p.q_sh
for i in 0..{qloads}u32 {{
let idx = tid + i * {CHUNK}u32
if idx < {qn}u32 {{
let g = idx / {d}u32
let dd = idx - g * {d}u32
qs[idx] = q[qb + g * p.q_sh + dd]
}}
}}
{key_of}let kr = min(key, p.tk - 1u32)
keys[tid] = select(ok, kr, p.tk)
barrier()
let kb = p.k_off + b * p.k_sb + kh * p.k_sh + kr * p.k_st
let sc: array<f32, {group}>
for g in 0..{group}u32 {{
sc[g] = 0.0
}}
for d in 0..{d}u32 {{
let kv = k[kb + d]
for g in 0..{group}u32 {{
sc[g] = sc[g] + qs[g * {d}u32 + d] * kv
}}
}}
let row0 = b * p.heads + kh * {group}u32
for g in 0..{group}u32 {{
let s = sc[g] * p.scale
{score}s = select(ok, s, {NEG})
let m = workgroup_reduce_max(s)
let e = select(s > -1.0e29, exp(s - m), 0.0)
let l = workgroup_reduce_add(e)
ps[g * {CHUNK}u32 + tid] = e
if tid == 0u32 {{
let slot = (row0 + g) * p.chunks + c
stats[slot * 2u32] = m
stats[slot * 2u32 + 1u32] = l
}}
}}
barrier()
if tid < {d}u32 {{
let acc: array<f32, {group}>
for g in 0..{group}u32 {{
acc[g] = 0.0
}}
let vb = p.v_off + b * p.v_sb + kh * p.v_sh + tid
for j in 0..{CHUNK}u32 {{
let kj = keys[j]
if kj < p.tk {{
let vv = v[vb + kj * p.v_st]
for g in 0..{group}u32 {{
acc[g] = acc[g] + ps[g * {CHUNK}u32 + j] * vv
}}
}}
}}
for g in 0..{group}u32 {{
part[((row0 + g) * p.chunks + c) * {d}u32 + tid] = acc[g]
}}
}}
}}
}}
",
        push = push(var, true),
        lens = lengths_param(var),
        pn = group * CHUNK,
        visible = visible(var),
        qloads = qn.div_ceil(CHUNK),
        key_of = key_of(var),
        live = if var.paged {
            "let vt = p.npages * p.page\nif first < vt"
        } else {
            "if first < n && first + {CHUNK}u32 > start"
        }
        .replace("{CHUNK}", &CHUNK.to_string()),
    )
}

fn merge_source(ty: &str, d: usize, var: &DecodeVariant) -> String {
    format!(
        "{push}
@workgroup_size({CHUNK})
kernel attn_decode_merge({lens}part: device buffer<f32>, stats: device buffer<f32>, out: device mut buffer<{ty}>, lse: device mut buffer<f32>, p: P, id: global_id) {{
let row = group_id().x
let tid = local_id().x
let b = row / p.heads
{range}
let used = c1 - min(c0, c1)
let base = row * p.chunks + c0
let mx: f32 = {NEG}
for i in 0..used {{
mx = max(mx, stats[(base + i) * 2u32])
}}
let acc: f32 = 0.0
let total: f32 = 0.0
for i in 0..used {{
let w = exp(stats[(base + i) * 2u32] - mx)
total = total + w * stats[(base + i) * 2u32 + 1u32]
if tid < {d}u32 {{
acc = acc + w * part[(base + i) * {d}u32 + tid]
}}
}}
let safe = max(total, 1.0e-30)
if tid < {d}u32 {{
out[row * {d}u32 + tid] = acc / safe
}}
if tid == 0u32 {{
lse[row] = mx + log(safe)
}}
}}
",
        push = push(var, false),
        lens = lengths_param(var),
        range = if var.paged {
            "let c0: u32 = 0u32\nlet c1 = p.chunks\n".to_string()
        } else {
            format!(
                "{}let c0 = start / {CHUNK}u32\nlet c1 = (n + {}u32) / {CHUNK}u32\n",
                visible(var),
                CHUNK - 1
            )
        },
    )
}

impl Gpu {
    /// Whether [`Gpu::attention_decode_dev`] takes heads of `dim` features with `group`
    /// query heads per key head.
    pub(crate) fn decode_fits(dim: usize, group: usize) -> bool {
        dim > 0 && dim <= MAX_HEAD_DIM && (1..=MAX_DECODE_GROUP).contains(&group)
    }

    /// Attention of one query per head over many keys, split into chunks of keys run in
    /// parallel and merged by their softmax statistics. Each workgroup reads one chunk of
    /// one key head once for every query head sharing it. The query sits after the last
    /// visible key: the first `lengths[b]` (or all `tk`) keys, less those a window drops.
    /// Gives the output `[batch, heads, 1, dim]` and each row's log-sum-exp in `f32`.
    pub(crate) fn attention_decode_dev(
        &self,
        views: [&AttentionView<'_>; 3],
        inputs: DecodeInputs<'_>,
        shape: &AttentionShape,
        var: &DecodeVariant,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "attention_decode";
        let [q, k, v] = views;
        let dtype = q.buf.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, k.buf.dtype(), dtype)?;
        expect_dtype(op, v.buf.dtype(), dtype)?;
        let AttentionShape {
            batch,
            heads,
            kv_heads,
            tq,
            tk,
            dim,
            scale,
            batched_mask,
            ..
        } = *shape;
        let bad = || DeviceError::InvalidShape { op };
        if tq != 1
            || kv_heads == 0
            || heads % kv_heads != 0
            || !Self::decode_fits(dim, heads / kv_heads)
            || var.lengths != inputs.lengths.is_some()
            || var.starts != inputs.starts.is_some()
            || var.mask != inputs.mask.is_some()
            || var.alibi != inputs.slopes.is_some()
            || var.paged != inputs.pages.is_some()
            || !(var.softcap >= 0.0 && var.softcap.is_finite())
        {
            return Err(bad());
        }
        let group = heads / kv_heads;
        let span = match inputs.pages {
            Some(t) => {
                expect_dtype(op, t.buf.dtype(), numina::DType::I32)?;
                if t.size == 0
                    || (t.heads != 1 && t.heads != kv_heads)
                    || Some(t.buf.len()) != batch.checked_mul(t.heads * t.count)
                {
                    return Err(bad());
                }
                t.count.checked_mul(t.size).ok_or(bad())?
            }
            None => tk,
        };
        let chunks = span.div_ceil(CHUNK);
        let rows = batch.checked_mul(heads).ok_or(bad())?;
        if batch * kv_heads > MAX_GROUPS_Y
            || rows
                .checked_mul(chunks.max(1))
                .and_then(|r| r.checked_mul(dim))
                .is_none_or(|n| u32::try_from(n).is_err())
            || !fits(q, [batch, heads, 1], dim)
            || !fits(k, [batch, kv_heads, tk], dim)
            || !fits(v, [batch, kv_heads, tk], dim)
        {
            return Err(bad());
        }
        let len_sb = match inputs.lengths {
            Some(lens) if lens.len() == batch => 1,
            Some(lens) if lens.len() == 1 => 0,
            Some(_) => return Err(bad()),
            None => 0,
        };
        if let Some(lens) = inputs.lengths {
            expect_dtype(op, lens.dtype(), numina::DType::I32)?;
        }
        let st_sb = match inputs.starts {
            Some(st) if st.len() == batch => 1,
            Some(st) if st.len() == 1 => 0,
            Some(_) => return Err(bad()),
            None => 0,
        };
        if let Some(st) = inputs.starts {
            expect_dtype(op, st.dtype(), numina::DType::I32)?;
        }
        if let Some(mask) = inputs.mask {
            expect_dtype(op, mask.dtype(), dtype)?;
            if mask.len() != if batched_mask { batch * tk } else { tk } {
                return Err(bad());
            }
        }
        if let Some(slopes) = inputs.slopes {
            expect_dtype(op, slopes.dtype(), numina::DType::F32)?;
            if slopes.len() != heads {
                return Err(bad());
            }
        }
        let out = self.alloc_dev_dtype(rows * dim, dtype)?;
        let lse = self.alloc_dev_dtype(rows, numina::DType::F32)?;
        if rows * dim == 0 {
            return Ok((out, lse));
        }
        let part = self.alloc_dev_dtype(rows * chunks.max(1) * dim, numina::DType::F32)?;
        let stats = self.alloc_dev_dtype(rows * chunks.max(1) * 2, numina::DType::F32)?;
        let word = |v: usize| count(op, v);
        let head = [word(heads)?, word(kv_heads)?, word(tk)?, word(len_sb)?];
        let mut scalars = head.to_vec();
        scalars.push(Scalar::F32(scale));
        scalars.extend([word(q.offset)?, word(q.strides[0])?, word(q.strides[1])?]);
        for view in [k, v] {
            scalars.extend([
                word(view.offset)?,
                word(view.strides[0])?,
                word(view.strides[1])?,
                word(view.strides[2])?,
            ]);
        }
        scalars.push(word(if batched_mask { tk } else { 0 })?);
        scalars.push(word(chunks)?);
        let mut tail = Vec::new();
        if var.window > 0 {
            tail.push(word(var.window)?);
        }
        if var.starts {
            tail.push(word(st_sb)?);
        }
        scalars.extend(tail.iter().copied());
        if var.softcap > 0.0 {
            scalars.push(Scalar::F32(var.softcap));
        }
        if let Some(t) = inputs.pages {
            let sh = if t.heads == 1 { 0 } else { t.count };
            scalars.extend([
                word(t.count)?,
                word(t.size)?,
                word(t.heads * t.count)?,
                word(sh)?,
            ]);
            word(span)?;
            word(tk + t.size)?;
        }
        let mut buffers = vec![q.buf, k.buf, v.buf];
        buffers.extend(inputs.lengths);
        buffers.extend(inputs.starts);
        buffers.extend(inputs.pages.map(|t| t.buf));
        buffers.extend(inputs.mask);
        buffers.extend(inputs.slopes);
        buffers.extend([&part, &stats]);
        let key = dim as u64 | (group as u64) << 8 | var.flags() << 16;
        let too_big = || DeviceError::SizeOverflow { op };
        if chunks > 0 {
            self.launch_grid(
                Kernel::new("attn_decode", ty).with(key),
                || Ok(split_source(ty, dim, group, var)),
                &buffers,
                &scalars,
                [
                    u32::try_from(chunks).map_err(|_| too_big())?,
                    u32::try_from(batch * kv_heads).map_err(|_| too_big())?,
                    1,
                ],
            )?;
        }
        let mut merge_scalars = head.to_vec();
        merge_scalars.push(word(chunks)?);
        merge_scalars.extend(tail);
        let mut buffers: Vec<&DeviceBuffer> = inputs.lengths.into_iter().collect();
        buffers.extend(inputs.starts);
        buffers.extend([&part, &stats, &out, &lse]);
        self.launch_grid(
            Kernel::new("attn_decode_merge", ty).with(key),
            || Ok(merge_source(ty, dim, var)),
            &buffers,
            &merge_scalars,
            [u32::try_from(rows).map_err(|_| too_big())?, 1, 1],
        )?;
        Ok((out, lse))
    }
}
