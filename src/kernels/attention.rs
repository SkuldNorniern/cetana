use zengpu::{BackendPreference, Bindings, Scalar};

use super::launch::{count, groups_for};
use super::walk::float_buffer;
use super::{flash, flash_mma, flash_staged};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};

pub(crate) const MAX_HEAD_DIM: usize = 128;
pub(super) const MAX_GROUPS_Y: usize = 65535;

/// Where one `[batch, heads, time, dim]` operand lives in its buffer: the offset of its
/// first element and the element strides of its batch, head and time axes. The `dim` axis
/// is contiguous.
#[derive(Clone, Copy)]
pub(crate) struct AttentionView<'a> {
    pub buf: &'a DeviceBuffer,
    pub offset: usize,
    pub strides: [usize; 3],
}

/// Gradients of the queries, keys and values: one `[batch, time, 3, heads, dim]` buffer,
/// laid out like the fused projection that made them, or one buffer each, `[batch, heads,
/// time, dim]`, with key and value gradients per query head.
pub(crate) enum AttentionGrads {
    Packed(DeviceBuffer),
    Split(DeviceBuffer, DeviceBuffer, DeviceBuffer),
}

/// Extents and options shared by the attention kernels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttentionShape {
    pub batch: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub tq: usize,
    pub tk: usize,
    pub dim: usize,
    pub causal: bool,
    pub scale: f32,
    pub batched_mask: bool,
}

use flash::PUSH;

pub(super) const NEG: &str = "-1.0e30";

pub(super) const PROLOGUE: &str = "let tid = local_id().x
let bh = group_id().y
let b = bh / p.heads
let h = bh - b * p.heads
let kh = h / p.group
let m_base = b * p.m_sb
let shift = p.tk - p.tq
let q_base = p.q_off + b * p.q_sb + h * p.q_sh
let k_base = p.k_off + b * p.k_sb + kh * p.k_sh
let v_base = p.v_off + b * p.v_sb + kh * p.v_sh
";

fn forward_source(ty: &str, d: usize, rows: usize, keys: usize) -> String {
    let loads = keys * d / rows;
    format!(
        "{PUSH}
@workgroup_size({rows})
kernel attn_fwd(q: device buffer<{ty}>, k: device buffer<{ty}>, v: device buffer<{ty}>, mask: device buffer<{ty}>, out: device mut buffer<{ty}>, lse: device mut buffer<f32>, p: P, id: global_id) {{
shared ks: array<f32, {kv}>
shared vs: array<f32, {kv}>
{PROLOGUE}{layout}let row = group_id().x * {rows}u32 + tid
let qr: array<f32, {d}>
let o: array<f32, {d}>
if row < p.tq {{
for d in 0..{d}u32 {{
qr[d] = q[q_base + row * p.q_st + d]
}}
}}
let m: f32 = {NEG}
let denom: f32 = 0.0
let last = min(group_id().x * {rows}u32 + {rows}u32, p.tq)
let limit = select(p.causal == 1u32, min(p.tk, last + shift), p.tk)
let tiles = (limit + {keys}u32 - 1u32) / {keys}u32
for t in 0..tiles {{
let j0 = t * {keys}u32
for l in 0..{loads}u32 {{
let idx = tid + l * {rows}u32
let kr = idx / {d}u32
let dd = idx - kr * {d}u32
let key = j0 + kr
let kv: f32 = 0.0
let vv: f32 = 0.0
if key < p.tk {{
kv = k[k_base + key * p.k_st + dd]
vv = v[v_base + key * p.v_st + dd]
}}
ks[idx] = kv
vs[idx] = vv
}}
barrier()
let sc: array<f32, {keys}>
let mt: f32 = {NEG}
for jj in 0..{keys}u32 {{
let key = j0 + jj
let dot: f32 = 0.0
for d in 0..{d}u32 {{
dot = dot + qr[d] * ks[jj * {d}u32 + d]
}}
let s = dot * p.scale
if (p.flags & 1u32) == 1u32 {{
if row < p.tq && key < p.tk {{
s = s + mask[m_base + row * p.tk + key]
}}
}}
let ok = key < p.tk && row < p.tq && (p.causal == 0u32 || key <= row + shift)
s = select(ok, s, {NEG})
sc[jj] = s
mt = max(mt, s)
}}
let mn = max(m, mt)
let alpha = exp(m - mn)
denom = denom * alpha
for d in 0..{d}u32 {{
o[d] = o[d] * alpha
}}
for jj in 0..{keys}u32 {{
let s = sc[jj]
let pj = select(s > -1.0e29, exp(s - mn), 0.0)
denom = denom + pj
for d in 0..{d}u32 {{
o[d] = o[d] + pj * vs[jj * {d}u32 + d]
}}
}}
m = mn
barrier()
}}
if row < p.tq {{
let inv = 1.0 / max(denom, 1.0e-30)
let ob = b * o_sb + h * o_sh + row * o_st
for d in 0..{d}u32 {{
out[ob + d] = o[d] * inv
}}
lse[bh * p.tq + row] = m + log(max(denom, 1.0e-30))
}}
}}
",
        kv = keys * d,
        layout = flash::layout(d),
    )
}

/// Threads of a delta launch's workgroup, as [`groups_for`] counts them.
pub(super) const DELTA_BLOCK: usize = super::launch::BLOCK as usize;

/// `delta[i] = dot(dout_i, out_i)`, a subgroup of `lanes` per row; `interleaved` reads rows
/// stored `[batch, time, heads, dim]`.
pub(super) fn delta_source(ty: &str, d: usize, interleaved: bool, lanes: usize) -> String {
    let (push, start) = match interleaved {
        true => (
            "n: u32, heads: u32, tq: u32",
            "let bh = row / p.tq\nlet r = row - bh * p.tq\nlet b = bh / p.heads\nlet first = (b * p.tq + r) * p.heads + bh - b * p.heads",
        ),
        false => ("n: u32", "let first = row"),
    };
    format!(
        "push P {{ {push} }}
@workgroup_size({DELTA_BLOCK})
kernel attn_delta(dout: device buffer<{ty}>, out: device buffer<{ty}>, delta: device mut buffer<f32>, p: P, id: global_id) {{
let lane = local_id().x % {lanes}u32
let wanted = group_id().x * {waves}u32 + local_id().x / {lanes}u32
let row = min(wanted, p.n - 1u32)
{start}
let at = first * {d}u32
let acc: f32 = 0.0
for c in 0..{chunks}u32 {{
let j = c * {lanes}u32 + lane
if j < {d}u32 {{
acc = acc + dout[at + j] * out[at + j]
}}
}}
let total = subgroup_reduce_add(acc)
if lane == 0u32 && wanted < p.n {{
delta[row] = total
}}
}}
",
        waves = DELTA_BLOCK / lanes,
        chunks = d.div_ceil(lanes),
    )
}

fn dq_source(ty: &str, d: usize, rows: usize, keys: usize) -> String {
    let loads = keys * d / rows;
    format!(
        "{PUSH}
@workgroup_size({rows})
kernel attn_dq(q: device buffer<{ty}>, k: device buffer<{ty}>, v: device buffer<{ty}>, mask: device buffer<{ty}>, dout: device buffer<{ty}>, lse: device buffer<f32>, delta: device buffer<f32>, dq: device mut buffer<{ty}>, p: P, id: global_id) {{
shared ks: array<f32, {kv}>
shared vs: array<f32, {kv}>
{PROLOGUE}{layout}let row = group_id().x * {rows}u32 + tid
let qr: array<f32, {d}>
let dor: array<f32, {d}>
let acc: array<f32, {d}>
let lr: f32 = 0.0
let dl: f32 = 0.0
if row < p.tq {{
for d in 0..{d}u32 {{
qr[d] = q[q_base + row * p.q_st + d]
dor[d] = dout[b * o_sb + h * o_sh + row * o_st + d]
}}
lr = lse[bh * p.tq + row]
dl = delta[bh * p.tq + row]
}}
let last = min(group_id().x * {rows}u32 + {rows}u32, p.tq)
let limit = select(p.causal == 1u32, min(p.tk, last + shift), p.tk)
let tiles = (limit + {keys}u32 - 1u32) / {keys}u32
for t in 0..tiles {{
let j0 = t * {keys}u32
for l in 0..{loads}u32 {{
let idx = tid + l * {rows}u32
let kr = idx / {d}u32
let dd = idx - kr * {d}u32
let key = j0 + kr
let kv: f32 = 0.0
let vv: f32 = 0.0
if key < p.tk {{
kv = k[k_base + key * p.k_st + dd]
vv = v[v_base + key * p.v_st + dd]
}}
ks[idx] = kv
vs[idx] = vv
}}
barrier()
for jj in 0..{keys}u32 {{
let key = j0 + jj
let dot: f32 = 0.0
let dp: f32 = 0.0
for d in 0..{d}u32 {{
dot = dot + qr[d] * ks[jj * {d}u32 + d]
dp = dp + dor[d] * vs[jj * {d}u32 + d]
}}
let s = dot * p.scale
if (p.flags & 1u32) == 1u32 {{
if row < p.tq && key < p.tk {{
s = s + mask[m_base + row * p.tk + key]
}}
}}
let ok = key < p.tk && row < p.tq && (p.causal == 0u32 || key <= row + shift)
let pj = select(ok, exp(s - lr), 0.0)
let ds = pj * (dp - dl)
for d in 0..{d}u32 {{
acc[d] = acc[d] + ds * ks[jj * {d}u32 + d]
}}
}}
barrier()
}}
if row < p.tq {{
for d in 0..{d}u32 {{
dq[b * dq_sb + h * dq_sh + row * w_st + d] = acc[d] * p.scale
}}
}}
}}
",
        kv = keys * d,
        layout = flash::layout(d),
    )
}

/// Queries `attn_dkv` stages per step: 32 for heads up to 64 wide, else 16, halved until its
/// shared arrays fit `limit` bytes (48 KiB of static shared memory on CUDA) while every lane
/// still loads the same number of query values.
pub(super) fn dkv_queries(d: usize, rows: usize, limit: u32) -> usize {
    let bytes = |queries: usize| 4 * (2 * rows * (d + 1) + 2 * queries * d + 2 * queries);
    let mut queries = if d <= 64 { 32 } else { 16 };
    while queries > 1 && bytes(queries) > limit as usize && (queries / 2 * d) % rows == 0 {
        queries /= 2;
    }
    queries
}

fn dkv_source(ty: &str, d: usize, rows: usize, queries: usize) -> String {
    let pitch = d + 1;
    let loads = queries * d / rows;
    format!(
        "{PUSH}
@workgroup_size({rows})
kernel attn_dkv(q: device buffer<{ty}>, k: device buffer<{ty}>, v: device buffer<{ty}>, mask: device buffer<{ty}>, dout: device buffer<{ty}>, lse: device buffer<f32>, delta: device buffer<f32>, dk: device mut buffer<{ty}>, dv: device mut buffer<{ty}>, p: P, id: global_id) {{
shared ksh: array<f32, {kr}>
shared vsh: array<f32, {kr}>
shared qs: array<f32, {qd}>
shared dos: array<f32, {qd}>
shared ls: array<f32, {queries}>
shared dls: array<f32, {queries}>
{PROLOGUE}{layout}let col = group_id().x * {rows}u32 + tid
let dka: array<f32, {d}>
let dva: array<f32, {d}>
for d in 0..{d}u32 {{
let kx: f32 = 0.0
let vx: f32 = 0.0
if col < p.tk {{
kx = k[k_base + col * p.k_st + d]
vx = v[v_base + col * p.v_st + d]
}}
ksh[tid * {pitch}u32 + d] = kx
vsh[tid * {pitch}u32 + d] = vx
}}
let first = group_id().x * {rows}u32
let start = select(p.causal == 1u32 && first > shift, first - shift, 0u32)
let t0 = start / {queries}u32
let tiles = (p.tq + {queries}u32 - 1u32) / {queries}u32
for tt in 0..(tiles - min(t0, tiles)) {{
let t = t0 + tt
for l in 0..{loads}u32 {{
let idx = tid + l * {rows}u32
let qi = idx / {d}u32
let dd = idx - qi * {d}u32
let r = t * {queries}u32 + qi
let qx: f32 = 0.0
let gx: f32 = 0.0
if r < p.tq {{
qx = q[q_base + r * p.q_st + dd]
gx = dout[b * o_sb + h * o_sh + r * o_st + dd]
}}
qs[idx] = qx
dos[idx] = gx
}}
if tid < {queries}u32 {{
let r = t * {queries}u32 + tid
let lv: f32 = 0.0
let dv2: f32 = 0.0
if r < p.tq {{
lv = lse[bh * p.tq + r]
dv2 = delta[bh * p.tq + r]
}}
ls[tid] = lv
dls[tid] = dv2
}}
barrier()
for ii in 0..{queries}u32 {{
let r = t * {queries}u32 + ii
let dot: f32 = 0.0
let dp: f32 = 0.0
for d in 0..{d}u32 {{
dot = dot + ksh[tid * {pitch}u32 + d] * qs[ii * {d}u32 + d]
dp = dp + vsh[tid * {pitch}u32 + d] * dos[ii * {d}u32 + d]
}}
let s = dot * p.scale
if (p.flags & 1u32) == 1u32 {{
if r < p.tq && col < p.tk {{
s = s + mask[m_base + r * p.tk + col]
}}
}}
let ok = col < p.tk && r < p.tq && (p.causal == 0u32 || col <= r + shift)
let pj = select(ok, exp(s - ls[ii]), 0.0)
let ds = pj * (dp - dls[ii])
for d in 0..{d}u32 {{
dva[d] = dva[d] + pj * dos[ii * {d}u32 + d]
dka[d] = dka[d] + ds * qs[ii * {d}u32 + d]
}}
}}
barrier()
}}
if col < p.tk {{
for d in 0..{d}u32 {{
dk[dk_off + b * kv_sb + h * kv_sh + col * w_st + d] = dka[d] * p.scale
dv[dv_off + b * kv_sb + h * kv_sh + col * w_st + d] = dva[d]
}}
}}
}}
",
        kr = rows * pitch,
        qd = queries * d,
        layout = flash::layout(d),
    )
}

const SPLIT: usize = 128;

fn split_source(ty: &str, d: usize) -> String {
    let push = PUSH.replace(" }", ", chunks: u32 }");
    format!(
        "{push}
@workgroup_size({SPLIT})
kernel attn_split(q: device buffer<{ty}>, k: device buffer<{ty}>, v: device buffer<{ty}>, mask: device buffer<{ty}>, part: device mut buffer<f32>, stats: device mut buffer<f32>, p: P, id: global_id) {{
shared qs: array<f32, {d}>
shared ps: array<f32, {SPLIT}>
{PROLOGUE}let c = group_id().x
if tid < {d}u32 {{
qs[tid] = q[q_base + tid]
}}
barrier()
let first = c * {SPLIT}u32
let key = first + tid
let s: f32 = {NEG}
if key < p.tk {{
let dot: f32 = 0.0
for d in 0..{d}u32 {{
dot = dot + qs[d] * k[k_base + key * p.k_st + d]
}}
s = dot * p.scale
if (p.flags & 1u32) == 1u32 {{
s = s + mask[m_base + key]
}}
}}
let m = workgroup_reduce_max(s)
let e = select(s > -1.0e29, exp(s - m), 0.0)
let l = workgroup_reduce_add(e)
ps[tid] = e
barrier()
let slot = bh * p.chunks + c
if tid < {d}u32 {{
let n = min({SPLIT}u32, p.tk - first)
let acc: f32 = 0.0
for j in 0..n {{
acc = acc + ps[j] * v[v_base + (first + j) * p.v_st + tid]
}}
part[slot * {d}u32 + tid] = acc
}}
if tid == 0u32 {{
stats[slot * 2u32] = m
stats[slot * 2u32 + 1u32] = l
}}
}}
"
    )
}

fn merge_source(ty: &str, d: usize) -> String {
    format!(
        "push P {{ chunks: u32 }}
@workgroup_size({SPLIT})
kernel attn_merge(part: device buffer<f32>, stats: device buffer<f32>, out: device mut buffer<{ty}>, lse: device mut buffer<f32>, p: P, id: global_id) {{
let bh = group_id().x
let tid = local_id().x
let base = bh * p.chunks
let mx: f32 = {NEG}
for c in 0..p.chunks {{
mx = max(mx, stats[(base + c) * 2u32])
}}
let acc: f32 = 0.0
let total: f32 = 0.0
for c in 0..p.chunks {{
let w = exp(stats[(base + c) * 2u32] - mx)
total = total + w * stats[(base + c) * 2u32 + 1u32]
if tid < {d}u32 {{
acc = acc + w * part[(base + c) * {d}u32 + tid]
}}
}}
let safe = max(total, 1.0e-30)
if tid < {d}u32 {{
out[bh * {d}u32 + tid] = acc / safe
}}
if tid == 0u32 {{
lse[bh] = mx + log(safe)
}}
}}
"
    )
}

pub(super) fn fits(view: &AttentionView<'_>, [batch, heads, time]: [usize; 3], dim: usize) -> bool {
    if batch == 0 || heads == 0 || time == 0 || dim == 0 {
        return true;
    }
    let reach = || {
        let mut last = view.offset;
        for (extent, stride) in [batch, heads, time].iter().zip(&view.strides) {
            last = last.checked_add((extent - 1).checked_mul(*stride)?)?;
        }
        last.checked_add(dim - 1)
    };
    reach().is_some_and(|last| last < view.buf.len() && u32::try_from(last).is_ok())
}

pub(super) fn words(op: &'static str, view: &AttentionView<'_>) -> DeviceResult<[Scalar; 4]> {
    let word = |v: usize| count(op, v);
    Ok([
        word(view.offset)?,
        word(view.strides[0])?,
        word(view.strides[1])?,
        word(view.strides[2])?,
    ])
}

fn wmma_vectors(
    plan: &Plan,
    indices: &[u32],
    [q, k, v]: [&DeviceBuffer; 3],
    dout: Option<&DeviceBuffer>,
) -> Vec<u32> {
    let mut all = indices.to_vec();
    if plan.flavor.is_some() {
        all.extend([q.buf.index(), k.buf.index(), v.buf.index()]);
        all.extend(dout.map(|d| d.buf.index()));
    } else if let Some(d) = dout {
        all.insert(4, d.buf.index());
    }
    all
}

struct Plan {
    ty: &'static str,
    scalars: Vec<Scalar>,
    rows: usize,
    /// Set when the launch runs on wave matrix instructions.
    flavor: Option<Flavor>,
}

/// Which wave matrix kernels a launch takes, by fragment layout.
#[derive(Clone, Copy)]
enum Flavor {
    /// HIP's wave32 layout, `flash.rs`.
    Wave32,
    /// CUDA's `mma.sync` layout, `flash_mma.rs`.
    Mma,
    /// No assumed layout, `flash_staged.rs`.
    Staged,
}

impl Gpu {
    /// Whether attention of `dim`-wide heads in `dtype` runs on wave matrix instructions.
    pub(crate) fn attention_wmma(&self, dtype: numina::DType, dim: usize) -> bool {
        dtype == numina::DType::BF16 && flash::supported_dim(dim) && self.bf16_fragment_kernels()
    }

    fn attention_plan(
        &self,
        op: &'static str,
        shape: &AttentionShape,
        [q, k, v]: [&AttentionView<'_>; 3],
        mask: Option<&DeviceBuffer>,
        packed: bool,
    ) -> DeviceResult<Plan> {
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
            causal,
            scale,
            batched_mask,
        } = *shape;
        let bad = || DeviceError::InvalidShape { op };
        if dim == 0
            || dim > MAX_HEAD_DIM
            || dim % 8 != 0
            || (causal && tk < tq)
            || kv_heads == 0
            || heads % kv_heads != 0
        {
            return Err(bad());
        }
        let groups = batch.checked_mul(heads).ok_or(bad())?;
        if groups > MAX_GROUPS_Y
            || batch
                .checked_mul(heads)
                .and_then(|g| g.checked_mul(tq.max(tk)))
                .and_then(|g| g.checked_mul(dim))
                .is_none_or(|n| u32::try_from(n).is_err())
        {
            return Err(bad());
        }
        if !fits(q, [batch, heads, tq], dim)
            || !fits(k, [batch, kv_heads, tk], dim)
            || !fits(v, [batch, kv_heads, tk], dim)
        {
            return Err(bad());
        }
        if let Some(mask) = mask {
            expect_dtype(op, mask.dtype(), dtype)?;
            let rows = if batched_mask { batch * tq } else { tq };
            if mask.len() != rows * tk {
                return Err(bad());
            }
        }
        let mut scalars = vec![
            count(op, heads)?,
            count(op, tq)?,
            count(op, tk)?,
            Scalar::F32(scale),
            Scalar::U32(u32::from(causal)),
            Scalar::U32(u32::from(mask.is_some()) | u32::from(packed) << 1),
        ];
        for view in [q, k, v] {
            scalars.extend(words(op, view)?);
        }
        scalars.push(count(op, heads / kv_heads)?);
        scalars.push(count(op, if batched_mask { tq * tk } else { 0 })?);
        // The layout is the device's own, not that of `kernel_backend()`; only HIP's staged
        // test run differs.
        let flavor = self.attention_wmma(dtype, dim).then(|| {
            if self.backend == BackendPreference::Cuda {
                Flavor::Mma
            } else if self.fragment_layout_known() {
                Flavor::Wave32
            } else {
                Flavor::Staged
            }
        });
        Ok(Plan {
            ty,
            scalars,
            rows: if flavor.is_some() {
                flash::ROWS
            } else if dim <= 64 {
                64
            } else {
                32
            },
            flavor,
        })
    }

    /// Scaled dot-product attention over `[batch, heads, time, dim]` operands with an
    /// optional causal mask, aligned so the last query sees every key, and an optional
    /// additive `[tq, tk]` mask. Gives the output, stored `[batch, time, heads, dim]`, and
    /// each row's log-sum-exp in `f32`.
    pub(crate) fn attention_dev(
        &self,
        views: [&AttentionView<'_>; 3],
        mask: Option<&DeviceBuffer>,
        shape: &AttentionShape,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "attention";
        let plan = self.attention_plan(op, shape, views, mask, false)?;
        let AttentionShape {
            batch,
            heads,
            tq,
            dim,
            ..
        } = *shape;
        let dtype = views[0].buf.dtype();
        let out = self.alloc_dev_dtype(batch * heads * tq * dim, dtype)?;
        let lse = self.alloc_dev_dtype(batch * heads * tq, numina::DType::F32)?;
        if batch * heads * tq * dim == 0 {
            return Ok((out, lse));
        }
        if shape.tk == 0 {
            self.zero_dev(&out)?;
            return Ok((out, lse));
        }
        if tq == 1 && shape.tk > SPLIT {
            return self.attention_split(views, mask, shape, plan, (out, lse));
        }
        let keys = if dim <= 64 { 32 } else { 16 };
        let pipeline = match plan.flavor {
            Some(Flavor::Wave32) => self.pipeline_text(
                Kernel::new("attn_fwd_wmma", "bf16").with(dim as u64),
                || Ok(flash::forward_source(dim)),
                [flash::THREADS as u32, 1, 1],
            )?,
            Some(Flavor::Mma) => self.pipeline_text(
                Kernel::new("attn_fwd_mma", "bf16").with(dim as u64),
                || Ok(flash_mma::forward_source(dim)),
                [flash::THREADS as u32, 1, 1],
            )?,
            Some(Flavor::Staged) => self.pipeline_text(
                Kernel::new("attn_fwd_staged", "bf16").with(dim as u64),
                || Ok(flash_staged::forward_source(dim)),
                [flash::THREADS as u32, 1, 1],
            )?,
            None => self.pipeline_text(
                Kernel::new("attn_fwd", plan.ty).with(dim as u64),
                || Ok(forward_source(plan.ty, dim, plan.rows, keys)),
                [plan.rows as u32, 1, 1],
            )?,
        };
        let mask_buf = mask.unwrap_or(views[0].buf);
        let indices = [
            views[0].buf.buf.index(),
            views[1].buf.buf.index(),
            views[2].buf.buf.index(),
            mask_buf.buf.index(),
            out.buf.index(),
            lse.buf.index(),
        ];
        let indices = wmma_vectors(
            &plan,
            &indices,
            [views[0].buf, views[1].buf, views[2].buf],
            None,
        );
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &plan.scalars,
        };
        let grid = [
            u32::try_from(tq.div_ceil(plan.rows)).map_err(|_| DeviceError::SizeOverflow { op })?,
            (batch * heads) as u32,
            1,
        ];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        Ok((out, lse))
    }

    /// One query row per head over many keys: chunks of keys run in parallel and a second
    /// kernel merges their partial outputs by their softmax statistics.
    fn attention_split(
        &self,
        views: [&AttentionView<'_>; 3],
        mask: Option<&DeviceBuffer>,
        shape: &AttentionShape,
        plan: Plan,
        (out, lse): (DeviceBuffer, DeviceBuffer),
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "attention";
        let (dim, rows) = (shape.dim, shape.batch * shape.heads);
        let chunks = shape.tk.div_ceil(SPLIT);
        let part = self.alloc_dev_dtype(rows * chunks * dim, numina::DType::F32)?;
        let stats = self.alloc_dev_dtype(rows * chunks * 2, numina::DType::F32)?;
        let mut scalars = plan.scalars;
        scalars.push(count(op, chunks)?);
        let pipeline = self.pipeline_text(
            Kernel::new("attn_split", plan.ty).with(dim as u64),
            || Ok(split_source(plan.ty, dim)),
            [SPLIT as u32, 1, 1],
        )?;
        let mask_buf = mask.unwrap_or(views[0].buf);
        let indices = [
            views[0].buf.buf.index(),
            views[1].buf.buf.index(),
            views[2].buf.buf.index(),
            mask_buf.buf.index(),
            part.buf.index(),
            stats.buf.index(),
        ];
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &scalars,
        };
        let too_big = || DeviceError::SizeOverflow { op };
        let grid = [
            u32::try_from(chunks).map_err(|_| too_big())?,
            u32::try_from(rows).map_err(|_| too_big())?,
            1,
        ];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        let pipeline = self.pipeline_text(
            Kernel::new("attn_merge", plan.ty).with(dim as u64),
            || Ok(merge_source(plan.ty, dim)),
            [SPLIT as u32, 1, 1],
        )?;
        let indices = [
            part.buf.index(),
            stats.buf.index(),
            out.buf.index(),
            lse.buf.index(),
        ];
        let scalars = [count(op, chunks)?];
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &scalars,
        };
        let grid = [u32::try_from(rows).map_err(|_| too_big())?, 1, 1];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        Ok((out, lse))
    }

    /// Gradients of [`Gpu::attention_dev`] with respect to the queries, keys and values,
    /// recomputed from the saved output and log-sum-exp, the output and its gradient both
    /// stored `[batch, time, heads, dim]`. Without
    /// grouped heads and with as many keys as queries the gradients come
    /// [`AttentionGrads::Packed`]; otherwise key and value gradients come per query head and
    /// heads sharing a key head are summed by the caller.
    pub(crate) fn attention_backward_dev(
        &self,
        views: [&AttentionView<'_>; 3],
        mask: Option<&DeviceBuffer>,
        saved: [&DeviceBuffer; 3],
        shape: &AttentionShape,
    ) -> DeviceResult<AttentionGrads> {
        let op = "attention_backward";
        let [out, lse, dout] = saved;
        let AttentionShape {
            batch,
            heads,
            tq,
            tk,
            dim,
            ..
        } = *shape;
        let dtype = views[0].buf.dtype();
        expect_dtype(op, out.dtype(), dtype)?;
        expect_dtype(op, dout.dtype(), dtype)?;
        expect_dtype(op, lse.dtype(), numina::DType::F32)?;
        let rows_q = batch * heads * tq;
        if out.len() != rows_q * dim || dout.len() != rows_q * dim || lse.len() != rows_q {
            return Err(DeviceError::InvalidShape { op });
        }
        let packed = heads == shape.kv_heads && tq == tk;
        let grads = if packed {
            AttentionGrads::Packed(self.alloc_dev_dtype(3 * rows_q * dim, dtype)?)
        } else {
            AttentionGrads::Split(
                self.alloc_dev_dtype(rows_q * dim, dtype)?,
                self.alloc_dev_dtype(batch * heads * tk * dim, dtype)?,
                self.alloc_dev_dtype(batch * heads * tk * dim, dtype)?,
            )
        };
        let [dq, dk, dv] = match &grads {
            AttentionGrads::Packed(all) => [all; 3],
            AttentionGrads::Split(dq, dk, dv) => [dq, dk, dv],
        };
        if rows_q * dim == 0 || tk == 0 {
            for buf in [dq, dk, dv] {
                self.zero_dev(buf)?;
            }
            return Ok(grads);
        }
        let plan = self.attention_plan(op, shape, views, mask, packed)?;
        let delta = self.alloc_dev_dtype(rows_q, numina::DType::F32)?;
        let lanes = self.subgroup();
        self.launch_groups(
            Kernel::new("attn_delta_interleaved", plan.ty).with(dim as u64 | (lanes as u64) << 32),
            || Ok(delta_source(plan.ty, dim, true, lanes)),
            &[dout, out, &delta],
            &[count(op, rows_q)?, count(op, heads)?, count(op, tq)?],
            groups_for(op, rows_q * lanes)?,
        )?;
        let mask_buf = mask.unwrap_or(views[0].buf);
        let too_big = || DeviceError::SizeOverflow { op };
        let grid_y = (batch * heads) as u32;
        let keys = if dim <= 64 { 32 } else { 16 };
        let pipeline = match plan.flavor {
            Some(Flavor::Wave32) => self.pipeline_text(
                Kernel::new("attn_dq_wmma", "bf16").with(dim as u64),
                || Ok(flash::dq_source(dim)),
                [flash::THREADS as u32, 1, 1],
            )?,
            Some(Flavor::Mma) => self.pipeline_text(
                Kernel::new("attn_dq_mma", "bf16").with(dim as u64),
                || Ok(flash_mma::dq_source(dim)),
                [flash::THREADS as u32, 1, 1],
            )?,
            Some(Flavor::Staged) => self.pipeline_text(
                Kernel::new("attn_dq_staged", "bf16").with(dim as u64),
                || Ok(flash_staged::dq_source(dim)),
                [flash::THREADS as u32, 1, 1],
            )?,
            None => self.pipeline_text(
                Kernel::new("attn_dq", plan.ty).with(dim as u64),
                || Ok(dq_source(plan.ty, dim, plan.rows, keys)),
                [plan.rows as u32, 1, 1],
            )?,
        };
        let indices = [
            views[0].buf.buf.index(),
            views[1].buf.buf.index(),
            views[2].buf.buf.index(),
            mask_buf.buf.index(),
            lse.buf.index(),
            delta.buf.index(),
            dq.buf.index(),
        ];
        let indices = wmma_vectors(
            &plan,
            &indices,
            [views[0].buf, views[1].buf, views[2].buf],
            Some(dout),
        );
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &plan.scalars,
        };
        let grid = [
            u32::try_from(tq.div_ceil(plan.rows)).map_err(|_| too_big())?,
            grid_y,
            1,
        ];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        let queries = dkv_queries(dim, plan.rows, self.device.compute_caps().shared_bytes);
        let pipeline = match plan.flavor {
            Some(Flavor::Wave32) => self.pipeline_text(
                Kernel::new("attn_dkv_wmma", "bf16").with(dim as u64),
                || Ok(flash::dkv_source(dim)),
                [flash::THREADS as u32, 1, 1],
            )?,
            Some(Flavor::Mma) => self.pipeline_text(
                Kernel::new("attn_dkv_mma", "bf16").with(dim as u64),
                || Ok(flash_mma::dkv_source(dim)),
                [flash::THREADS as u32, 1, 1],
            )?,
            Some(Flavor::Staged) => self.pipeline_text(
                Kernel::new("attn_dkv_staged", "bf16").with(dim as u64),
                || Ok(flash_staged::dkv_source(dim)),
                [flash::THREADS as u32, 1, 1],
            )?,
            None => self.pipeline_text(
                Kernel::new("attn_dkv", plan.ty).with(dim as u64 | (queries as u64) << 32),
                || Ok(dkv_source(plan.ty, dim, plan.rows, queries)),
                [plan.rows as u32, 1, 1],
            )?,
        };
        let indices = [
            views[0].buf.buf.index(),
            views[1].buf.buf.index(),
            views[2].buf.buf.index(),
            mask_buf.buf.index(),
            lse.buf.index(),
            delta.buf.index(),
            dk.buf.index(),
            dv.buf.index(),
        ];
        let indices = wmma_vectors(
            &plan,
            &indices,
            [views[0].buf, views[1].buf, views[2].buf],
            Some(dout),
        );
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &plan.scalars,
        };
        let grid = [
            u32::try_from(tk.div_ceil(plan.rows)).map_err(|_| too_big())?,
            grid_y,
            1,
        ];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        Ok(grads)
    }
}

#[cfg(test)]
mod tests {
    use super::dkv_queries;

    #[test]
    fn dkv_shared_arrays_fit_cuda_static_limit() {
        for (d, rows) in [(64, 64), (128, 32)] {
            let queries = dkv_queries(d, rows, 48 << 10);
            let bytes = 4 * (2 * rows * (d + 1) + 2 * queries * d + 2 * queries);
            assert!(bytes <= 48 << 10, "d {d}: {bytes} bytes");
            assert_eq!(queries * d % rows, 0);
        }
        assert_eq!(dkv_queries(64, 64, 64 << 10), 32);
    }
}
