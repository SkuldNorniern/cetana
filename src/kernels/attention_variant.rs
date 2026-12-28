use zengpu::hal::Scalar;

use super::attention::{
    AttentionShape, AttentionView, MAX_GROUPS_Y, MAX_HEAD_DIM, MaskLayout, NEG, PROLOGUE,
    delta_source, dkv_queries, fits, words,
};
use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};

/// What a variant kernel is compiled for: the causal mask and additive mask of
/// [`AttentionShape`], a sliding `window` of keys (zero for none), a `softcap` on the scaled
/// scores (zero for none), per-head ALiBi slopes, and packed sequences given by
/// `cu_seqlens` offsets along the time axis.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AttentionVariant {
    pub causal: bool,
    pub mask: bool,
    pub mask_heads: bool,
    pub window: usize,
    pub softcap: f32,
    pub alibi: bool,
    pub packed: bool,
}

impl AttentionVariant {
    fn flags(&self) -> u64 {
        u64::from(self.window > 0)
            | u64::from(self.softcap > 0.0) << 1
            | u64::from(self.alibi) << 2
            | u64::from(self.packed) << 3
            | u64::from(self.causal) << 4
            | u64::from(self.mask) << 5
            | u64::from(self.mask_heads) << 6
    }
}

/// Buffers a variant reads besides the queries, keys and values.
#[derive(Clone, Copy, Default)]
pub(crate) struct VariantInputs<'a> {
    pub mask: Option<&'a DeviceBuffer>,
    pub slopes: Option<&'a DeviceBuffer>,
    pub cu_seqlens: Option<&'a DeviceBuffer>,
}

fn push(var: &AttentionVariant) -> String {
    let mut s = String::from(
        "push P { heads: u32, tq: u32, tk: u32, scale: f32, q_off: u32, q_sb: u32, q_sh: u32, q_st: u32, k_off: u32, k_sb: u32, k_sh: u32, k_st: u32, v_off: u32, v_sb: u32, v_sh: u32, v_st: u32, group: u32, m_sb: u32",
    );
    if var.window > 0 {
        s.push_str(", window: u32");
    }
    if var.softcap > 0.0 {
        s.push_str(", softcap: f32");
    }
    if var.packed {
        s.push_str(", docs: u32");
    }
    s.push_str(" }");
    s
}

fn params(var: &AttentionVariant, ty: &str) -> String {
    let mut s = String::new();
    if var.mask {
        s.push_str(&format!("mask: device buffer<{ty}>, "));
    }
    if var.alibi {
        s.push_str("slopes: device buffer<f32>, ");
    }
    if var.packed {
        s.push_str("cu: device buffer<i32>, ");
    }
    s
}

/// Code giving `{n}_s` and `{n}_e`, the first and one past the last position of the packed
/// sequence holding position `pos`.
fn doc_of(var: &AttentionVariant, n: &str, pos: &str) -> String {
    if !var.packed {
        return String::new();
    }
    let clamp = |at: &str| format!("min(select(cu[{at}] < i32(0u32), 0u32, u32(cu[{at}])), p.tk)");
    format!(
        "let {n}_a: u32 = 0u32
let {n}_b: u32 = p.docs
let {n}_x = min({pos}, p.tk - 1u32)
for {n}_it in 0..32u32 {{
let {n}_m = ({n}_a + {n}_b) / 2u32
let {n}_go = {n}_a + 1u32 < {n}_b
let {n}_le = {c} <= {n}_x
{n}_b = select({n}_go && {n}_le, {n}_b, select({n}_go, {n}_m, {n}_b))
{n}_a = select({n}_go && {n}_le, {n}_m, {n}_a)
}}
let {n}_s = {lo}
let {n}_e = {hi}
",
        c = clamp(&format!("{n}_m")),
        lo = clamp(&format!("{n}_a")),
        hi = clamp(&format!("{n}_a + 1u32")),
    )
}

/// Whether query `r` sees key `j`; `doc` names the [`doc_of`] bounds of `r` or `j`, with
/// `by_row` telling which.
fn visible(var: &AttentionVariant, r: &str, j: &str, doc: &str, by_row: bool) -> String {
    let mut s = format!("{j} < p.tk && {r} < p.tq");
    if var.causal {
        s.push_str(&format!(" && {j} <= {r} + shift"));
    }
    if var.window > 0 {
        s.push_str(&format!(" && {r} + shift < {j} + p.window"));
        if !var.causal {
            s.push_str(&format!(" && {j} < {r} + shift + p.window"));
        }
    }
    if var.packed {
        let x = if by_row { j } else { r };
        s.push_str(&format!(" && {x} >= {doc}_s && {x} < {doc}_e"));
    }
    s
}

/// Code turning `s`, the scaled score of query `r` and key `j`, into the final score,
/// leaving the capped `tanh` in `tc`.
fn score(var: &AttentionVariant, r: &str, j: &str) -> String {
    let mut s = String::new();
    if var.softcap > 0.0 {
        s.push_str("let tc = tanh(s / p.softcap)\ns = p.softcap * tc\n");
    }
    if var.mask {
        s.push_str(&format!(
            "if {r} < p.tq && {j} < p.tk {{\ns = s + mask[m_base + {r} * p.tk + {j}]\n}}\n"
        ));
    }
    if var.alibi {
        s.push_str(&format!(
            "s = s + slopes[h] * (f32({j}) - f32({r} + shift))\n"
        ));
    }
    s
}

fn capped(var: &AttentionVariant) -> &'static str {
    if var.softcap > 0.0 {
        "ds = ds * (1.0 - tc * tc)\n"
    } else {
        ""
    }
}

/// Code giving `start` and `limit`, the keys a workgroup of query rows from `first` to `last`
/// must visit.
fn key_range(var: &AttentionVariant, rows: usize) -> String {
    let mut s = format!(
        "let first = group_id().x * {rows}u32
let last = min(first + {rows}u32, p.tq) - 1u32
let start: u32 = 0u32
let limit: u32 = {limit}
",
        limit = if var.causal {
            "min(p.tk, last + shift + 1u32)"
        } else {
            "p.tk"
        }
    );
    if var.window > 0 {
        s.push_str(
            "start = select(first + shift + 1u32 > p.window, first + shift + 1u32 - p.window, 0u32)\n",
        );
        if !var.causal {
            s.push_str("limit = min(limit, last + shift + p.window)\n");
        }
    }
    if var.packed {
        s.push_str(&doc_of(var, "fd", "first"));
        s.push_str(&doc_of(var, "ld", "last"));
        s.push_str("start = max(start, fd_s)\nlimit = min(limit, ld_e)\n");
    }
    s
}

fn load_keys(d: usize, rows: usize, loads: usize) -> String {
    format!(
        "for l in 0..{loads}u32 {{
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
"
    )
}

fn forward_source(ty: &str, d: usize, rows: usize, keys: usize, var: &AttentionVariant) -> String {
    let loads = keys * d / rows;
    format!(
        "{push}
@workgroup_size({rows})
kernel attn_fwd_var(q: device buffer<{ty}>, k: device buffer<{ty}>, v: device buffer<{ty}>, {params}out: device mut buffer<{ty}>, lse: device mut buffer<f32>, p: P, id: global_id) {{
shared ks: array<f32, {kv}>
shared vs: array<f32, {kv}>
let mask_heads = {heads}u32
{PROLOGUE}let row = group_id().x * {rows}u32 + tid
{range}{rdoc}let qr: array<f32, {d}>
let o: array<f32, {d}>
if row < p.tq {{
for d in 0..{d}u32 {{
qr[d] = q[q_base + row * p.q_st + d]
}}
}}
let m: f32 = {NEG}
let denom: f32 = 0.0
let t0 = start / {keys}u32
let tiles = (limit + {keys}u32 - 1u32) / {keys}u32
for tt in 0..(tiles - min(t0, tiles)) {{
let j0 = (t0 + tt) * {keys}u32
{load}let sc: array<f32, {keys}>
let mt: f32 = {NEG}
for jj in 0..{keys}u32 {{
let key = j0 + jj
let dot: f32 = 0.0
for d in 0..{d}u32 {{
dot = dot + qr[d] * ks[jj * {d}u32 + d]
}}
let s = dot * p.scale
{score}let ok = {ok}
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
let ob = (bh * p.tq + row) * {d}u32
for d in 0..{d}u32 {{
out[ob + d] = o[d] * inv
}}
lse[bh * p.tq + row] = m + log(max(denom, 1.0e-30))
}}
}}
",
        push = push(var),
        heads = u32::from(var.mask_heads),
        params = params(var, ty),
        kv = keys * d,
        range = key_range(var, rows),
        rdoc = doc_of(var, "rd", "row"),
        load = load_keys(d, rows, loads),
        score = score(var, "row", "key"),
        ok = visible(var, "row", "key", "rd", true),
    )
}

fn dq_source(ty: &str, d: usize, rows: usize, keys: usize, var: &AttentionVariant) -> String {
    let loads = keys * d / rows;
    format!(
        "{push}
@workgroup_size({rows})
kernel attn_dq_var(q: device buffer<{ty}>, k: device buffer<{ty}>, v: device buffer<{ty}>, {params}dout: device buffer<{ty}>, lse: device buffer<f32>, delta: device buffer<f32>, dq: device mut buffer<{ty}>, p: P, id: global_id) {{
shared ks: array<f32, {kv}>
shared vs: array<f32, {kv}>
let mask_heads = {heads}u32
{PROLOGUE}let row = group_id().x * {rows}u32 + tid
{range}{rdoc}let qr: array<f32, {d}>
let dor: array<f32, {d}>
let acc: array<f32, {d}>
let lr: f32 = 0.0
let dl: f32 = 0.0
if row < p.tq {{
for d in 0..{d}u32 {{
qr[d] = q[q_base + row * p.q_st + d]
dor[d] = dout[(bh * p.tq + row) * {d}u32 + d]
}}
lr = lse[bh * p.tq + row]
dl = delta[bh * p.tq + row]
}}
let t0 = start / {keys}u32
let tiles = (limit + {keys}u32 - 1u32) / {keys}u32
for tt in 0..(tiles - min(t0, tiles)) {{
let j0 = (t0 + tt) * {keys}u32
{load}for jj in 0..{keys}u32 {{
let key = j0 + jj
let dot: f32 = 0.0
let dp: f32 = 0.0
for d in 0..{d}u32 {{
dot = dot + qr[d] * ks[jj * {d}u32 + d]
dp = dp + dor[d] * vs[jj * {d}u32 + d]
}}
let s = dot * p.scale
{score}let ok = {ok}
let pj = select(ok, exp(s - lr), 0.0)
let ds = pj * (dp - dl)
{capped}for d in 0..{d}u32 {{
acc[d] = acc[d] + ds * ks[jj * {d}u32 + d]
}}
}}
barrier()
}}
if row < p.tq {{
for d in 0..{d}u32 {{
dq[(bh * p.tq + row) * {d}u32 + d] = acc[d] * p.scale
}}
}}
}}
",
        push = push(var),
        heads = u32::from(var.mask_heads),
        params = params(var, ty),
        kv = keys * d,
        range = key_range(var, rows),
        rdoc = doc_of(var, "rd", "row"),
        load = load_keys(d, rows, loads),
        score = score(var, "row", "key"),
        ok = visible(var, "row", "key", "rd", true),
        capped = capped(var),
    )
}

/// Code giving `start` and `stop`, the query rows a workgroup of keys from `first` must visit.
fn query_range(var: &AttentionVariant, rows: usize) -> String {
    let mut s = format!(
        "let first = group_id().x * {rows}u32
let lastc = min(first + {rows}u32, p.tk) - 1u32
let start: u32 = {start}
let stop: u32 = p.tq
",
        start = if var.causal {
            "select(first > shift, first - shift, 0u32)"
        } else {
            "0u32"
        }
    );
    if var.window > 0 {
        if !var.causal {
            s.push_str("start = select(first + 1u32 > shift + p.window, first + 1u32 - shift - p.window, 0u32)\n");
        }
        s.push_str(
            "stop = select(lastc + p.window > shift, min(stop, lastc + p.window - shift), 0u32)
",
        );
    }
    if var.packed {
        s.push_str(&doc_of(var, "fc", "first"));
        s.push_str(&doc_of(var, "lc", "lastc"));
        s.push_str("start = max(start, fc_s)\nstop = min(stop, lc_e)\n");
    }
    s
}

fn dkv_source(ty: &str, d: usize, rows: usize, queries: usize, var: &AttentionVariant) -> String {
    let pitch = d + 1;
    let loads = queries * d / rows;
    format!(
        "{push}
@workgroup_size({rows})
kernel attn_dkv_var(q: device buffer<{ty}>, k: device buffer<{ty}>, v: device buffer<{ty}>, {params}dout: device buffer<{ty}>, lse: device buffer<f32>, delta: device buffer<f32>, dk: device mut buffer<{ty}>, dv: device mut buffer<{ty}>, p: P, id: global_id) {{
shared ksh: array<f32, {kr}>
shared vsh: array<f32, {kr}>
shared qs: array<f32, {qd}>
shared dos: array<f32, {qd}>
shared ls: array<f32, {queries}>
shared dls: array<f32, {queries}>
let mask_heads = {heads}u32
{PROLOGUE}let col = group_id().x * {rows}u32 + tid
{range}{cdoc}let dka: array<f32, {d}>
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
let t0 = start / {queries}u32
let tiles = (stop + {queries}u32 - 1u32) / {queries}u32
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
gx = dout[(bh * p.tq + r) * {d}u32 + dd]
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
{score}let ok = {ok}
let pj = select(ok, exp(s - ls[ii]), 0.0)
let ds = pj * (dp - dls[ii])
{capped}for d in 0..{d}u32 {{
dva[d] = dva[d] + pj * dos[ii * {d}u32 + d]
dka[d] = dka[d] + ds * qs[ii * {d}u32 + d]
}}
}}
barrier()
}}
if col < p.tk {{
for d in 0..{d}u32 {{
dk[(bh * p.tk + col) * {d}u32 + d] = dka[d] * p.scale
dv[(bh * p.tk + col) * {d}u32 + d] = dva[d]
}}
}}
}}
",
        push = push(var),
        heads = u32::from(var.mask_heads),
        params = params(var, ty),
        kr = rows * pitch,
        qd = queries * d,
        range = query_range(var, rows),
        cdoc = doc_of(var, "cd", "col"),
        score = score(var, "r", "col"),
        ok = visible(var, "r", "col", "cd", false),
        capped = capped(var),
    )
}

struct Plan {
    ty: &'static str,
    scalars: Vec<Scalar>,
    rows: usize,
}

impl Gpu {
    fn variant_plan(
        &self,
        op: &'static str,
        shape: &AttentionShape,
        var: &AttentionVariant,
        [q, k, v]: [&AttentionView<'_>; 3],
        inputs: VariantInputs<'_>,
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
            mask: layout,
        } = *shape;
        let bad = || DeviceError::InvalidShape { op };
        if dim == 0
            || dim > MAX_HEAD_DIM
            || dim % 8 != 0
            || (causal && tk < tq)
            || kv_heads == 0
            || heads % kv_heads != 0
            || var.causal != causal
            || var.mask != inputs.mask.is_some()
            || var.mask_heads != (layout == MaskLayout::Head)
            || var.alibi != inputs.slopes.is_some()
            || var.packed != inputs.cu_seqlens.is_some()
            || (var.packed && (batch != 1 || tq != tk))
            || !(var.softcap >= 0.0 && var.softcap.is_finite())
        {
            return Err(bad());
        }
        let groups = batch.checked_mul(heads).ok_or(bad())?;
        if groups > MAX_GROUPS_Y
            || groups
                .checked_mul(tq.max(tk))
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
        if let Some(mask) = inputs.mask {
            expect_dtype(op, mask.dtype(), dtype)?;
            if Some(mask.len()) != layout.len(batch, heads, tq, tk) {
                return Err(bad());
            }
        }
        if let Some(slopes) = inputs.slopes {
            expect_dtype(op, slopes.dtype(), numina::DType::F32)?;
            if slopes.len() != heads {
                return Err(bad());
            }
        }
        let mut docs = 0;
        if let Some(cu) = inputs.cu_seqlens {
            expect_dtype(op, cu.dtype(), numina::DType::I32)?;
            if cu.len() < 2 {
                return Err(bad());
            }
            docs = cu.len() - 1;
        }
        let mut scalars = vec![
            count(op, heads)?,
            count(op, tq)?,
            count(op, tk)?,
            Scalar::F32(scale),
        ];
        for view in [q, k, v] {
            scalars.extend(words(op, view)?);
        }
        scalars.push(count(op, heads / kv_heads)?);
        scalars.push(count(op, layout.stride(tq, tk))?);
        if var.window > 0 {
            scalars.push(count(op, var.window)?);
        }
        if var.softcap > 0.0 {
            scalars.push(Scalar::F32(var.softcap));
        }
        if var.packed {
            scalars.push(count(op, docs)?);
        }
        Ok(Plan {
            ty,
            scalars,
            rows: if dim <= 64 { 64 } else { 32 },
        })
    }

    fn variant_buffers<'a>(
        views: [&AttentionView<'a>; 3],
        inputs: VariantInputs<'a>,
        rest: &[&'a DeviceBuffer],
    ) -> Vec<&'a DeviceBuffer> {
        let mut all = vec![views[0].buf, views[1].buf, views[2].buf];
        all.extend(inputs.mask);
        all.extend(inputs.slopes);
        all.extend(inputs.cu_seqlens);
        all.extend(rest);
        all
    }

    /// [`Gpu::attention_dev`] with the masks and score changes of `var`, reading `inputs`.
    pub(crate) fn attention_variant_dev(
        &self,
        views: [&AttentionView<'_>; 3],
        inputs: VariantInputs<'_>,
        shape: &AttentionShape,
        var: &AttentionVariant,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "attention";
        let plan = self.variant_plan(op, shape, var, views, inputs)?;
        let AttentionShape {
            batch,
            heads,
            tq,
            tk,
            dim,
            ..
        } = *shape;
        let dtype = views[0].buf.dtype();
        let out = self.alloc_dev_dtype(batch * heads * tq * dim, dtype)?;
        let lse = self.alloc_dev_dtype(batch * heads * tq, numina::DType::F32)?;
        if batch * heads * tq * dim == 0 {
            return Ok((out, lse));
        }
        if tk == 0 {
            self.zero_dev(&out)?;
            return Ok((out, lse));
        }
        let keys = if dim <= 64 { 32 } else { 16 };
        let key = Kernel::new("attn_fwd_var", plan.ty).with(dim as u64 | var.flags() << 32);
        let buffers = Self::variant_buffers(views, inputs, &[&out, &lse]);
        let too_big = || DeviceError::SizeOverflow { op };
        let grid = [
            u32::try_from(tq.div_ceil(plan.rows)).map_err(|_| too_big())?,
            (batch * heads) as u32,
            1,
        ];
        self.launch_grid(
            key,
            || Ok(forward_source(plan.ty, dim, plan.rows, keys, var)),
            &buffers,
            &plan.scalars,
            grid,
        )?;
        Ok((out, lse))
    }

    /// Gradients of [`Gpu::attention_variant_dev`], laid out as those of
    /// [`Gpu::attention_backward_dev`].
    pub(crate) fn attention_variant_backward_dev(
        &self,
        views: [&AttentionView<'_>; 3],
        inputs: VariantInputs<'_>,
        saved: [&DeviceBuffer; 3],
        shape: &AttentionShape,
        var: &AttentionVariant,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer, DeviceBuffer)> {
        let op = "attention_backward";
        let [out, lse, dout] = saved;
        let plan = self.variant_plan(op, shape, var, views, inputs)?;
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
        let dq = self.alloc_dev_dtype(rows_q * dim, dtype)?;
        let dk = self.alloc_dev_dtype(batch * heads * tk * dim, dtype)?;
        let dv = self.alloc_dev_dtype(batch * heads * tk * dim, dtype)?;
        if rows_q * dim == 0 || tk == 0 {
            self.zero_dev(&dq)?;
            self.zero_dev(&dk)?;
            self.zero_dev(&dv)?;
            return Ok((dq, dk, dv));
        }
        let delta = self.alloc_dev_dtype(rows_q, numina::DType::F32)?;
        let lanes = self.subgroup();
        self.launch_groups(
            Kernel::new("attn_delta", plan.ty).with(dim as u64 | (lanes as u64) << 32),
            || Ok(delta_source(plan.ty, dim, false, lanes)),
            &[dout, out, &delta],
            &[count(op, rows_q)?],
            groups_for(op, rows_q * lanes)?,
        )?;
        let too_big = || DeviceError::SizeOverflow { op };
        let grid_y = (batch * heads) as u32;
        let keys = if dim <= 64 { 32 } else { 16 };
        let buffers = Self::variant_buffers(views, inputs, &[dout, lse, &delta, &dq]);
        self.launch_grid(
            Kernel::new("attn_dq_var", plan.ty).with(dim as u64 | var.flags() << 32),
            || Ok(dq_source(plan.ty, dim, plan.rows, keys, var)),
            &buffers,
            &plan.scalars,
            [
                u32::try_from(tq.div_ceil(plan.rows)).map_err(|_| too_big())?,
                grid_y,
                1,
            ],
        )?;
        let queries = dkv_queries(dim, plan.rows, self.device.compute_caps().shared_bytes);
        let buffers = Self::variant_buffers(views, inputs, &[dout, lse, &delta, &dk, &dv]);
        self.launch_grid(
            Kernel::new("attn_dkv_var", plan.ty)
                .with(dim as u64 | (queries as u64) << 16 | var.flags() << 32),
            || Ok(dkv_source(plan.ty, dim, plan.rows, queries, var)),
            &buffers,
            &plan.scalars,
            [
                u32::try_from(tk.div_ceil(plan.rows)).map_err(|_| too_big())?,
                grid_y,
                1,
            ],
        )?;
        Ok((dq, dk, dv))
    }
}
