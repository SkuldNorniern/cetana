//! Attention on wave matrix instructions for `bf16`. A wave owns 16 queries (forward and
//! `dq`) or 16 keys (`dk`, `dv`). The forward and `dq` kernels hold scores transposed, a lane
//! holding one query and eight keys, so the softmax statistics are lane-local and the
//! probabilities feed the next product from registers. Exponentials use the hardware
//! `fast_exp`, a few ulp from `exp`, since the probabilities are rounded to `bf16` anyway.

pub(super) const WAVES: usize = 4;
pub(super) const THREADS: usize = 32 * WAVES;
pub(super) const ROWS: usize = 16 * WAVES;
pub(super) const BLOCK: usize = ROWS;
pub(super) const NEG: &str = "-1.0e30";

pub(super) fn supported_dim(d: usize) -> bool {
    d % 16 == 0 && (16..=128).contains(&d)
}

pub(super) struct Text(pub(super) String);

impl Text {
    pub(super) fn line(&mut self, s: impl AsRef<str>) {
        self.0.push_str(s.as_ref());
        self.0.push('\n');
    }
}

pub(super) const PUSH: &str = "push P { heads: u32, tq: u32, tk: u32, scale: f32, causal: u32, flags: u32, q_off: u32, q_sb: u32, q_sh: u32, q_st: u32, k_off: u32, k_sb: u32, k_sh: u32, k_st: u32, v_off: u32, v_sb: u32, v_sh: u32, v_st: u32, group: u32, m_sb: u32 }";

/// Strides of the output and its gradient, stored `[batch, time, heads, dim]`, and of the
/// query, key and value gradients: packed `[batch, time, 3, heads, dim]` when bit 1 of
/// `p.flags` is set, otherwise `[batch, heads, time, dim]` each.
pub(super) fn layout(d: usize) -> String {
    format!(
        "let o_st = p.heads * {d}u32
let o_sh = {d}u32
let o_sb = p.tq * o_st
let packed = (p.flags & 2u32) != 0u32
let w_st = select(packed, 3u32 * o_st, {d}u32)
let dq_sb = select(packed, p.tq * w_st, p.tq * o_st)
let dq_sh = select(packed, {d}u32, p.tq * {d}u32)
let kv_sb = select(packed, p.tk * w_st, p.tk * o_st)
let kv_sh = select(packed, {d}u32, p.tk * {d}u32)
let dk_off = select(packed, o_st, 0u32)
let dv_off = select(packed, 2u32 * o_st, 0u32)
"
    )
}

pub(super) fn prologue(t: &mut Text) {
    t.line(
        "let tid = local_id().x
let wave = tid / 32u32
let lane = tid % 32u32
let hi = lane / 16u32
let lo = lane % 16u32
let bh = group_id().y
let b = bh / p.heads
let h = bh - b * p.heads
let kh = h / p.group
let m_base = select((p.flags & 4u32) != 0u32, bh, b) * p.m_sb
let shift = p.tk - p.tq
let q_base = p.q_off + b * p.q_sb + h * p.q_sh
let k_base = p.k_off + b * p.k_sb + kh * p.k_sh
let v_base = p.v_off + b * p.v_sb + kh * p.v_sh
let qv = (p.q_off | p.q_sb | p.q_sh | p.q_st) & 7u32
let kv = (p.k_off | p.k_sb | p.k_sh | p.k_st) & 7u32
let vv = (p.v_off | p.v_sb | p.v_sh | p.v_st) & 7u32
let gv = 0u32",
    );
}

/// Rows `BLOCK` of a `[rows, d]` operand staged into `dst`, row-major with `pitch`, and
/// optionally transposed into `dst_t` with `pitch_t`; rows at or past `limit` are zero. A
/// transposing stage puts neighbouring lanes on neighbouring rows, so its scalar stores land
/// in distinct banks.
pub(super) struct Stage<'a> {
    pub(super) rows: usize,
    pub(super) src: &'a str,
    pub(super) base: &'a str,
    pub(super) stride: &'a str,
    pub(super) first: &'a str,
    pub(super) limit: &'a str,
    pub(super) dst: Option<(&'a str, usize)>,
    pub(super) dst_t: Option<(&'a str, usize)>,
    pub(super) d: usize,
    pub(super) vec: &'a str,
}

fn unpack(word: &str, e: usize) -> String {
    let w = ["x", "y", "z", "w"][e / 2];
    if e % 2 == 0 {
        format!("bitcast_f32(({word}.{w} & 65535u32) << 16u32)")
    } else {
        format!("bitcast_f32({word}.{w} & 4294901760u32)")
    }
}

pub(super) fn stage(t: &mut Text, s: &Stage<'_>) {
    let d = s.d;
    let per = d / 8;
    let total = s.rows * per;
    let loads = total.div_ceil(THREADS);
    t.line(format!(
        "for l in 0..{loads}u32 {{\nlet idx = tid + l * {THREADS}u32"
    ));
    if total % THREADS != 0 {
        t.line(format!("if idx < {total}u32 {{"));
    }
    let (r, c0) = if s.dst_t.is_some() {
        let rows = s.rows;
        (
            format!("idx % {rows}u32"),
            format!("(idx / {rows}u32) * 8u32"),
        )
    } else {
        (
            format!("idx / {per}u32"),
            format!("(idx - r * {per}u32) * 8u32"),
        )
    };
    t.line(format!(
        "let r = {r}
let c0 = {c0}
let row = {first} + r
if row < {limit}{guard} {{
let w = {src}4[({base} + row * {stride} + c0) / 8u32]",
        first = s.first,
        limit = s.limit,
        src = s.src,
        base = s.base,
        stride = s.stride,
        guard = if s.src == "dout" {
            String::new()
        } else {
            format!(" && {} == 0u32", s.vec)
        }
    ));
    if let Some((dst, pitch)) = s.dst {
        t.line(format!("{dst}4[(r * {pitch}u32 + c0) / 8u32] = w"));
    }
    if let Some((dst, pitch)) = s.dst_t {
        for e in 0..8 {
            t.line(format!(
                "{dst}[(c0 + {e}u32) * {pitch}u32 + r] = {}",
                unpack("w", e)
            ));
        }
    }
    t.line("} else {");
    if s.src == "dout" {
        for e in 0..8 {
            if let Some((dst, pitch)) = s.dst {
                t.line(format!("{dst}[r * {pitch}u32 + c0 + {e}u32] = 0.0"));
            }
        }
    }
    for e in 0..8 {
        if s.src == "dout" {
            break;
        }
        t.line(format!(
            "let x{e}: f32 = 0.0
if row < {limit} {{
x{e} = {src}[{base} + row * {stride} + c0 + {e}u32]
}}",
            limit = s.limit,
            src = s.src,
            base = s.base,
            stride = s.stride
        ));
        if let Some((dst, pitch)) = s.dst {
            t.line(format!("{dst}[r * {pitch}u32 + c0 + {e}u32] = x{e}"));
        }
        if let Some((dst, pitch)) = s.dst_t {
            t.line(format!("{dst}[(c0 + {e}u32) * {pitch}u32 + r] = x{e}"));
        }
    }
    t.line("}");
    if total % THREADS != 0 {
        t.line("}");
    }
    t.line("}");
}

pub(super) fn shared_array(t: &mut Text, name: &str, len: usize) {
    t.line(format!(
        "shared {name}: array<bf16, {len}>\nview {name}4: array<u32x4> = {name}"
    ));
}

fn frag_set_all(t: &mut Text, frag: &str, vals: &[String]) {
    for (i, v) in vals.iter().enumerate() {
        t.line(format!("{frag} = frag_set({frag}, {i}u32, {v})"));
    }
}

/// Whether every score of `rows` queries from `q0` against `cols` keys from `k0` is kept: no
/// additive mask, no padding and, when causal, every key at or before every query.
pub(super) fn whole_tile(q0: &str, rows: usize, k0: &str, cols: usize) -> String {
    format!(
        "(p.flags & 1u32) == 0u32 && {q0} + {rows}u32 <= p.tq && {k0} + {cols}u32 <= p.tk && (p.causal == 0u32 || {k0} + {last}u32 <= {q0} + shift)",
        last = cols - 1
    )
}

pub(super) fn mask_term(t: &mut Text, var: &str, mask_at: &str, guard: &str) {
    t.line(format!(
        "if (p.flags & 1u32) == 1u32 {{
if {guard} {{
{var} = {var} + mask[m_base + {mask_at}]
}}
}}"
    ));
}

pub(super) fn forward_source(d: usize) -> String {
    let keys = BLOCK;
    let (pitch, pitch_t) = (d + 8, keys + 8);
    let dc = d / 16;
    let mut t = Text(String::new());
    t.line(PUSH);
    t.line(format!("@workgroup_size({THREADS})"));
    t.line("kernel attn_fwd(q: device buffer<bf16>, k: device buffer<bf16>, v: device buffer<bf16>, mask: device buffer<bf16>, out: device mut buffer<bf16>, lse: device mut buffer<f32>, q4: device buffer<u32x4>, k4: device buffer<u32x4>, v4: device buffer<u32x4>, p: P, id: global_id) {");
    shared_array(&mut t, "ks", keys * pitch);
    shared_array(&mut t, "vt", d * pitch_t);
    prologue(&mut t);
    t.line(layout(d));
    t.line(format!(
        "let q0 = group_id().x * {BLOCK}u32
let qrow = q0 + wave * 16u32 + lo"
    ));
    stage(
        &mut t,
        &Stage {
            rows: BLOCK,
            src: "q",
            base: "q_base",
            stride: "p.q_st",
            first: "q0",
            limit: "p.tq",
            dst: Some(("ks", pitch)),
            dst_t: None,
            d,
            vec: "qv",
        },
    );
    t.line("barrier()");
    for c in 0..dc {
        t.line(format!(
            "let fq{c}: frag<bf16, 16, 16, b> = frag_load_b_t(ks, (wave * 16u32) * {pitch}u32 + {}u32, {pitch}u32)",
            c * 16
        ));
        t.line(format!(
            "let o{c}: frag<f32, 16, 16, acc> = frag_zero_acc()"
        ));
    }
    t.line(format!(
        "let m: f32 = {NEG}
let denom: f32 = 0.0
let last = min(q0 + {BLOCK}u32, p.tq)
let limit = select(p.causal == 1u32, min(p.tk, last + shift), p.tk)
let tiles = (limit + {keys}u32 - 1u32) / {keys}u32
for tile in 0..tiles {{
let j0 = tile * {keys}u32
barrier()"
    ));
    stage(
        &mut t,
        &Stage {
            rows: BLOCK,
            src: "k",
            base: "k_base",
            stride: "p.k_st",
            first: "j0",
            limit: "p.tk",
            dst: Some(("ks", pitch)),
            dst_t: None,
            d,
            vec: "kv",
        },
    );
    stage(
        &mut t,
        &Stage {
            rows: BLOCK,
            src: "v",
            base: "v_base",
            stride: "p.v_st",
            first: "j0",
            limit: "p.tk",
            dst: None,
            dst_t: Some(("vt", pitch_t)),
            d,
            vec: "vv",
        },
    );
    t.line("barrier()");
    t.line(format!(
        "let tmax: f32 = {NEG}\nlet whole = select({}, 1u32, 0u32)",
        whole_tile("q0 + wave * 16u32", 16, "j0", keys)
    ));
    for kb in 0..WAVES {
        t.line(format!(
            "let s{kb}: frag<f32, 16, 16, acc> = frag_zero_acc()"
        ));
        for c in 0..dc {
            t.line(format!(
                "let fk{kb}_{c}: frag<bf16, 16, 16, a> = frag_load_a(ks, {}u32 * {pitch}u32 + {}u32, {pitch}u32)",
                kb * 16,
                c * 16
            ));
            t.line(format!("s{kb} = mma(fk{kb}_{c}, fq{c}, s{kb})"));
        }
        for i in 0..8 {
            t.line(format!("let v{kb}_{i} = frag_get(s{kb}, {i}u32) * p.scale"));
        }
    }
    t.line("if whole == 0u32 {");
    for kb in 0..WAVES {
        for i in 0..8 {
            t.line(format!(
                "let key{kb}_{i} = j0 + {}u32 + 8u32 * hi + {i}u32",
                kb * 16
            ));
            mask_term(
                &mut t,
                &format!("v{kb}_{i}"),
                &format!("qrow * p.tk + key{kb}_{i}"),
                &format!("qrow < p.tq && key{kb}_{i} < p.tk"),
            );
            t.line(format!(
                "let ok{kb}_{i} = key{kb}_{i} < p.tk && qrow < p.tq && (p.causal == 0u32 || key{kb}_{i} <= qrow + shift)
v{kb}_{i} = select(ok{kb}_{i}, v{kb}_{i}, {NEG})"
            ));
        }
    }
    t.line("}");
    for kb in 0..WAVES {
        for i in 0..8 {
            t.line(format!("tmax = max(tmax, v{kb}_{i})"));
        }
    }
    t.line(
        "tmax = max(tmax, subgroup_shuffle_xor(tmax, 16u32))
let mn = max(m, tmax)
let alpha = fast_exp(m - mn)
denom = denom * alpha",
    );
    for c in 0..dc {
        for i in 0..8 {
            t.line(format!(
                "o{c} = frag_set(o{c}, {i}u32, frag_get(o{c}, {i}u32) * alpha)"
            ));
        }
    }
    for kb in 0..WAVES {
        t.line(format!(
            "let pb{kb}: frag<bf16, 16, 16, b> = frag_load_b(vt, 0u32, {pitch_t}u32)"
        ));
        let mut vals = Vec::new();
        for i in 0..8 {
            t.line(format!(
                "let pj{kb}_{i} = select(v{kb}_{i} > -1.0e29, fast_exp(v{kb}_{i} - mn), 0.0)
denom = denom + pj{kb}_{i}"
            ));
            vals.push(format!("pj{kb}_{i}"));
        }
        frag_set_all(&mut t, &format!("pb{kb}"), &vals);
        for c in 0..dc {
            t.line(format!(
                "let fv{kb}_{c}: frag<bf16, 16, 16, a> = frag_load_a(vt, {}u32 * {pitch_t}u32 + {}u32, {pitch_t}u32)
o{c} = mma(fv{kb}_{c}, pb{kb}, o{c})",
                c * 16,
                kb * 16
            ));
        }
    }
    t.line(
        "m = mn
}
denom = denom + subgroup_shuffle_xor(denom, 16u32)
let safe = max(denom, 1.0e-30)
let inv = 1.0 / safe",
    );
    for c in 0..dc {
        for i in 0..8 {
            t.line(format!("let ov{c}_{i} = frag_get(o{c}, {i}u32) * inv"));
        }
    }
    t.line("if qrow < p.tq {");
    t.line("let ob = b * o_sb + h * o_sh + qrow * o_st");
    for c in 0..dc {
        for i in 0..8 {
            t.line(format!(
                "out[ob + {}u32 + 8u32 * hi + {i}u32] = ov{c}_{i}",
                c * 16
            ));
        }
    }
    t.line(
        "if hi == 0u32 {
lse[bh * p.tq + qrow] = m + log(safe)
}
}
}",
    );
    t.0
}

pub(super) fn dq_source(d: usize) -> String {
    let keys = if d > 64 { 32 } else { BLOCK };
    let (pitch, pitch_t) = (d + 8, keys + 8);
    let dc = d / 16;
    let mut t = Text(String::new());
    t.line(PUSH);
    t.line(format!("@workgroup_size({THREADS})"));
    t.line("kernel attn_dq(q: device buffer<bf16>, k: device buffer<bf16>, v: device buffer<bf16>, mask: device buffer<bf16>, lse: device buffer<f32>, delta: device buffer<f32>, dq: device mut buffer<bf16>, q4: device buffer<u32x4>, k4: device buffer<u32x4>, v4: device buffer<u32x4>, dout4: device buffer<u32x4>, p: P, id: global_id) {");
    shared_array(&mut t, "ks", BLOCK * pitch);
    shared_array(&mut t, "vs", BLOCK * pitch);
    shared_array(&mut t, "kt", d * pitch_t);
    prologue(&mut t);
    t.line(layout(d));
    t.line(format!(
        "let q0 = group_id().x * {BLOCK}u32
let qrow = q0 + wave * 16u32 + lo
let dbase = b * o_sb + h * o_sh"
    ));
    stage(
        &mut t,
        &Stage {
            rows: BLOCK,
            src: "q",
            base: "q_base",
            stride: "p.q_st",
            first: "q0",
            limit: "p.tq",
            dst: Some(("ks", pitch)),
            dst_t: None,
            d,
            vec: "qv",
        },
    );
    stage(
        &mut t,
        &Stage {
            rows: BLOCK,
            src: "dout",
            base: "dbase",
            stride: "o_st",
            first: "q0",
            limit: "p.tq",
            dst: Some(("vs", pitch)),
            dst_t: None,
            d,
            vec: "gv",
        },
    );
    t.line("barrier()");
    for c in 0..dc {
        t.line(format!(
            "let fq{c}: frag<bf16, 16, 16, b> = frag_load_b_t(ks, (wave * 16u32) * {pitch}u32 + {}u32, {pitch}u32)
let fg{c}: frag<bf16, 16, 16, b> = frag_load_b_t(vs, (wave * 16u32) * {pitch}u32 + {}u32, {pitch}u32)
let dq{c}: frag<f32, 16, 16, acc> = frag_zero_acc()",
            c * 16,
            c * 16
        ));
    }
    t.line(format!(
        "let lr: f32 = 0.0
let dl: f32 = 0.0
if qrow < p.tq {{
lr = lse[bh * p.tq + qrow]
dl = delta[bh * p.tq + qrow]
}}
let last = min(q0 + {BLOCK}u32, p.tq)
let limit = select(p.causal == 1u32, min(p.tk, last + shift), p.tk)
let tiles = (limit + {keys}u32 - 1u32) / {keys}u32
for tile in 0..tiles {{
let j0 = tile * {keys}u32
barrier()"
    ));
    stage(
        &mut t,
        &Stage {
            rows: keys,
            src: "k",
            base: "k_base",
            stride: "p.k_st",
            first: "j0",
            limit: "p.tk",
            dst: Some(("ks", pitch)),
            dst_t: Some(("kt", pitch_t)),
            d,
            vec: "kv",
        },
    );
    stage(
        &mut t,
        &Stage {
            rows: keys,
            src: "v",
            base: "v_base",
            stride: "p.v_st",
            first: "j0",
            limit: "p.tk",
            dst: Some(("vs", pitch)),
            dst_t: None,
            d,
            vec: "vv",
        },
    );
    t.line("barrier()");
    for kb in 0..keys / 16 {
        t.line(format!(
            "let s{kb}: frag<f32, 16, 16, acc> = frag_zero_acc()
let dp{kb}: frag<f32, 16, 16, acc> = frag_zero_acc()"
        ));
        for c in 0..dc {
            t.line(format!(
                "let fk{kb}_{c}: frag<bf16, 16, 16, a> = frag_load_a(ks, {}u32 * {pitch}u32 + {}u32, {pitch}u32)
s{kb} = mma(fk{kb}_{c}, fq{c}, s{kb})
let fv{kb}_{c}: frag<bf16, 16, 16, a> = frag_load_a(vs, {}u32 * {pitch}u32 + {}u32, {pitch}u32)
dp{kb} = mma(fv{kb}_{c}, fg{c}, dp{kb})",
                kb * 16,
                c * 16,
                kb * 16,
                c * 16
            ));
        }
        t.line(format!(
            "let db{kb}: frag<bf16, 16, 16, b> = frag_load_b(kt, 0u32, {pitch_t}u32)"
        ));
        let mut vals = Vec::new();
        for i in 0..8 {
            t.line(format!(
                "let sc{kb}_{i} = frag_get(s{kb}, {i}u32) * p.scale\nlet pj{kb}_{i}: f32 = 0.0"
            ));
        }
        t.line(format!(
            "if {} {{",
            whole_tile("q0 + wave * 16u32", 16, &format!("j0 + {}u32", kb * 16), 16)
        ));
        for i in 0..8 {
            t.line(format!("pj{kb}_{i} = fast_exp(sc{kb}_{i} - lr)"));
        }
        t.line("} else {");
        for i in 0..8 {
            t.line(format!(
                "let key{kb}_{i} = j0 + {}u32 + 8u32 * hi + {i}u32",
                kb * 16
            ));
            mask_term(
                &mut t,
                &format!("sc{kb}_{i}"),
                &format!("qrow * p.tk + key{kb}_{i}"),
                &format!("qrow < p.tq && key{kb}_{i} < p.tk"),
            );
            t.line(format!(
                "let ok{kb}_{i} = key{kb}_{i} < p.tk && qrow < p.tq && (p.causal == 0u32 || key{kb}_{i} <= qrow + shift)
pj{kb}_{i} = select(ok{kb}_{i}, fast_exp(sc{kb}_{i} - lr), 0.0)"
            ));
        }
        t.line("}");
        for i in 0..8 {
            t.line(format!(
                "let ds{kb}_{i} = pj{kb}_{i} * (frag_get(dp{kb}, {i}u32) - dl)"
            ));
            vals.push(format!("ds{kb}_{i}"));
        }
        frag_set_all(&mut t, &format!("db{kb}"), &vals);
        for c in 0..dc {
            t.line(format!(
                "let fkt{kb}_{c}: frag<bf16, 16, 16, a> = frag_load_a(kt, {}u32 * {pitch_t}u32 + {}u32, {pitch_t}u32)
dq{c} = mma(fkt{kb}_{c}, db{kb}, dq{c})",
                c * 16,
                kb * 16
            ));
        }
    }
    t.line("}");
    for c in 0..dc {
        for i in 0..8 {
            t.line(format!("let ov{c}_{i} = frag_get(dq{c}, {i}u32) * p.scale"));
        }
    }
    t.line("if qrow < p.tq {");
    t.line("let ob = b * dq_sb + h * dq_sh + qrow * w_st");
    for c in 0..dc {
        for i in 0..8 {
            t.line(format!(
                "dq[ob + {}u32 + 8u32 * hi + {i}u32] = ov{c}_{i}",
                c * 16
            ));
        }
    }
    t.line("}\n}");
    t.0
}

pub(super) fn dkv_source(d: usize) -> String {
    let queries = 32;
    let pitch = d + 8;
    let dc = d / 16;
    let mut t = Text(String::new());
    t.line(PUSH);
    t.line(format!("@workgroup_size({THREADS})"));
    t.line("kernel attn_dkv(q: device buffer<bf16>, k: device buffer<bf16>, v: device buffer<bf16>, mask: device buffer<bf16>, lse: device buffer<f32>, delta: device buffer<f32>, dk: device mut buffer<bf16>, dv: device mut buffer<bf16>, q4: device buffer<u32x4>, k4: device buffer<u32x4>, v4: device buffer<u32x4>, dout4: device buffer<u32x4>, p: P, id: global_id) {");
    shared_array(&mut t, "ks", BLOCK * pitch);
    shared_array(&mut t, "vs", BLOCK * pitch);
    t.line(format!(
        "shared ls: array<f32, {queries}>
shared dls: array<f32, {queries}>"
    ));
    prologue(&mut t);
    t.line(layout(d));
    t.line(format!(
        "let k0 = group_id().x * {BLOCK}u32
let key = k0 + wave * 16u32 + lo
let dbase = b * o_sb + h * o_sh"
    ));
    stage(
        &mut t,
        &Stage {
            rows: BLOCK,
            src: "k",
            base: "k_base",
            stride: "p.k_st",
            first: "k0",
            limit: "p.tk",
            dst: Some(("ks", pitch)),
            dst_t: None,
            d,
            vec: "kv",
        },
    );
    stage(
        &mut t,
        &Stage {
            rows: BLOCK,
            src: "v",
            base: "v_base",
            stride: "p.v_st",
            first: "k0",
            limit: "p.tk",
            dst: Some(("vs", pitch)),
            dst_t: None,
            d,
            vec: "vv",
        },
    );
    t.line("barrier()");
    for c in 0..dc {
        t.line(format!(
            "let fk{c}: frag<bf16, 16, 16, b> = frag_load_b_t(ks, (wave * 16u32) * {pitch}u32 + {}u32, {pitch}u32)
let fv{c}: frag<bf16, 16, 16, b> = frag_load_b_t(vs, (wave * 16u32) * {pitch}u32 + {}u32, {pitch}u32)
let dk{c}: frag<f32, 16, 16, acc> = frag_zero_acc()
let dv{c}: frag<f32, 16, 16, acc> = frag_zero_acc()",
            c * 16,
            c * 16
        ));
    }
    t.line(format!(
        "let start = select(p.causal == 1u32 && k0 > shift, k0 - shift, 0u32)
let t0 = start / {queries}u32
let tiles = (p.tq + {queries}u32 - 1u32) / {queries}u32
for tt in 0..(tiles - min(t0, tiles)) {{
let q0 = (t0 + tt) * {queries}u32
barrier()"
    ));
    stage(
        &mut t,
        &Stage {
            rows: queries,
            src: "q",
            base: "q_base",
            stride: "p.q_st",
            first: "q0",
            limit: "p.tq",
            dst: Some(("ks", pitch)),
            dst_t: None,
            d,
            vec: "qv",
        },
    );
    stage(
        &mut t,
        &Stage {
            rows: queries,
            src: "dout",
            base: "dbase",
            stride: "o_st",
            first: "q0",
            limit: "p.tq",
            dst: Some(("vs", pitch)),
            dst_t: None,
            d,
            vec: "gv",
        },
    );
    t.line(format!(
        "if tid < {queries}u32 {{
let r = q0 + tid
let lv: f32 = 0.0
let dv2: f32 = 0.0
if r < p.tq {{
lv = lse[bh * p.tq + r]
dv2 = delta[bh * p.tq + r]
}}
ls[tid] = lv
dls[tid] = dv2
}}
barrier()"
    ));
    for qb in 0..queries / 16 {
        t.line(format!(
            "let s{qb}: frag<f32, 16, 16, acc> = frag_zero_acc()
let dp{qb}: frag<f32, 16, 16, acc> = frag_zero_acc()"
        ));
        for c in 0..dc {
            t.line(format!(
                "let fq{qb}_{c}: frag<bf16, 16, 16, a> = frag_load_a(ks, {}u32 * {pitch}u32 + {}u32, {pitch}u32)
s{qb} = mma(fq{qb}_{c}, fk{c}, s{qb})
let fg{qb}_{c}: frag<bf16, 16, 16, a> = frag_load_a(vs, {}u32 * {pitch}u32 + {}u32, {pitch}u32)
dp{qb} = mma(fg{qb}_{c}, fv{c}, dp{qb})",
                qb * 16,
                c * 16,
                qb * 16,
                c * 16
            ));
        }
        t.line(format!(
            "let pa{qb}: frag<bf16, 16, 16, a> = frag_load_a(ks, 0u32, {pitch}u32)
let da{qb}: frag<bf16, 16, 16, a> = frag_load_a(ks, 0u32, {pitch}u32)"
        ));
        let (mut pv, mut dv) = (Vec::new(), Vec::new());
        for i in 0..8 {
            t.line(format!(
                "let ql{qb}_{i} = {}u32 + 8u32 * hi + {i}u32
let sc{qb}_{i} = frag_get(s{qb}, {i}u32) * p.scale
let pj{qb}_{i}: f32 = 0.0",
                qb * 16
            ));
        }
        t.line(format!(
            "if {} {{",
            whole_tile(&format!("q0 + {}u32", qb * 16), 16, "k0 + wave * 16u32", 16)
        ));
        for i in 0..8 {
            t.line(format!(
                "pj{qb}_{i} = fast_exp(sc{qb}_{i} - ls[ql{qb}_{i}])"
            ));
        }
        t.line("} else {");
        for i in 0..8 {
            t.line(format!("let qi{qb}_{i} = q0 + ql{qb}_{i}"));
            mask_term(
                &mut t,
                &format!("sc{qb}_{i}"),
                &format!("qi{qb}_{i} * p.tk + key"),
                &format!("qi{qb}_{i} < p.tq && key < p.tk"),
            );
            t.line(format!(
                "let ok{qb}_{i} = key < p.tk && qi{qb}_{i} < p.tq && (p.causal == 0u32 || key <= qi{qb}_{i} + shift)
pj{qb}_{i} = select(ok{qb}_{i}, fast_exp(sc{qb}_{i} - ls[ql{qb}_{i}]), 0.0)"
            ));
        }
        t.line("}");
        for i in 0..8 {
            t.line(format!(
                "let ds{qb}_{i} = pj{qb}_{i} * (frag_get(dp{qb}, {i}u32) - dls[ql{qb}_{i}])"
            ));
            pv.push(format!("pj{qb}_{i}"));
            dv.push(format!("ds{qb}_{i}"));
        }
        frag_set_all(&mut t, &format!("pa{qb}"), &pv);
        frag_set_all(&mut t, &format!("da{qb}"), &dv);
        for c in 0..dc {
            t.line(format!(
                "let fgb{qb}_{c}: frag<bf16, 16, 16, b> = frag_load_b(vs, {}u32 * {pitch}u32 + {}u32, {pitch}u32)
dv{c} = mma(pa{qb}, fgb{qb}_{c}, dv{c})
let fqb{qb}_{c}: frag<bf16, 16, 16, b> = frag_load_b(ks, {}u32 * {pitch}u32 + {}u32, {pitch}u32)
dk{c} = mma(da{qb}, fqb{qb}_{c}, dk{c})",
                qb * 16,
                c * 16,
                qb * 16,
                c * 16
            ));
        }
    }
    t.line("}");
    t.line("let kw = k0 + wave * 16u32 + 8u32 * hi");
    for c in 0..dc {
        for e in 0..8 {
            t.line(format!(
                "let kv{c}_{e} = frag_get(dk{c}, {e}u32) * p.scale
let vv{c}_{e} = frag_get(dv{c}, {e}u32)"
            ));
        }
    }
    for e in 0..8 {
        t.line(format!(
            "if kw + {e}u32 < p.tk {{
let kr = (kw + {e}u32) * w_st + lo
let ob = dk_off + b * kv_sb + h * kv_sh + kr
let vb = dv_off + b * kv_sb + h * kv_sh + kr"
        ));
        for c in 0..dc {
            t.line(format!(
                "dk[ob + {o}u32] = kv{c}_{e}
dv[vb + {o}u32] = vv{c}_{e}",
                o = c * 16
            ));
        }
        t.line("}");
    }
    t.line("}");
    t.0
}
