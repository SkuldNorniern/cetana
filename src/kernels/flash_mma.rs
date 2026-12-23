//! Attention on `bf16` matrix fragments held in registers, for CUDA's `mma.sync` m16n8k16
//! layout. A wave owns 16 queries (forward and `dq`) or 16 keys (`dk`, `dv`).
//!
//! These kernels assume that layout. With `g = lane / 4`, `t = lane % 4`:
//! - `a` and `acc` element `i` is row `g + 8 * (i / 2 % 2)`, column `2t + i % 2 + 8 * (i / 4)`,
//!   so an `acc` tile moves into an `a` tile element by element.
//! - A lane thus has two rows, four elements each, and the lanes sharing them are `lane ^ 1`
//!   and `lane ^ 2`.

use super::flash::{
    BLOCK, NEG, PUSH, Stage, THREADS, Text, layout, mask_term, prologue, shared_array, stage,
};

/// Which of the lane's two rows element `i` of an `a` or `acc` fragment is in.
fn row_of(i: usize) -> usize {
    i / 2 % 2
}

fn pitch(d: usize) -> usize {
    d + 8
}

/// `col{i}` of each element, `quad`, and the lane's two rows of the tile starting at `first`.
fn positions(t: &mut Text, acc: &str, name: &str, first: &str) {
    t.line("let quad = lane % 4u32");
    for r in 0..2 {
        t.line(format!(
            "let {name}{r} = {first} + frag_row({acc}, {}u32)",
            2 * r
        ));
    }
    for i in 0..8 {
        t.line(format!("let col{i} = frag_col({acc}, {i}u32)"));
    }
}

/// Folds `var` over the four lanes that share its row.
fn across_row(t: &mut Text, var: &str, fold: impl Fn(&str, &str) -> String) {
    for mask in [1, 2] {
        let other = format!("subgroup_shuffle_xor({var}, {mask}u32)");
        t.line(format!("{var} = {}", fold(var, &other)));
    }
}

/// `let` of a 16x16 fragment loaded at `rows * pitch + cols`.
fn load(t: &mut Text, name: &str, func: &str, src: &str, rows: &str, cols: usize, d: usize) {
    let pitch = pitch(d);
    let usage = if func.starts_with("frag_load_a") {
        "a"
    } else {
        "b"
    };
    t.line(format!(
        "let {name}: frag<bf16, 16, 16, {usage}> = {func}({src}, ({rows}) * {pitch}u32 + {cols}u32, {pitch}u32)"
    ));
}

fn zero_acc(t: &mut Text, name: &str) {
    t.line(format!(
        "let {name}: frag<f32, 16, 16, acc> = frag_zero_acc()"
    ));
}

pub(super) fn forward_source(d: usize) -> String {
    let keys = BLOCK;
    let (pitch, dc, kbs) = (pitch(d), d / 16, keys / 16);
    let mut t = Text(String::new());
    t.line(PUSH);
    t.line(format!("@workgroup_size({THREADS})"));
    t.line("kernel attn_fwd(q: device buffer<bf16>, k: device buffer<bf16>, v: device buffer<bf16>, mask: device buffer<bf16>, out: device mut buffer<bf16>, lse: device mut buffer<f32>, q4: device buffer<u32x4>, k4: device buffer<u32x4>, v4: device buffer<u32x4>, p: P, id: global_id) {");
    shared_array(&mut t, "ks", BLOCK * pitch);
    shared_array(&mut t, "vs", keys * pitch);
    prologue(&mut t);
    t.line(layout(d));
    t.line(format!("let q0 = group_id().x * {BLOCK}u32"));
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
        load(
            &mut t,
            &format!("fq{c}"),
            "frag_load_a",
            "ks",
            "wave * 16u32",
            c * 16,
            d,
        );
        zero_acc(&mut t, &format!("o{c}"));
    }
    load(&mut t, "pa", "frag_load_a", "ks", "0u32", 0, d);
    positions(&mut t, "o0", "qrow", "q0 + wave * 16u32");
    for r in 0..2 {
        t.line(format!("let m{r}: f32 = {NEG}\nlet denom{r}: f32 = 0.0"));
    }
    t.line(format!(
        "let last = min(q0 + {BLOCK}u32, p.tq)
let limit = select(p.causal == 1u32, min(p.tk, last + shift), p.tk)
let tiles = (limit + {keys}u32 - 1u32) / {keys}u32
for tile in 0..tiles {{
let j0 = tile * {keys}u32
barrier()"
    ));
    for (src, base, stride, dst, vec) in [
        ("k", "k_base", "p.k_st", "ks", "kv"),
        ("v", "v_base", "p.v_st", "vs", "vv"),
    ] {
        stage(
            &mut t,
            &Stage {
                rows: keys,
                src,
                base,
                stride,
                first: "j0",
                limit: "p.tk",
                dst: Some((dst, pitch)),
                dst_t: None,
                d,
                vec,
            },
        );
    }
    t.line("barrier()");
    for kb in 0..kbs {
        zero_acc(&mut t, &format!("s{kb}"));
        for c in 0..dc {
            let (fk, rows) = (format!("fk{kb}_{c}"), format!("{}u32", kb * 16));
            load(&mut t, &fk, "frag_load_b_t", "ks", &rows, c * 16, d);
            t.line(format!("s{kb} = mma(fq{c}, {fk}, s{kb})"));
        }
    }
    t.line(format!("let tmax0: f32 = {NEG}\nlet tmax1: f32 = {NEG}"));
    for kb in 0..kbs {
        for i in 0..8 {
            let r = row_of(i);
            t.line(format!(
                "let key{kb}_{i} = j0 + {}u32 + col{i}
let sc{kb}_{i} = frag_get(s{kb}, {i}u32) * p.scale",
                kb * 16
            ));
            mask_term(
                &mut t,
                &format!("sc{kb}_{i}"),
                &format!("qrow{r} * p.tk + key{kb}_{i}"),
                &format!("qrow{r} < p.tq && key{kb}_{i} < p.tk"),
            );
            t.line(format!(
                "let ok{kb}_{i} = key{kb}_{i} < p.tk && qrow{r} < p.tq && (p.causal == 0u32 || key{kb}_{i} <= qrow{r} + shift)
let v{kb}_{i} = select(ok{kb}_{i}, sc{kb}_{i}, {NEG})
tmax{r} = max(tmax{r}, v{kb}_{i})"
            ));
        }
    }
    for r in 0..2 {
        across_row(&mut t, &format!("tmax{r}"), |a, b| format!("max({a}, {b})"));
        t.line(format!(
            "let mn{r} = max(m{r}, tmax{r})
let alpha{r} = exp(m{r} - mn{r})
denom{r} = denom{r} * alpha{r}
m{r} = mn{r}"
        ));
    }
    for c in 0..dc {
        for i in 0..8 {
            t.line(format!(
                "o{c} = frag_set(o{c}, {i}u32, frag_get(o{c}, {i}u32) * alpha{})",
                row_of(i)
            ));
        }
    }
    for kb in 0..kbs {
        for i in 0..8 {
            let r = row_of(i);
            t.line(format!(
                "let pj{kb}_{i} = select(v{kb}_{i} > -1.0e29, exp(v{kb}_{i} - mn{r}), 0.0)
denom{r} = denom{r} + pj{kb}_{i}
pa = frag_set(pa, {i}u32, pj{kb}_{i})"
            ));
        }
        for c in 0..dc {
            let (fv, rows) = (format!("fv{kb}_{c}"), format!("{}u32", kb * 16));
            load(&mut t, &fv, "frag_load_b", "vs", &rows, c * 16, d);
            t.line(format!("o{c} = mma(pa, {fv}, o{c})"));
        }
    }
    t.line("}");
    for r in 0..2 {
        across_row(&mut t, &format!("denom{r}"), |a, b| format!("{a} + {b}"));
        t.line(format!(
            "let safe{r} = max(denom{r}, 1.0e-30)
let inv{r} = 1.0 / safe{r}
let ob{r} = b * o_sb + h * o_sh + qrow{r} * o_st"
        ));
    }
    for c in 0..dc {
        for i in 0..8 {
            t.line(format!(
                "let ov{c}_{i} = frag_get(o{c}, {i}u32) * inv{}",
                row_of(i)
            ));
        }
    }
    for r in 0..2 {
        t.line(format!("if qrow{r} < p.tq {{"));
        for c in 0..dc {
            for i in (0..8).filter(|&i| row_of(i) == r) {
                t.line(format!("out[ob{r} + {}u32 + col{i}] = ov{c}_{i}", c * 16));
            }
        }
        t.line(format!(
            "if quad == 0u32 {{
lse[bh * p.tq + qrow{r}] = m{r} + log(safe{r})
}}
}}"
        ));
    }
    t.line("}");
    t.0
}

pub(super) fn dq_source(d: usize) -> String {
    let keys = if d > 64 { 32 } else { BLOCK };
    let (pitch, dc) = (pitch(d), d / 16);
    let mut t = Text(String::new());
    t.line(PUSH);
    t.line(format!("@workgroup_size({THREADS})"));
    t.line("kernel attn_dq(q: device buffer<bf16>, k: device buffer<bf16>, v: device buffer<bf16>, mask: device buffer<bf16>, lse: device buffer<f32>, delta: device buffer<f32>, dq: device mut buffer<bf16>, q4: device buffer<u32x4>, k4: device buffer<u32x4>, v4: device buffer<u32x4>, dout4: device buffer<u32x4>, p: P, id: global_id) {");
    shared_array(&mut t, "ks", BLOCK * pitch);
    shared_array(&mut t, "vs", BLOCK * pitch);
    prologue(&mut t);
    t.line(layout(d));
    t.line(format!(
        "let q0 = group_id().x * {BLOCK}u32
let dbase = b * o_sb + h * o_sh"
    ));
    for (src, base, stride, dst, vec) in [
        ("q", "q_base", "p.q_st", "ks", "qv"),
        ("dout", "dbase", "o_st", "vs", "gv"),
    ] {
        stage(
            &mut t,
            &Stage {
                rows: BLOCK,
                src,
                base,
                stride,
                first: "q0",
                limit: "p.tq",
                dst: Some((dst, pitch)),
                dst_t: None,
                d,
                vec,
            },
        );
    }
    t.line("barrier()");
    for c in 0..dc {
        load(
            &mut t,
            &format!("fq{c}"),
            "frag_load_a",
            "ks",
            "wave * 16u32",
            c * 16,
            d,
        );
        load(
            &mut t,
            &format!("fg{c}"),
            "frag_load_a",
            "vs",
            "wave * 16u32",
            c * 16,
            d,
        );
        zero_acc(&mut t, &format!("dq{c}"));
    }
    load(&mut t, "pa", "frag_load_a", "ks", "0u32", 0, d);
    positions(&mut t, "dq0", "qrow", "q0 + wave * 16u32");
    for r in 0..2 {
        t.line(format!(
            "let lr{r}: f32 = 0.0
let dl{r}: f32 = 0.0
if qrow{r} < p.tq {{
lr{r} = lse[bh * p.tq + qrow{r}]
dl{r} = delta[bh * p.tq + qrow{r}]
}}"
        ));
    }
    t.line(format!(
        "let last = min(q0 + {BLOCK}u32, p.tq)
let limit = select(p.causal == 1u32, min(p.tk, last + shift), p.tk)
let tiles = (limit + {keys}u32 - 1u32) / {keys}u32
for tile in 0..tiles {{
let j0 = tile * {keys}u32
barrier()"
    ));
    for (src, base, stride, dst, vec) in [
        ("k", "k_base", "p.k_st", "ks", "kv"),
        ("v", "v_base", "p.v_st", "vs", "vv"),
    ] {
        stage(
            &mut t,
            &Stage {
                rows: keys,
                src,
                base,
                stride,
                first: "j0",
                limit: "p.tk",
                dst: Some((dst, pitch)),
                dst_t: None,
                d,
                vec,
            },
        );
    }
    t.line("barrier()");
    for kb in 0..keys / 16 {
        let rows = format!("{}u32", kb * 16);
        zero_acc(&mut t, &format!("s{kb}"));
        zero_acc(&mut t, &format!("dp{kb}"));
        for c in 0..dc {
            let (fk, fv) = (format!("fk{kb}_{c}"), format!("fv{kb}_{c}"));
            load(&mut t, &fk, "frag_load_b_t", "ks", &rows, c * 16, d);
            t.line(format!("s{kb} = mma(fq{c}, {fk}, s{kb})"));
            load(&mut t, &fv, "frag_load_b_t", "vs", &rows, c * 16, d);
            t.line(format!("dp{kb} = mma(fg{c}, {fv}, dp{kb})"));
        }
        for i in 0..8 {
            let r = row_of(i);
            t.line(format!(
                "let key{kb}_{i} = j0 + {}u32 + col{i}
let sc{kb}_{i} = frag_get(s{kb}, {i}u32) * p.scale",
                kb * 16
            ));
            mask_term(
                &mut t,
                &format!("sc{kb}_{i}"),
                &format!("qrow{r} * p.tk + key{kb}_{i}"),
                &format!("qrow{r} < p.tq && key{kb}_{i} < p.tk"),
            );
            t.line(format!(
                "let ok{kb}_{i} = key{kb}_{i} < p.tk && qrow{r} < p.tq && (p.causal == 0u32 || key{kb}_{i} <= qrow{r} + shift)
let pj{kb}_{i} = select(ok{kb}_{i}, exp(sc{kb}_{i} - lr{r}), 0.0)
pa = frag_set(pa, {i}u32, pj{kb}_{i} * (frag_get(dp{kb}, {i}u32) - dl{r}))"
            ));
        }
        for c in 0..dc {
            let fkb = format!("fkb{kb}_{c}");
            load(&mut t, &fkb, "frag_load_b", "ks", &rows, c * 16, d);
            t.line(format!("dq{c} = mma(pa, {fkb}, dq{c})"));
        }
    }
    t.line("}");
    for c in 0..dc {
        for i in 0..8 {
            t.line(format!("let ov{c}_{i} = frag_get(dq{c}, {i}u32) * p.scale"));
        }
    }
    for r in 0..2 {
        t.line(format!(
            "if qrow{r} < p.tq {{
let ob{r} = b * dq_sb + h * dq_sh + qrow{r} * w_st"
        ));
        for c in 0..dc {
            for i in (0..8).filter(|&i| row_of(i) == r) {
                t.line(format!("dq[ob{r} + {}u32 + col{i}] = ov{c}_{i}", c * 16));
            }
        }
        t.line("}");
    }
    t.line("}");
    t.0
}

pub(super) fn dkv_source(d: usize) -> String {
    let queries = if d > 64 { 32 } else { BLOCK };
    let (pitch, dc) = (pitch(d), d / 16);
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
let dbase = b * o_sb + h * o_sh"
    ));
    for (src, base, stride, dst, vec) in [
        ("k", "k_base", "p.k_st", "ks", "kv"),
        ("v", "v_base", "p.v_st", "vs", "vv"),
    ] {
        stage(
            &mut t,
            &Stage {
                rows: BLOCK,
                src,
                base,
                stride,
                first: "k0",
                limit: "p.tk",
                dst: Some((dst, pitch)),
                dst_t: None,
                d,
                vec,
            },
        );
    }
    t.line("barrier()");
    for c in 0..dc {
        load(
            &mut t,
            &format!("fk{c}"),
            "frag_load_a",
            "ks",
            "wave * 16u32",
            c * 16,
            d,
        );
        load(
            &mut t,
            &format!("fv{c}"),
            "frag_load_a",
            "vs",
            "wave * 16u32",
            c * 16,
            d,
        );
        zero_acc(&mut t, &format!("dk{c}"));
        zero_acc(&mut t, &format!("dv{c}"));
    }
    load(&mut t, "pa", "frag_load_a", "ks", "0u32", 0, d);
    load(&mut t, "da", "frag_load_a", "ks", "0u32", 0, d);
    positions(&mut t, "dk0", "key", "k0 + wave * 16u32");
    t.line(format!(
        "let start = select(p.causal == 1u32 && k0 > shift, k0 - shift, 0u32)
let t0 = start / {queries}u32
let tiles = (p.tq + {queries}u32 - 1u32) / {queries}u32
for tt in 0..(tiles - min(t0, tiles)) {{
let q0 = (t0 + tt) * {queries}u32
barrier()"
    ));
    for (src, base, stride, dst, vec) in [
        ("q", "q_base", "p.q_st", "ks", "qv"),
        ("dout", "dbase", "o_st", "vs", "gv"),
    ] {
        stage(
            &mut t,
            &Stage {
                rows: queries,
                src,
                base,
                stride,
                first: "q0",
                limit: "p.tq",
                dst: Some((dst, pitch)),
                dst_t: None,
                d,
                vec,
            },
        );
    }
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
        let rows = format!("{}u32", qb * 16);
        zero_acc(&mut t, &format!("s{qb}"));
        zero_acc(&mut t, &format!("dp{qb}"));
        for c in 0..dc {
            let (fq, fg) = (format!("fq{qb}_{c}"), format!("fg{qb}_{c}"));
            load(&mut t, &fq, "frag_load_b_t", "ks", &rows, c * 16, d);
            t.line(format!("s{qb} = mma(fk{c}, {fq}, s{qb})"));
            load(&mut t, &fg, "frag_load_b_t", "vs", &rows, c * 16, d);
            t.line(format!("dp{qb} = mma(fv{c}, {fg}, dp{qb})"));
        }
        for i in 0..8 {
            let r = row_of(i);
            t.line(format!(
                "let ql{qb}_{i} = {}u32 + col{i}
let qi{qb}_{i} = q0 + ql{qb}_{i}
let sc{qb}_{i} = frag_get(s{qb}, {i}u32) * p.scale",
                qb * 16
            ));
            mask_term(
                &mut t,
                &format!("sc{qb}_{i}"),
                &format!("qi{qb}_{i} * p.tk + key{r}"),
                &format!("qi{qb}_{i} < p.tq && key{r} < p.tk"),
            );
            t.line(format!(
                "let ok{qb}_{i} = key{r} < p.tk && qi{qb}_{i} < p.tq && (p.causal == 0u32 || key{r} <= qi{qb}_{i} + shift)
let pj{qb}_{i} = select(ok{qb}_{i}, exp(sc{qb}_{i} - ls[ql{qb}_{i}]), 0.0)
pa = frag_set(pa, {i}u32, pj{qb}_{i})
da = frag_set(da, {i}u32, pj{qb}_{i} * (frag_get(dp{qb}, {i}u32) - dls[ql{qb}_{i}]))"
            ));
        }
        for c in 0..dc {
            let (fgb, fqb) = (format!("fgb{qb}_{c}"), format!("fqb{qb}_{c}"));
            load(&mut t, &fgb, "frag_load_b", "vs", &rows, c * 16, d);
            t.line(format!("dv{c} = mma(pa, {fgb}, dv{c})"));
            load(&mut t, &fqb, "frag_load_b", "ks", &rows, c * 16, d);
            t.line(format!("dk{c} = mma(da, {fqb}, dk{c})"));
        }
    }
    t.line("}");
    for c in 0..dc {
        for i in 0..8 {
            t.line(format!(
                "let kv{c}_{i} = frag_get(dk{c}, {i}u32) * p.scale
let vv{c}_{i} = frag_get(dv{c}, {i}u32)"
            ));
        }
    }
    for r in 0..2 {
        t.line(format!(
            "if key{r} < p.tk {{
let ob{r} = dk_off + b * kv_sb + h * kv_sh + key{r} * w_st
let vb{r} = dv_off + b * kv_sb + h * kv_sh + key{r} * w_st"
        ));
        for c in 0..dc {
            for i in (0..8).filter(|&i| row_of(i) == r) {
                t.line(format!(
                    "dk[ob{r} + {o}u32 + col{i}] = kv{c}_{i}
dv[vb{r} + {o}u32 + col{i}] = vv{c}_{i}",
                    o = c * 16
                ));
            }
        }
        t.line("}");
    }
    t.line("}");
    t.0
}
