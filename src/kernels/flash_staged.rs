//! Attention on `bf16` matrix fragments that never reads or writes a fragment element, for
//! backends whose fragment lane layout is opaque. Score tiles go through shared memory with
//! `frag_store`, lanes take the softmax over rows of known layout there, and probabilities
//! come back as fragments with `frag_load`. The forward kernel takes two sweeps over the keys:
//! the first finds each query's log-sum-exp, the second sums the normalized products, so no
//! accumulator is ever rescaled.

use super::flash::{
    BLOCK, NEG, PUSH, Stage, THREADS, Text, WAVES, layout, mask_term, prologue, shared_array, stage,
};

/// Static shared memory a kernel may use on every backend.
pub(super) const SHARED_LIMIT: usize = 48 << 10;

/// Which staged kernel, for sizing its shared arrays.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Pass {
    Forward,
    Dq,
    Dkv,
}

fn pitch(d: usize) -> usize {
    d + 8
}

/// `f32` score row pitch: `frag_store` needs a multiple of 4.
fn score_pitch(tile: usize) -> usize {
    tile + 4
}

/// `bf16` probability row pitch: `frag_load` needs a multiple of 8.
fn prob_pitch(tile: usize) -> usize {
    tile + 8
}

/// Bytes of shared memory `pass` takes with `tile` keys (or queries for `Dkv`) per step.
pub(super) fn shared_bytes(pass: Pass, d: usize, tile: usize) -> usize {
    let staged = BLOCK.max(tile) * pitch(d) * 2;
    let rows = tile * pitch(d) * 2;
    let scores = WAVES * 16 * score_pitch(tile) * 4;
    let probs = WAVES * 16 * prob_pitch(tile) * 2;
    match pass {
        Pass::Forward => staged + rows + scores + probs,
        Pass::Dq => staged + rows + 2 * scores + probs,
        Pass::Dkv => staged + rows + 2 * scores + 2 * probs + 2 * tile * 4,
    }
}

/// Widest step of 64, 32 or 16 rows whose arrays fit [`SHARED_LIMIT`].
pub(super) fn tile(pass: Pass, d: usize) -> usize {
    [64, 32, 16]
        .into_iter()
        .find(|&t| shared_bytes(pass, d, t) <= SHARED_LIMIT)
        .unwrap_or(16)
}

/// Lane `lo` takes row `lo` of its wave's tile, lane half `hi` every other column.
fn row_at(base: &str, row: &str, col: &str, pitch: usize) -> String {
    format!("{base} + {row} * {pitch}u32 + {col}")
}

/// Stores an accumulator in 16-column chunks through the wave's score tile and writes each
/// row half of eight values with `write(chunk, e, value)` when `guard` holds.
fn write_out(
    t: &mut Text,
    accs: &[String],
    sp: usize,
    guard: &str,
    write: impl Fn(usize, usize, &str) -> String,
) {
    for (c, acc) in accs.iter().enumerate() {
        t.line(format!(
            "barrier()\nfrag_store(sw, wb, {sp}u32, {acc})\nbarrier()\nif {guard} {{"
        ));
        for e in 0..8 {
            let v = format!("sw[wb + lo * {sp}u32 + 8u32 * hi + {e}u32]");
            t.line(write(c, e, &v));
        }
        t.line("}");
    }
}

fn wave_tiles(t: &mut Text, sp: usize, pp: usize) {
    t.line(format!(
        "let wb = wave * 16u32 * {sp}u32\nlet pb = wave * 16u32 * {pp}u32"
    ));
}

pub(super) fn forward_source(d: usize) -> String {
    let keys = tile(Pass::Forward, d);
    let (pitch, sp, pp) = (pitch(d), score_pitch(keys), prob_pitch(keys));
    let (dc, kbs, half) = (d / 16, keys / 16, keys / 2);
    let mut t = Text(String::new());
    t.line(PUSH);
    t.line(format!("@workgroup_size({THREADS})"));
    t.line("kernel attn_fwd(q: device buffer<bf16>, k: device buffer<bf16>, v: device buffer<bf16>, mask: device buffer<bf16>, out: device mut buffer<bf16>, lse: device mut buffer<f32>, q4: device buffer<u32x4>, k4: device buffer<u32x4>, v4: device buffer<u32x4>, p: P, id: global_id) {");
    shared_array(&mut t, "ks", BLOCK.max(keys) * pitch);
    shared_array(&mut t, "vs", keys * pitch);
    t.line(format!(
        "shared sw: array<f32, {}>\nshared ps: array<bf16, {}>",
        WAVES * 16 * sp,
        WAVES * 16 * pp
    ));
    prologue(&mut t);
    t.line(layout(d));
    wave_tiles(&mut t, sp, pp);
    t.line(format!(
        "let q0 = group_id().x * {BLOCK}u32\nlet qrow = q0 + wave * 16u32 + lo"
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
            "let fq{c}: frag<bf16, 16, 16, a> = frag_load_a(ks, (wave * 16u32) * {pitch}u32 + {}u32, {pitch}u32)",
            c * 16
        ));
    }
    t.line(format!(
        "let last = min(q0 + {BLOCK}u32, p.tq)
let limit = select(p.causal == 1u32, min(p.tk, last + shift), p.tk)
let tiles = (limit + {keys}u32 - 1u32) / {keys}u32
let m: f32 = {NEG}
let l: f32 = 0.0"
    ));
    for sweep in 0..2 {
        t.line(format!(
            "for tile{sweep} in 0..tiles {{\nlet j0 = tile{sweep} * {keys}u32\nbarrier()"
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
                dst_t: None,
                d,
                vec: "kv",
            },
        );
        if sweep == 1 {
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
        }
        t.line("barrier()");
        for kb in 0..kbs {
            t.line(format!(
                "let s{kb}: frag<f32, 16, 16, acc> = frag_zero_acc()"
            ));
            for c in 0..dc {
                t.line(format!(
                    "let fk{kb}_{c}: frag<bf16, 16, 16, b> = frag_load_b_t(ks, {}u32 * {pitch}u32 + {}u32, {pitch}u32)
s{kb} = mma(fq{c}, fk{kb}_{c}, s{kb})",
                    kb * 16,
                    c * 16
                ));
            }
            t.line(format!(
                "frag_store(sw, wb + {}u32, {sp}u32, s{kb})",
                kb * 16
            ));
        }
        t.line("barrier()");
        if sweep == 0 {
            t.line(format!("let tmax: f32 = {NEG}"));
        }
        for j in 0..half {
            let at = row_at("wb", "lo", &format!("{}u32 + hi", 2 * j), sp);
            t.line(format!(
                "let key{j} = j0 + {}u32 + hi\nlet sc{j} = sw[{at}] * p.scale",
                2 * j
            ));
            mask_term(
                &mut t,
                &format!("sc{j}"),
                &format!("qrow * p.tk + key{j}"),
                &format!("qrow < p.tq && key{j} < p.tk"),
            );
            t.line(format!(
                "let ok{j} = key{j} < p.tk && qrow < p.tq && (p.causal == 0u32 || key{j} <= qrow + shift)"
            ));
            if sweep == 0 {
                t.line(format!(
                    "let v{j} = select(ok{j}, sc{j}, {NEG})\ntmax = max(tmax, v{j})"
                ));
            } else {
                t.line(format!(
                    "ps[{}] = select(ok{j}, exp(sc{j} - lr), 0.0)",
                    row_at("pb", "lo", &format!("{}u32 + hi", 2 * j), pp)
                ));
            }
        }
        if sweep == 0 {
            t.line(
                "tmax = max(tmax, subgroup_shuffle_xor(tmax, 16u32))
let mn = max(m, tmax)
l = l * exp(m - mn)",
            );
            for j in 0..half {
                t.line(format!(
                    "l = l + select(v{j} > -1.0e29, exp(v{j} - mn), 0.0)"
                ));
            }
            t.line("m = mn\n}");
            t.line(
                "l = l + subgroup_shuffle_xor(l, 16u32)
let lr = m + log(max(l, 1.0e-30))
if hi == 0u32 && qrow < p.tq {
lse[bh * p.tq + qrow] = lr
}",
            );
            for c in 0..dc {
                t.line(format!(
                    "let o{c}: frag<f32, 16, 16, acc> = frag_zero_acc()"
                ));
            }
        } else {
            t.line("barrier()");
            for kb in 0..kbs {
                t.line(format!(
                    "let fp{kb}: frag<bf16, 16, 16, a> = frag_load_a(ps, pb + {}u32, {pp}u32)",
                    kb * 16
                ));
                for c in 0..dc {
                    t.line(format!(
                        "let fv{kb}_{c}: frag<bf16, 16, 16, b> = frag_load_b(vs, {}u32 * {pitch}u32 + {}u32, {pitch}u32)
o{c} = mma(fp{kb}, fv{kb}_{c}, o{c})",
                        kb * 16,
                        c * 16
                    ));
                }
            }
            t.line("}");
        }
    }
    let accs: Vec<String> = (0..dc).map(|c| format!("o{c}")).collect();
    t.line("let ob = b * o_sb + h * o_sh + qrow * o_st");
    write_out(&mut t, &accs, sp, "qrow < p.tq", |c, e, v| {
        format!("out[ob + {}u32 + 8u32 * hi + {e}u32] = {v}", c * 16)
    });
    t.line("}");
    t.0
}

pub(super) fn dq_source(d: usize) -> String {
    let keys = tile(Pass::Dq, d);
    let (pitch, sp, pp) = (pitch(d), score_pitch(keys), prob_pitch(keys));
    let (dc, kbs, half) = (d / 16, keys / 16, keys / 2);
    let mut t = Text(String::new());
    t.line(PUSH);
    t.line(format!("@workgroup_size({THREADS})"));
    t.line("kernel attn_dq(q: device buffer<bf16>, k: device buffer<bf16>, v: device buffer<bf16>, mask: device buffer<bf16>, lse: device buffer<f32>, delta: device buffer<f32>, dq: device mut buffer<bf16>, q4: device buffer<u32x4>, k4: device buffer<u32x4>, v4: device buffer<u32x4>, dout4: device buffer<u32x4>, p: P, id: global_id) {");
    shared_array(&mut t, "ks", BLOCK.max(keys) * pitch);
    shared_array(&mut t, "vs", keys * pitch);
    t.line(format!(
        "shared sw: array<f32, {n}>\nshared dw: array<f32, {n}>\nshared ps: array<bf16, {}>",
        WAVES * 16 * pp,
        n = WAVES * 16 * sp,
    ));
    prologue(&mut t);
    t.line(layout(d));
    wave_tiles(&mut t, sp, pp);
    t.line(format!(
        "let q0 = group_id().x * {BLOCK}u32
let qrow = q0 + wave * 16u32 + lo
let dbase = b * o_sb + h * o_sh"
    ));
    let operands = [
        ("q", "q_base", "p.q_st", "qv", "fq"),
        ("dout", "dbase", "", "gv", "fg"),
    ];
    let dstride = String::from("o_st");
    for (i, (src, base, stride, vec, frag)) in operands.into_iter().enumerate() {
        if i > 0 {
            t.line("barrier()");
        }
        stage(
            &mut t,
            &Stage {
                rows: BLOCK,
                src,
                base,
                stride: if stride.is_empty() { &dstride } else { stride },
                first: "q0",
                limit: "p.tq",
                dst: Some(("ks", pitch)),
                dst_t: None,
                d,
                vec,
            },
        );
        t.line("barrier()");
        for c in 0..dc {
            t.line(format!(
                "let {frag}{c}: frag<bf16, 16, 16, a> = frag_load_a(ks, (wave * 16u32) * {pitch}u32 + {}u32, {pitch}u32)",
                c * 16
            ));
        }
    }
    for c in 0..dc {
        t.line(format!(
            "let dq{c}: frag<f32, 16, 16, acc> = frag_zero_acc()"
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
        t.line(format!(
            "let s{kb}: frag<f32, 16, 16, acc> = frag_zero_acc()
let dp{kb}: frag<f32, 16, 16, acc> = frag_zero_acc()"
        ));
        for c in 0..dc {
            t.line(format!(
                "let fk{kb}_{c}: frag<bf16, 16, 16, b> = frag_load_b_t(ks, {r}u32 * {pitch}u32 + {o}u32, {pitch}u32)
s{kb} = mma(fq{c}, fk{kb}_{c}, s{kb})
let fv{kb}_{c}: frag<bf16, 16, 16, b> = frag_load_b_t(vs, {r}u32 * {pitch}u32 + {o}u32, {pitch}u32)
dp{kb} = mma(fg{c}, fv{kb}_{c}, dp{kb})",
                r = kb * 16,
                o = c * 16
            ));
        }
        t.line(format!(
            "frag_store(sw, wb + {o}u32, {sp}u32, s{kb})\nfrag_store(dw, wb + {o}u32, {sp}u32, dp{kb})",
            o = kb * 16
        ));
    }
    t.line("barrier()");
    for j in 0..half {
        let at = row_at("wb", "lo", &format!("{}u32 + hi", 2 * j), sp);
        t.line(format!(
            "let key{j} = j0 + {}u32 + hi\nlet sc{j} = sw[{at}] * p.scale",
            2 * j
        ));
        mask_term(
            &mut t,
            &format!("sc{j}"),
            &format!("qrow * p.tk + key{j}"),
            &format!("qrow < p.tq && key{j} < p.tk"),
        );
        t.line(format!(
            "let ok{j} = key{j} < p.tk && qrow < p.tq && (p.causal == 0u32 || key{j} <= qrow + shift)
let pj{j} = select(ok{j}, exp(sc{j} - lr), 0.0)
ps[{}] = pj{j} * (dw[{at}] - dl)",
            row_at("pb", "lo", &format!("{}u32 + hi", 2 * j), pp)
        ));
    }
    t.line("barrier()");
    for kb in 0..kbs {
        t.line(format!(
            "let fd{kb}: frag<bf16, 16, 16, a> = frag_load_a(ps, pb + {}u32, {pp}u32)",
            kb * 16
        ));
        for c in 0..dc {
            t.line(format!(
                "let fkb{kb}_{c}: frag<bf16, 16, 16, b> = frag_load_b(ks, {}u32 * {pitch}u32 + {}u32, {pitch}u32)
dq{c} = mma(fd{kb}, fkb{kb}_{c}, dq{c})",
                kb * 16,
                c * 16
            ));
        }
    }
    t.line("}");
    let accs: Vec<String> = (0..dc).map(|c| format!("dq{c}")).collect();
    t.line("let ob = b * dq_sb + h * dq_sh + qrow * w_st");
    write_out(&mut t, &accs, sp, "qrow < p.tq", |c, e, v| {
        format!(
            "dq[ob + {}u32 + 8u32 * hi + {e}u32] = {v} * p.scale",
            c * 16
        )
    });
    t.line("}");
    t.0
}

pub(super) fn dkv_source(d: usize) -> String {
    let queries = tile(Pass::Dkv, d);
    let (pitch, sp, pp) = (pitch(d), score_pitch(queries), prob_pitch(queries));
    let (dc, qbs, half) = (d / 16, queries / 16, queries / 2);
    let mut t = Text(String::new());
    t.line(PUSH);
    t.line(format!("@workgroup_size({THREADS})"));
    t.line("kernel attn_dkv(q: device buffer<bf16>, k: device buffer<bf16>, v: device buffer<bf16>, mask: device buffer<bf16>, lse: device buffer<f32>, delta: device buffer<f32>, dk: device mut buffer<bf16>, dv: device mut buffer<bf16>, q4: device buffer<u32x4>, k4: device buffer<u32x4>, v4: device buffer<u32x4>, dout4: device buffer<u32x4>, p: P, id: global_id) {");
    shared_array(&mut t, "qs", BLOCK.max(queries) * pitch);
    shared_array(&mut t, "gs", queries * pitch);
    t.line(format!(
        "shared sw: array<f32, {n}>
shared dw: array<f32, {n}>
shared ps: array<bf16, {m}>
shared ds: array<bf16, {m}>
shared ls: array<f32, {queries}>
shared dls: array<f32, {queries}>",
        n = WAVES * 16 * sp,
        m = WAVES * 16 * pp,
    ));
    prologue(&mut t);
    t.line(layout(d));
    wave_tiles(&mut t, sp, pp);
    t.line(format!(
        "let k0 = group_id().x * {BLOCK}u32
let key = k0 + wave * 16u32 + lo
let dbase = b * o_sb + h * o_sh"
    ));
    for (i, (src, base, stride, vec, frag)) in [
        ("k", "k_base", "p.k_st", "kv", "fk"),
        ("v", "v_base", "p.v_st", "vv", "fv"),
    ]
    .into_iter()
    .enumerate()
    {
        if i > 0 {
            t.line("barrier()");
        }
        stage(
            &mut t,
            &Stage {
                rows: BLOCK,
                src,
                base,
                stride,
                first: "k0",
                limit: "p.tk",
                dst: Some(("qs", pitch)),
                dst_t: None,
                d,
                vec,
            },
        );
        t.line("barrier()");
        for c in 0..dc {
            t.line(format!(
                "let {frag}{c}: frag<bf16, 16, 16, a> = frag_load_a(qs, (wave * 16u32) * {pitch}u32 + {}u32, {pitch}u32)",
                c * 16
            ));
        }
    }
    for c in 0..dc {
        t.line(format!(
            "let dk{c}: frag<f32, 16, 16, acc> = frag_zero_acc()
let dv{c}: frag<f32, 16, 16, acc> = frag_zero_acc()"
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
    let dstride = String::from("o_st");
    for (src, base, stride, dst, vec) in [
        ("q", "q_base", "p.q_st", "qs", "qv"),
        ("dout", "dbase", dstride.as_str(), "gs", "gv"),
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
    for qb in 0..qbs {
        t.line(format!(
            "let s{qb}: frag<f32, 16, 16, acc> = frag_zero_acc()
let dp{qb}: frag<f32, 16, 16, acc> = frag_zero_acc()"
        ));
        for c in 0..dc {
            t.line(format!(
                "let fq{qb}_{c}: frag<bf16, 16, 16, b> = frag_load_b_t(qs, {r}u32 * {pitch}u32 + {o}u32, {pitch}u32)
s{qb} = mma(fk{c}, fq{qb}_{c}, s{qb})
let fg{qb}_{c}: frag<bf16, 16, 16, b> = frag_load_b_t(gs, {r}u32 * {pitch}u32 + {o}u32, {pitch}u32)
dp{qb} = mma(fv{c}, fg{qb}_{c}, dp{qb})",
                r = qb * 16,
                o = c * 16
            ));
        }
        t.line(format!(
            "frag_store(sw, wb + {o}u32, {sp}u32, s{qb})\nfrag_store(dw, wb + {o}u32, {sp}u32, dp{qb})",
            o = qb * 16
        ));
    }
    t.line("barrier()");
    for j in 0..half {
        let col = format!("{}u32 + hi", 2 * j);
        let at = row_at("wb", "lo", &col, sp);
        let to = row_at("pb", "lo", &col, pp);
        t.line(format!(
            "let ql{j} = {col}\nlet qi{j} = q0 + ql{j}\nlet sc{j} = sw[{at}] * p.scale"
        ));
        mask_term(
            &mut t,
            &format!("sc{j}"),
            &format!("qi{j} * p.tk + key"),
            &format!("qi{j} < p.tq && key < p.tk"),
        );
        t.line(format!(
            "let ok{j} = key < p.tk && qi{j} < p.tq && (p.causal == 0u32 || key <= qi{j} + shift)
let pj{j} = select(ok{j}, exp(sc{j} - ls[ql{j}]), 0.0)
ps[{to}] = pj{j}
ds[{to}] = pj{j} * (dw[{at}] - dls[ql{j}])"
        ));
    }
    t.line("barrier()");
    for qb in 0..qbs {
        t.line(format!(
            "let fp{qb}: frag<bf16, 16, 16, a> = frag_load_a(ps, pb + {o}u32, {pp}u32)
let fd{qb}: frag<bf16, 16, 16, a> = frag_load_a(ds, pb + {o}u32, {pp}u32)",
            o = qb * 16
        ));
        for c in 0..dc {
            t.line(format!(
                "let fgb{qb}_{c}: frag<bf16, 16, 16, b> = frag_load_b(gs, {r}u32 * {pitch}u32 + {o}u32, {pitch}u32)
dv{c} = mma(fp{qb}, fgb{qb}_{c}, dv{c})
let fqb{qb}_{c}: frag<bf16, 16, 16, b> = frag_load_b(qs, {r}u32 * {pitch}u32 + {o}u32, {pitch}u32)
dk{c} = mma(fd{qb}, fqb{qb}_{c}, dk{c})",
                r = qb * 16,
                o = c * 16
            ));
        }
    }
    t.line("}");
    t.line(
        "let ob = dk_off + b * kv_sb + h * kv_sh + key * w_st\nlet vb = dv_off + b * kv_sb + h * kv_sh + key * w_st",
    );
    let dks: Vec<String> = (0..dc).map(|c| format!("dk{c}")).collect();
    write_out(&mut t, &dks, sp, "key < p.tk", |c, e, v| {
        format!(
            "dk[ob + {}u32 + 8u32 * hi + {e}u32] = {v} * p.scale",
            c * 16
        )
    });
    let dvs: Vec<String> = (0..dc).map(|c| format!("dv{c}")).collect();
    write_out(&mut t, &dvs, sp, "key < p.tk", |c, e, v| {
        format!("dv[vb + {}u32 + 8u32 * hi + {e}u32] = {v}", c * 16)
    });
    t.line("}");
    t.0
}

#[cfg(test)]
mod tests {
    use super::{Pass, SHARED_LIMIT, shared_bytes, tile};

    #[test]
    fn staged_attention_fits_static_shared_limit() {
        for d in (16..=128).step_by(16) {
            for pass in [Pass::Forward, Pass::Dq, Pass::Dkv] {
                let t = tile(pass, d);
                assert!(
                    shared_bytes(pass, d, t) <= SHARED_LIMIT,
                    "{pass:?} d {d}: {} bytes",
                    shared_bytes(pass, d, t)
                );
            }
        }
    }
}
