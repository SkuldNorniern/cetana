use numina::DType;
use zengpu::Scalar;

use super::super::launch::count;
use super::super::walk::float_buffer;
use super::{KDA_CHUNK, KdaShape, index_bound};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

const C: usize = KDA_CHUNK;
const THREADS: usize = 256;
const PITCH: usize = 17;
/// Value columns of the state one workgroup of the sequential passes carries.
const STATE_COLS: usize = 32;
/// Key channels one workgroup of the decay gradient pass covers.
const DECAY_COLS: usize = 16;

/// How one operand of [`product`] is staged: `code` sets `val` for tile row `row` and inner
/// index `x`, both in scope, and leaves it zero by not assigning. `x_fast` puts consecutive
/// threads on consecutive `x`; otherwise on consecutive `row`.
struct Load<'a> {
    code: &'a str,
    x_fast: bool,
}

fn load(code: &str) -> Load<'_> {
    Load { code, x_fast: true }
}

fn load_rows(code: &str) -> Load<'_> {
    Load {
        code,
        x_fast: false,
    }
}

/// The tile position of the `e`-th value a thread stages: `row` and `xx`.
fn place(rows: usize, e: usize, l: &Load) -> String {
    let idx = format!("(tid + {}u32)", e * THREADS);
    if l.x_fast {
        format!("let row = {idx} / 16u32\nlet xx = {idx} % 16u32\n")
    } else {
        format!("let row = {idx} % {rows}u32\nlet xx = {idx} / {rows}u32\n")
    }
}

/// Loads the thread's share of the tile starting at inner index `x0` into the registers
/// `{regs}0`, `{regs}1`, ...
fn fetch(regs: &str, rows: usize, inner: &str, x0: &str, l: &Load) -> String {
    let mut s = String::new();
    for e in 0..rows * 16 / THREADS {
        s.push_str(&format!(
            "{at}let x = {x0} + xx
let val: f32 = 0.0
if x < {inner} {{
{code}
}}
{regs}{e} = val
",
            at = place(rows, e, l),
            code = l.code,
        ));
    }
    s
}

fn put(tile: &str, regs: &str, rows: usize, l: &Load) -> String {
    let mut s = String::new();
    for e in 0..rows * 16 / THREADS {
        s.push_str(&format!(
            "{at}{tile}[row * {PITCH}u32 + xx] = {regs}{e}\n",
            at = place(rows, e, l)
        ));
    }
    s
}

/// ZSL adding to `acc` the 64-row by `cols` product of `a` (rows by inner) and `b`
/// (`cols` by inner) over an inner extent `inner`, through the shared tiles `sa` and `sb`;
/// each step loads the next tiles into registers while it works on the current one.
/// Thread `(ty, tx)` holds rows `4 ty + i` and columns `tx + 16 j` at `acc[i * cols / 16 + j]`.
fn product(acc: &str, cols: usize, inner: &str, a: &Load, b: &Load) -> String {
    let nj = cols / 16;
    let mut fma = String::new();
    for i in 0..4 {
        fma.push_str(&format!(
            "let a{i} = sa[(ty * 4u32 + {i}u32) * {PITCH}u32 + xx]\n"
        ));
    }
    for j in 0..nj {
        fma.push_str(&format!(
            "let b{j} = sb[(tx + {o}u32) * {PITCH}u32 + xx]\n",
            o = 16 * j
        ));
        for i in 0..4 {
            let n = i * nj + j;
            fma.push_str(&format!("{acc}[{n}] = {acc}[{n}] + a{i} * b{j}\n"));
        }
    }
    let mut regs = String::new();
    for (name, rows) in [("ra", C), ("rb", cols)] {
        for e in 0..rows * 16 / THREADS {
            regs.push_str(&format!("let {name}{e}: f32 = 0.0\n"));
        }
    }
    format!(
        "{regs}{fa}{fb}let steps = ({inner} + 15u32) / 16u32
for x0b in 0..steps {{
{pa}{pb}barrier()
if x0b + 1u32 < steps {{
{na}{nb}}}
for xx in 0..16u32 {{
{fma}}}
barrier()
}}
",
        fa = fetch("ra", C, inner, "0u32", a),
        fb = fetch("rb", cols, inner, "0u32", b),
        pa = put("sa", "ra", C, a),
        pb = put("sb", "rb", cols, b),
        na = fetch("ra", C, inner, "(x0b + 1u32) * 16u32", a),
        nb = fetch("rb", cols, inner, "(x0b + 1u32) * 16u32", b),
    )
}

/// Declares or clears `acc` for a product `cols` wide.
fn zero(acc: &str, cols: usize, declare: bool) -> String {
    let n = 4 * cols / 16;
    let mut s = if declare {
        format!("let {acc}: array<f32, {n}>\n")
    } else {
        String::new()
    };
    for i in 0..n {
        s.push_str(&format!("{acc}[{i}] = 0.0\n"));
    }
    s
}

/// `body` once per value the thread holds, with `t`, `col` and `a` bound to its row, column
/// and value.
fn each(acc: &str, cols: usize, body: &str) -> String {
    let nj = cols / 16;
    let mut s = String::new();
    for i in 0..4 {
        for j in 0..nj {
            s.push_str(&format!(
                "let t = ty * 4u32 + {i}u32
let col = tx + {o}u32
let a = {acc}[{n}]
{body}",
                o = 16 * j,
                n = i * nj + j,
            ));
        }
    }
    s
}

const CHUNK_PUSH: &str = "push P { heads: u32, chunks: u32, cmeta: u32, scale: f32 }";

const CHUNK_PROLOGUE: &str = "let tid = local_id().x
let ty = tid / 16u32
let tx = tid % 16u32
let ch = group_id().x
let h = group_id().y
let first = meta[p.cmeta + ch]
let len = meta[p.cmeta + p.chunks + ch]
let base = (ch * p.heads + h) * 64u32
";

const STATE_PUSH: &str = "push P { heads: u32, seqs: u32, scale: f32, has_state: u32 }";

const STATE_PROLOGUE: &str = "let tid = local_id().x
let ty = tid / 16u32
let tx = tid % 16u32
let c0 = group_id().x * 32u32
let h = group_id().y
let n = group_id().z
let t0 = meta[n]
let t1 = meta[n + 1u32]
let fc = meta[p.seqs + 1u32 + n]
let nch = (t1 - t0 + 63u32) / 64u32
";

fn tiles() -> String {
    format!(
        "shared sa: array<f32, {n}>
shared sb: array<f32, {n}>
",
        n = C * PITCH
    )
}

/// Rows of the state the sequential passes keep in shared memory: `k` rounded up to 64.
fn state_rows(k: usize) -> usize {
    k.div_ceil(C) * C
}

/// The shared `f32` words of each kernel, for the 48 KiB static limit of CUDA.
#[cfg(test)]
fn shared_words(k: usize) -> [usize; 3] {
    let tiles = 2 * C * PITCH;
    [
        C * PITCH + C * (C + 1) + 256 + tiles,
        state_rows(k) * STATE_COLS + C * STATE_COLS + tiles,
        3 * C * DECAY_COLS + 3 * 1536 + C + 256,
    ]
}

/// ZSL running sums down the 64 rows of each of the 16 columns of the shared `arr` (row
/// pitch `pitch`), from the top or, `reverse`, from the bottom, through the shared `sums`.
fn column_sums(arr: &str, pitch: usize, reverse: bool) -> String {
    let row = |j: &str| {
        if reverse {
            format!("(63u32 - (cs_s * 4u32 + {j}))")
        } else {
            format!("(cs_s * 4u32 + {j})")
        }
    };
    format!(
        "let cs_c = tid % 16u32
let cs_s = tid / 16u32
let cs_v: f32 = 0.0
for j in 0..4u32 {{
let at = {r} * {pitch}u32 + cs_c
cs_v = cs_v + {arr}[at]
{arr}[at] = cs_v
}}
sums[cs_s * 16u32 + cs_c] = cs_v
barrier()
if tid < 16u32 {{
let run: f32 = 0.0
for s in 0..16u32 {{
let x = sums[s * 16u32 + tid]
sums[s * 16u32 + tid] = run
run = run + x
}}
}}
barrier()
let off = sums[cs_s * 16u32 + cs_c]
for j in 0..4u32 {{
let at = {r} * {pitch}u32 + cs_c
{arr}[at] = {arr}[at] + off
}}
barrier()
",
        r = row("j"),
    )
}

/// ZSL that inverts the unit lower triangular `I + L` held in the shared `ms` (pitch 65),
/// with the strictly lower `L` stored transposed above the diagonal and ones on it: the
/// inverse lands on and below the diagonal. Inverts the four diagonal 16 by 16 blocks row by
/// row, then fills the blocks below them one block diagonal at a time, using `gt` as
/// scratch.
fn invert() -> &'static str {
    "for i in 1..16u32 {
if tid < 64u32 {
let b = (tid / 16u32) * 16u32
let j = tid % 16u32
if j < i {
let s: f32 = 0.0
for m in j..i {
s = s + ms[(b + m) * 65u32 + b + i] * ms[(b + m) * 65u32 + b + j]
}
ms[(b + i) * 65u32 + b + j] = 0.0 - s
}
}
barrier()
}
for d in 1..4u32 {
for e in 0..3u32 {
let idx = tid + e * 256u32
let blk = idx / 256u32
if blk + d < 4u32 {
let bi = (blk + d) * 16u32
let bj = blk * 16u32
let r = (idx % 256u32) / 16u32
let c = idx % 16u32
let s: f32 = 0.0
for m in bj + c..bi {
s = s + ms[m * 65u32 + bi + r] * ms[m * 65u32 + bj + c]
}
gt[idx] = s
}
}
barrier()
for e in 0..3u32 {
let idx = tid + e * 256u32
let blk = idx / 256u32
if blk + d < 4u32 {
let bi = (blk + d) * 16u32
let bj = blk * 16u32
let r = (idx % 256u32) / 16u32
let c = idx % 16u32
let s: f32 = 0.0
for q in 0..r + 1u32 {
s = s + ms[(bi + r) * 65u32 + bi + q] * gt[blk * 256u32 + q * 16u32 + c]
}
ms[(bi + r) * 65u32 + bj + c] = 0.0 - s
}
}
barrier()
}
"
}

/// The per-chunk part of the forward: the decay inside the chunk, the decay-weighted key
/// Gram matrix `a` and query-key matrix `pm`, the inverse `tm = (I + diag(beta) a)^-1` and
/// from it `wm` and `um`, all `f32` and padded to 64 rows per chunk.
fn intra_source(ty: &str, k: usize, v: usize) -> String {
    let p = PITCH;
    let mut gram = String::new();
    for i in 0..4 {
        gram.push_str(&format!(
            "let gr{i} = gt[(ty * 4u32 + {i}u32) * {p}u32 + rr]
let qr{i} = sb[(ty * 4u32 + {i}u32) * {p}u32 + rr]
let kr{i} = sa[(ty * 4u32 + {i}u32) * {p}u32 + rr]
let gc{i} = gt[(tx * 4u32 + {i}u32) * {p}u32 + rr]
let kc{i} = sa[(tx * 4u32 + {i}u32) * {p}u32 + rr]
"
        ));
    }
    for i in 0..4 {
        for j in 0..4 {
            let n = i * 4 + j;
            let lower = if j <= i { "tx <= ty" } else { "tx < ty" };
            gram.push_str(&format!(
                "let e{n} = select({lower}, exp(gr{i} - gc{j}), 0.0) * kc{j}
pa[{n}] = pa[{n}] + qr{i} * e{n}
aa[{n}] = aa[{n}] + kr{i} * e{n}
"
            ));
        }
    }
    let mut keep = String::new();
    for i in 0..4 {
        keep.push_str(&format!(
            "let t = ty * 4u32 + {i}u32
let bt: f32 = 0.0
if t < len {{
bt = bb[(first + t) * p.heads + h]
}}
"
        ));
        for j in 0..4 {
            let n = i * 4 + j;
            keep.push_str(&format!(
                "let c = tx * 4u32 + {j}u32
pm[(base + t) * 64u32 + c] = select(c <= t, pa[{n}], 0.0)
am[(base + t) * 64u32 + c] = select(c < t, aa[{n}], 0.0)
if c < t {{
ms[c * 65u32 + t] = aa[{n}] * bt
}}
if c == t {{
ms[t * 65u32 + t] = 1.0
}}
"
            ));
        }
    }
    let solve_w = product(
        "acc",
        64,
        "64u32",
        &load(
            "if x <= row {
val = ms[row * 65u32 + x]
}",
        ),
        &load_rows(&format!(
            "if x < len && cb * 64u32 + row < {k}u32 {{
val = kg[(base + x) * {k}u32 + cb * 64u32 + row] * bb[(first + x) * p.heads + h]
}}"
        )),
    );
    let solve_u = product(
        "acc",
        64,
        "64u32",
        &load(
            "if x <= row {
val = ms[row * 65u32 + x]
}",
        ),
        &load_rows(&format!(
            "if x < len && cb * 64u32 + row < {v}u32 {{
val = vb[((first + x) * p.heads + h) * {v}u32 + cb * 64u32 + row] * bb[(first + x) * p.heads + h]
}}"
        )),
    );
    format!(
        "{CHUNK_PUSH}
@workgroup_size({THREADS})
kernel kda_intra(qb: device buffer<{ty}>, kb: device buffer<{ty}>, vb: device buffer<{ty}>, gb: device buffer<{ty}>, bb: device buffer<{ty}>, meta: device buffer<u32>, qg: device mut buffer<f32>, kd: device mut buffer<f32>, kg: device mut buffer<f32>, gl: device mut buffer<f32>, pm: device mut buffer<f32>, am: device mut buffer<f32>, tm: device mut buffer<f32>, wm: device mut buffer<f32>, um: device mut buffer<f32>, p: P) {{
shared gt: array<f32, {tile}>
shared ms: array<f32, {square}>
shared sums: array<f32, 256>
{tiles}{CHUNK_PROLOGUE}{pa}{aa}for rt in 0..{rtiles}u32 {{
let r0 = rt * 16u32
for e in 0..4u32 {{
let idx = tid + e * {THREADS}u32
let t = idx / 16u32
let rr = idx % 16u32
let r = r0 + rr
let kx: f32 = 0.0
let qx: f32 = 0.0
let gx: f32 = 0.0
if t < len && r < {k}u32 {{
let at = ((first + t) * p.heads + h) * {k}u32 + r
kx = kb[at]
qx = qb[at]
gx = gb[at]
}}
sa[t * {p}u32 + rr] = kx
sb[t * {p}u32 + rr] = qx
gt[t * {p}u32 + rr] = gx
}}
barrier()
{scan}for e in 0..4u32 {{
let idx = tid + e * {THREADS}u32
let t = idx / 16u32
let rr = idx % 16u32
let r = r0 + rr
if r < {k}u32 {{
let gx = gt[t * {p}u32 + rr]
let kx = sa[t * {p}u32 + rr]
let at = (base + t) * {k}u32 + r
qg[at] = sb[t * {p}u32 + rr] * exp(gx)
kg[at] = kx * exp(gx)
kd[at] = kx * exp(gt[63u32 * {p}u32 + rr] - gx)
if t == 63u32 {{
gl[(ch * p.heads + h) * {k}u32 + r] = exp(gx)
}}
}}
}}
if tx <= ty {{
for rr in 0..16u32 {{
{gram}}}
}}
barrier()
}}
{keep}barrier()
{invert}for e in 0..16u32 {{
let idx = tid + e * {THREADS}u32
let r = idx / 64u32
let c = idx % 64u32
tm[base * 64u32 + idx] = select(c <= r, ms[r * 65u32 + c], 0.0)
}}
{acc}for cb in 0..{kb}u32 {{
{clear}{solve_w}{store_w}}}
for cb in 0..{vbl}u32 {{
{clear}{solve_u}{store_u}}}
}}
",
        tile = C * p,
        square = C * (C + 1),
        scan = column_sums("gt", p, false),
        invert = invert(),
        tiles = tiles(),
        pa = zero("pa", 64, true),
        aa = zero("aa", 64, true),
        rtiles = k.div_ceil(16),
        acc = zero("acc", 64, true),
        clear = zero("acc", 64, false),
        kb = k.div_ceil(64),
        vbl = v.div_ceil(64),
        store_w = each(
            "acc",
            64,
            &format!(
                "if cb * 64u32 + col < {k}u32 {{
wm[(base + t) * {k}u32 + cb * 64u32 + col] = a
}}
"
            )
        ),
        store_u = each(
            "acc",
            64,
            &format!(
                "if cb * 64u32 + col < {v}u32 {{
um[(base + t) * {v}u32 + cb * 64u32 + col] = a
}}
"
            )
        ),
    )
}

fn state_io(k: usize, v: usize, body: &str) -> String {
    let sc = STATE_COLS;
    format!(
        "for e in 0..{loads}u32 {{
let idx = tid + e * {THREADS}u32
let r = idx / {sc}u32
let c = idx % {sc}u32
if r < {k}u32 && c0 + c < {v}u32 {{
{body}
}}
}}
",
        loads = state_rows(k) * sc / THREADS,
    )
}

/// Clears the shared state, then loads it from `src` when the call has one.
fn state_init(k: usize, v: usize, src: &str) -> String {
    format!(
        "for e in 0..{loads}u32 {{
st[tid + e * {THREADS}u32] = 0.0
}}
barrier()
if p.has_state == 1u32 {{
{load}}}
",
        loads = state_rows(k) * STATE_COLS / THREADS,
        load = state_io(
            k,
            v,
            &format!("st[idx] = {src}[((n * p.heads + h) * {k}u32 + r) * {v}u32 + c0 + c]")
        ),
    )
}

/// `st = diag(gl) st + a^T b` for the chunk, where `a` gives the 64 by `k` operand stored
/// `[t, r]` in `ak` and `b` the residual-like `[t, col]` operand in shared `us`. A non-empty
/// `extra` adds another product to the same sums first and negates `a`.
fn state_step(k: usize, ak: &str, extra: &str) -> String {
    let neg = if extra.is_empty() { "" } else { "0.0 - " };
    let sc = STATE_COLS;
    format!(
        "for rb in 0..{rbs}u32 {{
{clear}{extra}{prod}{store}}}
barrier()
",
        rbs = k.div_ceil(64),
        clear = zero("acc", sc, false),
        prod = product(
            "acc",
            sc,
            "64u32",
            &load_rows(&format!(
                "if rb * 64u32 + row < {k}u32 {{
val = {neg}{ak}[(base + x) * {k}u32 + rb * 64u32 + row]
}}"
            )),
            &load_rows(&format!("val = us[x * {sc}u32 + row]")),
        ),
        store = each(
            "acc",
            sc,
            &format!(
                "let r = rb * 64u32 + t
if r < {k}u32 {{
st[r * {sc}u32 + col] = gl[(ch * p.heads + h) * {k}u32 + r] * st[r * {sc}u32 + col] + a
}}
"
            )
        ),
    )
}

/// The sequential pass over the chunks of each sequence: one workgroup per sequence, head
/// and 32 value columns, the state in shared memory. Keeps each chunk's starting state and
/// its residuals times beta, and gives the final state.
fn state_source(k: usize, v: usize) -> String {
    let sc = STATE_COLS;
    let residual = product(
        "acc",
        sc,
        &format!("{k}u32"),
        &load(&format!("val = wm[(base + row) * {k}u32 + x]")),
        &load_rows(&format!("val = st[x * {sc}u32 + row]")),
    );
    format!(
        "{STATE_PUSH}
@workgroup_size({THREADS})
kernel kda_state(kd: device buffer<f32>, gl: device buffer<f32>, wm: device buffer<f32>, um: device buffer<f32>, h0: device buffer<f32>, meta: device buffer<u32>, ht: device mut buffer<f32>, states: device mut buffer<f32>, ub: device mut buffer<f32>, p: P) {{
shared st: array<f32, {stl}>
shared us: array<f32, {usl}>
{tiles}{STATE_PROLOGUE}{acc}{init}barrier()
for cc in 0..nch {{
let ch = fc + cc
let base = (ch * p.heads + h) * 64u32
{keep}{clear}{residual}{store_u}barrier()
{step}}}
{fin}}}
",
        stl = state_rows(k) * sc,
        usl = C * sc,
        tiles = tiles(),
        acc = zero("acc", sc, true),
        clear = zero("acc", sc, false),
        init = state_init(k, v, "h0"),
        keep = state_io(
            k,
            v,
            &format!("states[((ch * p.heads + h) * {k}u32 + r) * {v}u32 + c0 + c] = st[idx]")
        ),
        store_u = each(
            "acc",
            sc,
            &format!(
                "let u: f32 = 0.0
if c0 + col < {v}u32 {{
u = um[(base + t) * {v}u32 + c0 + col] - a
ub[(base + t) * {v}u32 + c0 + col] = u
}}
us[t * {sc}u32 + col] = u
"
            )
        ),
        step = state_step(k, "kd", ""),
        fin = state_io(
            k,
            v,
            &format!("ht[((n * p.heads + h) * {k}u32 + r) * {v}u32 + c0 + c] = st[idx]")
        ),
    )
}

/// Per chunk and block of 64 value columns: `o = scale (qg S + pm u)` from the chunk's
/// starting state `S` and residuals `u`.
fn output_source(ty: &str, k: usize, v: usize) -> String {
    format!(
        "{CHUNK_PUSH}
@workgroup_size({THREADS})
kernel kda_output(qg: device buffer<f32>, pm: device buffer<f32>, states: device buffer<f32>, ub: device buffer<f32>, meta: device buffer<u32>, ob: device mut buffer<{ty}>, p: P) {{
{tiles}{CHUNK_PROLOGUE}let cb = group_id().z * 64u32
{acc}{inter}{intra}{store}}}
",
        tiles = tiles(),
        acc = zero("acc", 64, true),
        inter = product(
            "acc",
            64,
            &format!("{k}u32"),
            &load(&format!("val = qg[(base + row) * {k}u32 + x]")),
            &load_rows(&format!(
                "if cb + row < {v}u32 {{
val = states[((ch * p.heads + h) * {k}u32 + x) * {v}u32 + cb + row]
}}"
            )),
        ),
        intra = product(
            "acc",
            64,
            "64u32",
            &load("val = pm[(base + row) * 64u32 + x]"),
            &load_rows(&format!(
                "if cb + row < {v}u32 {{
val = ub[(base + x) * {v}u32 + cb + row]
}}"
            )),
        ),
        store = each(
            "acc",
            64,
            &format!(
                "if t < len && cb + col < {v}u32 {{
ob[((first + t) * p.heads + h) * {v}u32 + cb + col] = a * p.scale
}}
"
            )
        ),
    )
}

/// The sequential pass of the backward, from the last chunk of each sequence to the first:
/// keeps the gradient of each chunk's final state and the gradient of its residuals, and
/// gives the initial state's gradient.
fn state_back_source(ty: &str, k: usize, v: usize) -> String {
    let sc = STATE_COLS;
    let dout_rows = format!(
        "if x < len && c0 + row < {v}u32 {{
val = dout[((first + x) * p.heads + h) * {v}u32 + c0 + row]
}}"
    );
    let scale = |acc: &str| -> String {
        (0..4 * sc / 16)
            .map(|i| format!("{acc}[{i}] = {acc}[{i}] * p.scale\n"))
            .collect()
    };
    let du = format!(
        "{pt}{s}{kds}",
        pt = product(
            "acc",
            sc,
            "64u32",
            &load_rows("val = pm[(base + x) * 64u32 + row]"),
            &load_rows(&dout_rows),
        ),
        s = scale("acc"),
        kds = product(
            "acc",
            sc,
            &format!("{k}u32"),
            &load(&format!("val = kd[(base + row) * {k}u32 + x]")),
            &load_rows(&format!("val = st[x * {sc}u32 + row]")),
        ),
    );
    let qdo = format!(
        "{q}{s}",
        q = product(
            "acc",
            sc,
            "64u32",
            &load_rows(&format!(
                "if rb * 64u32 + row < {k}u32 {{
val = qg[(base + x) * {k}u32 + rb * 64u32 + row]
}}"
            )),
            &load_rows(&dout_rows),
        ),
        s = scale("acc"),
    );
    format!(
        "{STATE_PUSH}
@workgroup_size({THREADS})
kernel kda_state_back(qg: device buffer<f32>, kd: device buffer<f32>, gl: device buffer<f32>, pm: device buffer<f32>, wm: device buffer<f32>, dout: device buffer<{ty}>, dht: device buffer<f32>, meta: device buffer<u32>, dstates: device mut buffer<f32>, dub: device mut buffer<f32>, dh0: device mut buffer<f32>, p: P) {{
shared st: array<f32, {stl}>
shared us: array<f32, {usl}>
{tiles}{STATE_PROLOGUE}{acc}{init}barrier()
for cc in 0..nch {{
let ci = nch - 1u32 - cc
let ch = fc + ci
let first = t0 + ci * 64u32
let len = min(64u32, t1 - first)
let base = (ch * p.heads + h) * 64u32
{keep}{clear}{du}{store_du}barrier()
{step}}}
{fin}}}
",
        stl = state_rows(k) * sc,
        usl = C * sc,
        tiles = tiles(),
        acc = zero("acc", sc, true),
        clear = zero("acc", sc, false),
        init = state_init(k, v, "dht"),
        keep = state_io(
            k,
            v,
            &format!("dstates[((ch * p.heads + h) * {k}u32 + r) * {v}u32 + c0 + c] = st[idx]")
        ),
        store_du = each(
            "acc",
            sc,
            &format!(
                "us[t * {sc}u32 + col] = a
if c0 + col < {v}u32 {{
dub[(base + t) * {v}u32 + c0 + col] = a
}}
"
            )
        ),
        step = state_step(k, "wm", &qdo),
        fin = state_io(
            k,
            v,
            &format!("dh0[((n * p.heads + h) * {k}u32 + r) * {v}u32 + c0 + c] = st[idx]")
        ),
    )
}

/// Per chunk and block of 64 key channels: `dqg = scale dout S^T`, `dkd = u dS^T` and
/// `dwm = du S^T` for the chunk's starting state `S` and final state gradient `dS`, and per
/// channel the gradient through the decay to the chunk's last token, `dgl = gl sum dS * S +
/// sum kd * dkd`.
fn dense_source(ty: &str, k: usize, v: usize) -> String {
    let sb = |buf: &str| {
        format!(
            "if rb * 64u32 + row < {k}u32 {{
val = {buf}[(sbase + rb * 64u32 + row) * {v}u32 + x]
}}"
        )
    };
    let store = |buf: &str, scale: &str| {
        each(
            "acc",
            64,
            &format!(
                "if rb * 64u32 + col < {k}u32 {{
{buf}[(base + t) * {k}u32 + rb * 64u32 + col] = a{scale}
}}
"
            ),
        )
    };
    let vi = format!("{v}u32");
    format!(
        "{CHUNK_PUSH}
@workgroup_size({THREADS})
kernel kda_grad_dense(dout: device buffer<{ty}>, ub: device buffer<f32>, dub: device buffer<f32>, states: device buffer<f32>, dstates: device buffer<f32>, kd: device buffer<f32>, gl: device buffer<f32>, meta: device buffer<u32>, dqg: device mut buffer<f32>, dkd: device mut buffer<f32>, dwm: device mut buffer<f32>, dgl: device mut buffer<f32>, p: P) {{
shared lp: array<f32, 1024>
{tiles}{CHUNK_PROLOGUE}let rb = group_id().z
let sbase = (ch * p.heads + h) * {k}u32
{acc}{p1}{s1}{clear}{p2}{s2}{part}{clear}{p3}{s3}let rl = tid / 4u32
let q = tid % 4u32
let r = rb * 64u32 + rl
let s: f32 = 0.0
if r < {k}u32 {{
for c in 0..{vq}u32 {{
let cc = q + c * 4u32
if cc < {v}u32 {{
s = s + dstates[(sbase + r) * {v}u32 + cc] * states[(sbase + r) * {v}u32 + cc]
}}
}}
}}
s = s + subgroup_shuffle_xor(s, 1u32)
s = s + subgroup_shuffle_xor(s, 2u32)
barrier()
if q == 0u32 && r < {k}u32 {{
let lv: f32 = 0.0
for z in 0..16u32 {{
lv = lv + lp[z * 64u32 + rl]
}}
dgl[sbase + r] = gl[sbase + r] * s + lv
}}
}}
",
        tiles = tiles(),
        acc = zero("acc", 64, true),
        clear = zero("acc", 64, false),
        p1 = product(
            "acc",
            64,
            &vi,
            &load(&format!(
                "if row < len {{
val = dout[((first + row) * p.heads + h) * {v}u32 + x]
}}"
            )),
            &load(&sb("states")),
        ),
        s1 = store("dqg", " * p.scale"),
        p2 = product(
            "acc",
            64,
            &vi,
            &load(&format!("val = ub[(base + row) * {v}u32 + x]")),
            &load(&sb("dstates")),
        ),
        s2 = store("dkd", ""),
        vq = v.div_ceil(4),
        part = {
            let mut part = String::new();
            for j in 0..4 {
                part.push_str(&format!(
                    "let col = tx + {o}u32
let pj: f32 = 0.0
if rb * 64u32 + col < {k}u32 {{
"
                    ,
                    o = 16 * j
                ));
                for i in 0..4 {
                    part.push_str(&format!(
                        "pj = pj + kd[(base + ty * 4u32 + {i}u32) * {k}u32 + rb * 64u32 + col] * acc[{n}]\n",
                        n = i * 4 + j
                    ));
                }
                part.push_str("}\nlp[ty * 64u32 + col] = pj\n");
            }
            part
        },
        p3 = product(
            "acc",
            64,
            &vi,
            &load(&format!("val = dub[(base + row) * {v}u32 + x]")),
            &load(&sb("states")),
        ),
        s3 = store("dwm", ""),
    )
}

/// Per chunk and block of 64 columns: `dx = -tm^T dwm` over the key blocks, then
/// `dy = tm^T du` over the value blocks, which also gives `dv = beta dy`.
fn tri_source(ty: &str, k: usize, v: usize) -> String {
    let half = |src: &str, d: usize, z: &str| {
        product(
            "acc",
            64,
            "64u32",
            &load_rows("val = tm[(base + x) * 64u32 + row]"),
            &load_rows(&format!(
                "if {z} * 64u32 + row < {d}u32 {{
val = {src}[(base + x) * {d}u32 + {z} * 64u32 + row]
}}"
            )),
        )
    };
    format!(
        "{CHUNK_PUSH}
@workgroup_size({THREADS})
kernel kda_grad_tri(bb: device buffer<{ty}>, tm: device buffer<f32>, dwm: device buffer<f32>, dub: device buffer<f32>, meta: device buffer<u32>, dxm: device mut buffer<f32>, dym: device mut buffer<f32>, dv: device mut buffer<{ty}>, p: P) {{
{tiles}{CHUNK_PROLOGUE}let z = group_id().z
{acc}if z < {kb}u32 {{
{px}{sx}}}
if z >= {kb}u32 {{
let zv = z - {kb}u32
{py}{sy}}}
}}
",
        tiles = tiles(),
        acc = zero("acc", 64, true),
        kb = k.div_ceil(64),
        px = half("dwm", k, "z"),
        sx = each(
            "acc",
            64,
            &format!(
                "if z * 64u32 + col < {k}u32 {{
dxm[(base + t) * {k}u32 + z * 64u32 + col] = 0.0 - a
}}
"
            )
        ),
        py = half("dub", v, "zv"),
        sy = each(
            "acc",
            64,
            &format!(
                "let c = zv * 64u32 + col
if c < {v}u32 {{
dym[(base + t) * {v}u32 + c] = a
if t < len {{
let bt: f32 = bb[(first + t) * p.heads + h]
dv[((first + t) * p.heads + h) * {v}u32 + c] = a * bt
}}
}}
"
            )
        ),
    )
}

/// Per chunk: the strictly lower `dmm = -(dx wm^T + dy um^T)` and lower `dpm =
/// scale dout u^T`, each also transposed, then `dbeta`.
fn gram_grad_source(ty: &str, k: usize, v: usize) -> String {
    let (ki, vi) = (format!("{k}u32"), format!("{v}u32"));
    format!(
        "{CHUNK_PUSH}
@workgroup_size({THREADS})
kernel kda_grad_gram(vb: device buffer<{ty}>, dout: device buffer<{ty}>, ub: device buffer<f32>, wm: device buffer<f32>, um: device buffer<f32>, am: device buffer<f32>, kg: device buffer<f32>, dxm: device buffer<f32>, dym: device buffer<f32>, meta: device buffer<u32>, dmm: device mut buffer<f32>, dpm: device mut buffer<f32>, dmt: device mut buffer<f32>, dpt: device mut buffer<f32>, db: device mut buffer<{ty}>, p: P) {{
{tiles}{CHUNK_PROLOGUE}{acc}{p1}{p2}{s1}{clear}{p3}{s3}barrier()
if tid < len {{
let t = tid
let s: f32 = 0.0
for i in 0..t {{
s = s + dmm[(base + t) * 64u32 + i] * am[(base + t) * 64u32 + i]
}}
for r in 0..{k}u32 {{
s = s + dxm[(base + t) * {k}u32 + r] * kg[(base + t) * {k}u32 + r]
}}
for c in 0..{v}u32 {{
let vx: f32 = vb[((first + t) * p.heads + h) * {v}u32 + c]
s = s + dym[(base + t) * {v}u32 + c] * vx
}}
db[(first + t) * p.heads + h] = s
}}
}}
",
        tiles = tiles(),
        acc = zero("acc", 64, true),
        clear = zero("acc", 64, false),
        p1 = product(
            "acc",
            64,
            &ki,
            &load(&format!("val = dxm[(base + row) * {k}u32 + x]")),
            &load(&format!("val = wm[(base + row) * {k}u32 + x]")),
        ),
        p2 = product(
            "acc",
            64,
            &vi,
            &load(&format!("val = dym[(base + row) * {v}u32 + x]")),
            &load(&format!("val = um[(base + row) * {v}u32 + x]")),
        ),
        s1 = each(
            "acc",
            64,
            "let x = select(col < t, 0.0 - a, 0.0)
dmm[(base + t) * 64u32 + col] = x
dmt[(base + col) * 64u32 + t] = x
"
        ),
        p3 = product(
            "acc",
            64,
            &vi,
            &load(&format!(
                "if row < len {{
val = dout[((first + row) * p.heads + h) * {v}u32 + x]
}}"
            )),
            &load(&format!("val = ub[(base + row) * {v}u32 + x]")),
        ),
        s3 = each(
            "acc",
            64,
            "let x = select(col <= t, a * p.scale, 0.0)
dpm[(base + t) * 64u32 + col] = x
dpt[(base + col) * 64u32 + t] = x
"
        ),
    )
}

/// Per chunk and 16 key channels: the query, key and decay gradients, through the
/// decay-weighted products with `dpm` and `dmm`, and the decay's reverse sum over the chunk.
/// Thread `t + 64 quad` takes row `t` and channels `4 quad..4 quad + 4`. A product over `i`
/// in an earlier 16-row block than `t` splits `e^(G_t - G_i)` at the first row `s` of `t`'s
/// block into `e^(G_t - G_s) e^(G_s - G_i)`, a later block at the last row of `t`'s block,
/// so neither factor exceeds one; `t`'s own block takes each exponential whole.
fn decay_source(ty: &str, k: usize) -> String {
    let quad = |body: &dyn Fn(usize) -> String| -> String { (0..4).map(body).collect() };
    let lower = quad(&|j| {
        format!(
            "let y{j} = ys[yo + i * 16u32 + c0 + {j}u32]
qa{j} = qa{j} + dp * y{j}
pa{j} = pa{j} + dm * y{j}
"
        )
    });
    let lower_diag = quad(&|j| {
        format!(
            "let w{j} = select(i <= t, exp(g{j} - gs[i * 16u32 + c0 + {j}u32]), 0.0) * ks[i * 16u32 + c0 + {j}u32]
qa{j} = qa{j} + dp * w{j}
pa{j} = pa{j} + dm * w{j}
"
        )
    });
    let upper = quad(&|j| {
        format!(
            "mi{j} = mi{j} + dp * zq[zo + i * 16u32 + c0 + {j}u32] + dm * zk[zo + i * 16u32 + c0 + {j}u32]\n"
        )
    });
    let upper_diag = quad(&|j| {
        format!(
            "let w{j} = select(i >= t, exp(gs[i * 16u32 + c0 + {j}u32] - g{j}), 0.0)
mi{j} = mi{j} + (dp * qs[i * 16u32 + c0 + {j}u32] + dm * bs[i] * ks[i * 16u32 + c0 + {j}u32]) * w{j}
"
        )
    });
    let finish = quad(&|j| {
        format!(
            "let rc{j} = r0 + c0 + {j}u32
let dgv{j}: f32 = 0.0
if rc{j} < {k}u32 {{
let at = (base + t) * {k}u32 + rc{j}
qa{j} = qa{j} + dqg[at] * exp(g{j})
pa{j} = pa{j} + dxm[at] * exp(g{j})
mi{j} = mi{j} + dkd[at] * exp(gs[1008u32 + c0 + {j}u32] - g{j})
let pl = bs[t] * pa{j}
if t < len {{
let tok = ((first + t) * p.heads + h) * {k}u32 + rc{j}
dq[tok] = qa{j}
dk[tok] = pl + mi{j}
}}
dgv{j} = qs[t * 16u32 + c0 + {j}u32] * qa{j} + ks[t * 16u32 + c0 + {j}u32] * (pl - mi{j})
}}
"
        )
    });
    let scale_lower = quad(&|j| {
        format!(
            "let f{j} = exp(g{j} - gs[bi * 256u32 + c0 + {j}u32])
qa{j} = qa{j} * f{j}
pa{j} = pa{j} * f{j}
"
        )
    });
    let scale_upper = quad(&|j| {
        format!("mi{j} = mi{j} * exp(gs[(bi * 16u32 + 15u32) * 16u32 + c0 + {j}u32] - g{j})\n")
    });
    let mut decl = String::new();
    for j in 0..4 {
        decl.push_str(&format!(
            "let g{j} = gs[t * 16u32 + c0 + {j}u32]
let qa{j}: f32 = 0.0
let pa{j}: f32 = 0.0
let mi{j}: f32 = 0.0
"
        ));
    }
    let store_dg = quad(&|j| format!("gs[t * 16u32 + c0 + {j}u32] = dgv{j}\n"));
    format!(
        "{CHUNK_PUSH}
@workgroup_size({THREADS})
kernel kda_grad_decay(qb: device buffer<{ty}>, kb: device buffer<{ty}>, gb: device buffer<{ty}>, bb: device buffer<{ty}>, dqg: device buffer<f32>, dkd: device buffer<f32>, dgl: device buffer<f32>, dxm: device buffer<f32>, dmm: device buffer<f32>, dpm: device buffer<f32>, dmt: device buffer<f32>, dpt: device buffer<f32>, meta: device buffer<u32>, dq: device mut buffer<{ty}>, dk: device mut buffer<{ty}>, dg: device mut buffer<{ty}>, p: P) {{
shared gs: array<f32, 1024>
shared ks: array<f32, 1024>
shared qs: array<f32, 1024>
shared ys: array<f32, 1536>
shared zq: array<f32, 1536>
shared zk: array<f32, 1536>
shared bs: array<f32, 64>
shared sums: array<f32, 256>
{CHUNK_PROLOGUE}let r0 = group_id().z * 16u32
for e in 0..4u32 {{
let idx = tid + e * {THREADS}u32
let t = idx / 16u32
let cr = idx % 16u32
let kx: f32 = 0.0
let qx: f32 = 0.0
let gx: f32 = 0.0
if t < len && r0 + cr < {k}u32 {{
let at = ((first + t) * p.heads + h) * {k}u32 + r0 + cr
kx = kb[at]
qx = qb[at]
gx = gb[at]
}}
ks[idx] = kx
qs[idx] = qx
gs[idx] = gx
}}
if tid < 64u32 {{
let bt: f32 = 0.0
if tid < len {{
bt = bb[(first + tid) * p.heads + h]
}}
bs[tid] = bt
}}
barrier()
{scan}for e in 0..6u32 {{
let idx = tid + e * {THREADS}u32
let c = idx % 16u32
let yb = select(idx < 256u32, 1u32, select(idx < 768u32, 2u32, 3u32))
let yr = (idx - (yb - 1u32) * yb / 2u32 * 256u32) / 16u32
ys[idx] = ks[yr * 16u32 + c] * exp(gs[yb * 256u32 + c] - gs[yr * 16u32 + c])
let zb = select(idx < 768u32, 0u32, select(idx < 1280u32, 1u32, 2u32))
let zr = select(idx < 768u32, idx, select(idx < 1280u32, idx - 768u32, idx - 1280u32)) / 16u32 + zb * 16u32 + 16u32
let ez = exp(gs[zr * 16u32 + c] - gs[(zb * 16u32 + 15u32) * 16u32 + c])
zq[idx] = qs[zr * 16u32 + c] * ez
zk[idx] = ks[zr * 16u32 + c] * ez * bs[zr]
}}
barrier()
let t = tid % 64u32
let c0 = (tid / 64u32) * 4u32
let bi = t / 16u32
{decl}let yo = select(bi == 1u32, 0u32, select(bi == 2u32, 256u32, 768u32))
for i in 0..bi * 16u32 {{
let dp = dpt[(base + i) * 64u32 + t]
let dm = dmt[(base + i) * 64u32 + t]
{lower}}}
{scale_lower}for ii in 0..16u32 {{
let i = bi * 16u32 + ii
let dp = dpt[(base + i) * 64u32 + t]
let dm = dmt[(base + i) * 64u32 + t]
{lower_diag}}}
let zo = select(bi == 0u32, 0u32, select(bi == 1u32, 768u32, 1280u32)) - (bi * 16u32 + 16u32) * 16u32
for i in bi * 16u32 + 16u32..64u32 {{
let dp = dpm[(base + i) * 64u32 + t]
let dm = dmm[(base + i) * 64u32 + t]
{upper}}}
{scale_upper}for ii in 0..16u32 {{
let i = bi * 16u32 + ii
let dp = dpm[(base + i) * 64u32 + t]
let dm = dmm[(base + i) * 64u32 + t]
{upper_diag}}}
{finish}barrier()
{store_dg}barrier()
if tid < 16u32 && r0 + tid < {k}u32 {{
gs[1008u32 + tid] = gs[1008u32 + tid] + dgl[(ch * p.heads + h) * {k}u32 + r0 + tid]
}}
barrier()
{rscan}for e in 0..4u32 {{
let idx = tid + e * {THREADS}u32
let t = idx / 16u32
let cr = idx % 16u32
if t < len && r0 + cr < {k}u32 {{
dg[((first + t) * p.heads + h) * {k}u32 + r0 + cr] = gs[idx]
}}
}}
}}
",
        scan = column_sums("gs", 16, false),
        rscan = column_sums("gs", 16, true),
    )
}

fn grid(op: &'static str, dims: [usize; 3]) -> DeviceResult<[u32; 3]> {
    let dim = |n: usize| {
        u32::try_from(n)
            .ok()
            .filter(|&n| n <= 65535)
            .ok_or(DeviceError::SizeOverflow { op })
    };
    Ok([dim(dims[0])?, dim(dims[1])?, dim(dims[2])?])
}

/// The per-chunk products of [`intra_source`], `f32`, 64 rows per chunk and head.
struct Intra {
    qg: DeviceBuffer,
    kd: DeviceBuffer,
    kg: DeviceBuffer,
    gl: DeviceBuffer,
    pm: DeviceBuffer,
    am: DeviceBuffer,
    tm: DeviceBuffer,
    wm: DeviceBuffer,
    um: DeviceBuffer,
}

impl Gpu {
    fn f32_buffer(&self, len: usize) -> DeviceResult<DeviceBuffer> {
        self.alloc_dev_dtype(len, DType::F32)
    }

    fn kda_intra(
        &self,
        x: [&DeviceBuffer; 5],
        meta: &DeviceBuffer,
        shape: &KdaShape,
        ty: &'static str,
    ) -> DeviceResult<Intra> {
        let op = "kda_intra";
        let rows = shape.chunks * shape.heads * C;
        let (k, v) = (shape.k, shape.v);
        index_bound(op, &[rows * k.max(v).max(C)])?;
        let intra = Intra {
            qg: self.f32_buffer(rows * k)?,
            kd: self.f32_buffer(rows * k)?,
            kg: self.f32_buffer(rows * k)?,
            gl: self.f32_buffer(shape.chunks * shape.heads * k)?,
            pm: self.f32_buffer(rows * C)?,
            am: self.f32_buffer(rows * C)?,
            tm: self.f32_buffer(rows * C)?,
            wm: self.f32_buffer(rows * k)?,
            um: self.f32_buffer(rows * v)?,
        };
        let mut buffers = x.to_vec();
        buffers.extend([
            meta, &intra.qg, &intra.kd, &intra.kg, &intra.gl, &intra.pm, &intra.am, &intra.tm,
            &intra.wm, &intra.um,
        ]);
        self.launch_sized(
            Kernel::new("kda_intra", ty).with(key(k, v)),
            || Ok(intra_source(ty, k, v)),
            THREADS as u32,
            &buffers,
            &self.chunk_push(op, shape)?,
            grid(op, [shape.chunks, shape.heads, 1])?,
        )?;
        Ok(intra)
    }

    fn chunk_push(&self, op: &'static str, shape: &KdaShape) -> DeviceResult<[Scalar; 4]> {
        Ok([
            count(op, shape.heads)?,
            count(op, shape.chunks)?,
            count(op, 2 * shape.seqs + 1)?,
            Scalar::F32(shape.scale),
        ])
    }

    fn state_push(
        &self,
        op: &'static str,
        shape: &KdaShape,
        has_state: bool,
    ) -> DeviceResult<[Scalar; 4]> {
        Ok([
            count(op, shape.heads)?,
            count(op, shape.seqs)?,
            Scalar::F32(shape.scale),
            Scalar::U32(u32::from(has_state)),
        ])
    }

    /// Runs [`state_source`]: gives the final state, each chunk's starting state and the
    /// residuals.
    fn kda_states(
        &self,
        intra: &Intra,
        h0: Option<&DeviceBuffer>,
        meta: &DeviceBuffer,
        shape: &KdaShape,
        ty: &'static str,
    ) -> DeviceResult<[DeviceBuffer; 3]> {
        let op = "kda_state";
        let (k, v) = (shape.k, shape.v);
        let states_len = shape.chunks * shape.heads * k * v;
        index_bound(op, &[states_len])?;
        let ht = self.f32_buffer(shape.seqs * shape.heads * k * v)?;
        let states = self.f32_buffer(states_len)?;
        let ub = self.f32_buffer(shape.chunks * shape.heads * C * v)?;
        self.launch_sized(
            Kernel::new("kda_state", ty).with(key(k, v)),
            || Ok(state_source(k, v)),
            THREADS as u32,
            &[
                &intra.kd,
                &intra.gl,
                &intra.wm,
                &intra.um,
                h0.unwrap_or(&intra.gl),
                meta,
                &ht,
                &states,
                &ub,
            ],
            &self.state_push(op, shape, h0.is_some())?,
            grid(op, [v.div_ceil(STATE_COLS), shape.heads, shape.seqs])?,
        )?;
        Ok([ht, states, ub])
    }

    /// The chunked forward of Kimi delta attention, for long sequences: the same result as
    /// [`Gpu::kda_dev`] with `meta` also holding each chunk's first token and length.
    pub(crate) fn kda_chunked_dev(
        &self,
        x: [&DeviceBuffer; 5],
        h0: Option<&DeviceBuffer>,
        meta: &DeviceBuffer,
        shape: &KdaShape,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "kda_chunked";
        let dtype = x[0].dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let out = self.alloc_dev_dtype(shape.tokens * shape.heads * shape.v, dtype)?;
        if shape.chunks * shape.heads * shape.v == 0 || shape.k == 0 {
            let ht = self.f32_buffer(shape.seqs * shape.heads * shape.k * shape.v)?;
            if !ht.is_empty() {
                return Err(DeviceError::InvalidShape { op });
            }
            return Ok((out, ht));
        }
        let intra = self.kda_intra(x, meta, shape, ty)?;
        let [ht, states, ub] = self.kda_states(&intra, h0, meta, shape, ty)?;
        let (k, v) = (shape.k, shape.v);
        self.launch_sized(
            Kernel::new("kda_output", ty).with(key(k, v)),
            || Ok(output_source(ty, k, v)),
            THREADS as u32,
            &[&intra.qg, &intra.pm, &states, &ub, meta, &out],
            &self.chunk_push(op, shape)?,
            grid(op, [shape.chunks, shape.heads, v.div_ceil(64)])?,
        )?;
        Ok((out, ht))
    }

    /// Gradients of [`Gpu::kda_chunked_dev`]: `dq`, `dk`, `dv`, `dg` and `dbeta` in the
    /// input dtype, then the initial state's gradient in `f32`.
    pub(crate) fn kda_chunked_backward_dev(
        &self,
        x: [&DeviceBuffer; 5],
        h0: Option<&DeviceBuffer>,
        meta: &DeviceBuffer,
        (dout, dht): (&DeviceBuffer, Option<&DeviceBuffer>),
        shape: &KdaShape,
    ) -> DeviceResult<([DeviceBuffer; 5], DeviceBuffer)> {
        let op = "kda_chunked_backward";
        let dtype = x[0].dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let (k, v) = (shape.k, shape.v);
        let qlen = shape.tokens * shape.heads * k;
        let grads = [
            self.alloc_dev_dtype(qlen, dtype)?,
            self.alloc_dev_dtype(qlen, dtype)?,
            self.alloc_dev_dtype(shape.tokens * shape.heads * v, dtype)?,
            self.alloc_dev_dtype(qlen, dtype)?,
            self.alloc_dev_dtype(shape.tokens * shape.heads, dtype)?,
        ];
        let state_len = shape.seqs * shape.heads * k * v;
        let dh0 = self.f32_buffer(state_len)?;
        if shape.chunks * shape.heads * v == 0 || k == 0 {
            if state_len != 0 {
                return Err(DeviceError::InvalidShape { op });
            }
            return Ok((grads, dh0));
        }
        let rows = shape.chunks * shape.heads * C;
        let states_len = shape.chunks * shape.heads * k * v;
        index_bound(op, &[states_len, rows * k.max(v).max(C)])?;
        let intra = self.kda_intra(x, meta, shape, ty)?;
        let [_, states, ub] = self.kda_states(&intra, h0, meta, shape, ty)?;
        let key = key(k, v);
        let state_grid = grid(op, [v.div_ceil(STATE_COLS), shape.heads, shape.seqs])?;
        let dstates = self.f32_buffer(states_len)?;
        let dub = self.f32_buffer(rows * v)?;
        self.launch_sized(
            Kernel::new("kda_state_back", ty).with(key),
            || Ok(state_back_source(ty, k, v)),
            THREADS as u32,
            &[
                &intra.qg,
                &intra.kd,
                &intra.gl,
                &intra.pm,
                &intra.wm,
                dout,
                dht.unwrap_or(&intra.gl),
                meta,
                &dstates,
                &dub,
                &dh0,
            ],
            &self.state_push(op, shape, dht.is_some())?,
            state_grid,
        )?;
        let push = self.chunk_push(op, shape)?;
        let (dqg, dkd, dwm) = (
            self.f32_buffer(rows * k)?,
            self.f32_buffer(rows * k)?,
            self.f32_buffer(rows * k)?,
        );
        let dgl = self.f32_buffer(shape.chunks * shape.heads * k)?;
        self.launch_sized(
            Kernel::new("kda_grad_dense", ty).with(key),
            || Ok(dense_source(ty, k, v)),
            THREADS as u32,
            &[
                dout, &ub, &dub, &states, &dstates, &intra.kd, &intra.gl, meta, &dqg, &dkd, &dwm,
                &dgl,
            ],
            &push,
            grid(op, [shape.chunks, shape.heads, k.div_ceil(64)])?,
        )?;
        let (dxm, dym) = (self.f32_buffer(rows * k)?, self.f32_buffer(rows * v)?);
        self.launch_sized(
            Kernel::new("kda_grad_tri", ty).with(key),
            || Ok(tri_source(ty, k, v)),
            THREADS as u32,
            &[x[4], &intra.tm, &dwm, &dub, meta, &dxm, &dym, &grads[2]],
            &push,
            grid(
                op,
                [shape.chunks, shape.heads, k.div_ceil(64) + v.div_ceil(64)],
            )?,
        )?;
        let (dmm, dpm) = (self.f32_buffer(rows * C)?, self.f32_buffer(rows * C)?);
        let (dmt, dpt) = (self.f32_buffer(rows * C)?, self.f32_buffer(rows * C)?);
        self.launch_sized(
            Kernel::new("kda_grad_gram", ty).with(key),
            || Ok(gram_grad_source(ty, k, v)),
            THREADS as u32,
            &[
                x[2], dout, &ub, &intra.wm, &intra.um, &intra.am, &intra.kg, &dxm, &dym, meta,
                &dmm, &dpm, &dmt, &dpt, &grads[4],
            ],
            &push,
            grid(op, [shape.chunks, shape.heads, 1])?,
        )?;
        let [dq, dk, _, dg, _] = &grads;
        self.launch_sized(
            Kernel::new("kda_grad_decay", ty).with(key),
            || Ok(decay_source(ty, k)),
            THREADS as u32,
            &[
                x[0], x[1], x[3], x[4], &dqg, &dkd, &dgl, &dxm, &dmm, &dpm, &dmt, &dpt, meta, dq,
                dk, dg,
            ],
            &push,
            grid(op, [shape.chunks, shape.heads, k.div_ceil(DECAY_COLS)])?,
        )?;
        Ok((grads, dh0))
    }
}

fn key(k: usize, v: usize) -> u64 {
    (k as u64) << 16 | v as u64
}

#[cfg(test)]
mod tests {
    use super::shared_words;

    #[test]
    fn chunked_shared_arrays_fit_cuda_static_limit() {
        for words in shared_words(super::super::KDA_MAX_DIM) {
            assert!(4 * words <= 48 << 10, "{words}");
        }
    }
}
