use numina::DType;
use zengpu::BackendPreference;
use zengpu::hal::{Bindings, Scalar};

use super::element::compute_buffer;
use super::gradient::gelu_slope;
use super::unary::GELU;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};
use crate::trace::Epilogue;

mod tiled;

/// One operand of a [`Gemm`]: where it starts, how far apart its batch entries are along
/// each of the two batch axes, and the stride between the rows of the matrix as stored.
/// `transposed` means the logical `[rows, cols]` matrix is stored `[cols, rows]`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GemmOperand {
    pub offset: usize,
    pub batch_strides: [usize; 2],
    pub ld: usize,
    pub transposed: bool,
}

/// A product of `[m, k]` by `[k, n]` matrices over `batch[0] * batch[1]` entries.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Gemm {
    pub batch: [usize; 2],
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: GemmOperand,
    pub b: GemmOperand,
}

impl Gemm {
    /// Dense row-major operands, either of which may be stored transposed.
    pub(crate) fn dense(batch: usize, [m, n, k]: [usize; 3], ta: bool, tb: bool) -> Gemm {
        Gemm {
            batch: [batch, 1],
            m,
            n,
            k,
            a: GemmOperand {
                offset: 0,
                batch_strides: [m * k, 0],
                ld: if ta { m } else { k },
                transposed: ta,
            },
            b: GemmOperand {
                offset: 0,
                batch_strides: [k * n, 0],
                ld: if tb { k } else { n },
                transposed: tb,
            },
        }
    }

    fn entries(&self) -> Option<usize> {
        self.batch[0].checked_mul(self.batch[1])
    }
}

/// A bias of one value per output column: `n` elements of `buf`, `stride` apart from
/// `offset` on.
#[derive(Clone, Copy)]
pub(crate) struct GemmBias<'a> {
    pub buf: &'a DeviceBuffer,
    pub offset: usize,
    pub stride: usize,
}

impl GemmBias<'_> {
    /// Whether `n` columns of it lie inside its buffer.
    fn fits(&self, n: usize) -> bool {
        n == 0
            || (n - 1)
                .checked_mul(self.stride)
                .and_then(|v| v.checked_add(self.offset))
                .is_some_and(|last| last < self.buf.len() && u32::try_from(last).is_ok())
    }
}

/// An [`Epilogue`] for [`Gpu::gemm_epilogue_dev`] and its second operand, stored like the
/// product from `offset` on.
#[derive(Clone, Copy)]
pub(crate) struct GemmEpilogue<'a> {
    pub kind: Epilogue,
    pub operand: Option<(&'a DeviceBuffer, usize)>,
}

/// Stores `v`, the sum at `at` with its bias, through `epilogue`: the epilogue reads `v`
/// rounded to `bf16` as a plain store leaves it, computes as the separate kernel does, and
/// writes `c`; a kept product goes to `y2`, the second operand comes from `x2`.
fn epilogue_store(epilogue: Option<Epilogue>, at: &str) -> String {
    let Some(kind) = epilogue else {
        return format!("c[{at}] = v\n");
    };
    let rounded = format!("let r = bitcast_f32({} << 16u32)\n", bf16_bits("v"));
    match kind {
        Epilogue::Gelu { keep } => {
            let kept = if keep {
                format!("y2[{at}] = v\n")
            } else {
                String::new()
            };
            format!("{kept}{rounded}let x = r\nc[{at}] = {GELU}\n")
        }
        Epilogue::GeluBackward => format!(
            "{rounded}let g = x2[p.e_off + {at}]\n{}c[{at}] = r * gs\n",
            gelu_slope("g")
        ),
        Epilogue::Residual => {
            format!("{rounded}let x = x2[p.e_off + {at}]\nlet y = r\nc[{at}] = x + y\n")
        }
    }
}

/// Whether every element the operand names, as a `[rows, cols]` matrix over `batch`
/// entries, lies inside a buffer of `len` elements.
fn operand_fits(op: &GemmOperand, batch: [usize; 2], rows: usize, cols: usize, len: usize) -> bool {
    let (outer, inner) = if op.transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let reach = || {
        let mut last = op.offset;
        for (&extent, &stride) in batch.iter().zip(&op.batch_strides) {
            last = last.checked_add((extent - 1).checked_mul(stride)?)?;
        }
        last = last.checked_add((outer - 1).checked_mul(op.ld)?)?;
        last.checked_add(inner - 1)
    };
    if rows == 0 || cols == 0 || batch.contains(&0) {
        return true;
    }
    reach().is_some_and(|last| last < len)
}

const WMMA_BK: usize = 32;

struct WmmaTile {
    bm: usize,
    bn: usize,
    /// k depth of one staged tile.
    bk: usize,
    waves_m: usize,
    waves_n: usize,
    /// Transpose a stored `[k][m]` operand four `k` rows at a time, which keeps CUDA's large
    /// tiles within the 128 registers that fit two blocks per SM.
    transpose_halves: bool,
}

impl WmmaTile {
    /// CUDA small grids take 64 by 64 blocks over 64-deep k tiles: fewer barriers per product.
    fn new(big: bool, backend: BackendPreference) -> WmmaTile {
        let (bm, bn, bk, waves_m, waves_n) = match (big, backend) {
            (true, _) => (128, 128, WMMA_BK, 2, 4),
            (false, BackendPreference::Cuda) => (64, 64, 64, 2, 2),
            (false, _) => (64, 64, WMMA_BK, 2, 2),
        };
        WmmaTile {
            bm,
            bn,
            bk,
            waves_m,
            waves_n,
            transpose_halves: big && backend == BackendPreference::Cuda,
        }
    }

    /// Row pitch of a `[row][k]` shared tile: 8 past `bk` keeps ldmatrix rows on distinct banks.
    fn pitch(&self) -> usize {
        self.bk + 8
    }

    fn threads(&self) -> usize {
        32 * self.waves_m * self.waves_n
    }
}

/// Stages one operand tile into `dst` at element `off`, laid out `[row][k]` with the shared
/// pitch, from a global matrix whose `k` axis is contiguous. `tile` names the k tile. With
/// `copy`, whole in-bounds chunks go through `copy_async`; partial ones are stored directly.
struct WmmaStage<'a> {
    x: &'a str,
    dst: &'a str,
    rows: usize,
    bk: usize,
    threads: usize,
    block: &'a str,
    row_limit: &'a str,
    tile: &'a str,
    off: &'a str,
    copy: bool,
}

impl WmmaStage<'_> {
    fn source(&self) -> String {
        let WmmaStage {
            x,
            dst,
            rows,
            bk,
            threads,
            block,
            row_limit,
            tile,
            off,
            copy,
        } = self;
        let chunks = bk / 8;
        let loads = rows * chunks / threads;
        let base = format!("{x}_base");
        let pitch = bk + 8;
        let chunk = format!("({off} + r * {pitch}u32 + k0) / 8u32");
        let global = format!("({base} + gr * p.{x}_ld + gk) / 8u32");
        let whole = if *copy {
            format!("copy_async({dst}4, {chunk}, {x}4, {global})")
        } else {
            format!("{dst}4[{chunk}] = {x}4[{global}]")
        };
        let mut out = format!(
            "for l in 0..{loads}u32 {{
let v = tid + l * {threads}u32
let r = v / {chunks}u32
let k0 = (v % {chunks}u32) * 8u32
let gr = {block} + r
let gk = {tile} * {bk}u32 + k0
if gr < {row_limit} && gk + 8u32 <= p.k && {x}_vec == 0u32 {{
{whole}
}} else {{
"
        );
        for e in 0..8 {
            out.push_str(&format!(
                "let {x}v{e}: f32 = 0.0
if gr < {row_limit} && gk + {e}u32 < p.k {{
{x}v{e} = {x}[{base} + gr * p.{x}_ld + gk + {e}u32]
}}
{dst}[{off} + r * {pitch}u32 + k0 + {e}u32] = {x}v{e}
"
            ));
        }
        out.push_str("}\n}\n");
        out
    }
}

fn stage_a_km(bm: usize, threads: usize, halves: bool) -> String {
    let mblocks = bm / 8;
    let blocks = WMMA_BK / 8 * mblocks;
    let pitch = WMMA_BK + 8;
    let guard = if blocks < threads {
        format!("if tid < {blocks}u32 {{\n")
    } else {
        String::from("{\n")
    };
    let mut out = format!(
        "{guard}let kb = tid / {mblocks}u32
let mb = tid % {mblocks}u32
let gk = t * {WMMA_BK}u32 + kb * 8u32
let gr = block_row + mb * 8u32
if gk + 8u32 <= p.k && gr + 8u32 <= p.m && a_vec == 0u32 {{
"
    );
    let (parts, rows) = if halves { (2, 4) } else { (1, 8) };
    for part in 0..parts {
        for i in rows * part..rows * (part + 1) {
            out.push_str(&format!(
                "let r{i} = a4[(a_base + (gk + {i}u32) * p.a_ld + gr) / 8u32]\n"
            ));
        }
        for j in 0..8 {
            let comp = ["x", "y", "z", "w"][j / 2];
            let mut lanes = Vec::new();
            for w in rows / 2 * part..rows / 2 * (part + 1) {
                let (lo, hi) = (2 * w, 2 * w + 1);
                lanes.push(if j % 2 == 0 {
                    format!("(r{lo}.{comp} & 65535u32) | (r{hi}.{comp} << 16u32)")
                } else {
                    format!("(r{lo}.{comp} >> 16u32) | (r{hi}.{comp} & 4294901760u32)")
                });
            }
            let k = if part == 0 { "" } else { " + 4u32" };
            let at = format!("(mb * 8u32 + {j}u32) * {pitch}u32 + kb * 8u32{k}");
            out.push_str(&if halves {
                format!("a_s2[({at}) / 4u32] = u32x2({})\n", lanes.join(", "))
            } else {
                format!("a_s4[({at}) / 8u32] = u32x4({})\n", lanes.join(", "))
            });
        }
    }
    out.push_str("} else {\n");
    for i in 0..8 {
        for e in 0..8 {
            out.push_str(&format!(
                "let av{i}_{e}: f32 = 0.0
if gk + {i}u32 < p.k && gr + {e}u32 < p.m {{
av{i}_{e} = a[a_base + (gk + {i}u32) * p.a_ld + gr + {e}u32]
}}
a_s[(mb * 8u32 + {e}u32) * {pitch}u32 + kb * 8u32 + {i}u32] = av{i}_{e}
"
            ));
        }
    }
    out.push_str("}\n}\n");
    out
}

/// Stages a `[k][cols]` tile into `dst` at element `off` with pitch `cols + 8`, from a global
/// matrix whose column axis is contiguous. Fields as in [`WmmaStage`].
struct KnStage<'a> {
    x: &'a str,
    dst: &'a str,
    cols: usize,
    bk: usize,
    threads: usize,
    block: &'a str,
    col_limit: &'a str,
    tile: &'a str,
    off: &'a str,
    copy: bool,
}

impl KnStage<'_> {
    fn source(&self) -> String {
        let KnStage {
            x,
            dst,
            cols,
            bk,
            threads,
            block,
            col_limit,
            tile,
            off,
            copy,
        } = self;
        let pitch = cols + 8;
        let per = cols / 8;
        let loads = bk * per / threads;
        let chunk = format!("({off} + k * {pitch}u32 + c0) / 8u32");
        let global = format!("({x}_base + gk * p.{x}_ld + gc) / 8u32");
        let whole = if *copy {
            format!("copy_async({dst}4, {chunk}, {x}4, {global})")
        } else {
            format!("{dst}4[{chunk}] = {x}4[{global}]")
        };
        let mut out = format!(
            "for l in 0..{loads}u32 {{
let v = tid + l * {threads}u32
let k = v / {per}u32
let c0 = (v % {per}u32) * 8u32
let gk = {tile} * {bk}u32 + k
let gc = {block} + c0
if gk < p.k && gc + 8u32 <= {col_limit} && {x}_vec == 0u32 {{
{whole}
}} else {{
"
        );
        for e in 0..8 {
            out.push_str(&format!(
                "let {x}v{e}: f32 = 0.0
if gk < p.k && gc + {e}u32 < {col_limit} {{
{x}v{e} = {x}[{x}_base + gk * p.{x}_ld + gc + {e}u32]
}}
{dst}[{off} + k * {pitch}u32 + c0 + {e}u32] = {x}v{e}
"
            ));
        }
        out.push_str("}\n}\n");
        out
    }
}

/// k splits for grids that leave over half the compute units idle, bringing `blocks` up to about
/// one per unit with at least 4 k tiles per split. Fuller grids do better unsplit: the partials
/// and the last block's sum cost more than the idle units.
fn split_count(blocks: usize, k_tiles: usize, compute_units: usize) -> usize {
    if blocks == 0 || 2 * blocks >= compute_units {
        return 1;
    }
    compute_units.div_ceil(blocks).min(k_tiles / 4).clamp(1, 16)
}

/// Stores accumulator `acc` covering rows `row` and columns `col` of the wave's output through
/// the wave's 16 by 16 tile of `cs`, never touching a fragment element: lane `lo` writes eight
/// columns of row `lo`.
fn staged_store(
    acc: &str,
    row: &str,
    col: &str,
    bias_add: &str,
    epilogue: Option<Epilogue>,
) -> String {
    let mut out = format!(
        "barrier()
frag_store(cs, wave * {CS}u32, {CP}u32, {acc})
barrier()
let row_{acc} = {row} + lo
let col_{acc} = {col} + 8u32 * hi
let lw_{acc} = cs4[(wave * {CS}u32 + lo * {CP}u32 + 8u32 * hi) / 4u32]
let hw_{acc} = cs4[(wave * {CS}u32 + lo * {CP}u32 + 8u32 * hi) / 4u32 + 1u32]
if row_{acc} < p.m {{
"
    );
    for e in 0..8 {
        let word = ["lw", "hw"][e / 4];
        let comp = ["x", "y", "z", "w"][e % 4];
        out.push_str(&format!(
            "if col_{acc} + {e}u32 < p.n {{
let col = col_{acc} + {e}u32
let v = bitcast_f32({word}_{acc}.{comp})
{bias_add}{}}}
",
            epilogue_store(epilogue, &format!("z * p.m * p.n + row_{acc} * p.n + col"))
        ));
    }
    out.push_str("}\n");
    out
}

/// Whether [`quad_store`] writes the output: CUDA's direct stores with two accumulators across
/// each wave.
fn quad_stores(tile: &WmmaTile, staged: bool, cuda: bool) -> bool {
    cuda && !staged && tile.bn == 32 * tile.waves_n
}

/// Transposes the quad's 4 by 4 matrix of `{w}0..{w}3` words (lane by word) in place: the
/// off-diagonal 2 by 2 blocks swap, then the words within each block, so lane `t` ends with
/// word `t` of every lane of its quad, in lane order.
fn quad_transpose(w: &str) -> String {
    format!(
        "let {w}x0 = subgroup_shuffle_xor(select(q_hi, {w}0, {w}2), 2u32)
let {w}x1 = subgroup_shuffle_xor(select(q_hi, {w}1, {w}3), 2u32)
{w}0 = select(q_hi, {w}x0, {w}0)
{w}1 = select(q_hi, {w}x1, {w}1)
{w}2 = select(q_hi, {w}2, {w}x0)
{w}3 = select(q_hi, {w}3, {w}x1)
let {w}y0 = subgroup_shuffle_xor(select(q_odd, {w}0, {w}1), 1u32)
let {w}y1 = subgroup_shuffle_xor(select(q_odd, {w}2, {w}3), 1u32)
{w}0 = select(q_odd, {w}y0, {w}0)
{w}1 = select(q_odd, {w}1, {w}y0)
{w}2 = select(q_odd, {w}y1, {w}2)
{w}3 = select(q_odd, {w}3, {w}y1)
"
    )
}

/// `f32_to_bf16` of `x` in u32 ops: round to nearest even, NaN kept quiet.
fn bf16_bits(x: &str) -> String {
    format!(
        "select((bitcast_u32({x}) & 2147483647u32) > 2139095040u32, (bitcast_u32({x}) >> 16u32) | 64u32, (bitcast_u32({x}) + 32767u32 + ((bitcast_u32({x}) >> 16u32) & 1u32)) >> 16u32)"
    )
}

/// CUDA store of `mi` by 2 accumulators per wave, as bf16 or, for split partials, `f32`. mma.sync
/// leaves a lane column pairs spread over eight rows, so direct stores fill a quarter of each
/// sector. Each quad of lanes trades pairs (see [`quad_transpose`]) until lane `t` holds the
/// eight columns of group `t` of its row, then writes them as whole 16-byte stores.
fn quad_store(mi: usize, bias: bool, f32_out: bool) -> String {
    let per = if f32_out { 4 } else { 8 };
    let mut out = format!(
        "let q_lane = tid % 32u32
let qg = q_lane / 4u32
let qt = q_lane % 4u32
let q_hi = qt >= 2u32
let q_odd = qt % 2u32 == 1u32
let c_vec = p.n & {}u32
let qcol = block_col + wave_col + 8u32 * qt
",
        per - 1
    );
    // Group `j` is columns `8j..8j+8` of the wave; this lane holds two of them.
    for j in 0..4 {
        for half in 0..2 {
            out.push_str(&format!("let qb{j}_{half}: f32 = 0.0\n"));
            if bias {
                out.push_str(&format!(
                    "if block_col + wave_col + {}u32 + 2u32 * qt < p.n {{
qb{j}_{half} = bias[p.bias_off + (block_col + wave_col + {}u32 + 2u32 * qt) * p.bias_st]
}}
",
                    8 * j + half,
                    8 * j + half
                ));
            }
        }
    }
    for i in 0..mi {
        for h in 0..2 {
            // Words of this row: bf16 pairs in `w`, or the pairs' two f32 in `l` and `u`.
            let (w, l, u) = (
                format!("w{i}_{h}_"),
                format!("l{i}_{h}_"),
                format!("u{i}_{h}_"),
            );
            for j in 0..4 {
                let (acc, e) = (format!("acc{i}_{}", j / 2), 4 * (j % 2) + 2 * h);
                let v0 = format!("(frag_get({acc}, {e}) + qb{j}_0)");
                let v1 = format!("(frag_get({acc}, {}) + qb{j}_1)", e + 1);
                out.push_str(&if f32_out {
                    format!("let {l}{j} = bitcast_u32({v0})\nlet {u}{j} = bitcast_u32({v1})\n")
                } else {
                    format!(
                        "let {w}{j} = {} | ({} << 16u32)\n",
                        bf16_bits(&v0),
                        bf16_bits(&v1)
                    )
                });
            }
            let (words, vector) = if f32_out {
                (
                    quad_transpose(&l) + &quad_transpose(&u),
                    format!(
                        "c4[q_at / 4u32] = u32x4({l}0, {u}0, {l}1, {u}1)
c4[q_at / 4u32 + 1u32] = u32x4({l}2, {u}2, {l}3, {u}3)
"
                    ),
                )
            } else {
                (
                    quad_transpose(&w),
                    format!("c4[q_at / 8u32] = u32x4({w}0, {w}1, {w}2, {w}3)\n"),
                )
            };
            out.push_str(&format!(
                "{words}let qrow_{i}_{h} = block_row + wave_row + {}u32 + qg
if qrow_{i}_{h} < p.m {{
let q_at = z * p.m * p.n + qrow_{i}_{h} * p.n + qcol
if qcol + 8u32 <= p.n && c_vec == 0u32 {{
{vector}}} else {{
",
                16 * i + 8 * h
            ));
            for s in 0..4 {
                for half in 0..2 {
                    let bits = match (f32_out, half) {
                        (true, 0) => format!("{l}{s}"),
                        (true, _) => format!("{u}{s}"),
                        (false, 0) => format!("{w}{s} << 16u32"),
                        (false, _) => format!("{w}{s} & 4294901760u32"),
                    };
                    out.push_str(&format!(
                        "if qcol + {e}u32 < p.n {{
c[q_at + {e}u32] = bitcast_f32({bits})
}}
",
                        e = 2 * s + half
                    ));
                }
            }
            out.push_str("}\n}\n");
        }
    }
    out
}

/// Run by every block of a split gemm after its partials are stored: the last of the tile's
/// `p.splits` blocks to count in on `count` sums them, adds the bias, writes `y` and sets the
/// count back to zero for the next split gemm.
fn split_fixup(tile: &WmmaTile, bias_add: &str) -> String {
    let (bm, bn) = (tile.bm, tile.bn);
    let threads = tile.threads();
    let per = bm * bn / threads;
    let mut out = format!(
        "device_fence()
barrier()
let tiles_n = (p.n + {bn}u32 - 1u32) / {bn}u32
let tiles_m = (p.m + {bm}u32 - 1u32) / {bm}u32
let tile_id = (batch * tiles_m + group_id().y) * tiles_n + group_id().x
if tid == 0u32 {{
let seen = atomic_add(count, tile_id, 1u32)
last_s[0] = seen
}}
barrier()
if last_s[0] + 1u32 == p.splits {{
device_fence()
let mn = p.m * p.n
"
    );
    // Splits outside, elements inside: each split's loads are independent, so they overlap.
    for l in 0..per {
        out.push_str(&format!(
            "let fr{l} = block_row + (tid + {l}u32 * {threads}u32) / {bn}u32
let fc{l} = block_col + (tid + {l}u32 * {threads}u32) % {bn}u32
let fin{l} = fr{l} < p.m && fc{l} < p.n
let fv{l}: f32 = 0.0
"
        ));
    }
    out.push_str("for s in 0..p.splits {\nlet sb = (batch * p.splits + s) * mn\n");
    for l in 0..per {
        out.push_str(&format!(
            "if fin{l} {{\nfv{l} = fv{l} + c[sb + fr{l} * p.n + fc{l}]\n}}\n"
        ));
    }
    out.push_str("}\n");
    for l in 0..per {
        out.push_str(&format!(
            "if fin{l} {{
let col = fc{l}
let v = fv{l}
{bias_add}y[batch * mn + fr{l} * p.n + col] = v
}}
"
        ));
    }
    out.push_str("if tid == 0u32 {\ncount[tile_id] = 0u32\n}\n}\n");
    out
}

/// Row pitch and per-wave length of the `f32` tile [`staged_store`] goes through: a pitch of 20
/// keeps each eight-lane quarter of a wave on distinct banks for 16-byte reads.
const CP: usize = 20;
const CS: usize = 16 * CP;

/// `split`: block `z` sums k tiles `[split * ks, split * ks + ks)` of batch `z / splits` and
/// writes f32 partials to `c[z]`; the last block of a tile to finish (see [`split_fixup`]) adds
/// them up into `y`. `staged`: the store reads no fragment element (see [`staged_store`]).
/// `pipelined`: two shared stages, the next k tile copied in with `copy_async` while this one
/// multiplies. `quad`: the output goes through [`quad_store`] (see [`quad_stores`]).
#[allow(clippy::too_many_arguments)]
fn wmma_source(
    ta: bool,
    tb: bool,
    tile: &WmmaTile,
    bias: bool,
    split: bool,
    staged: bool,
    pipelined: bool,
    quad: bool,
    epilogue: Option<Epilogue>,
) -> String {
    let out = if split { "f32" } else { "bf16" };
    let (bm, bn) = (tile.bm, tile.bn);
    let threads = tile.threads();
    let mi = bm / (16 * tile.waves_m);
    let ni = bn / (16 * tile.waves_n);
    let (bk, pitch) = (tile.bk, tile.pitch());
    let bias_param = if bias {
        "bias: device buffer<bf16>, "
    } else {
        ""
    };
    let bias_add = if bias {
        "v = v + bias[p.bias_off + col * p.bias_st]\n"
    } else {
        ""
    };
    let (store_bias, split_param, fixup) = if split {
        (
            "",
            "y: device mut buffer<bf16>, count: device mut buffer<u32>, ",
            split_fixup(tile, bias_add),
        )
    } else {
        (bias_add, "", String::new())
    };
    let quad_param = if quad {
        "c4: device mut buffer<u32x4>, "
    } else {
        ""
    };
    let stage = |k_tile: &str, a_off: &str, b_off: &str| {
        let a = if ta && pipelined {
            KnStage {
                x: "a",
                dst: "a_s",
                cols: bm,
                bk,
                threads,
                block: "block_row",
                col_limit: "p.m",
                tile: k_tile,
                off: a_off,
                copy: true,
            }
            .source()
        } else if ta {
            stage_a_km(bm, threads, tile.transpose_halves)
        } else {
            WmmaStage {
                x: "a",
                dst: "a_s",
                rows: bm,
                bk,
                threads,
                block: "block_row",
                row_limit: "p.m",
                tile: k_tile,
                off: a_off,
                copy: pipelined,
            }
            .source()
        };
        let b = if tb {
            WmmaStage {
                x: "b",
                dst: "b_s",
                rows: bn,
                bk,
                threads,
                block: "block_col",
                row_limit: "p.n",
                tile: k_tile,
                off: b_off,
                copy: pipelined,
            }
            .source()
        } else {
            KnStage {
                x: "b",
                dst: "b_s",
                cols: bn,
                bk,
                threads,
                block: "block_col",
                col_limit: "p.n",
                tile: k_tile,
                off: b_off,
                copy: pipelined,
            }
            .source()
        };
        a + &b
    };
    // Pipelined, a stored `[k][m]` is staged as is and read with `frag_load_a_t`.
    let a_kn = ta && pipelined;
    let pitch_a = bm + 8;
    let pitch_b = bn + 8;
    let a_len = if a_kn { bk * pitch_a } else { bm * pitch };
    let b_len = if tb { bn * pitch } else { bk * pitch_b };
    let stages = if pipelined { 2 } else { 1 };
    let (a_at, b_at) = if pipelined {
        ("a_cur + ", "b_cur + ")
    } else {
        ("", "")
    };
    let mut zero = String::new();
    for i in 0..mi {
        for j in 0..ni {
            zero.push_str(&format!(
                "let acc{i}_{j}: frag<f32, 16, 16, acc> = frag_zero_acc()\n"
            ));
        }
    }
    let mut steps = String::new();
    for kk in (0..bk).step_by(16) {
        for i in 0..mi {
            steps.push_str(&if a_kn {
                format!(
                    "let fa{i}_{kk}: frag<bf16, 16, 16, a> = frag_load_a_t(a_s, {a_at}{kk}u32 * {pitch_a}u32 + wave_row + {}u32, {pitch_a}u32)\n",
                    i * 16
                )
            } else {
                format!(
                    "let fa{i}_{kk}: frag<bf16, 16, 16, a> = frag_load_a(a_s, {a_at}(wave_row + {}u32) * {pitch}u32 + {kk}u32, {pitch}u32)\n",
                    i * 16
                )
            });
        }
        for j in 0..ni {
            if tb {
                steps.push_str(&format!(
                    "let fb{j}_{kk}: frag<bf16, 16, 16, b> = frag_load_b_t(b_s, {b_at}(wave_col + {}u32) * {pitch}u32 + {kk}u32, {pitch}u32)\n",
                    j * 16
                ));
            } else {
                steps.push_str(&format!(
                    "let fb{j}_{kk}: frag<bf16, 16, 16, b> = frag_load_b(b_s, {b_at}{kk}u32 * {pitch_b}u32 + wave_col + {}u32, {pitch_b}u32)\n",
                    j * 16
                ));
            }
        }
        for i in 0..mi {
            for j in 0..ni {
                steps.push_str(&format!(
                    "acc{i}_{j} = mma(fa{i}_{kk}, fb{j}_{kk}, acc{i}_{j})\n"
                ));
            }
        }
    }
    let mut store = if quad {
        quad_store(mi, bias && !split, split)
    } else {
        String::new()
    };
    for i in 0..mi {
        for j in 0..ni {
            if quad {
                continue;
            }
            if staged {
                store.push_str(&staged_store(
                    &format!("acc{i}_{j}"),
                    &format!("block_row + wave_row + {}u32", i * 16),
                    &format!("block_col + wave_col + {}u32", j * 16),
                    store_bias,
                    epilogue,
                ));
                continue;
            }
            store.push_str(&format!(
                "for e in 0..8 {{
let row = block_row + wave_row + {}u32 + frag_row(acc{i}_{j}, e)
let col = block_col + wave_col + {}u32 + frag_col(acc{i}_{j}, e)
let v = frag_get(acc{i}_{j}, e)
if row < p.m && col < p.n {{
{store_bias}{}}}
}}
",
                i * 16,
                j * 16,
                epilogue_store(epilogue, "z * p.m * p.n + row * p.n + col")
            ));
        }
    }
    let cs_len = tile.waves_m * tile.waves_n * CS;
    // The store runs after the last k tile, so with two stages the f32 tile fits in `a_s`,
    // keeping both stages within 48 KiB.
    let cs_decl = if pipelined && 2 * a_len * 2 >= cs_len * 4 {
        "view cs: array<f32> = a_s\nview cs4: array<u32x4> = a_s\n".to_string()
    } else {
        format!("shared cs: array<f32, {cs_len}>\nview cs4: array<u32x4> = cs\n")
    };
    let (staged_decl, lanes) = if staged {
        (
            cs_decl,
            "let lane = tid % 32u32\nlet lo = lane % 16u32\nlet hi = lane / 16u32\n",
        )
    } else {
        (String::new(), "")
    };
    let main_loop = if pipelined {
        format!(
            "if t0 < t1 {{
{}}}
copy_async_commit()
for t in t0..t1 {{
let cur = (t - t0) % 2u32
let a_cur = cur * {a_len}u32
let b_cur = cur * {b_len}u32
let a_next = {a_len}u32 - a_cur
let b_next = {b_len}u32 - b_cur
let tn = t + 1u32
if tn < t1 {{
{}}}
copy_async_commit()
copy_async_wait(1)
barrier()
{steps}barrier()
}}
",
            stage("t0", "0u32", "0u32"),
            stage("tn", "a_next", "b_next"),
        )
    } else {
        format!(
            "for t in t0..t1 {{
{}barrier()
{steps}barrier()
}}
",
            stage("t", "0u32", "0u32")
        )
    };
    let halves_view = if ta && !a_kn && tile.transpose_halves {
        "view a_s2: array<u32x2> = a_s\n"
    } else {
        ""
    };
    let cu_mode = if ta { "@cu_mode\n" } else { "" };
    let last_decl = if split {
        "shared last_s: array<u32, 1>\n"
    } else {
        ""
    };
    let (e_field, epilogue_param) = match epilogue {
        Some(Epilogue::Gelu { keep: true }) => ("", "y2: device mut buffer<bf16>, "),
        Some(kind) if kind.operand() => (", e_off: u32", "x2: device buffer<bf16>, "),
        _ => ("", ""),
    };
    format!(
        "push P {{ m: u32, n: u32, k: u32, n1: u32, a_off: u32, a_s0: u32, a_s1: u32, a_ld: u32, b_off: u32, b_s0: u32, b_s1: u32, b_ld: u32, splits: u32, ks: u32, bias_off: u32, bias_st: u32{e_field} }}
{cu_mode}@workgroup_size({threads})
kernel gemm(a: device buffer<bf16>, b: device buffer<bf16>, c: device mut buffer<{out}>, {bias_param}a4: device buffer<u32x4>, b4: device buffer<u32x4>, {quad_param}{split_param}{epilogue_param}p: P) {{
shared a_s: array<bf16, {}>
shared b_s: array<bf16, {}>
{last_decl}view a_s4: array<u32x4> = a_s
{halves_view}view b_s4: array<u32x4> = b_s
{staged_decl}let tid = local_id().x
let block_row = group_id().y * {bm}u32
let block_col = group_id().x * {bn}u32
let z = group_id().z
let batch = z / p.splits
let split = z - batch * p.splits
let z0 = batch / p.n1
let z1 = batch - z0 * p.n1
let a_base = p.a_off + z0 * p.a_s0 + z1 * p.a_s1
let b_base = p.b_off + z0 * p.b_s0 + z1 * p.b_s1
let a_vec = (p.a_off | p.a_s0 | p.a_s1 | p.a_ld) & 7u32
let b_vec = (p.b_off | p.b_s0 | p.b_s1 | p.b_ld) & 7u32
let wave = tid / 32u32
{lanes}let wave_row = (wave / {}u32) * {}u32
let wave_col = (wave % {}u32) * {}u32
{zero}let tiles = (p.k + {bk}u32 - 1u32) / {bk}u32
let t0 = split * p.ks
let t1 = t0 + p.ks
if t1 > tiles {{
t1 = tiles
}}
{main_loop}{store}{fixup}}}
",
        stages * a_len,
        stages * b_len,
        tile.waves_n,
        mi * 16,
        tile.waves_n,
        ni * 16,
    )
}

impl Gpu {
    /// Batched product with `f32` accumulation over `f32`, `f16` or `bf16` operands (`f64` operands
    /// accumulate in `f64` in the plain tiled kernel), with `bias`,
    /// one value per column, added to each result in the accumulator type before it is
    /// rounded to the output dtype. `bf16` runs on wave matrix instructions where
    /// [`Gpu::bf16_wmma`] holds.
    pub(crate) fn gemm_bias_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        shape: Gemm,
        bias: Option<GemmBias<'_>>,
    ) -> DeviceResult<DeviceBuffer> {
        self.gemm_run(a, b, shape, bias, None)?
            .map(|(c, _)| c)
            .ok_or(DeviceError::InvalidShape { op: "gemm" })
    }

    /// [`Gpu::gemm_bias_dev`] for `bf16` with `epilogue` in the store: the epilogue's
    /// result and, for a kept [`Epilogue::Gelu`], the product. `None` when the product
    /// takes a kernel without epilogues.
    pub(crate) fn gemm_epilogue_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        shape: Gemm,
        bias: Option<GemmBias<'_>>,
        epilogue: GemmEpilogue<'_>,
    ) -> DeviceResult<Option<(DeviceBuffer, Option<DeviceBuffer>)>> {
        self.gemm_run(a, b, shape, bias, Some(epilogue))
    }

    fn gemm_run(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        shape: Gemm,
        bias: Option<GemmBias<'_>>,
        epilogue: Option<GemmEpilogue<'_>>,
    ) -> DeviceResult<Option<(DeviceBuffer, Option<DeviceBuffer>)>> {
        let op = "gemm";
        let Gemm { m, n, k, .. } = shape;
        let dtype = a.dtype();
        expect_dtype(op, b.dtype(), dtype)?;
        if let Some(bias) = bias {
            expect_dtype(op, bias.buf.dtype(), dtype)?;
            if !bias.fits(n) {
                return Err(DeviceError::InvalidShape { op });
            }
        }
        if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16 | DType::F64) {
            return Err(DeviceError::UnsupportedDType { dtype });
        }
        let too_big = || DeviceError::SizeOverflow { op };
        let entries = shape.entries().ok_or_else(too_big)?;
        let c_len = entries
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(too_big)?;
        if [a.len(), b.len(), c_len]
            .iter()
            .any(|&len| u32::try_from(len).is_err())
        {
            return Err(too_big());
        }
        if !operand_fits(&shape.a, shape.batch, m, k, a.len())
            || !operand_fits(&shape.b, shape.batch, k, n, b.len())
        {
            return Err(DeviceError::InvalidShape { op });
        }
        let (ta, tb) = (shape.a.transposed, shape.b.transposed);
        let big = dtype != DType::F64
            && shape.batch[0] * shape.batch[1] * m.div_ceil(128) * n.div_ceil(128) >= 96;
        // `frag_row` and `frag_col` give real positions on HIP and CUDA (mma.sync), so their
        // stores write fragment elements straight to `c`.
        let staged = !matches!(
            self.kernel_backend(),
            BackendPreference::Hip | BackendPreference::Cuda
        );
        let tile = if big { 128 } else { 64 };
        let wmma = dtype == DType::BF16 && self.bf16_wmma();
        let backend = self.kernel_backend();
        let layout = WmmaTile::new(big, backend);
        let (tile_m, tile_n) = if wmma {
            (layout.bm, layout.bn)
        } else {
            (tile, tile)
        };
        let k_tiles = k.div_ceil(layout.bk);
        let splits = if wmma && !big && backend == BackendPreference::Cuda {
            let blocks = entries * m.div_ceil(tile_m) * n.div_ceil(tile_n);
            split_count(blocks, k_tiles, self.compute_units as usize)
        } else {
            1
        };
        let ks = k_tiles.div_ceil(splits);
        let splits = k_tiles.div_ceil(ks.max(1)).max(1);
        let split = splits > 1;
        // Quad stores hard-code the mma.sync register layout, so only a real CUDA device
        // takes them; CUDA kernels checked on HIP store through `frag_row`/`frag_col`.
        let quad = wmma && quad_stores(&layout, staged, self.backend == BackendPreference::Cuda);
        if let Some(epilogue) = epilogue {
            if !wmma || split || quad || c_len == 0 || k == 0 || self.gemv_fits(&shape, dtype) {
                return Ok(None);
            }
            if let Some((x, offset)) = epilogue.operand {
                expect_dtype(op, x.dtype(), dtype)?;
                let end = offset.checked_add(c_len).ok_or_else(too_big)?;
                if end > x.len() || u32::try_from(end).is_err() {
                    return Err(DeviceError::InvalidShape { op });
                }
            }
            if epilogue.operand.is_some() != epilogue.kind.operand() {
                return Err(DeviceError::InvalidShape { op });
            }
        }
        let c = self.alloc_dev_dtype(c_len, dtype)?;
        let kept = match epilogue.map(|e| e.kind) {
            Some(Epilogue::Gelu { keep: true }) => Some(self.alloc_dev_dtype(c_len, dtype)?),
            _ => None,
        };
        if c_len == 0 || k == 0 {
            if k == 0 && c_len != 0 {
                if bias.is_some() {
                    return Err(DeviceError::InvalidShape { op });
                }
                self.zero_dev(&c)?;
            }
            return Ok(Some((c, kept)));
        }
        if self.gemv_dev(a, b, &c, &shape, bias)? {
            return Ok(Some((c, kept)));
        }
        let word = |v: usize| u32::try_from(v).map(Scalar::U32).map_err(|_| too_big());
        let tag = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let epilogue_code = match epilogue.map(|e| e.kind) {
            None => 0,
            Some(Epilogue::Gelu { keep: false }) => 1,
            Some(Epilogue::Gelu { keep: true }) => 2,
            Some(Epilogue::GeluBackward) => 3,
            Some(Epilogue::Residual) => 4,
        };
        let name_bits = u64::from(ta)
            | u64::from(tb) << 1
            | u64::from(big) << 2
            | u64::from(bias.is_some()) << 3
            | u64::from(self.kernel_backend() == BackendPreference::Cuda) << 5
            | u64::from(staged) << 6
            | epilogue_code << 7;
        let name = Kernel::new("gemm", tag).with(name_bits);
        let name = if split {
            name.with(name_bits | 1 << 4)
        } else {
            name
        };
        let pipeline = match self.cached_pipeline(name) {
            Some(pipeline) => pipeline,
            None if wmma => self.pipeline(name, || {
                Ok(wmma_source(
                    ta,
                    tb,
                    &layout,
                    bias.is_some(),
                    split,
                    staged,
                    backend == BackendPreference::Cuda,
                    quad,
                    epilogue.map(|e| e.kind),
                ))
            })?,
            None => self.pipeline(name, || {
                Ok(tiled::kernel(dtype, &shape, tile as u32, bias.is_some()))
            })?,
        };
        let mut scalars = vec![
            word(m)?,
            word(n)?,
            word(k)?,
            word(shape.batch[1])?,
            word(shape.a.offset)?,
            word(shape.a.batch_strides[0])?,
            word(shape.a.batch_strides[1])?,
            word(shape.a.ld)?,
            word(shape.b.offset)?,
            word(shape.b.batch_strides[0])?,
            word(shape.b.batch_strides[1])?,
            word(shape.b.ld)?,
        ];
        if wmma {
            scalars.extend([word(splits)?, word(ks)?]);
        }
        let (bias_off, bias_st) = bias.map_or((0, 0), |b| (b.offset, b.stride));
        scalars.extend([word(bias_off)?, word(bias_st)?]);
        let partials = if split {
            let len = c_len.checked_mul(splits).ok_or_else(too_big)?;
            Some(self.alloc_dev_dtype(len, DType::F32)?)
        } else {
            None
        };
        let out = partials.as_ref().unwrap_or(&c);
        let mut indices = vec![a.buf.index(), b.buf.index(), out.buf.index()];
        match bias {
            Some(bias) => indices.push(bias.buf.buf.index()),
            // the tiled kernel always takes a bias and reads it only when there is one
            None if !wmma => indices.push(a.buf.index()),
            None => {}
        }
        if wmma {
            indices.extend([a.buf.index(), b.buf.index()]);
            if quad {
                indices.push(out.buf.index());
            }
        }
        if split {
            indices.extend([c.buf.index(), self.split_counts()?.index()]);
        }
        if let Some(kept) = &kept {
            indices.push(kept.buf.index());
        }
        if let Some((x, offset)) = epilogue.and_then(|e| e.operand) {
            indices.push(x.buf.index());
            scalars.push(word(offset)?);
        }
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &scalars,
        };
        let grid = [
            u32::try_from(n.div_ceil(tile_n)).map_err(|_| too_big())?,
            u32::try_from(m.div_ceil(tile_m)).map_err(|_| too_big())?,
            u32::try_from(entries * splits).map_err(|_| too_big())?,
        ];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        Ok(Some((c, kept)))
    }
}

#[cfg(test)]
mod tests {
    use numina::{BFloat16, DType, as_bytes};

    use super::{Gemm, GemmBias, GemmOperand};
    use crate::device::{DeviceBuffer, DeviceResult, Gpu, with_cuda_kernels};

    fn bf16_round(x: f32) -> f32 {
        BFloat16::from_f32(x).to_f32()
    }

    fn values(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 37 + seed * 11) % 211) as f32 / 53.0 - 2.0)
            .collect()
    }

    fn upload(gpu: &Gpu, dtype: DType, data: &[f32]) -> DeviceResult<DeviceBuffer> {
        match dtype {
            DType::BF16 => {
                let half: Vec<BFloat16> = data.iter().map(|&x| BFloat16::from_f32(x)).collect();
                gpu.upload_dev_bytes(dtype, as_bytes(&half))
            }
            _ => gpu.upload_dev_bytes(DType::F32, as_bytes(data)),
        }
    }

    fn download(gpu: &Gpu, buf: &DeviceBuffer) -> DeviceResult<Vec<f32>> {
        let raw = gpu.download_dev_bytes(buf)?;
        Ok(match buf.dtype() {
            DType::BF16 => raw
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect(),
            _ => raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        })
    }

    #[test]
    fn gemm_matches_cpu_reference() -> DeviceResult<()> {
        let gpu = match Gpu::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                println!("skipping gemm_matches_cpu_reference: {error}");
                return Ok(());
            }
        };
        check_gemm(&gpu)?;
        // They address fragment elements by thread, as only HIP and CUDA lay them out.
        if gpu.bf16_fragment_kernels() {
            with_cuda_kernels(|| check_gemm(&gpu))?;
        }
        Ok(())
    }

    fn check_gemm(gpu: &Gpu) -> DeviceResult<()> {
        for (batch, m, n, k) in [
            (3, 37, 29, 41),
            (2, 64, 72, 80),
            (24, 130, 130, 24),
            (1, 1, 37, 64),
            (3, 5, 29, 96),
            // Few blocks over a long k: split k on CUDA, ragged and whole 16-byte rows.
            (2, 37, 70, 600),
            (1, 40, 64, 640),
        ] {
            for dtype in [DType::F32, DType::BF16] {
                let quant = |x: &f32| {
                    if dtype == DType::BF16 {
                        bf16_round(*x)
                    } else {
                        *x
                    }
                };
                for (ta, tb, with_bias) in [
                    (false, false, false),
                    (true, false, true),
                    (false, true, true),
                    (true, true, false),
                ] {
                    let a: Vec<f32> = values(batch * m * k, 1).iter().map(quant).collect();
                    let b: Vec<f32> = values(batch * k * n, 2).iter().map(quant).collect();
                    let bias: Vec<f32> = values(n, 3).iter().map(quant).collect();
                    let da = upload(gpu, dtype, &a)?;
                    let db = upload(gpu, dtype, &b)?;
                    let dbias = upload(gpu, dtype, &bias)?;
                    let shape = Gemm::dense(batch, [m, n, k], ta, tb);
                    let out = gpu.gemm_bias_dev(
                        &da,
                        &db,
                        shape,
                        with_bias.then_some(GemmBias {
                            buf: &dbias,
                            offset: 0,
                            stride: 1,
                        }),
                    )?;
                    assert_eq!(out.dtype(), dtype);
                    let got = download(gpu, &out)?;
                    for z in 0..batch {
                        for r in 0..m {
                            for c in 0..n {
                                let mut sum = if with_bias { f64::from(bias[c]) } else { 0.0 };
                                for q in 0..k {
                                    let av = if ta {
                                        a[z * m * k + q * m + r]
                                    } else {
                                        a[z * m * k + r * k + q]
                                    };
                                    let bv = if tb {
                                        b[z * k * n + c * k + q]
                                    } else {
                                        b[z * k * n + q * n + c]
                                    };
                                    sum += f64::from(av) * f64::from(bv);
                                }
                                let want = sum as f32;
                                let want = if dtype == DType::BF16 {
                                    bf16_round(want)
                                } else {
                                    want
                                };
                                let at = z * m * n + r * n + c;
                                let tol = if dtype == DType::BF16 { 1.6e-2 } else { 1e-4 };
                                assert!(
                                    (got[at] - want).abs() <= tol * want.abs().max(1.0),
                                    "{dtype:?} ta={ta} tb={tb} bias={with_bias} at {at}: {} vs {want}",
                                    got[at]
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn gemm_reads_strided_batches() -> DeviceResult<()> {
        let gpu = match Gpu::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                println!("skipping gemm_reads_strided_batches: {error}");
                return Ok(());
            }
        };
        let (m, n, k, ld) = (9, 7, 5, 11);
        let a = values(2 * 3 * 100, 4);
        let b = values(2 * 3 * 100, 5);
        let shape = Gemm {
            batch: [2, 3],
            m,
            n,
            k,
            a: GemmOperand {
                offset: 3,
                batch_strides: [300, 100],
                ld,
                transposed: false,
            },
            b: GemmOperand {
                offset: 2,
                batch_strides: [300, 100],
                ld,
                transposed: false,
            },
        };
        let out = gpu.gemm_bias_dev(
            &upload(&gpu, DType::F32, &a)?,
            &upload(&gpu, DType::F32, &b)?,
            shape,
            None,
        )?;
        let got = download(&gpu, &out)?;
        for z in 0..6 {
            for r in 0..m {
                for c in 0..n {
                    let sum: f32 = (0..k)
                        .map(|q| a[3 + z * 100 + r * ld + q] * b[2 + z * 100 + q * ld + c])
                        .sum();
                    let got = got[z * m * n + r * n + c];
                    assert!(
                        (got - sum).abs() <= 1e-4 * sum.abs().max(1.0),
                        "{got} vs {sum}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cast_matches_numina_rounding() -> DeviceResult<()> {
        let gpu = match Gpu::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                println!("skipping cast_matches_numina_rounding: {error}");
                return Ok(());
            }
        };
        let mut input: Vec<f32> = (0..4099u32)
            .map(|i| f32::from_bits(i.wrapping_mul(0x9e37_79b1)))
            .collect();
        input.extend([
            0.0,
            -0.0,
            1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x3f80_8000),
            f32::from_bits(0x3f81_8000),
            f32::from_bits(0x3f80_8001),
            f32::from_bits(0x7f7f_ffff),
            f32::from_bits(1),
        ]);
        let src = upload(&gpu, DType::F32, &input)?;
        let narrow = gpu.cast_dev(&src, DType::BF16)?;
        let copy = gpu.cast_dev(&narrow, DType::BF16)?;
        let wide = gpu.cast_dev(&copy, DType::F32)?;
        let got = download(&gpu, &wide)?;
        for (at, (&x, &y)) in input.iter().zip(&got).enumerate() {
            let want = BFloat16::from_f32(x).to_f32();
            assert!(
                want.to_bits() == y.to_bits() || (want.is_nan() && y.is_nan()),
                "{at}: {x:e} gave {y:e}, want {want:e}"
            );
        }
        let zeroed = gpu.fill_dev(5, 1.0, DType::BF16)?;
        gpu.zero_dev(&zeroed)?;
        assert!(download(&gpu, &zeroed)?.iter().all(|&v| v == 0.0));
        Ok(())
    }
}
