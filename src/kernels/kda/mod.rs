use zengpu::Scalar;

use super::launch::count;
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

mod chunked;

pub(crate) const KDA_MAX_DIM: usize = 128;
pub(crate) const KDA_CHUNK: usize = 64;
const THREADS: usize = 64;

/// Extents of one call. `meta` holds the `seqs + 1` token offsets of the sequences, then,
/// per sequence, the index of its first 64-token chunk among all `chunks`, then each chunk's
/// first token and then each chunk's length.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KdaShape {
    pub tokens: usize,
    pub heads: usize,
    pub seqs: usize,
    pub chunks: usize,
    pub k: usize,
    pub v: usize,
    pub scale: f32,
}

/// How a workgroup splits the state: `lanes` threads share one value column, `rows` rows
/// each, and the workgroup covers `cols` columns.
#[derive(Clone, Copy)]
struct Split {
    k: usize,
    v: usize,
    lanes: usize,
    rows: usize,
    cols: usize,
}

impl Split {
    fn new(k: usize, v: usize) -> Split {
        let lanes = k.div_ceil(32).next_power_of_two();
        Split {
            k,
            v,
            lanes,
            rows: k.div_ceil(lanes),
            cols: THREADS / lanes,
        }
    }

    fn padded(&self) -> usize {
        self.rows * self.lanes
    }

    fn blocks(&self) -> usize {
        self.v.div_ceil(self.cols)
    }

    fn key(&self) -> u64 {
        (self.k as u64) << 16 | self.v as u64
    }

    fn reduce(&self, x: &str) -> String {
        let mut s = String::new();
        let mut m = 1;
        while m < self.lanes {
            s.push_str(&format!("{x} = {x} + subgroup_shuffle_xor({x}, {m}u32)\n"));
            m *= 2;
        }
        s
    }

    fn prologue(&self) -> String {
        let Split { k, lanes, cols, .. } = *self;
        let kp = self.padded();
        format!(
            "shared vk: array<f32, {kp}>
shared vq: array<f32, {kp}>
shared va: array<f32, {kp}>
let tid = local_id().x
let lane = tid & {lm}u32
let cl = tid / {lanes}u32
let col = group_id().x * {cols}u32 + cl
let h = group_id().y
let n = group_id().z
let t0 = meta[n]
let t1 = meta[n + 1u32]
for e in 0..{loads}u32 {{
let idx = tid + e * {THREADS}u32
if idx < {kp}u32 && idx >= {k}u32 {{
vk[idx] = 0.0
vq[idx] = 0.0
va[idx] = 0.0
}}
}}
let s: array<f32, {r}>
",
            lm = lanes - 1,
            r = self.rows,
            loads = kp.div_ceil(THREADS),
        )
    }

    /// Loads the key, query and decay of token `t` into shared memory, then waits.
    fn load(&self) -> String {
        let k = self.k;
        format!(
            "let tok = t * p.heads + h
for e in 0..{loads}u32 {{
let idx = tid + e * {THREADS}u32
if idx < {k}u32 {{
vk[idx] = kb[tok * {k}u32 + idx]
vq[idx] = qb[tok * {k}u32 + idx]
va[idx] = exp(gb[tok * {k}u32 + idx])
}}
}}
barrier()
let be: f32 = bb[tok]
let vv: f32 = 0.0
if col < {v}u32 {{
vv = vb[tok * {v}u32 + col]
}}
",
            loads = k.div_ceil(THREADS),
            v = self.v,
        )
    }

    /// Decays `s` and applies the delta update of the loaded token; `s` holds the decayed
    /// state and `u` the residual before `update` runs.
    fn step(&self, update: &str) -> String {
        format!(
            "let sk: f32 = 0.0
for i in 0..{r}u32 {{
let row = lane + i * {l}u32
s[i] = s[i] * va[row]
sk = sk + s[i] * vk[row]
}}
{red}let u = vv - sk
{update}",
            r = self.rows,
            l = self.lanes,
            red = self.reduce("sk"),
        )
    }

    fn rows_loop(&self, body: &str) -> String {
        format!(
            "for i in 0..{r}u32 {{
let row = lane + i * {l}u32
{body}}}
",
            r = self.rows,
            l = self.lanes,
        )
    }

    fn state_io(&self, guard: &str, body: &str) -> String {
        format!(
            "if {guard}col < {v}u32 {{
for i in 0..{r}u32 {{
let row = lane + i * {l}u32
if row < {k}u32 {{
let at = ((n * p.heads + h) * {k}u32 + row) * {v}u32 + col
{body}
}}
}}
}}
",
            v = self.v,
            k = self.k,
            r = self.rows,
            l = self.lanes,
        )
    }

    fn update(&self) -> String {
        self.rows_loop("s[i] = s[i] + vk[row] * be * u\n")
    }

    fn forward_source(&self, ty: &str) -> String {
        let out = format!(
            "{update}let ov: f32 = 0.0
{dot}{red}if lane == 0u32 && col < {v}u32 {{
ob[tok * {v}u32 + col] = ov * p.scale
}}
",
            update = self.update(),
            dot = self.rows_loop("ov = ov + s[i] * vq[row]\n"),
            red = self.reduce("ov"),
            v = self.v,
        );
        format!(
            "push P {{ heads: u32, scale: f32, has_h0: u32 }}
@workgroup_size({THREADS})
kernel kda_fwd(qb: device buffer<{ty}>, kb: device buffer<{ty}>, vb: device buffer<{ty}>, gb: device buffer<{ty}>, bb: device buffer<{ty}>, h0: device buffer<f32>, meta: device buffer<u32>, ob: device mut buffer<{ty}>, ht: device mut buffer<f32>, p: P) {{
{prologue}{init}for t in t0..t1 {{
{load}{step}barrier()
}}
{fin}}}
",
            prologue = self.prologue(),
            init = self.state_io("p.has_h0 == 1u32 && ", "s[i] = h0[at]"),
            load = self.load(),
            step = self.step(&out),
            fin = self.state_io("", "ht[at] = s[i]"),
        )
    }

    /// The backward kernel. A first pass keeps the state at the start of every chunk in
    /// `work`; then, chunk by chunk from the last, it replays the chunk keeping each step's
    /// state in the scratch part of `work`, and runs the steps back. Gradients summed over
    /// value columns go to `part` per column block, `[blocks, tokens, heads, 3k + 1]`.
    fn backward_source(&self, ty: &str) -> String {
        let Split { k, v, rows, .. } = *self;
        let kp = self.padded();
        let cols = self.cols;
        let width = 3 * k + 1;
        let slot = format!("(i * {THREADS}u32 + tid)");
        let replay = self.update();
        let back = format!(
            "let dov: f32 = 0.0
if col < {v}u32 {{
dov = dout[tok * {v}u32 + col]
}}
let kd: f32 = 0.0
{first}{red}let du = be * kd
if lane == 0u32 {{
rb[cl] = u * kd
if col < {v}u32 {{
dvb[tok * {v}u32 + col] = du
}}
}}
{second}barrier()
let pb = ((group_id().x * p.tokens + t) * p.heads + h) * {width}u32
for e in 0..{loads}u32 {{
let row = tid + e * {THREADS}u32
if row < {k}u32 {{
let aq: f32 = 0.0
let ak: f32 = 0.0
let ag: f32 = 0.0
for c in 0..{cols}u32 {{
aq = aq + rq[c * {kp}u32 + row]
ak = ak + rk[c * {kp}u32 + row]
ag = ag + rg[c * {kp}u32 + row]
}}
part[pb + row] = aq
part[pb + {k}u32 + row] = ak
part[pb + {k2}u32 + row] = ag
}}
}}
if tid == 0u32 {{
let ab: f32 = 0.0
for c in 0..{cols}u32 {{
ab = ab + rb[c]
}}
part[pb + {k3}u32] = ab
}}
",
            first = self.rows_loop(&format!(
                "rq[cl * {kp}u32 + row] = p.scale * (s[i] + be * vk[row] * u) * dov
ds[i] = ds[i] + p.scale * vq[row] * dov
kd = kd + ds[i] * vk[row]
"
            )),
            red = self.reduce("kd"),
            second = self.rows_loop(&format!(
                "rk[cl * {kp}u32 + row] = be * ds[i] * u - s[i] * du
let da = ds[i] - vk[row] * du
rg[cl * {kp}u32 + row] = da * s[i]
ds[i] = va[row] * da
"
            )),
            loads = k.div_ceil(THREADS),
            k2 = 2 * k,
            k3 = 3 * k,
        );
        format!(
            "push P {{ heads: u32, scale: f32, has_h0: u32, has_dht: u32, seqs: u32, blocks: u32, tokens: u32, scratch: u32 }}
@workgroup_size({THREADS})
kernel kda_bwd(qb: device buffer<{ty}>, kb: device buffer<{ty}>, vb: device buffer<{ty}>, gb: device buffer<{ty}>, bb: device buffer<{ty}>, h0: device buffer<f32>, meta: device buffer<u32>, dout: device buffer<{ty}>, dht: device buffer<f32>, work: device mut buffer<f32>, dvb: device mut buffer<{ty}>, part: device mut buffer<f32>, dh0: device mut buffer<f32>, p: P) {{
shared rq: array<f32, {red}>
shared rk: array<f32, {red}>
shared rg: array<f32, {red}>
shared rb: array<f32, {cols}>
{prologue}{init}let first = meta[p.seqs + 1u32 + n]
let chunks = (t1 - t0 + {C}u32 - 1u32) / {C}u32
let block = (n * p.heads + h) * p.blocks + group_id().x
for c in 0..chunks {{
let kept = (((first + c) * p.heads + h) * p.blocks + group_id().x) * {rows}u32
for i in 0..{rows}u32 {{
work[kept * {THREADS}u32 + {slot}] = s[i]
}}
let ta = t0 + c * {C}u32
let tb = select(c + 1u32 < chunks, ta + {C}u32, ta)
for t in ta..tb {{
{load}{replay_step}barrier()
}}
}}
let ds: array<f32, {rows}>
{dinit}for cc in 0..chunks {{
let c = chunks - 1u32 - cc
let kept = (((first + c) * p.heads + h) * p.blocks + group_id().x) * {rows}u32
for i in 0..{rows}u32 {{
s[i] = work[kept * {THREADS}u32 + {slot}]
}}
let ta = t0 + c * {C}u32
let tb = min(ta + {C}u32, t1)
for t in ta..tb {{
let at = p.scratch + (block * {C}u32 + t - ta) * {rows}u32 * {THREADS}u32
for i in 0..{rows}u32 {{
work[at + {slot}] = s[i]
}}
{load}{replay_step}barrier()
}}
for j in 0..tb - ta {{
let t = tb - 1u32 - j
let at = p.scratch + (block * {C}u32 + t - ta) * {rows}u32 * {THREADS}u32
for i in 0..{rows}u32 {{
s[i] = work[at + {slot}]
}}
{load}{back_step}barrier()
}}
}}
{fin}}}
",
            red = cols * kp,
            C = KDA_CHUNK,
            prologue = self.prologue(),
            init = self.state_io("p.has_h0 == 1u32 && ", "s[i] = h0[at]"),
            dinit = self.state_io("p.has_dht == 1u32 && ", "ds[i] = dht[at]"),
            load = self.load(),
            replay_step = self.step(&replay),
            back_step = self.step(&back),
            fin = self.state_io("p.has_h0 == 1u32 && ", "dh0[at] = ds[i]"),
        )
    }
}

fn index_bound(op: &'static str, lens: &[usize]) -> DeviceResult<()> {
    if lens.iter().all(|&n| u32::try_from(n).is_ok()) {
        Ok(())
    } else {
        Err(DeviceError::SizeOverflow { op })
    }
}

fn grid(op: &'static str, split: &Split, shape: &KdaShape) -> DeviceResult<[u32; 3]> {
    let too_big = || DeviceError::SizeOverflow { op };
    let dim = |n: usize| {
        u32::try_from(n)
            .ok()
            .filter(|&n| n <= 65535)
            .ok_or_else(too_big)
    };
    Ok([dim(split.blocks())?, dim(shape.heads)?, dim(shape.seqs)?])
}

impl Gpu {
    /// The recurrent forward of Kimi delta attention: one workgroup per sequence, head and
    /// block of value columns, the state in registers. Gives the output in the input dtype
    /// and the final `[seqs, heads, k, v]` state in `f32`.
    pub(crate) fn kda_dev(
        &self,
        x: [&DeviceBuffer; 5],
        h0: Option<&DeviceBuffer>,
        meta: &DeviceBuffer,
        shape: &KdaShape,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "kda";
        let dtype = x[0].dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let split = Split::new(shape.k, shape.v);
        let out_len = shape.tokens * shape.heads * shape.v;
        let state_len = shape.seqs * shape.heads * shape.k * shape.v;
        index_bound(
            op,
            &[out_len, state_len, shape.tokens * shape.heads * shape.k],
        )?;
        let out = self.alloc_dev_dtype(out_len, dtype)?;
        let ht = self.alloc_dev_dtype(state_len, numina::DType::F32)?;
        if shape.seqs * shape.heads * shape.v == 0 || shape.k == 0 {
            return Ok((out, ht));
        }
        let mut buffers = x.to_vec();
        buffers.extend([h0.unwrap_or(x[0]), meta, &out, &ht]);
        self.launch_sized(
            Kernel::new("kda_fwd", ty).with(split.key()),
            || Ok(split.forward_source(ty)),
            THREADS as u32,
            &buffers,
            &[
                count(op, shape.heads)?,
                Scalar::F32(shape.scale),
                Scalar::U32(u32::from(h0.is_some())),
            ],
            grid(op, &split, shape)?,
        )?;
        Ok((out, ht))
    }

    /// Gradients of [`Gpu::kda_dev`]: `dv` in the input dtype, then the query, key, decay
    /// and beta gradients as `[blocks, tokens, heads, 3k + 1]` `f32` partial sums over
    /// blocks of value columns, then the initial state's gradient.
    pub(crate) fn kda_backward_dev(
        &self,
        x: [&DeviceBuffer; 5],
        h0: Option<&DeviceBuffer>,
        meta: &DeviceBuffer,
        (dout, dht): (&DeviceBuffer, Option<&DeviceBuffer>),
        shape: &KdaShape,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer, DeviceBuffer, usize)> {
        let op = "kda_backward";
        let dtype = x[0].dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let split = Split::new(shape.k, shape.v);
        let blocks = split.blocks();
        let dv_len = shape.tokens * shape.heads * shape.v;
        let part_len = blocks * shape.tokens * shape.heads * (3 * shape.k + 1);
        let state_len = shape.seqs * shape.heads * shape.k * shape.v;
        let per_block = split.rows * THREADS;
        let kept = shape.chunks * shape.heads * blocks * per_block;
        let work_len = kept + shape.seqs * shape.heads * blocks * KDA_CHUNK * per_block;
        index_bound(op, &[dv_len, part_len, state_len, work_len])?;
        let dv = self.alloc_dev_dtype(dv_len, dtype)?;
        let part = self.alloc_dev_dtype(part_len, numina::DType::F32)?;
        let dh0 = self.alloc_dev_dtype(state_len, numina::DType::F32)?;
        if shape.seqs * shape.heads * shape.v == 0 || shape.k == 0 {
            return Ok((dv, part, dh0, blocks));
        }
        let work = self.alloc_dev_dtype(work_len, numina::DType::F32)?;
        let mut buffers = x.to_vec();
        buffers.extend([
            h0.unwrap_or(x[0]),
            meta,
            dout,
            dht.unwrap_or(x[0]),
            &work,
            &dv,
            &part,
            &dh0,
        ]);
        self.launch_sized(
            Kernel::new("kda_bwd", ty).with(split.key()),
            || Ok(split.backward_source(ty)),
            THREADS as u32,
            &buffers,
            &[
                count(op, shape.heads)?,
                Scalar::F32(shape.scale),
                Scalar::U32(u32::from(h0.is_some())),
                Scalar::U32(u32::from(dht.is_some())),
                count(op, shape.seqs)?,
                count(op, blocks)?,
                count(op, shape.tokens)?,
                count(op, kept)?,
            ],
            grid(op, &split, shape)?,
        )?;
        Ok((dv, part, dh0, blocks))
    }
}
