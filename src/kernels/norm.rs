use numina::DType;
use zengpu::{BackendPreference, Bindings, Scalar};

use super::launch::count;
use super::walk::float_buffer;
use crate::device::{
    DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype, expect_len,
};

const PARAMS_LANES: usize = 16;
const PARAMS_BLOCK: usize = 32 * PARAMS_LANES;

const ROW_BLOCK: usize = 128;

const SUM_LOOP: &str = "for c in 0..chunks {
let j = lane + c * 128u32
if j < p.n {
";

fn forward_source(ty: &str) -> String {
    format!(
        "push P {{ n: u32, inv_n: f32, eps: f32, g_off: u32, g_st: u32, b_off: u32, b_st: u32 }}
@cu_mode
@workgroup_size({ROW_BLOCK})
kernel layer_norm(x: device buffer<{ty}>, g: device buffer<{ty}>, b: device buffer<{ty}>, out: device mut buffer<{ty}>, mean_out: device mut buffer<f32>, rstd_out: device mut buffer<f32>, p: P, id: global_id) {{
let r = group_id().x
let lane = local_id().x
let row = r * p.n
let chunks = (p.n + 127u32) / 128u32
let s: f32 = 0.0
{SUM_LOOP}s = s + x[row + j]
}}
}}
let mean = workgroup_reduce_add(s) * p.inv_n
let q: f32 = 0.0
{SUM_LOOP}let d = x[row + j] - mean
q = q + d * d
}}
}}
let rstd = 1.0 / sqrt(workgroup_reduce_add(q) * p.inv_n + p.eps)
{SUM_LOOP}out[row + j] = (x[row + j] - mean) * rstd * g[p.g_off + j * p.g_st] + b[p.b_off + j * p.b_st]
}}
}}
if lane == 0u32 {{
mean_out[r] = mean
rstd_out[r] = rstd
}}
}}
"
    )
}

fn rms_source(ty: &str) -> String {
    format!(
        "push P {{ n: u32, inv_n: f32, eps: f32, g_off: u32, g_st: u32 }}
@workgroup_size({ROW_BLOCK})
kernel rms_norm(x: device buffer<{ty}>, g: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
let r = group_id().x
let lane = local_id().x
let row = r * p.n
let chunks = (p.n + 127u32) / 128u32
let q: f32 = 0.0
{SUM_LOOP}let v = x[row + j]
q = q + v * v
}}
}}
let rstd = 1.0 / sqrt(workgroup_reduce_add(q) * p.inv_n + p.eps)
{SUM_LOOP}out[row + j] = x[row + j] * rstd * g[p.g_off + j * p.g_st]
}}
}}
}}
"
    )
}

fn input_source(ty: &str) -> String {
    format!(
        "push P {{ n: u32, inv_n: f32, g_off: u32, g_st: u32 }}
@workgroup_size({ROW_BLOCK})
kernel layer_norm_dx(dy: device buffer<{ty}>, x: device buffer<{ty}>, g: device buffer<{ty}>, mean: device buffer<f32>, rstd: device buffer<f32>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
let r = group_id().x
let lane = local_id().x
let row = r * p.n
let mu = mean[r]
let rs = rstd[r]
let chunks = (p.n + 127u32) / 128u32
let a: f32 = 0.0
let b: f32 = 0.0
{SUM_LOOP}let gd = dy[row + j] * g[p.g_off + j * p.g_st]
a = a + gd
b = b + gd * (x[row + j] - mu) * rs
}}
}}
let m1 = workgroup_reduce_add(a) * p.inv_n
let m2 = workgroup_reduce_add(b) * p.inv_n
{SUM_LOOP}let gd = dy[row + j] * g[p.g_off + j * p.g_st]
let xh = (x[row + j] - mu) * rs
out[row + j] = rs * (gd - m1 - xh * m2)
}}
}}
}}
"
    )
}

fn params_source(ty: &str) -> String {
    format!(
        "push P {{ rows: u32, n: u32 }}
@workgroup_size({PARAMS_BLOCK})
kernel layer_norm_params(dy: device buffer<{ty}>, x: device buffer<{ty}>, mean: device buffer<f32>, rstd: device buffer<f32>, dg: device mut buffer<{ty}>, db: device mut buffer<{ty}>, p: P, id: global_id) {{
shared sg: array<f32, {PARAMS_BLOCK}>
shared sb: array<f32, {PARAMS_BLOCK}>
let lane = local_id().x
let tx = lane % 32u32
let ty = lane / 32u32
let col = group_id().x * 32u32 + tx
let a: f32 = 0.0
let b: f32 = 0.0
let steps = (p.rows + {lanes_m1}u32 - ty) / {PARAMS_LANES}u32
if col < p.n {{
for k in 0..steps {{
let r = ty + k * {PARAMS_LANES}u32
let d = dy[r * p.n + col]
a = a + d * (x[r * p.n + col] - mean[r]) * rstd[r]
b = b + d
}}
}}
sg[lane] = a
sb[lane] = b
barrier()
if ty == 0u32 && col < p.n {{
let ta: f32 = 0.0
let tb: f32 = 0.0
for k in 0..{PARAMS_LANES}u32 {{
ta = ta + sg[tx + 32u32 * k]
tb = tb + sb[tx + 32u32 * k]
}}
dg[col] = ta
db[col] = tb
}}
}}
",
        lanes_m1 = PARAMS_LANES - 1,
    )
}

/// Most elements per lane the subgroup-per-row kernels keep in registers.
const WAVE_CHUNKS: usize = 16;
const WAVE_BLOCK: usize = 256;
/// Most row blocks a fused backward sums in its last block.
const BACKWARD_BLOCKS: usize = 64;

/// Rows of `n` taken a subgroup of `lanes` each, the row held in registers: `chunks`
/// elements per lane, element `c` at column `c * lanes + lane`.
struct Waves {
    n: usize,
    lanes: usize,
}

impl Waves {
    fn chunks(&self) -> usize {
        self.n.div_ceil(self.lanes)
    }

    fn waves(&self) -> usize {
        WAVE_BLOCK / self.lanes
    }

    /// `body` for every chunk with `{c}` as its index and `j{c}` its column, run only for
    /// columns inside the row.
    fn each(&self, body: &str) -> String {
        let mut out = String::new();
        let guard = self.n % self.lanes != 0;
        for c in 0..self.chunks() {
            let body = body.replace("{c}", &c.to_string());
            out.push_str(&format!("let j{c} = {c}u32 * {}u32 + lane\n", self.lanes));
            match guard {
                true => out.push_str(&format!("if j{c} < {}u32 {{\n{body}}}\n", self.n)),
                false => out.push_str(&body),
            }
        }
        out
    }

    /// `let {name}{c}: f32 = 0.0` for every chunk.
    fn zeros(&self, name: &str) -> String {
        (0..self.chunks())
            .map(|c| format!("let {name}{c}: f32 = 0.0\n"))
            .collect()
    }

    /// Sum of `{name}{c}` over the chunks.
    fn sum(&self, name: &str) -> String {
        let terms: Vec<String> = (0..self.chunks()).map(|c| format!("{name}{c}")).collect();
        terms.join(" + ")
    }
}

/// [`forward_source`] with a subgroup per row and the row read once.
fn wave_forward_source(ty: &str, w: &Waves) -> String {
    format!(
        "push P {{ rows: u32, inv_n: f32, eps: f32, g_off: u32, g_st: u32, b_off: u32, b_st: u32 }}
@workgroup_size({WAVE_BLOCK})
kernel layer_norm(x: device buffer<{ty}>, g: device buffer<{ty}>, b: device buffer<{ty}>, out: device mut buffer<{ty}>, mean_out: device mut buffer<f32>, rstd_out: device mut buffer<f32>, p: P, id: global_id) {{
let lane = local_id().x % {lanes}u32
let wanted = group_id().x * {waves}u32 + subgroup_id()
let r = min(wanted, p.rows - 1u32)
let row = r * {n}u32
{zx}{load}let mean = subgroup_reduce_add({sx}) * p.inv_n
{zd}{center}let rstd = 1.0 / sqrt(subgroup_reduce_add({sq}) * p.inv_n + p.eps)
if wanted < p.rows {{
{store}if lane == 0u32 {{
mean_out[r] = mean
rstd_out[r] = rstd
}}
}}
}}
",
        lanes = w.lanes,
        waves = w.waves(),
        n = w.n,
        zx = w.zeros("x"),
        load = w.each("x{c} = x[row + j{c}]\n"),
        sx = w.sum("x"),
        zd = w.zeros("d"),
        center = w.each("d{c} = x{c} - mean\n"),
        sq = (0..w.chunks())
            .map(|c| format!("d{c} * d{c}"))
            .collect::<Vec<_>>()
            .join(" + "),
        store = w.each(
            "out[row + j{c}] = d{c} * rstd * g[p.g_off + j{c} * p.g_st] + b[p.b_off + j{c} * p.b_st]\n"
        ),
    )
}

/// The input, scale and shift gradients in one launch of `p.blocks` blocks: each subgroup
/// takes rows `p.blocks` subgroups apart and keeps its column sums in registers, each block
/// stores its sums to `parts`, and the last block to count in on `count` adds them up and
/// sets the count back to zero.
fn wave_backward_source(ty: &str, w: &Waves) -> String {
    let (n, waves) = (w.n, w.waves());
    format!(
        "push P {{ rows: u32, inv_n: f32, g_off: u32, g_st: u32, blocks: u32 }}
@workgroup_size({WAVE_BLOCK})
kernel layer_norm_backward(dy: device buffer<{ty}>, x: device buffer<{ty}>, g: device buffer<{ty}>, mean: device buffer<f32>, rstd: device buffer<f32>, dx: device mut buffer<{ty}>, parts: device mut buffer<f32>, count: device mut buffer<u32>, dg: device mut buffer<{ty}>, db: device mut buffer<{ty}>, p: P, id: global_id) {{
shared sg: array<f32, {wn}>
shared sb: array<f32, {wn}>
shared last_s: array<u32, 1>
let tid = local_id().x
let lane = tid % {lanes}u32
let wave = subgroup_id()
let first = group_id().x * {waves}u32 + wave
let stride = p.blocks * {waves}u32
{zg}{zsg}{zsb}{gamma}let steps = (p.rows + stride - 1u32 - first) / stride
for k in 0..steps {{
let r = first + k * stride
let row = r * {n}u32
let mu = mean[r]
let rs = rstd[r]
{zy}{zh}{rowload}let m1 = subgroup_reduce_add({sa}) * p.inv_n
let m2 = subgroup_reduce_add({sb2}) * p.inv_n
{rowstore}}}
{spill}barrier()
for c in 0..{col_chunks}u32 {{
let col = c * {WAVE_BLOCK}u32 + tid
if col < {n}u32 {{
let a: f32 = 0.0
let s: f32 = 0.0
for v in 0..{waves}u32 {{
a = a + sg[v * {n}u32 + col]
s = s + sb[v * {n}u32 + col]
}}
parts[group_id().x * {n2}u32 + col] = a
parts[group_id().x * {n2}u32 + {n}u32 + col] = s
}}
}}
device_fence()
barrier()
if tid == 0u32 {{
let seen = atomic_add(count, 0u32, 1u32)
last_s[0] = seen
}}
barrier()
if last_s[0] + 1u32 == p.blocks {{
device_fence()
for c in 0..{col_chunks}u32 {{
let col = c * {WAVE_BLOCK}u32 + tid
if col < {n}u32 {{
let a: f32 = 0.0
let s: f32 = 0.0
for q in 0..p.blocks {{
a = a + parts[q * {n2}u32 + col]
s = s + parts[q * {n2}u32 + {n}u32 + col]
}}
dg[col] = a
db[col] = s
}}
}}
if tid == 0u32 {{
count[0] = 0u32
}}
}}
}}
",
        lanes = w.lanes,
        wn = waves * n,
        n2 = 2 * n,
        col_chunks = n.div_ceil(WAVE_BLOCK),
        zg = w.zeros("gm"),
        zsg = w.zeros("ag"),
        zsb = w.zeros("ab"),
        gamma = w.each("gm{c} = g[p.g_off + j{c} * p.g_st]\n"),
        zy = w.zeros("y") + &w.zeros("gd"),
        zh = w.zeros("xh") + &w.zeros("gx"),
        rowload = w.each(
            "y{c} = dy[row + j{c}]\ngd{c} = y{c} * gm{c}\nxh{c} = (x[row + j{c}] - mu) * rs\ngx{c} = gd{c} * xh{c}\n"
        ),
        sa = w.sum("gd"),
        sb2 = w.sum("gx"),
        rowstore = w.each(
            "dx[row + j{c}] = rs * (gd{c} - m1 - xh{c} * m2)\nag{c} = ag{c} + y{c} * xh{c}\nab{c} = ab{c} + y{c}\n"
        ),
        spill = w.each(&format!(
            "sg[wave * {n}u32 + j{{c}}] = ag{{c}}\nsb[wave * {n}u32 + j{{c}}] = ab{{c}}\n"
        )),
    )
}

/// A vector of `n` elements of `buf`, `stride` apart from `offset` on: a scale or shift
/// that may be a view into a larger buffer.
#[derive(Clone, Copy)]
pub(crate) struct NormVector<'a> {
    pub buf: &'a DeviceBuffer,
    pub offset: usize,
    pub stride: usize,
}

impl NormVector<'_> {
    fn words(&self, op: &'static str, n: usize, dtype: DType) -> DeviceResult<[Scalar; 2]> {
        expect_dtype(op, self.buf.dtype(), dtype)?;
        let last = n
            .checked_sub(1)
            .map_or(Some(self.offset), |k| {
                k.checked_mul(self.stride)?.checked_add(self.offset)
            })
            .ok_or(DeviceError::SizeOverflow { op })?;
        if n > 0 && last >= self.buf.len() {
            return Err(DeviceError::InvalidShape { op });
        }
        Ok([count(op, self.offset)?, count(op, self.stride)?])
    }
}

impl Gpu {
    /// The subgroup-per-row layout for rows of `n`, when a row fits the registers of one
    /// subgroup of at least 8 lanes.
    fn wave_rows(&self, n: usize) -> Option<Waves> {
        let w = Waves {
            n,
            lanes: self.subgroup(),
        };
        (w.lanes >= 8 && w.chunks() <= WAVE_CHUNKS).then_some(w)
    }

    /// Layer norm of each of `rows` rows of `n` elements: the output plus each row's mean
    /// and reciprocal standard deviation in `f32`.
    pub(crate) fn layer_norm_dev(
        &self,
        x: &DeviceBuffer,
        gamma: NormVector<'_>,
        beta: NormVector<'_>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer, DeviceBuffer)> {
        let op = "layer_norm";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_len(op, x.len(), rows * n)?;
        let [g_off, g_st] = gamma.words(op, n, dtype)?;
        let [b_off, b_st] = beta.words(op, n, dtype)?;
        let out = self.alloc_dev_dtype(rows * n, dtype)?;
        let mean = self.alloc_dev_dtype(rows, DType::F32)?;
        let rstd = self.alloc_dev_dtype(rows, DType::F32)?;
        if rows * n == 0 {
            return Ok((out, mean, rstd));
        }
        let waves = self.wave_rows(n);
        // The subgroup kernel has `n` built in and takes the row count instead.
        let scalars = [
            count(op, if waves.is_some() { rows } else { n })?,
            Scalar::F32(1.0 / n as f32),
            Scalar::F32(eps),
            g_off,
            g_st,
            b_off,
            b_st,
        ];
        if let Some(w) = waves {
            self.launch_sized(
                Kernel::new("layer_norm_waves", ty).with((n as u64) << 8 | w.lanes as u64),
                || Ok(wave_forward_source(ty, &w)),
                WAVE_BLOCK as u32,
                &[x, gamma.buf, beta.buf, &out, &mean, &rstd],
                &scalars,
                [count_u32(op, rows.div_ceil(w.waves()))?, 1, 1],
            )?;
            return Ok((out, mean, rstd));
        }
        self.launch_sized(
            Kernel::new("layer_norm", ty),
            || Ok(forward_source(ty)),
            ROW_BLOCK as u32,
            &[x, gamma.buf, beta.buf, &out, &mean, &rstd],
            &scalars,
            [count_u32(op, rows)?, 1, 1],
        )?;
        Ok((out, mean, rstd))
    }

    /// RMS norm of each of `rows` rows of `n` elements with statistics in `f32`, scaled by
    /// `gamma`; forward only.
    pub(crate) fn rms_norm_dev(
        &self,
        x: &DeviceBuffer,
        gamma: NormVector<'_>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "rms_norm";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_len(op, x.len(), rows * n)?;
        let [g_off, g_st] = gamma.words(op, n, dtype)?;
        let out = self.alloc_dev_dtype(rows * n, dtype)?;
        if rows * n == 0 {
            return Ok(out);
        }
        let scalars = [
            count(op, n)?,
            Scalar::F32(1.0 / n as f32),
            Scalar::F32(eps),
            g_off,
            g_st,
        ];
        self.launch_sized(
            Kernel::new("rms_norm", ty),
            || Ok(rms_source(ty)),
            ROW_BLOCK as u32,
            &[x, gamma.buf, &out],
            &scalars,
            [count_u32(op, rows)?, 1, 1],
        )?;
        Ok(out)
    }

    /// Gradients of [`Gpu::layer_norm_dev`] with respect to the input, scale and shift.
    pub(crate) fn layer_norm_backward_dev(
        &self,
        dy: &DeviceBuffer,
        x: &DeviceBuffer,
        gamma: NormVector<'_>,
        mean: &DeviceBuffer,
        rstd: &DeviceBuffer,
        [rows, n]: [usize; 2],
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer, DeviceBuffer)> {
        let op = "layer_norm_backward";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, dy.dtype(), dtype)?;
        expect_len(op, x.len(), rows * n)?;
        expect_len(op, dy.len(), rows * n)?;
        let [g_off, g_st] = gamma.words(op, n, dtype)?;
        expect_len(op, mean.len(), rows)?;
        expect_len(op, rstd.len(), rows)?;
        let dx = self.alloc_dev_dtype(rows * n, dtype)?;
        let dg = self.alloc_dev_dtype(n, dtype)?;
        let db = self.alloc_dev_dtype(n, dtype)?;
        if n == 0 {
            return Ok((dx, dg, db));
        }
        let fused = self.wave_rows(n).filter(|_| {
            rows != 0
                && matches!(
                    self.kernel_backend(),
                    BackendPreference::Cuda | BackendPreference::Vulkan
                )
        });
        if let Some(w) = fused {
            let blocks = rows.div_ceil(w.waves()).min(BACKWARD_BLOCKS);
            let parts = self.alloc_dev_dtype(blocks * 2 * n, DType::F32)?;
            let counts = self.split_counts()?;
            let pipeline = self.pipeline_text(
                Kernel::new("layer_norm_backward", ty).with((n as u64) << 8 | w.lanes as u64),
                || Ok(wave_backward_source(ty, &w)),
                [WAVE_BLOCK as u32, 1, 1],
            )?;
            let buffers = [dy, x, gamma.buf, mean, rstd, &dx, &parts]
                .map(|b| b.buf.index())
                .into_iter()
                .chain([counts.index(), dg.buf.index(), db.buf.index()])
                .collect::<Vec<_>>();
            let scalars = [
                count(op, rows)?,
                Scalar::F32(1.0 / n as f32),
                g_off,
                g_st,
                count(op, blocks)?,
            ];
            let bindings = Bindings {
                buffers: &buffers,
                textures: &[],
                images: &[],
                scalars: &scalars,
            };
            self.dispatch_profiled(pipeline, bindings, [count_u32(op, blocks)?, 1, 1])?;
            return Ok((dx, dg, db));
        }
        if rows != 0 {
            self.launch_sized(
                Kernel::new("layer_norm_dx", ty),
                || Ok(input_source(ty)),
                ROW_BLOCK as u32,
                &[dy, x, gamma.buf, mean, rstd, &dx],
                &[count(op, n)?, Scalar::F32(1.0 / n as f32), g_off, g_st],
                [count_u32(op, rows)?, 1, 1],
            )?;
        }
        self.launch_sized(
            Kernel::new("layer_norm_params", ty),
            || Ok(params_source(ty)),
            PARAMS_BLOCK as u32,
            &[dy, x, mean, rstd, &dg, &db],
            &[count(op, rows)?, count(op, n)?],
            [count_u32(op, n.div_ceil(32))?, 1, 1],
        )?;
        Ok((dx, dg, db))
    }
}

fn count_u32(op: &'static str, n: usize) -> DeviceResult<u32> {
    u32::try_from(n).map_err(|_| DeviceError::SizeOverflow { op })
}
