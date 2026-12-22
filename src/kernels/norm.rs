use numina::DType;
use zengpu::Scalar;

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
        "push P {{ n: u32, inv_n: f32, eps: f32 }}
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
{SUM_LOOP}out[row + j] = (x[row + j] - mean) * rstd * g[j] + b[j]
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
        "push P {{ n: u32, inv_n: f32, eps: f32 }}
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
{SUM_LOOP}out[row + j] = x[row + j] * rstd * g[j]
}}
}}
}}
"
    )
}

fn input_source(ty: &str) -> String {
    format!(
        "push P {{ n: u32, inv_n: f32 }}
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
{SUM_LOOP}let gd = dy[row + j] * g[j]
a = a + gd
b = b + gd * (x[row + j] - mu) * rs
}}
}}
let m1 = workgroup_reduce_add(a) * p.inv_n
let m2 = workgroup_reduce_add(b) * p.inv_n
{SUM_LOOP}let gd = dy[row + j] * g[j]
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

impl Gpu {
    /// Layer norm of each of `rows` rows of `n` elements: the output plus each row's mean
    /// and reciprocal standard deviation in `f32`.
    pub(crate) fn layer_norm_dev(
        &self,
        x: &DeviceBuffer,
        gamma: &DeviceBuffer,
        beta: &DeviceBuffer,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer, DeviceBuffer)> {
        let op = "layer_norm";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, gamma.dtype(), dtype)?;
        expect_dtype(op, beta.dtype(), dtype)?;
        expect_len(op, x.len(), rows * n)?;
        expect_len(op, gamma.len(), n)?;
        expect_len(op, beta.len(), n)?;
        let out = self.alloc_dev_dtype(rows * n, dtype)?;
        let mean = self.alloc_dev_dtype(rows, DType::F32)?;
        let rstd = self.alloc_dev_dtype(rows, DType::F32)?;
        if rows * n == 0 {
            return Ok((out, mean, rstd));
        }
        let scalars = [count(op, n)?, Scalar::F32(1.0 / n as f32), Scalar::F32(eps)];
        self.launch_sized(
            Kernel::new("layer_norm", ty),
            || Ok(forward_source(ty)),
            ROW_BLOCK as u32,
            &[x, gamma, beta, &out, &mean, &rstd],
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
        gamma: &DeviceBuffer,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "rms_norm";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, gamma.dtype(), dtype)?;
        expect_len(op, x.len(), rows * n)?;
        expect_len(op, gamma.len(), n)?;
        let out = self.alloc_dev_dtype(rows * n, dtype)?;
        if rows * n == 0 {
            return Ok(out);
        }
        let scalars = [count(op, n)?, Scalar::F32(1.0 / n as f32), Scalar::F32(eps)];
        self.launch_sized(
            Kernel::new("rms_norm", ty),
            || Ok(rms_source(ty)),
            ROW_BLOCK as u32,
            &[x, gamma, &out],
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
        gamma: &DeviceBuffer,
        mean: &DeviceBuffer,
        rstd: &DeviceBuffer,
        [rows, n]: [usize; 2],
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer, DeviceBuffer)> {
        let op = "layer_norm_backward";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, dy.dtype(), dtype)?;
        expect_dtype(op, gamma.dtype(), dtype)?;
        expect_len(op, x.len(), rows * n)?;
        expect_len(op, dy.len(), rows * n)?;
        expect_len(op, gamma.len(), n)?;
        expect_len(op, mean.len(), rows)?;
        expect_len(op, rstd.len(), rows)?;
        let dx = self.alloc_dev_dtype(rows * n, dtype)?;
        let dg = self.alloc_dev_dtype(n, dtype)?;
        let db = self.alloc_dev_dtype(n, dtype)?;
        if n == 0 {
            return Ok((dx, dg, db));
        }
        if rows != 0 {
            self.launch_sized(
                Kernel::new("layer_norm_dx", ty),
                || Ok(input_source(ty)),
                ROW_BLOCK as u32,
                &[dy, x, gamma, mean, rstd, &dx],
                &[count(op, n)?, Scalar::F32(1.0 / n as f32)],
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
