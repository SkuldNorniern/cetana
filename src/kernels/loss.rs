use numina::DType;
use zengpu::Scalar;

use super::launch::count;
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, Gpu, Result, expect_dtype, expect_len};

const NEG_INF: &str = "bitcast_f32(4286578688u32)";

fn forward_source(ty: &str) -> String {
    format!(
        "push P {{ n: u32 }}
@workgroup_size(256)
kernel cross_entropy(x: device buffer<{ty}>, t: device buffer<i32>, loss: device mut buffer<{ty}>, lse_out: device mut buffer<f32>, p: P, id: global_id) {{
let r = group_id().x
let lane = local_id().x
let row = r * p.n
let chunks = (p.n + 255u32) / 256u32
let local_m: f32 = {NEG_INF}
for c in 0..chunks {{
let j = lane + c * 256u32
if j < p.n {{
local_m = select(x[row + j] > local_m, x[row + j], local_m)
}}
}}
let m = workgroup_reduce_max(local_m)
let local_sum: f32 = 0.0
for c in 0..chunks {{
let j = lane + c * 256u32
if j < p.n {{
local_sum = local_sum + exp(x[row + j] - m)
}}
}}
let lse = m + log(workgroup_reduce_add(local_sum))
if lane == 0u32 {{
let tgt = t[r]
let ok = tgt >= 0 && tgt < i32(p.n)
let at = select(ok, tgt, tgt - tgt)
loss[r] = select(ok, lse - x[row + u32(at)], 0.0)
lse_out[r] = lse
}}
}}
"
    )
}

fn backward_source(ty: &str) -> String {
    format!(
        "push P {{ n: u32 }}
@workgroup_size(256)
kernel cross_entropy_backward(x: device buffer<{ty}>, t: device buffer<i32>, lse: device buffer<f32>, g: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
let r = group_id().x
let lane = local_id().x
let row = r * p.n
let tgt = t[r]
let ok = tgt >= 0 && tgt < i32(p.n)
let scale = select(ok, g[r], 0.0)
let l = lse[r]
let chunks = (p.n + 255u32) / 256u32
for c in 0..chunks {{
let j = lane + c * 256u32
if j < p.n {{
let hit = select(i32(j) == tgt, 1.0, 0.0)
out[row + j] = (exp(x[row + j] - l) - hit) * scale
}}
}}
}}
"
    )
}

impl Gpu {
    /// Negative log-likelihood of integer `targets` under the softmax of each of `rows`
    /// rows of `n` logits, with each row's log-sum-exp in `f32`. Targets outside `0..n`
    /// give zero loss.
    pub(crate) fn cross_entropy_dev(
        &self,
        x: &DeviceBuffer,
        targets: &DeviceBuffer,
        rows: usize,
        n: usize,
    ) -> Result<(DeviceBuffer, DeviceBuffer)> {
        let op = "cross_entropy";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, targets.dtype(), DType::I32)?;
        expect_len(op, x.len(), rows * n)?;
        expect_len(op, targets.len(), rows)?;
        let loss = self.alloc_dev_dtype(rows, dtype)?;
        let lse = self.alloc_dev_dtype(rows, DType::F32)?;
        if rows * n == 0 {
            return Ok((loss, lse));
        }
        self.launch_groups(
            &format!("cross_entropy_{ty}"),
            &forward_source(ty),
            &[x, targets, &loss, &lse],
            &[count(op, n)?],
            u32::try_from(rows).map_err(|_| DeviceError::SizeOverflow { op })?,
        )?;
        Ok((loss, lse))
    }

    /// Gradient of [`Gpu::cross_entropy_dev`] with respect to the logits, given the
    /// gradient `g` of each row's loss.
    pub(crate) fn cross_entropy_backward_dev(
        &self,
        x: &DeviceBuffer,
        targets: &DeviceBuffer,
        lse: &DeviceBuffer,
        g: &DeviceBuffer,
        n: usize,
    ) -> Result<DeviceBuffer> {
        let op = "cross_entropy_backward";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, targets.dtype(), DType::I32)?;
        expect_dtype(op, g.dtype(), dtype)?;
        expect_dtype(op, lse.dtype(), DType::F32)?;
        let rows = targets.len();
        expect_len(op, x.len(), rows * n)?;
        expect_len(op, lse.len(), rows)?;
        expect_len(op, g.len(), rows)?;
        let out = self.alloc_dev_dtype(rows * n, dtype)?;
        if rows * n == 0 {
            return Ok(out);
        }
        self.launch_groups(
            &format!("cross_entropy_backward_{ty}"),
            &backward_source(ty),
            &[x, targets, lse, g, &out],
            &[Scalar::U32(n as u32)],
            u32::try_from(rows).map_err(|_| DeviceError::SizeOverflow { op })?,
        )?;
        Ok(out)
    }
}
