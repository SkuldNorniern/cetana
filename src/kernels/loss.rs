use numina::DType;
use zengpu::hal::Scalar;

use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{
    DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype, expect_len,
};

const NEG_INF: &str = "bitcast_f32(4286578688u32)";
const NAN: &str = "bitcast_f32(2143289344u32)";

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
loss[r] = select(ok, lse - x[row + u32(at)], {NAN})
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
let scale = select(ok, g[r], {NAN})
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

fn weights_source() -> String {
    format!(
        "push P {{ rows: u32, n: u32, ign: f32, use_ign: f32, use_w: f32 }}
@workgroup_size(256)
kernel target_weights(t: device buffer<i32>, w: device buffer<f32>, safe: device mut buffer<i32>, out: device mut buffer<f32>, p: P, id: global_id) {{
let i = id.x
if i < p.rows {{
let tgt = t[i]
let ig = p.use_ign > 0.5 && f32(tgt) == p.ign
let ok = tgt >= 0 && tgt < i32(p.n)
let at = select(ok, tgt, tgt - tgt)
safe[i] = select(ig, tgt - tgt, at)
let slot = select(p.use_w > 0.5, u32(at), 0u32)
let wt = select(p.use_w > 0.5, w[slot], 1.0)
out[i] = select(ig, 0.0, select(ok, wt, {NAN}))
}}
}}
"
    )
}

fn shard_source() -> String {
    "push P { rows: u32, start: u32, n: u32 }
@workgroup_size(256)
kernel shard_ids(t: device buffer<i32>, local: device mut buffer<i32>, owned: device mut buffer<f32>, p: P, id: global_id) {
let i = id.x
if i < p.rows {
let rel = t[i] - i32(p.start)
let ok = rel >= 0 && rel < i32(p.n)
local[i] = select(ok, rel, rel - rel)
owned[i] = select(ok, 1.0, 0.0)
}
}
"
    .to_string()
}

impl Gpu {
    /// For each id of `targets` its offset from `start` and whether that offset lies in
    /// `0..n`; offsets outside it read 0.
    pub(crate) fn shard_ids_dev(
        &self,
        targets: &DeviceBuffer,
        start: usize,
        n: usize,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "shard_ids";
        expect_dtype(op, targets.dtype(), DType::I32)?;
        let rows = targets.len();
        let local = self.alloc_dev_dtype(rows, DType::I32)?;
        let owned = self.alloc_dev_dtype(rows, DType::F32)?;
        if rows == 0 {
            return Ok((local, owned));
        }
        self.launch_groups(
            Kernel::new("shard_ids", ""),
            || Ok(shard_source()),
            &[targets, &local, &owned],
            &[count(op, rows)?, count(op, start)?, count(op, n)?],
            groups_for(op, rows)?,
        )?;
        Ok((local, owned))
    }

    /// Per-target `(ids, weights)` for a loss over `n` classes: an ignored target reads
    /// class 0 with weight 0, a target outside `0..n` gets a NaN weight, and the rest
    /// carry their entry of `weight` (`f32`, `n` long) when `use_weight`, else 1.
    pub(crate) fn target_weights_dev(
        &self,
        targets: &DeviceBuffer,
        weight: &DeviceBuffer,
        n: usize,
        ignore: Option<i32>,
        use_weight: bool,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "target_weights";
        expect_dtype(op, targets.dtype(), DType::I32)?;
        expect_dtype(op, weight.dtype(), DType::F32)?;
        let rows = targets.len();
        let safe = self.alloc_dev_dtype(rows, DType::I32)?;
        let out = self.alloc_dev_dtype(rows, DType::F32)?;
        if rows == 0 {
            return Ok((safe, out));
        }
        let flag = |on: bool| Scalar::F32(if on { 1.0 } else { 0.0 });
        self.launch_groups(
            Kernel::new("target_weights", ""),
            || Ok(weights_source()),
            &[targets, weight, &safe, &out],
            &[
                count(op, rows)?,
                count(op, n)?,
                Scalar::F32(ignore.unwrap_or(0) as f32),
                flag(ignore.is_some()),
                flag(use_weight),
            ],
            groups_for(op, rows)?,
        )?;
        Ok((safe, out))
    }

    /// Negative log-likelihood of integer `targets` under the softmax of each of `rows`
    /// rows of `n` logits, with each row's log-sum-exp in `f32`. Targets outside `0..n`
    /// give a NaN loss and gradient.
    pub(crate) fn cross_entropy_dev(
        &self,
        x: &DeviceBuffer,
        targets: &DeviceBuffer,
        rows: usize,
        n: usize,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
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
            Kernel::new("cross_entropy", ty),
            || Ok(forward_source(ty)),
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
    ) -> DeviceResult<DeviceBuffer> {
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
        count(op, rows.saturating_mul(n))?;
        let out = self.alloc_dev_dtype(rows * n, dtype)?;
        if rows * n == 0 {
            return Ok(out);
        }
        self.launch_groups(
            Kernel::new("cross_entropy_backward", ty),
            || Ok(backward_source(ty)),
            &[x, targets, lse, g, &out],
            &[count(op, n)?],
            u32::try_from(rows).map_err(|_| DeviceError::SizeOverflow { op })?,
        )?;
        Ok(out)
    }
}
