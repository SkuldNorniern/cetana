use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{
    DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype, expect_len,
};

fn source(ty: &str) -> String {
    format!(
        "push P {{ total: u32, t: u32, c: u32, w: u32 }}
@workgroup_size(256)
kernel short_conv(x: device buffer<{ty}>, wt: device buffer<{ty}>, ring: device buffer<{ty}>, reset: device buffer<u8>, y: device mut buffer<{ty}>, next: device mut buffer<{ty}>, p: P, id: global_id) {{
let i = id.x
if i < p.total {{
let h = p.w - 1u32
let l = p.t + h
let rest = i / p.c
let ch = i - rest * p.c
let b = rest / l
let q = rest - b * l
if q < p.t {{
let acc: f32 = 0.0
let live: u32 = 1u32
for j in 0..p.w {{
let at = q + h - j
if live == 1u32 {{
let xv: f32 = 0.0
if at < h {{
xv = ring[(b * h + at) * p.c + ch]
}} else {{
xv = x[(b * p.t + at - h) * p.c + ch]
if reset[b * p.t + at - h] != 0u {{
live = 0u32
}}
}}
acc = acc + xv * wt[ch * p.w + h - j]
}}
}}
y[(b * p.t + q) * p.c + ch] = acc
}} else {{
let at = q
let xv: f32 = 0.0
if at < h {{
xv = ring[(b * h + at) * p.c + ch]
}} else {{
xv = x[(b * p.t + at - h) * p.c + ch]
}}
let lo = max(at + 1u32, h) - h
for s in 0..(p.t - min(lo, p.t)) {{
if reset[b * p.t + lo + s] != 0u {{
xv = 0.0
}}
}}
next[(b * h + q - p.t) * p.c + ch] = xv
}}
}}
}}
"
    )
}

impl Gpu {
    /// One step of a depthwise causal convolution of `x`, `[batch, time, channels]`, by
    /// `weight`, `[channels, width]`, continuing from `ring`, `[batch, width - 1, channels]`,
    /// the inputs before `x`. A set `reset[b, t]` starts a new document at `t`, hiding every
    /// earlier input from it and later steps. Gives the output and the next ring.
    pub(crate) fn short_conv_dev(
        &self,
        [x, weight, ring, reset]: [&DeviceBuffer; 4],
        [batch, time, channels, width]: [usize; 4],
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "short_conv";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, weight.dtype(), dtype)?;
        expect_dtype(op, ring.dtype(), dtype)?;
        expect_dtype(op, reset.dtype(), numina::DType::Bool)?;
        if width == 0 {
            return Err(DeviceError::InvalidShape { op });
        }
        let held = width - 1;
        let bad = || DeviceError::SizeOverflow { op };
        let span = time.checked_add(held).ok_or(bad())?;
        let total = batch
            .checked_mul(span)
            .and_then(|n| n.checked_mul(channels))
            .ok_or(bad())?;
        expect_len(op, x.len(), batch * time * channels)?;
        expect_len(op, weight.len(), channels * width)?;
        expect_len(op, ring.len(), batch * held * channels)?;
        expect_len(op, reset.len(), batch * time)?;
        let y = self.alloc_dev_dtype(batch * time * channels, dtype)?;
        let next = self.alloc_dev_dtype(batch * held * channels, dtype)?;
        if total == 0 {
            return Ok((y, next));
        }
        self.launch_groups(
            Kernel::new("short_conv", ty),
            || Ok(source(ty)),
            &[x, weight, ring, reset, &y, &next],
            &[
                count(op, total)?,
                count(op, time)?,
                count(op, channels)?,
                count(op, width)?,
            ],
            groups_for(op, total)?,
        )?;
        Ok((y, next))
    }
}
