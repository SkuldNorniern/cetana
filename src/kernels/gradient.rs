use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, Gpu, Result, expect_dtype, expect_len};

fn softmax_source(ty: &str, log: bool) -> String {
    let (term, write) = if log {
        ("dy[row + j]", "dy[row + j] - exp(y[row + j]) * s")
    } else {
        ("dy[row + j] * y[row + j]", "y[row + j] * (dy[row + j] - s)")
    };
    format!(
        "push P {{ n: u32 }}
@workgroup_size(256)
kernel softmax_backward(y: device buffer<{ty}>, dy: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
let r = group_id().x
let lane = local_id().x
let row = r * p.n
let chunks = (p.n + 255u32) / 256u32
let acc: f32 = 0.0
for c in 0..chunks {{
let j = lane + c * 256u32
if j < p.n {{
acc = acc + {term}
}}
}}
let s = workgroup_reduce_add(acc)
for c in 0..chunks {{
let j = lane + c * 256u32
if j < p.n {{
out[row + j] = {write}
}}
}}
}}
"
    )
}

fn gelu_source(ty: &str) -> String {
    format!(
        "push P {{ n: u32 }}
@workgroup_size(256)
kernel gelu_backward(x: device buffer<{ty}>, dy: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
let i = id.x
if i < p.n {{
let v = x[i]
let v2 = v * v
let t = tanh(0.7978845608028654 * (v + 0.044715 * v2 * v))
let slope = 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * v2)
out[i] = dy[i] * slope
}}
}}
"
    )
}

const SUM_SQ_GROUPS: usize = 64;

fn sum_sq_source(ty: &str) -> String {
    format!(
        "push P {{ n: u32, slot: u32 }}
@workgroup_size(256)
kernel sum_squares(x: device buffer<{ty}>, parts: device mut buffer<f32>, p: P, id: global_id) {{
let g = group_id().x
let lane = local_id().x
let acc: f32 = 0.0
let stride = 64u32 * 256u32
let chunks = (p.n + stride - 1u32) / stride
for c in 0..chunks {{
let j = g * 256u32 + lane + c * stride
if j < p.n {{
acc = acc + x[j] * x[j]
}}
}}
let total = workgroup_reduce_add(acc)
if lane == 0u32 {{
parts[p.slot * 64u32 + g] = total
}}
}}
"
    )
}

impl Gpu {
    /// Writes the sum of squares of `x` as 64 partial sums to slot `slot` of `parts`.
    pub(crate) fn sum_squares_dev(
        &self,
        x: &DeviceBuffer,
        parts: &DeviceBuffer,
        slot: usize,
    ) -> Result<()> {
        let op = "sum_squares";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, parts.dtype(), numina::DType::F32)?;
        if (slot + 1) * SUM_SQ_GROUPS > parts.len() {
            return Err(DeviceError::InvalidShape { op });
        }
        self.launch_groups(
            &format!("sum_squares_{ty}"),
            &sum_sq_source(ty),
            &[x, parts],
            &[count(op, x.len())?, count(op, slot)?],
            SUM_SQ_GROUPS as u32,
        )
    }

    /// Sum of squares of every element of `tensors` as a one-element `f32` buffer.
    pub(crate) fn sum_squares_many_dev(&self, tensors: &[&DeviceBuffer]) -> Result<DeviceBuffer> {
        let live: Vec<&DeviceBuffer> = tensors.iter().copied().filter(|x| !x.is_empty()).collect();
        if live.is_empty() {
            return self.zeros_dev(1);
        }
        let parts = self.alloc_dev_dtype(live.len() * SUM_SQ_GROUPS, numina::DType::F32)?;
        for (slot, x) in live.iter().enumerate() {
            self.sum_squares_dev(x, &parts, slot)?;
        }
        self.reduce_rows_dev(
            super::ReduceKind::Sum,
            &parts,
            0,
            1,
            live.len() * SUM_SQ_GROUPS,
        )
    }

    /// Gradient of softmax (or log-softmax when `log`) over each of `rows` rows of `n`
    /// outputs `y`, given the output gradient `dy`.
    pub(crate) fn softmax_backward_dev(
        &self,
        y: &DeviceBuffer,
        dy: &DeviceBuffer,
        rows: usize,
        n: usize,
        log: bool,
    ) -> Result<DeviceBuffer> {
        let op = "softmax_backward";
        let dtype = y.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, dy.dtype(), dtype)?;
        expect_len(op, y.len(), rows * n)?;
        expect_len(op, dy.len(), rows * n)?;
        let out = self.alloc_dev_dtype(rows * n, dtype)?;
        if rows * n == 0 {
            return Ok(out);
        }
        self.launch_groups(
            &format!("softmax_backward_{ty}_{log}"),
            &softmax_source(ty, log),
            &[y, dy, &out],
            &[count(op, n)?],
            u32::try_from(rows).map_err(|_| DeviceError::SizeOverflow { op })?,
        )?;
        Ok(out)
    }

    /// Gradient of tanh-approximated GELU at `x`, given the output gradient `dy`.
    pub(crate) fn gelu_backward_dev(
        &self,
        x: &DeviceBuffer,
        dy: &DeviceBuffer,
    ) -> Result<DeviceBuffer> {
        let op = "gelu_backward";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, dy.dtype(), dtype)?;
        expect_len(op, dy.len(), x.len())?;
        let out = self.alloc_dev_dtype(x.len(), dtype)?;
        if x.is_empty() {
            return Ok(out);
        }
        self.launch_groups(
            &format!("gelu_backward_{ty}"),
            &gelu_source(ty),
            &[x, dy, &out],
            &[count(op, x.len())?],
            groups_for(op, x.len())?,
        )?;
        Ok(out)
    }
}
