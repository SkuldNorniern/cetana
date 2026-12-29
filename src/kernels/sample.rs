use numina::DType;
use zengpu::hal::Scalar;

use super::launch::count;
use super::walk::float_buffer;
use crate::device::{CaptureFault, DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

/// How [`Gpu::sample_rows_dev`] draws a token from each row of logits.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SampleSettings {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub seed: u32,
    pub step: u32,
}

const SEARCH_STEPS: u32 = 40;

fn source(ty: &str, device_step: bool) -> String {
    let (steps, step) = if device_step {
        ("steps: device buffer<i32>, ", "u32(steps[0])")
    } else {
        ("", "p.step")
    };
    format!(
        "push P {{ vocab: u32, temp: f32, top_k: u32, top_p: f32, seed: u32, step: u32 }}
@workgroup_size(256)
kernel sample_rows(x: device buffer<{ty}>, {steps}out: device mut buffer<i32>, p: P, id: global_id) {{
shared part: array<f32, 256>
shared pick: array<f32, 2>
let r = group_id().x
let lane = local_id().x
let row = r * p.vocab
let chunk = (p.vocab + 255u32) / 256u32
let lo_j = min(lane * chunk, p.vocab)
let hi_j = min(lo_j + chunk, p.vocab)
let mx: f32 = -3.0e38
let mn: f32 = 3.0e38
for j in lo_j..hi_j {{
let v = x[row + j]
mx = max(mx, v)
mn = min(mn, v)
}}
let top = workgroup_reduce_max(mx)
let bottom = workgroup_reduce_min(mn)
let temp = max(p.temp, 1.0e-6)
if p.temp <= 0.0 {{
let cand: f32 = 4.0e9
for j in lo_j..hi_j {{
if x[row + j] == top {{
cand = min(cand, f32(j))
}}
}}
let first = workgroup_reduce_min(cand)
if lane == 0u32 {{
out[r] = i32(first)
}}
}} else {{
let kfloor = (bottom - top) / temp
let kth = kfloor
if p.top_k > 0u32 {{
let lo = kfloor
let hi: f32 = 0.0
for it in 0..{SEARCH_STEPS}u32 {{
let mid = 0.5 * (lo + hi)
let c: f32 = 0.0
for j in lo_j..hi_j {{
if (x[row + j] - top) / temp >= mid {{
c = c + 1.0
}}
}}
let total = workgroup_reduce_add(c)
if total >= f32(p.top_k) {{
lo = mid
}} else {{
hi = mid
}}
}}
kth = lo
}}
let zk: f32 = 0.0
for j in lo_j..hi_j {{
let s = (x[row + j] - top) / temp
if s >= kth {{
zk = zk + exp(s)
}}
}}
let zkeep = workgroup_reduce_add(zk)
let nucleus = kth
if p.top_p < 1.0 {{
let lo = kth
let hi: f32 = 0.0
for it in 0..{SEARCH_STEPS}u32 {{
let mid = 0.5 * (lo + hi)
let m: f32 = 0.0
for j in lo_j..hi_j {{
let s = (x[row + j] - top) / temp
if s >= mid {{
m = m + exp(s)
}}
}}
let mass = workgroup_reduce_add(m)
if mass >= p.top_p * zkeep {{
lo = mid
}} else {{
hi = mid
}}
}}
nucleus = lo
}}
let w: f32 = 0.0
let last: f32 = -1.0
for j in lo_j..hi_j {{
let s = (x[row + j] - top) / temp
if s >= nucleus {{
w = w + exp(s)
last = f32(j)
}}
}}
part[lane] = w
barrier()
let total = workgroup_reduce_add(w)
let final_j = workgroup_reduce_max(last)
let h = p.seed ^ ({step} * 2654435769u32) ^ (r * 2246822519u32)
h = h ^ (h >> 16u32)
h = h * 2146121005u32
h = h ^ (h >> 15u32)
h = h * 2221713035u32
h = h ^ (h >> 16u32)
let want = f32(h >> 8u32) / 16777216.0 * total
if lane == 0u32 {{
let acc: f32 = 0.0
let sel: f32 = -1.0
let resid: f32 = 0.0
for t in 0..256u32 {{
if sel < 0.0 && acc + part[t] > want {{
sel = f32(t)
resid = want - acc
}}
acc = acc + part[t]
}}
pick[0] = sel
pick[1] = resid
}}
barrier()
let sel = pick[0]
if f32(lane) == sel {{
let acc: f32 = 0.0
let found: f32 = -1.0
for j in lo_j..hi_j {{
let s = (x[row + j] - top) / temp
if s >= nucleus {{
acc = acc + exp(s)
if found < 0.0 && acc > pick[1] {{
found = f32(j)
}}
}}
}}
out[r] = i32(select(found < 0.0, final_j, found))
}}
if sel < 0.0 && lane == 0u32 {{
out[r] = i32(final_j)
}}
}}
}}
"
    )
}

impl Gpu {
    /// One token index per row of `rows` rows of `vocab` logits: the first maximum when the
    /// temperature is not positive, otherwise a draw from the softmax of the logits over
    /// the temperature, limited to the `top_k` largest and the smallest nucleus holding
    /// `top_p` of the mass. The uniform draw comes from `seed`, `step` and the row, or with
    /// `steps` from the step held in its single `I32` element, so a recording replays a
    /// fresh draw for each step it is given.
    pub(crate) fn sample_rows_dev(
        &self,
        logits: &DeviceBuffer,
        rows: usize,
        vocab: usize,
        settings: SampleSettings,
        steps: Option<&DeviceBuffer>,
    ) -> DeviceResult<DeviceBuffer> {
        if steps.is_none() {
            self.note_fault(CaptureFault::HostRandom);
        }
        let op = "sample_rows";
        let dtype = logits.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        if logits.len() != rows * vocab || vocab == 0 || vocab >= 1 << 24 {
            return Err(DeviceError::InvalidShape { op });
        }
        let out = self.alloc_dev_dtype(rows, DType::I32)?;
        if rows == 0 {
            return Ok(out);
        }
        let scalars = [
            count(op, vocab)?,
            Scalar::F32(settings.temperature),
            Scalar::U32(settings.top_k),
            Scalar::F32(settings.top_p),
            Scalar::U32(settings.seed),
            Scalar::U32(settings.step),
        ];
        if let Some(steps) = steps
            && (steps.dtype() != DType::I32 || steps.len() != 1)
        {
            return Err(DeviceError::InvalidShape { op });
        }
        let mut buffers = vec![logits];
        buffers.extend(steps);
        buffers.push(&out);
        self.launch_groups(
            Kernel::new("sample_rows", ty).with(u64::from(steps.is_some())),
            || Ok(source(ty, steps.is_some())),
            &buffers,
            &scalars,
            u32::try_from(rows).map_err(|_| DeviceError::SizeOverflow { op })?,
        )?;
        Ok(out)
    }
}
