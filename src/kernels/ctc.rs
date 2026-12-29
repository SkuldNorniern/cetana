use numina::DType;
use zengpu::hal::Scalar;

use super::launch::count;
use super::walk::float_buffer;
use crate::device::{
    DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype, expect_len,
};

/// Lattice states the two rows in workgroup memory can hold.
const MAX_WIDTH: usize = 2048;
const NEG_INF: &str = "bitcast_f32(4286578688u32)";
const NAN: &str = "bitcast_f32(2143289344u32)";

/// `acc = ln(exp(acc) + exp(term))`, with names kept apart by `tag`.
fn log_add(tag: &str, term: &str) -> String {
    format!(
        "let v{tag}: f32 = {term}
let hi{tag} = select(v{tag} > acc, v{tag}, acc)
let lo{tag} = select(v{tag} > acc, acc, v{tag})
acc = hi{tag} + log(1.0 + exp(select(hi{tag} > {NEG_INF}, lo{tag} - hi{tag}, 0.0)))
"
    )
}

/// `name`, the class of state `state`: the blank for even states, else a target.
fn label(name: &str, state: &str) -> String {
    format!(
        "let {name}: i32 = i32(p.blank)
if ({state}) % 2u32 == 1u32 {{
{name} = targets[n * p.slots + ({state}) / 2u32]
}}
"
    )
}

/// Reads the lengths of item `n` and checks them and its targets, leaving `frames` at zero
/// for an item that is out of bounds.
const PROLOGUE: &str = "let n = group_id().x
let lane = local_id().x
let tn = ilen[n]
let ln = tlen[n]
let fits = tn >= 1 && tn <= i32(p.frames) && ln >= 0 && ln <= i32(p.slots)
let used = u32(select(fits, ln, ln - ln))
let local_bad: f32 = 0.0
for c in 0..(used + 255u32) / 256u32 {
let j = lane + c * 256u32
if j < used {
let y = targets[n * p.slots + j]
let wrong = y < 0 || y >= i32(p.classes) || y == i32(p.blank)
local_bad = select(wrong, 1.0, local_bad)
}
}
let bad = workgroup_reduce_max(local_bad)
let valid = fits && bad < 0.5
let width = 2u32 * p.slots + 1u32
let wn = 2u32 * used + 1u32
let chunks = (wn + 255u32) / 256u32
";

const PUSH: &str = "push P { frames: u32, batch: u32, classes: u32, slots: u32, blank: u32 }";

fn forward_source(ty: &str, cap: usize) -> String {
    let own = label("lab", "j");
    let skip = label("back", "j - 2u32");
    let one = log_add("1", "rows[prev + j - 1u32]");
    let two = log_add("2", "rows[prev + j - 2u32]");
    let end = log_add("3", "rows[last + wn - 2u32]");
    let size = 2 * cap;
    format!(
        "{PUSH}
@workgroup_size(256)
kernel ctc_forward(x: device buffer<{ty}>, targets: device buffer<i32>, ilen: device buffer<i32>, tlen: device buffer<i32>, alpha: device mut buffer<f32>, loss: device mut buffer<f32>, p: P, id: global_id) {{
shared rows: array<f32, {size}>
{PROLOGUE}let steps = u32(select(fits, tn, tn - tn))
for t in 0..steps {{
let base = (n * p.frames + t) * width
let cur = (t % 2u32) * {cap}u32
let prev = ((t + 1u32) % 2u32) * {cap}u32
for c in 0..chunks {{
let j = lane + c * 256u32
if valid && j < wn {{
{own}let acc: f32 = select(j < 2u32, 0.0, {NEG_INF})
if t > 0u32 {{
acc = rows[prev + j]
if j >= 1u32 {{
{one}}}
if j >= 2u32 && j % 2u32 == 1u32 {{
{skip}if back != lab {{
{two}}}
}}
}}
let next = acc + x[(t * p.batch + n) * p.classes + u32(lab)]
rows[cur + j] = next
alpha[base + j] = next
}}
}}
barrier()
}}
if lane == 0u32 {{
let value: f32 = {NAN}
if valid {{
let last = ((steps - 1u32) % 2u32) * {cap}u32
let acc: f32 = rows[last + wn - 1u32]
if wn > 1u32 {{
{end}}}
value = -acc
}}
loss[n] = value
}}
}}
"
    )
}

fn backward_source(ty: &str, cap: usize) -> String {
    let size = 2 * cap;
    let own = label("lab", "j");
    let next = label("lab1", "j + 1u32");
    let skip = label("lab2", "j + 2u32");
    let scatter = label("lab", "s");
    let end = log_add("3", "alpha[last + wn - 2u32]");
    let one = log_add("1", "rows[from + j + 1u32] + x[row + u32(lab1)]");
    let two = log_add("2", "rows[from + j + 2u32] + x[row + u32(lab2)]");
    format!(
        "{PUSH}
@workgroup_size(256)
kernel ctc_backward(x: device buffer<{ty}>, targets: device buffer<i32>, ilen: device buffer<i32>, tlen: device buffer<i32>, alpha: device buffer<f32>, g: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {{
shared rows: array<f32, {size}>
{PROLOGUE}let steps = u32(select(fits && g[n] != 0.0, tn, tn - tn))
let ll: f32 = 0.0
if valid && steps > 0u32 {{
let last = (n * p.frames + steps - 1u32) * width
let acc: f32 = alpha[last + wn - 1u32]
if wn > 1u32 {{
{end}}}
ll = acc
}}
for k in 0..steps {{
let t = steps - 1u32 - k
let into = (k % 2u32) * {cap}u32
let from = ((k + 1u32) % 2u32) * {cap}u32
for c in 0..chunks {{
let j = lane + c * 256u32
if valid && j < wn {{
let acc: f32 = select(j + 2u32 >= wn, 0.0, {NEG_INF})
if k > 0u32 {{
let row = ((t + 1u32) * p.batch + n) * p.classes
{own}acc = rows[from + j] + x[row + u32(lab)]
if j + 1u32 < wn {{
{next}{one}}}
if j % 2u32 == 1u32 && j + 2u32 < wn {{
{skip}if lab2 != lab {{
{two}}}
}}
}}
rows[into + j] = acc
}}
}}
barrier()
if valid && lane == 0u32 {{
let row = (t * p.batch + n) * p.classes
let base = (n * p.frames + t) * width
for s in 0..wn {{
{scatter}let at = row + u32(lab)
out[at] = out[at] - g[n] * exp(alpha[base + s] + rows[into + s] - ll)
}}
}}
}}
if lane == 0u32 && select(valid, 0u32, 1u32) == 1u32 {{
for k in 0..p.classes {{
out[n * p.classes + k] = {NAN}
}}
}}
}}
"
    )
}

/// Sizes of a CTC problem: log-probabilities `[frames, batch, classes]` and targets
/// `[batch, slots]`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CtcShape {
    pub frames: usize,
    pub batch: usize,
    pub classes: usize,
    pub slots: usize,
    pub blank: usize,
}

impl CtcShape {
    /// Lattice states of the longest target.
    pub(crate) fn width(&self) -> usize {
        2 * self.slots + 1
    }

    fn scalars(&self, op: &'static str) -> DeviceResult<[Scalar; 5]> {
        Ok([
            count(op, self.frames)?,
            count(op, self.batch)?,
            count(op, self.classes)?,
            count(op, self.slots)?,
            count(op, self.blank)?,
        ])
    }

    /// Workgroup row length of the kernels.
    fn row(&self, op: &'static str) -> DeviceResult<usize> {
        if self.width() > MAX_WIDTH {
            return Err(DeviceError::NoKernelForOp { op });
        }
        Ok(self.width().next_power_of_two())
    }

    fn lattice(&self, op: &'static str) -> DeviceResult<usize> {
        let len = self
            .batch
            .checked_mul(self.frames)
            .and_then(|n| n.checked_mul(self.width()))
            .ok_or(DeviceError::SizeOverflow { op })?;
        count(op, len)?;
        Ok(len)
    }
}

impl Gpu {
    fn check_ctc(
        &self,
        op: &'static str,
        x: &DeviceBuffer,
        items: [&DeviceBuffer; 3],
        shape: &CtcShape,
    ) -> DeviceResult<&'static str> {
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let total = shape
            .frames
            .checked_mul(shape.batch)
            .and_then(|n| n.checked_mul(shape.classes))
            .ok_or(DeviceError::SizeOverflow { op })?;
        count(op, total)?;
        expect_len(op, x.len(), total)?;
        for item in items {
            expect_dtype(op, item.dtype(), DType::I32)?;
        }
        expect_len(op, items[0].len(), shape.batch * shape.slots)?;
        expect_len(op, items[1].len(), shape.batch)?;
        expect_len(op, items[2].len(), shape.batch)?;
        Ok(ty)
    }

    /// Per-item CTC loss and forward lattice `[batch, frames, width]`, both `f32`. An item
    /// whose lengths or targets are out of bounds gets a NaN loss. Targets may have up to
    /// 1023 slots.
    pub(crate) fn ctc_forward_dev(
        &self,
        x: &DeviceBuffer,
        items: [&DeviceBuffer; 3],
        shape: &CtcShape,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "ctc_loss";
        let ty = self.check_ctc(op, x, items, shape)?;
        let lattice = shape.lattice(op)?;
        let cap = shape.row(op)?;
        let loss = self.alloc_dev_dtype(shape.batch, DType::F32)?;
        let alpha = self.alloc_dev_dtype(lattice, DType::F32)?;
        if shape.batch == 0 {
            return Ok((loss, alpha));
        }
        let [targets, ilen, tlen] = items;
        self.launch_groups(
            Kernel::new("ctc_forward", ty).with(cap as u64),
            || Ok(forward_source(ty, cap)),
            &[x, targets, ilen, tlen, &alpha, &loss],
            &shape.scalars(op)?,
            u32::try_from(shape.batch).map_err(|_| DeviceError::SizeOverflow { op })?,
        )?;
        Ok((loss, alpha))
    }

    /// Gradient in `f32` of [`Gpu::ctc_forward_dev`] with respect to the
    /// log-probabilities, given the `f32` gradient `g` of each item's loss.
    pub(crate) fn ctc_backward_dev(
        &self,
        x: &DeviceBuffer,
        items: [&DeviceBuffer; 3],
        [alpha, g]: [&DeviceBuffer; 2],
        shape: &CtcShape,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "ctc_loss_backward";
        let ty = self.check_ctc(op, x, items, shape)?;
        for t in [alpha, g] {
            expect_dtype(op, t.dtype(), DType::F32)?;
        }
        expect_len(op, alpha.len(), shape.lattice(op)?)?;
        let cap = shape.row(op)?;
        expect_len(op, g.len(), shape.batch)?;
        let out = self.fill_dev(x.len(), 0.0, DType::F32)?;
        if x.is_empty() {
            return Ok(out);
        }
        let [targets, ilen, tlen] = items;
        self.launch_groups(
            Kernel::new("ctc_backward", ty).with(cap as u64),
            || Ok(backward_source(ty, cap)),
            &[x, targets, ilen, tlen, alpha, g, &out],
            &shape.scalars(op)?,
            u32::try_from(shape.batch).map_err(|_| DeviceError::SizeOverflow { op })?,
        )?;
        Ok(out)
    }
}
