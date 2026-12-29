use std::fmt::Write;

use zengpu::hal::Scalar;

use super::launch::count;
use super::update::AdamScalars;
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};

/// Tensors one sum-of-squares launch can take: a kernel gets at most 32 parameters, and
/// tensors that start inside their buffer need one more each.
pub(crate) fn sum_sq_slots(xs: &[Span<'_>]) -> usize {
    if offset(xs) { 10 } else { 15 }
}

/// Tensors one scaling launch can take, like [`sum_sq_slots`].
pub(crate) fn scale_slots(xs: &[Span<'_>]) -> usize {
    if offset(xs) { 7 } else { 10 }
}

fn offset(xs: &[Span<'_>]) -> bool {
    xs.iter().any(|x| x.at != 0)
}

fn push_counts(s: &mut String, slots: usize, offset: bool) {
    for i in 0..slots {
        let _ = write!(s, ", n{i}: u32");
        if offset {
            let _ = write!(s, ", f{i}: u32");
        }
    }
}

fn at(i: usize, offset: bool) -> String {
    match offset {
        true => format!("p.f{i} + "),
        false => String::new(),
    }
}
const ADAM_SLOTS: usize = 5;
const ADAM_MASTER_SLOTS: usize = 4;
const ADAM_COUNTED_MASTER_SLOTS: usize = 3;

/// Tensors one Adam launch takes; master copies, a skip flag, a skipped-step count, a
/// gradient factor and a clock on the device leave room for fewer.
pub(crate) fn adam_slots(
    master: bool,
    skip: bool,
    counted: bool,
    scaled: bool,
    clocked: bool,
) -> usize {
    if clocked {
        if master {
            ADAM_MASTER_SLOTS
        } else {
            ADAM_SLOTS
        }
    } else if master && (counted || (skip && scaled)) {
        ADAM_COUNTED_MASTER_SLOTS
    } else if master || skip || counted || scaled {
        ADAM_MASTER_SLOTS
    } else {
        ADAM_SLOTS
    }
}
const SUM_SQ_GROUPS: usize = 64;

/// `len` elements of `buf` from element `at` on: a contiguous tensor that may share its
/// buffer with others.
#[derive(Clone, Copy)]
pub(crate) struct Span<'a> {
    pub buf: &'a DeviceBuffer,
    pub at: usize,
    pub len: usize,
}

fn check_spans(op: &'static str, spans: &[Span<'_>]) -> DeviceResult<()> {
    let inside = |x: &Span<'_>| {
        x.at.checked_add(x.len)
            .is_some_and(|end| end <= x.buf.len())
    };
    match spans.iter().all(inside) {
        true => Ok(()),
        false => Err(DeviceError::InvalidShape { op }),
    }
}

fn sum_sq_source(ty: &str, slots: usize, offset: bool) -> String {
    let mut s = String::from("push P { slot: u32");
    push_counts(&mut s, slots, offset);
    s.push_str(" }\n@workgroup_size(256)\nkernel sum_squares(");
    for i in 0..slots {
        let _ = write!(s, "x{i}: device buffer<{ty}>, ");
    }
    s.push_str("parts: device mut buffer<f32>, p: P, id: global_id) {\n");
    s.push_str("let t = group_id().x / 64u32\nlet g = group_id().x % 64u32\nlet lane = local_id().x\nlet n: u32 = 0u32\n");
    for i in 0..slots {
        let _ = writeln!(s, "if t == {i}u32 {{\nn = p.n{i}\n}}");
    }
    s.push_str("let acc: f32 = 0.0\nlet stride = 64u32 * 256u32\nlet chunks = (n + stride - 1u32) / stride\nfor c in 0..chunks {\nlet j = g * 256u32 + lane + c * stride\nif j < n {\nlet v: f32 = 0.0\n");
    for i in 0..slots {
        let _ = writeln!(s, "if t == {i}u32 {{\nv = x{i}[{}j]\n}}", at(i, offset));
    }
    s.push_str("acc = acc + v * v\n}\n}\nlet total = workgroup_reduce_add(acc)\nif lane == 0u32 {\nparts[(p.slot + t) * 64u32 + g] = total\n}\n}\n");
    s
}

fn scale_source(ty: &str, from_device: bool, slots: usize, offset: bool) -> String {
    let mut s = String::from(if from_device {
        "push P { pad: u32"
    } else {
        "push P { scale: f32"
    });
    push_counts(&mut s, slots, offset);
    s.push_str(" }\n@workgroup_size(256)\nkernel scale(");
    for i in 0..slots {
        let _ = write!(
            s,
            "x{i}: device buffer<{ty}>, o{i}: device mut buffer<{ty}>, "
        );
    }
    let factor = if from_device { "s[0]" } else { "p.scale" };
    if from_device {
        s.push_str("s: device buffer<f32>, ");
    }
    s.push_str("p: P, id: global_id) {\nlet t = group_id().y\nlet i = id.x\n");
    for k in 0..slots {
        let _ = writeln!(
            s,
            "if t == {k}u32 && i < p.n{k} {{\no{k}[i] = x{k}[{}i] * {factor}\n}}",
            at(k, offset)
        );
    }
    s.push_str("}\n");
    s
}

fn clip_scale_source() -> String {
    String::from(
        "push P { max_norm: f32, eps: f32 }
@workgroup_size(256)
kernel clip_scale(sumsq: device buffer<f32>, norm: device mut buffer<f32>, scale: device mut buffer<f32>, p: P, id: global_id) {
if id.x == 0u32 {
let n = sqrt(sumsq[0])
let s: f32 = 1.0
let ratio = p.max_norm / (n + p.eps)
if n - n == 0.0 && ratio < 1.0 {
s = ratio
}
norm[0] = n
scale[0] = s
}
}
",
    )
}

/// `1 - beta^t` for `t = p.t - skipped[0]`, as `-expm1(t * ln beta)`: a Taylor series near
/// zero keeps the small corrections of early steps exact to f32 rounding.
fn bias_correction(k: &str, t: &str) -> String {
    format!(
        "let bias_x{k} = ({t}) * ln_b{k}
let bias_s{k} = bias_x{k} * (1.0 + bias_x{k} * (0.5 + bias_x{k} * (0.16666667 + bias_x{k} * (0.041666668 + bias_x{k} * (0.008333334 + bias_x{k} * (0.0013888889 + bias_x{k} * (0.0001984127 + bias_x{k} * 0.0000248015873)))))))
let bias{k} = 0.0 - select(bias_x{k} > -0.5, bias_s{k}, exp(bias_x{k}) - 1.0)
"
    )
}

fn adam_source(
    weight: &str,
    grad: &str,
    master: bool,
    skip: bool,
    counted: bool,
    scaled: bool,
    clocked: bool,
) -> String {
    let slots = adam_slots(master, skip, counted, scaled, clocked);
    let mut s = String::from(if clocked {
        "push P { "
    } else if counted {
        "push P { lr: f32, b1: f32, b2: f32, eps: f32, l2: f32, keep: f32, t: f32, ln_b1: f32, ln_b2: f32, "
    } else {
        "push P { step: f32, b1: f32, b2: f32, eps: f32, l2: f32, keep: f32, inv_bias2: f32, "
    });
    let lengths: Vec<String> = (0..slots).map(|i| format!("n{i}: u32")).collect();
    s.push_str(&lengths.join(", "));
    s.push_str(" }\n@workgroup_size(256)\nkernel adam(");
    for i in 0..slots {
        let _ = write!(
            s,
            "w{i}: device mut buffer<{weight}>, g{i}: device buffer<{grad}>, m{i}: device mut buffer<f32>, v{i}: device mut buffer<f32>, "
        );
        if master {
            let _ = write!(s, "s{i}: device mut buffer<f32>, ");
        }
    }
    if skip {
        s.push_str("skip: device buffer<f32>, ");
    }
    if counted {
        s.push_str("skipped: device buffer<f32>, ");
    }
    if scaled {
        s.push_str("grad_scale: device buffer<f32>, ");
    }
    if clocked {
        s.push_str(
            "lr_now: device buffer<f32>, step_now: device buffer<f32>, hyper: device buffer<f32>, ",
        );
    }
    s.push_str("p: P, id: global_id) {\nlet t = group_id().y\nlet i = id.x\n");
    if clocked {
        let t = if counted {
            "step_now[0] - skipped[0]"
        } else {
            "step_now[0]"
        };
        s.push_str(
            "let b1 = hyper[1]\nlet b2 = hyper[2]\nlet eps = hyper[3]\nlet l2 = hyper[4]\n\
             let ln_b1 = hyper[6]\nlet ln_b2 = hyper[7]\n\
             let lr = lr_now[0] * hyper[0]\nlet keep = 1.0 - lr * hyper[5]\n",
        );
        s.push_str(&bias_correction("1", t));
        s.push_str(&bias_correction("2", t));
        s.push_str("let step = lr / bias1\nlet ib2 = 1.0 / bias2\n");
    } else {
        s.push_str("let b1 = p.b1\nlet b2 = p.b2\nlet eps = p.eps\nlet l2 = p.l2\n");
        if counted {
            s.push_str("let ln_b1 = p.ln_b1\nlet ln_b2 = p.ln_b2\n");
            s.push_str(&bias_correction("1", "p.t - skipped[0]"));
            s.push_str(&bias_correction("2", "p.t - skipped[0]"));
            s.push_str("let keep = p.keep\nlet step = p.lr / bias1\nlet ib2 = 1.0 / bias2\n");
        } else {
            s.push_str("let keep = p.keep\nlet step = p.step\nlet ib2 = p.inv_bias2\n");
        }
    }
    let live = if skip { " && skip[0] == 0.0" } else { "" };
    let factor = if scaled { " * grad_scale[0]" } else { "" };
    for k in 0..slots {
        let (read, write) = if master {
            (format!("s{k}[i]"), format!("s{k}[i] = nw\nw{k}[i] = nw"))
        } else {
            (format!("w{k}[i]"), format!("w{k}[i] = nw"))
        };
        let _ = write!(
            s,
            "if t == {k}u32 && i < p.n{k}{live} {{
let wv = {read} * keep
let gv = g{k}[i]{factor} + l2 * wv
let mn = b1 * m{k}[i] + (1.0 - b1) * gv
let vn = b2 * v{k}[i] + (1.0 - b2) * gv * gv
m{k}[i] = mn
v{k}[i] = vn
let nw = wv - step * mn / (sqrt(vn * ib2) + eps)
{write}
}}
"
        );
    }
    s.push_str("}\n");
    s
}

enum Scale<'a> {
    Value(f32),
    Device(&'a DeviceBuffer),
}

/// The learning rate and one-based step count of an Adam launch, read from one-element
/// `f32` device buffers so a recorded launch replays with new values, and its constants
/// `[lr_scale, beta1, beta2, eps, l2, decay, ln beta1, ln beta2]`, read from `hyper`: the
/// rate is scaled by `lr_scale` and the weight decays by `decay` times it.
pub(crate) struct AdamClock<'a> {
    pub lr: &'a DeviceBuffer,
    pub step: &'a DeviceBuffer,
    pub hyper: &'a DeviceBuffer,
}

/// Number of constants an [`AdamClock`] reads from its `hyper` buffer.
pub(crate) const ADAM_HYPER: usize = 8;

/// One tensor of a multi-tensor Adam launch.
pub(crate) struct AdamSlot<'a> {
    pub weight: &'a DeviceBuffer,
    pub grad: &'a DeviceBuffer,
    pub m: &'a DeviceBuffer,
    pub v: &'a DeviceBuffer,
    /// `f32` copy of the weight that the update reads and writes, the weight then taking
    /// its rounded value. Every slot of one launch has one or none.
    pub master: Option<&'a DeviceBuffer>,
}

impl Gpu {
    /// Writes the sum of squares of each of `xs` as 64 partial sums at slot `slot + i` of
    /// `parts`. `xs` must hold at most [`sum_sq_slots`] tensors of one dtype.
    pub(crate) fn sum_squares_group_dev(
        &self,
        xs: &[Span<'_>],
        parts: &DeviceBuffer,
        slot: usize,
    ) -> DeviceResult<()> {
        let op = "sum_squares";
        let Some(first) = xs.first().map(|x| x.buf) else {
            return Ok(());
        };
        let dtype = first.dtype();
        check_spans(op, xs)?;
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, parts.dtype(), numina::DType::F32)?;
        let (slots, offset) = (sum_sq_slots(xs), offset(xs));
        if xs.len() > slots || (slot + xs.len()) * SUM_SQ_GROUPS > parts.len() {
            return Err(DeviceError::InvalidShape { op });
        }
        let mut buffers: Vec<&DeviceBuffer> = xs.iter().map(|x| x.buf).collect();
        buffers.resize(slots, first);
        buffers.push(parts);
        let mut scalars = vec![count(op, slot)?];
        for i in 0..slots {
            let (len, at) = xs.get(i).map_or((0, 0), |x| (x.len, x.at));
            if let Some(x) = xs.get(i) {
                expect_dtype(op, x.buf.dtype(), dtype)?;
            }
            scalars.push(count(op, len)?);
            if offset {
                scalars.push(count(op, at)?);
            }
        }
        let groups = u32::try_from(xs.len() * SUM_SQ_GROUPS)
            .map_err(|_| DeviceError::SizeOverflow { op })?;
        self.launch_groups(
            Kernel::new("sum_squares_multi", ty).with(u64::from(offset)),
            || Ok(sum_sq_source(ty, slots, offset)),
            &buffers,
            &scalars,
            groups,
        )
    }

    /// Each of `xs` times `scale`, as new buffers. `xs` must hold at most [`scale_slots`]
    /// buffers of one dtype.
    pub(crate) fn scale_group_dev(
        &self,
        xs: &[Span<'_>],
        scale: f32,
    ) -> DeviceResult<Vec<DeviceBuffer>> {
        self.scale_group_with(xs, Scale::Value(scale))
    }

    /// Each of `xs` times the one-element `f32` buffer `scale`, as new buffers, with no
    /// host read of the factor.
    pub(crate) fn scale_group_by_dev(
        &self,
        xs: &[Span<'_>],
        scale: &DeviceBuffer,
    ) -> DeviceResult<Vec<DeviceBuffer>> {
        expect_dtype("scale", scale.dtype(), numina::DType::F32)?;
        if scale.len() != 1 {
            return Err(DeviceError::InvalidShape { op: "scale" });
        }
        self.scale_group_with(xs, Scale::Device(scale))
    }

    /// The L2 norm and the clipping factor `min(1, max_norm / (norm + eps))` as one-element
    /// `f32` buffers, from the sum of squares `sumsq`. A norm that is not finite gives
    /// factor 1.
    pub(crate) fn clip_scale_dev(
        &self,
        sumsq: &DeviceBuffer,
        max_norm: f32,
        eps: f32,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "clip_scale";
        expect_dtype(op, sumsq.dtype(), numina::DType::F32)?;
        if sumsq.len() != 1 {
            return Err(DeviceError::InvalidShape { op });
        }
        let norm = self.alloc_dev_dtype(1, numina::DType::F32)?;
        let scale = self.alloc_dev_dtype(1, numina::DType::F32)?;
        self.launch_groups(
            Kernel::new("clip_scale", ""),
            || Ok(clip_scale_source()),
            &[sumsq, &norm, &scale],
            &[Scalar::F32(max_norm), Scalar::F32(eps)],
            1,
        )?;
        Ok((norm, scale))
    }

    fn scale_group_with(
        &self,
        xs: &[Span<'_>],
        scale: Scale<'_>,
    ) -> DeviceResult<Vec<DeviceBuffer>> {
        let op = "scale";
        let Some(first) = xs.first().map(|x| x.buf) else {
            return Ok(Vec::new());
        };
        let dtype = first.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let (slots, offset) = (scale_slots(xs), offset(xs));
        if xs.len() > slots {
            return Err(DeviceError::InvalidShape { op });
        }
        check_spans(op, xs)?;
        let mut outs = Vec::with_capacity(xs.len());
        for x in xs {
            expect_dtype(op, x.buf.dtype(), dtype)?;
            outs.push(self.alloc_dev_dtype(x.len, dtype)?);
        }
        let mut buffers: Vec<&DeviceBuffer> = Vec::new();
        for i in 0..slots {
            buffers.push(xs.get(i).map_or(first, |x| x.buf));
            buffers.push(outs.get(i).unwrap_or(&outs[0]));
        }
        let (mut scalars, from_device) = match scale {
            Scale::Value(v) => (vec![Scalar::F32(v)], false),
            Scale::Device(d) => {
                buffers.push(d);
                (vec![Scalar::U32(0)], true)
            }
        };
        let mut widest = 0;
        for i in 0..slots {
            let (len, at) = xs.get(i).map_or((0, 0), |x| (x.len, x.at));
            widest = widest.max(len);
            scalars.push(count(op, len)?);
            if offset {
                scalars.push(count(op, at)?);
            }
        }
        if widest == 0 {
            return Ok(outs);
        }
        let blocks =
            u32::try_from(widest.div_ceil(256)).map_err(|_| DeviceError::SizeOverflow { op })?;
        self.launch_grid(
            Kernel::new("scale_multi", ty).with(u64::from(from_device) | u64::from(offset) << 1),
            || Ok(scale_source(ty, from_device, slots, offset)),
            &buffers,
            &scalars,
            [blocks, slots as u32, 1],
        )?;
        Ok(outs)
    }

    /// One Adam step on every slot in place, doing nothing when the one-element `f32`
    /// buffer `skip` is not zero. Every gradient element is first multiplied by the
    /// one-element `f32` buffer `grad_scale`. `slots` must hold at most [`adam_slots`]
    /// entries that share weight and gradient dtypes and all have a master copy or none do.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn adam_group_dev(
        &self,
        slots: &[AdamSlot<'_>],
        s: AdamScalars,
        skip: Option<&DeviceBuffer>,
        skipped: Option<&DeviceBuffer>,
        grad_scale: Option<&DeviceBuffer>,
        clock: Option<AdamClock<'_>>,
    ) -> DeviceResult<()> {
        let op = "adam_update";
        let counted = skipped.is_some();
        let Some(first) = slots.first() else {
            return Ok(());
        };
        let with_master = first.master.is_some();
        let slot_count = adam_slots(
            with_master,
            skip.is_some(),
            counted,
            grad_scale.is_some(),
            clock.is_some(),
        );
        let (wd, gd) = (first.weight.dtype(), first.grad.dtype());
        let wt = float_buffer(wd).ok_or(DeviceError::UnsupportedDType { dtype: wd })?;
        let gt = float_buffer(gd).ok_or(DeviceError::UnsupportedDType { dtype: gd })?;
        if slots.len() > slot_count {
            return Err(DeviceError::InvalidShape { op });
        }
        let mut buffers: Vec<&DeviceBuffer> = Vec::new();
        let mut scalars = match &clock {
            Some(_) => Vec::new(),
            None => vec![
                Scalar::F32(if counted { s.lr } else { s.lr / s.bias1 }),
                Scalar::F32(s.beta1),
                Scalar::F32(s.beta2),
                Scalar::F32(s.eps),
                Scalar::F32(s.l2),
                Scalar::F32(s.keep),
            ],
        };
        if clock.is_some() {
        } else if counted {
            scalars.extend([
                Scalar::F32(s.step),
                Scalar::F32(s.ln_beta1),
                Scalar::F32(s.ln_beta2),
            ]);
        } else {
            scalars.push(Scalar::F32(1.0 / s.bias2));
        }
        let mut widest = 0;
        for i in 0..slot_count {
            let slot = slots.get(i).unwrap_or(first);
            if i < slots.len() {
                expect_dtype(op, slot.weight.dtype(), wd)?;
                expect_dtype(op, slot.grad.dtype(), gd)?;
                expect_dtype(op, slot.m.dtype(), numina::DType::F32)?;
                expect_dtype(op, slot.v.dtype(), numina::DType::F32)?;
                super::update::expect_same_len(op, slot.weight, [slot.grad, slot.m, slot.v])?;
            }
            buffers.extend([slot.weight, slot.grad, slot.m, slot.v]);
            if with_master {
                let master = slot.master.ok_or(DeviceError::InvalidShape { op })?;
                if i < slots.len() {
                    expect_dtype(op, master.dtype(), numina::DType::F32)?;
                    super::update::expect_same_len(op, slot.weight, [master])?;
                }
                buffers.push(master);
            } else if slot.master.is_some() {
                return Err(DeviceError::InvalidShape { op });
            }
            let len = if i < slots.len() {
                slot.weight.len()
            } else {
                0
            };
            widest = widest.max(len);
            scalars.push(count(op, len)?);
        }
        if widest == 0 {
            return Ok(());
        }
        if let Some(flag) = skip {
            expect_dtype(op, flag.dtype(), numina::DType::F32)?;
            if flag.len() != 1 {
                return Err(DeviceError::InvalidShape { op });
            }
            buffers.push(flag);
        }
        if let Some(count) = skipped {
            expect_dtype(op, count.dtype(), numina::DType::F32)?;
            if count.len() != 1 {
                return Err(DeviceError::InvalidShape { op });
            }
            buffers.push(count);
        }
        if let Some(factor) = grad_scale {
            expect_dtype(op, factor.dtype(), numina::DType::F32)?;
            if factor.len() != 1 {
                return Err(DeviceError::InvalidShape { op });
            }
            buffers.push(factor);
        }
        if let Some(clock) = &clock {
            for (scalar, len) in [(clock.lr, 1), (clock.step, 1), (clock.hyper, ADAM_HYPER)] {
                expect_dtype(op, scalar.dtype(), numina::DType::F32)?;
                if scalar.len() != len {
                    return Err(DeviceError::InvalidShape { op });
                }
                buffers.push(scalar);
            }
        }
        let blocks =
            u32::try_from(widest.div_ceil(256)).map_err(|_| DeviceError::SizeOverflow { op })?;
        for slot in slots {
            slot.weight.note_write();
            slot.m.note_write();
            slot.v.note_write();
            if let Some(master) = slot.master {
                master.note_write();
            }
        }
        self.launch_grid(
            Kernel::new("adam_multi", wt).alt(gt).with(
                u64::from(with_master)
                    | (u64::from(skip.is_some()) << 1)
                    | (u64::from(counted) << 2)
                    | (u64::from(clock.is_some()) << 3)
                    | (u64::from(grad_scale.is_some()) << 4),
            ),
            || {
                Ok(adam_source(
                    wt,
                    gt,
                    with_master,
                    skip.is_some(),
                    counted,
                    grad_scale.is_some(),
                    clock.is_some(),
                ))
            },
            &buffers,
            &scalars,
            [blocks, slot_count as u32, 1],
        )
    }
}
