use numina::DType;
use zengpu::hal::Scalar;

use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{
    DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype, expect_len,
};

/// Scalars of one [`Gpu::adam_update_dev`] step; `keep` multiplies the weight before the
/// update and `l2` is the penalty added to the gradient.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdamScalars {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub l2: f32,
    pub keep: f32,
    pub bias1: f32,
    pub bias2: f32,
    /// One-based step count and `ln beta1`, `ln beta2` for a launch that corrects bias on
    /// the device from a skipped-step count.
    pub step: f32,
    pub ln_beta1: f32,
    pub ln_beta2: f32,
}

/// Scalars of one [`Gpu::sgd_update_dev`] step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SgdScalars {
    pub lr: f32,
    pub momentum: f32,
    pub l2: f32,
    pub nesterov: bool,
    pub first: bool,
}

/// One step of a rule from [`Gpu::rule_update_dev`]; `l2` is the penalty added to the
/// gradient.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RuleStep {
    RmsProp {
        lr: f32,
        alpha: f32,
        eps: f32,
        momentum: f32,
        l2: f32,
        centered: bool,
    },
    Adagrad {
        rate: f32,
        eps: f32,
        l2: f32,
    },
    Lion {
        lr: f32,
        beta1: f32,
        beta2: f32,
        keep: f32,
    },
    /// `w * keep + g * rest`: a moving average of `g` kept in `w`.
    Blend {
        keep: f32,
        rest: f32,
    },
    /// `w * keep - g * lr` for a finished direction `g`.
    Apply {
        lr: f32,
        keep: f32,
    },
    /// Muon's momentum in the one slot, and its update direction, Nesterov or not, written
    /// to `w`.
    MuonMomentum {
        momentum: f32,
        nesterov: bool,
    },
}

impl RuleStep {
    fn state_slots(&self) -> usize {
        match *self {
            RuleStep::RmsProp {
                momentum, centered, ..
            } => 1 + usize::from(centered) + usize::from(momentum > 0.0),
            RuleStep::Adagrad { .. } | RuleStep::Lion { .. } | RuleStep::MuonMomentum { .. } => 1,
            RuleStep::Blend { .. } | RuleStep::Apply { .. } => 0,
        }
    }

    fn variant(&self) -> u64 {
        match *self {
            RuleStep::RmsProp {
                momentum, centered, ..
            } => u64::from(centered) | u64::from(momentum > 0.0) << 1,
            RuleStep::Adagrad { .. } => 4,
            RuleStep::Lion { .. } => 5,
            RuleStep::Blend { .. } => 6,
            RuleStep::Apply { .. } => 7,
            RuleStep::MuonMomentum { nesterov, .. } => 8 | u64::from(nesterov) << 4,
        }
    }

    fn scalars(&self) -> Vec<f32> {
        match *self {
            RuleStep::RmsProp {
                lr,
                alpha,
                eps,
                momentum,
                l2,
                ..
            } => vec![lr, alpha, eps, momentum, l2],
            RuleStep::Adagrad { rate, eps, l2 } => vec![rate, eps, l2],
            RuleStep::Lion {
                lr,
                beta1,
                beta2,
                keep,
            } => vec![lr, beta1, beta2, keep],
            RuleStep::Blend { keep, rest } => vec![keep, rest],
            RuleStep::Apply { lr, keep } => vec![lr, keep],
            RuleStep::MuonMomentum { momentum, .. } => vec![momentum],
        }
    }

    fn source(&self, weight: &str, grad: &str) -> String {
        let names: &[&str] = match self {
            RuleStep::RmsProp { .. } => &["lr", "alpha", "eps", "momentum", "l2"],
            RuleStep::Adagrad { .. } => &["rate", "eps", "l2"],
            RuleStep::Lion { .. } => &["lr", "beta1", "beta2", "keep"],
            RuleStep::Blend { .. } => &["keep", "rest"],
            RuleStep::Apply { .. } => &["lr", "keep"],
            RuleStep::MuonMomentum { .. } => &["momentum"],
        };
        let mut push = String::from("push P { n: u32");
        for name in names {
            push.push_str(&format!(", {name}: f32"));
        }
        push.push_str(" }");
        let slots = self.state_slots();
        let mut params = String::new();
        for k in 0..slots {
            params.push_str(&format!("s{k}: device mut buffer<f32>, "));
        }
        let body = match *self {
            RuleStep::RmsProp {
                momentum, centered, ..
            } => {
                let mut b = String::from(
                    "let gv = g[i] + p.l2 * wv
let sq = s0[i] * p.alpha + gv * gv * (1.0 - p.alpha)
s0[i] = sq
let den: f32 = sq
",
                );
                let mut next = 1;
                if centered {
                    b.push_str(&format!(
                        "let mean = s{next}[i] * p.alpha + gv * (1.0 - p.alpha)
s{next}[i] = mean
den = sq - mean * mean
"
                    ));
                    next += 1;
                }
                b.push_str(
                    "let dir: f32 = gv / (sqrt(den) + p.eps)
",
                );
                if momentum > 0.0 {
                    b.push_str(&format!(
                        "let carried = s{next}[i] * p.momentum + dir
s{next}[i] = carried
dir = carried
"
                    ));
                }
                b.push_str(
                    "w[i] = wv - p.lr * dir
",
                );
                b
            }
            RuleStep::Adagrad { .. } => String::from(
                "let gv = g[i] + p.l2 * wv
let total = s0[i] + gv * gv
s0[i] = total
w[i] = wv - gv / (sqrt(total) + p.eps) * p.rate
",
            ),
            RuleStep::Lion { .. } => String::from(
                "let gv = g[i]
let m = s0[i]
let c = m * p.beta1 + gv * (1.0 - p.beta1)
let dir = select(c > 0.0, 1.0, select(c < 0.0, -1.0, 0.0))
w[i] = wv * p.keep - dir * p.lr
s0[i] = m * p.beta2 + gv * (1.0 - p.beta2)
",
            ),
            RuleStep::Blend { .. } => String::from("w[i] = wv * p.keep + g[i] * p.rest\n"),
            RuleStep::Apply { .. } => String::from("w[i] = wv * p.keep - g[i] * p.lr\n"),
            RuleStep::MuonMomentum { nesterov, .. } => {
                let dir = if nesterov {
                    "gv * (1.0 - p.momentum) + buf * p.momentum"
                } else {
                    "buf"
                };
                format!(
                    "let gv = g[i]
let buf = s0[i] * p.momentum + gv * (1.0 - p.momentum)
s0[i] = buf
w[i] = {dir}
"
                )
            }
        };
        format!(
            "{push}
@workgroup_size(256)
kernel rule(w: device mut buffer<{weight}>, g: device buffer<{grad}>, {params}p: P, id: global_id) {{
let i = id.x
if i < p.n {{
let wv = w[i]
{body}}}
}}
"
        )
    }
}

fn sgd_source(weight: &str, grad: &str) -> String {
    format!(
        "push P {{ n: u32, lr: f32, momentum: f32, l2: f32, nesterov: f32, first: f32 }}
@workgroup_size(256)
kernel sgd(w: device mut buffer<{weight}>, g: device buffer<{grad}>, buf: device mut buffer<f32>, p: P, id: global_id) {{
let i = id.x
if i < p.n {{
let wv = w[i]
let gv = g[i] + p.l2 * wv
let carried = p.momentum * buf[i] + gv
let b = select(p.first > 0.5, gv, carried)
buf[i] = b
let step = select(p.momentum > 0.0, select(p.nesterov > 0.5, gv + p.momentum * b, b), gv)
w[i] = wv - p.lr * step
}}
}}
"
    )
}

pub(super) fn expect_same_len<const N: usize>(
    op: &'static str,
    weight: &DeviceBuffer,
    others: [&DeviceBuffer; N],
) -> DeviceResult<()> {
    for buf in others {
        expect_len(op, buf.len(), weight.len())?;
    }
    Ok(())
}

fn check(
    op: &'static str,
    weight: &DeviceBuffer,
    grad: &DeviceBuffer,
    state: &[&DeviceBuffer],
) -> DeviceResult<(&'static str, &'static str)> {
    let wt = float_buffer(weight.dtype()).ok_or(DeviceError::UnsupportedDType {
        dtype: weight.dtype(),
    })?;
    let gt = float_buffer(grad.dtype()).ok_or(DeviceError::UnsupportedDType {
        dtype: grad.dtype(),
    })?;
    expect_len(op, grad.len(), weight.len())?;
    for buf in state {
        expect_dtype(op, buf.dtype(), DType::F32)?;
        expect_len(op, buf.len(), weight.len())?;
    }
    Ok((wt, gt))
}

impl Gpu {
    /// One `step` of a rule on `weight` in place, with its `f32` state buffers in `state`
    /// in the order the rule keeps its slots: second moment, then the gradient mean when
    /// centered, then the momentum buffer.
    pub(crate) fn rule_update_dev(
        &self,
        weight: &DeviceBuffer,
        grad: &DeviceBuffer,
        state: &[&DeviceBuffer],
        step: RuleStep,
    ) -> DeviceResult<()> {
        let op = "rule_update";
        let (wt, gt) = check(op, weight, grad, state)?;
        if state.len() != step.state_slots() {
            return Err(DeviceError::InvalidShape { op });
        }
        if weight.is_empty() {
            return Ok(());
        }
        let mut scalars = vec![count(op, weight.len())?];
        scalars.extend(step.scalars().into_iter().map(Scalar::F32));
        weight.note_write();
        let mut buffers = vec![weight, grad];
        for buf in state {
            buf.note_write();
            buffers.push(buf);
        }
        self.launch_groups(
            Kernel::new("rule_update", wt).alt(gt).with(step.variant()),
            || Ok(step.source(wt, gt)),
            &buffers,
            &scalars,
            groups_for(op, weight.len())?,
        )
    }

    /// One SGD step on `weight` in place, with the momentum buffer `buf` in `f32`.
    pub(crate) fn sgd_update_dev(
        &self,
        weight: &DeviceBuffer,
        grad: &DeviceBuffer,
        buf: &DeviceBuffer,
        s: SgdScalars,
    ) -> DeviceResult<()> {
        let op = "sgd_update";
        let (wt, gt) = check(op, weight, grad, &[buf])?;
        if weight.is_empty() {
            return Ok(());
        }
        let flag = |on: bool| Scalar::F32(if on { 1.0 } else { 0.0 });
        let scalars = [
            count(op, weight.len())?,
            Scalar::F32(s.lr),
            Scalar::F32(s.momentum),
            Scalar::F32(s.l2),
            flag(s.nesterov),
            flag(s.first),
        ];
        weight.note_write();
        buf.note_write();
        self.launch_groups(
            Kernel::new("sgd", wt).alt(gt),
            || Ok(sgd_source(wt, gt)),
            &[weight, grad, buf],
            &scalars,
            groups_for(op, weight.len())?,
        )
    }
}
