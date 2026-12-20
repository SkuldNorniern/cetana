use numina::DType;
use zengpu::Scalar;

use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, Gpu, Result, expect_dtype, expect_len};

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
) -> Result<()> {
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
) -> Result<(&'static str, &'static str)> {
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
    /// One SGD step on `weight` in place, with the momentum buffer `buf` in `f32`.
    pub(crate) fn sgd_update_dev(
        &self,
        weight: &DeviceBuffer,
        grad: &DeviceBuffer,
        buf: &DeviceBuffer,
        s: SgdScalars,
    ) -> Result<()> {
        let op = "sgd_update";
        let (wt, gt) = check(op, weight, grad, &[buf])?;
        if weight.is_empty() {
            return Ok(());
        }
        let key = format!("sgd_{wt}_{gt}");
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
            &key,
            &sgd_source(wt, gt),
            &[weight, grad, buf],
            &scalars,
            groups_for(op, weight.len())?,
        )
    }
}
