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

fn adam_source(weight: &str, grad: &str) -> String {
    format!(
        "push P {{ n: u32, lr: f32, b1: f32, b2: f32, eps: f32, l2: f32, keep: f32, bias1: f32, bias2: f32 }}
@workgroup_size(256)
kernel adam(w: device mut buffer<{weight}>, g: device buffer<{grad}>, m: device mut buffer<f32>, v: device mut buffer<f32>, p: P, id: global_id) {{
let i = id.x
if i < p.n {{
let wv = w[i] * p.keep
let gv = g[i] + p.l2 * wv
let mn = p.b1 * m[i] + (1.0 - p.b1) * gv
let vn = p.b2 * v[i] + (1.0 - p.b2) * gv * gv
m[i] = mn
v[i] = vn
let denom = sqrt(vn / p.bias2) + p.eps
w[i] = wv - p.lr * (mn / p.bias1) / denom
}}
}}
"
    )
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
    /// One Adam or AdamW step on `weight` in place, with `m` and `v` in `f32`.
    pub(crate) fn adam_update_dev(
        &self,
        weight: &DeviceBuffer,
        grad: &DeviceBuffer,
        m: &DeviceBuffer,
        v: &DeviceBuffer,
        s: AdamScalars,
    ) -> Result<()> {
        let op = "adam_update";
        let (wt, gt) = check(op, weight, grad, &[m, v])?;
        if weight.is_empty() {
            return Ok(());
        }
        let key = format!("adam_{wt}_{gt}");
        let scalars = [
            count(op, weight.len())?,
            Scalar::F32(s.lr),
            Scalar::F32(s.beta1),
            Scalar::F32(s.beta2),
            Scalar::F32(s.eps),
            Scalar::F32(s.l2),
            Scalar::F32(s.keep),
            Scalar::F32(s.bias1),
            Scalar::F32(s.bias2),
        ];
        self.launch_groups(
            &key,
            &adam_source(wt, gt),
            &[weight, grad, m, v],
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
        self.launch_groups(
            &key,
            &sgd_source(wt, gt),
            &[weight, grad, buf],
            &scalars,
            groups_for(op, weight.len())?,
        )
    }
}
