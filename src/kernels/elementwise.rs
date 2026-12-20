use zengpu::Scalar;

use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, Gpu, Kernel, Result};
use numina::DType;

fn fill_source(ty: &str) -> String {
    format!(
        "push P {{ n: u32, v: f32 }}
@workgroup_size(256)
kernel fill(out: device mut buffer<{ty}>, p: P, id: global_id) {{
let i = id.x
if i < p.n {{
out[i] = p.v
}}
}}
"
    )
}

fn place_source(ty: &str) -> String {
    format!(
        "push P {{ n: u32, at: u32 }}
@workgroup_size(256)
kernel place(src: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
let i = id.x
if i < p.n {{
out[p.at + i] = src[i]
}}
}}
"
    )
}

impl Gpu {
    /// Write `src` into `dst` starting at element `at`.
    pub(crate) fn place_dev(
        &self,
        dst: &DeviceBuffer,
        at: usize,
        src: &DeviceBuffer,
    ) -> Result<()> {
        let ty =
            float_buffer(dst.dtype).ok_or(DeviceError::UnsupportedDType { dtype: dst.dtype })?;
        if src.dtype != dst.dtype || at.checked_add(src.len).is_none_or(|end| end > dst.len) {
            return Err(DeviceError::LengthMismatch {
                op: "place",
                expected: dst.len.saturating_sub(at),
                got: src.len,
            });
        }
        if src.len == 0 {
            return Ok(());
        }
        let op = "place";
        self.launch_groups(
            Kernel::new("place", ty),
            || Ok(place_source(ty)),
            &[src, dst],
            &[count(op, src.len)?, count(op, at)?],
            groups_for(op, src.len)?,
        )
    }

    /// A buffer of `len` elements of `dtype` holding `value`, written by a kernel so the
    /// host never touches the device.
    pub(crate) fn fill_dev(&self, len: usize, value: f32, dtype: DType) -> Result<DeviceBuffer> {
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let out = self.alloc_dev_dtype(len, dtype)?;
        if len == 0 {
            return Ok(out);
        }
        let op = "fill";
        self.launch_groups(
            Kernel::new("fill", ty),
            || Ok(fill_source(ty)),
            &[&out],
            &[count(op, len)?, Scalar::F32(value)],
            groups_for(op, len)?,
        )?;
        Ok(out)
    }

    pub(crate) fn zero_dev(&self, out: &DeviceBuffer) -> Result<()> {
        let ty =
            float_buffer(out.dtype).ok_or(DeviceError::UnsupportedDType { dtype: out.dtype })?;
        if out.len == 0 {
            return Ok(());
        }
        let op = "zero";
        self.launch_groups(
            Kernel::new("fill", ty),
            || Ok(fill_source(ty)),
            &[out],
            &[count(op, out.len)?, Scalar::F32(0.0)],
            groups_for(op, out.len)?,
        )
    }

    pub(crate) fn zeros_dev(&self, len: usize) -> Result<DeviceBuffer> {
        let out = self.alloc_dev(len)?;
        if let Err(error) = self.zero_dev(&out) {
            drop(out);
            return Err(error);
        }
        Ok(out)
    }
}
