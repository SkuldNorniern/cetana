use zengpu::Scalar;

use super::double::{compute_buffer, kernel_text};
use super::launch::{count, groups_for};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};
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

fn fill_from_source() -> String {
    "push P { n: u32 }
@workgroup_size(256)
kernel fill_from(v: device buffer<f64>, out: device mut buffer<f64>, p: P, id: global_id) {
let i = id.x
if i < p.n {
out[i] = v[0u32]
}
}
"
    .to_owned()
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
    ) -> DeviceResult<()> {
        let ty =
            compute_buffer(dst.dtype).ok_or(DeviceError::UnsupportedDType { dtype: dst.dtype })?;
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
    pub(crate) fn fill_dev(
        &self,
        len: usize,
        value: f32,
        dtype: DType,
    ) -> DeviceResult<DeviceBuffer> {
        self.fill_value_dev(len, f64::from(value), dtype)
    }

    /// Like [`Gpu::fill_dev`] with `value` kept at full width for `f64` buffers.
    pub(crate) fn fill_value_dev(
        &self,
        len: usize,
        value: f64,
        dtype: DType,
    ) -> DeviceResult<DeviceBuffer> {
        compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let out = self.alloc_dev_dtype(len, dtype)?;
        self.fill_into(&out, value)?;
        Ok(out)
    }

    fn fill_into(&self, out: &DeviceBuffer, value: f64) -> DeviceResult<()> {
        let dtype = out.dtype;
        let ty = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        if out.len == 0 {
            return Ok(());
        }
        let op = "fill";
        if dtype == DType::F64 && f64::from(value as f32) != value && value.is_finite() {
            let scalar = self.upload_dev_bytes(DType::F64, &value.to_le_bytes())?;
            return self.launch_groups(
                Kernel::new("fill_from", ty),
                || Ok(fill_from_source()),
                &[&scalar, out],
                &[count(op, out.len)?],
                groups_for(op, out.len)?,
            );
        }
        self.launch_groups(
            Kernel::new("fill", ty),
            || Ok(kernel_text(ty, fill_source(ty))),
            &[out],
            &[count(op, out.len)?, Scalar::F32(value as f32)],
            groups_for(op, out.len)?,
        )
    }

    pub(crate) fn zero_dev(&self, out: &DeviceBuffer) -> DeviceResult<()> {
        self.fill_into(out, 0.0)
    }

    pub(crate) fn zeros_dev(&self, len: usize) -> DeviceResult<DeviceBuffer> {
        let out = self.alloc_dev(len)?;
        if let Err(error) = self.zero_dev(&out) {
            drop(out);
            return Err(error);
        }
        Ok(out)
    }
}
