use std::fmt::Write;

use zengpu::hal::Scalar;
use zengpu::shader::{ZslShader, zsl_shader};

use super::element::{compute_buffer, stored, typed};
use super::launch::{count, groups_for};
use super::multi::Span;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};
use numina::DType;

const FILL: ZslShader = zsl_shader!(
    type T = f32
    type ACC = f32
    push P { n: u32, v: f32 }
    @workgroup_size(256)
    kernel fill(out: device mut buffer<T>, p: P, id: global_id) {
        if id.x < p.n { out[id.x] = ACC(p.v) }
    }
);

/// [`FILL`] with a value `f32` cannot hold, read from a buffer.
const FILL_FROM: ZslShader = zsl_shader!(
    type T = f64
    push P { n: u32 }
    @workgroup_size(256)
    kernel fill_from(v: device buffer<T>, out: device mut buffer<T>, p: P, id: global_id) {
        if id.x < p.n { out[id.x] = v[0] }
    }
);

/// Parts one [`Gpu::place_many_dev`] launch copies: a kernel gets at most 32 parameters.
pub(crate) const PLACE_SLOTS: usize = 10;

fn place_many_source(ty: &str) -> String {
    let mut s = String::from("push P { at: u32");
    for i in 0..PLACE_SLOTS {
        let _ = write!(s, ", n{i}: u32, f{i}: u32");
    }
    s.push_str(" }\n@workgroup_size(256)\nkernel place_many(");
    for i in 0..PLACE_SLOTS {
        let _ = write!(s, "s{i}: device buffer<{ty}>, ");
    }
    s.push_str(&format!(
        "out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet t = group_id().y\nlet i = id.x\nlet at = p.at\n"
    ));
    for i in 0..PLACE_SLOTS {
        let _ = writeln!(
            s,
            "if t == {i}u32 && i < p.n{i} {{\nout[at + i] = s{i}[p.f{i} + i]\n}}\nat = at + p.n{i}"
        );
    }
    s.push_str("}\n");
    s
}

impl Gpu {
    /// Write `parts` end to end into `dst` from element `at` on. At most [`PLACE_SLOTS`]
    /// parts, one launch.
    pub(crate) fn place_many_dev(
        &self,
        dst: &DeviceBuffer,
        at: usize,
        parts: &[Span<'_>],
    ) -> DeviceResult<()> {
        let op = "place_many";
        let dtype = dst.dtype;
        let ty = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let Some(first) = parts.first().map(|part| part.buf) else {
            return Ok(());
        };
        let total: usize = parts.iter().map(|part| part.len).sum();
        let fits = parts.len() <= PLACE_SLOTS
            && at.checked_add(total).is_some_and(|end| end <= dst.len)
            && parts.iter().all(|part| {
                part.buf.dtype == dtype
                    && part
                        .at
                        .checked_add(part.len)
                        .is_some_and(|end| end <= part.buf.len)
            });
        if !fits {
            return Err(DeviceError::InvalidShape { op });
        }
        let widest = parts.iter().map(|part| part.len).max().unwrap_or(0);
        if widest == 0 {
            return Ok(());
        }
        let mut buffers: Vec<&DeviceBuffer> = Vec::with_capacity(PLACE_SLOTS + 1);
        let mut scalars = vec![count(op, at)?];
        for k in 0..PLACE_SLOTS {
            let part = parts.get(k).copied().unwrap_or(Span {
                buf: first,
                at: 0,
                len: 0,
            });
            buffers.push(part.buf);
            scalars.extend([count(op, part.len)?, count(op, part.at)?]);
        }
        buffers.push(dst);
        self.launch_grid(
            Kernel::new("place_many", ty),
            || Ok(place_many_source(ty)),
            &buffers,
            &scalars,
            [groups_for(op, widest)?, PLACE_SLOTS as u32, 1],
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
                || Ok(FILL_FROM.with("T", stored(dtype))),
                &[&scalar, out],
                &[count(op, out.len)?],
                groups_for(op, out.len)?,
            );
        }
        self.launch_groups(
            Kernel::new("fill", ty),
            || Ok(typed(FILL, dtype)),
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
