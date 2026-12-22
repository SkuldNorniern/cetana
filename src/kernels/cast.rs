use numina::DType;

use super::double::compute_buffer;
use super::launch::{count, groups_for};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, elem_bytes};

fn convert_source(from: &str, to: &str) -> String {
    let load = match (from, to) {
        (a, b) if a == b => "x[i]".to_owned(),
        (_, "f64" | "i32") => format!("{to}(x[i])"),
        ("f64" | "i32", _) => "f32(x[i])".to_owned(),
        _ => "x[i]".to_owned(),
    };
    format!(
        "push P {{ n: u32 }}
@workgroup_size(256)
kernel convert(x: device buffer<{from}>, out: device mut buffer<{to}>, p: P, id: global_id) {{
let i = id.x
if i < p.n {{
out[i] = {load}
}}
}}
"
    )
}

const HALF_PROBE: &str = "push P { n: u32 }
@workgroup_size(256)
kernel half_probe(x: device mut buffer<f16>, p: P, id: global_id) {
let i = id.x
if i < p.n {
x[i] = x[i] + 1.0
}
}
";

const DOUBLE_PROBE: &str = "push P { n: u32 }
@workgroup_size(256)
kernel double_probe(x: device mut buffer<f64>, p: P, id: global_id) {
let i = id.x
if i < p.n {
x[i] = x[i] + 1.0f64
}
}
";

impl Gpu {
    /// `Ok` when kernels on this device can read and write `f64` buffers; a device without
    /// `shaderFloat64` refuses the probe at pipeline creation.
    pub(crate) fn require_double(&self) -> DeviceResult<()> {
        self.pipeline_text(
            Kernel::new("double_probe", "f64"),
            || Ok(DOUBLE_PROBE.to_owned()),
            [256, 1, 1],
        )
        .map(|_| ())
        .map_err(|_| DeviceError::UnsupportedDType { dtype: DType::F64 })
    }

    /// `Ok` when kernels on this device can read and write `f16` buffers; Vulkan needs
    /// 16-bit storage and `shaderFloat16`, so building a small kernel decides.
    pub(crate) fn require_half(&self) -> DeviceResult<()> {
        self.pipeline_text(
            Kernel::new("half_probe", "f16"),
            || Ok(HALF_PROBE.to_owned()),
            [256, 1, 1],
        )
        .map(|_| ())
        .map_err(|_| DeviceError::UnsupportedDType { dtype: DType::F16 })
    }

    pub(crate) fn cast_dev(&self, x: &DeviceBuffer, to: DType) -> DeviceResult<DeviceBuffer> {
        elem_bytes(to)?;
        if to == DType::F16 {
            self.require_half()?;
        }
        if to == DType::F64 {
            self.require_double()?;
        }
        let op = "cast_dev";
        let ty = |dtype| match dtype {
            DType::I32 => Some("i32"),
            other => compute_buffer(other),
        };
        let (Some(from_ty), Some(to_ty)) = (ty(x.dtype), ty(to)) else {
            return Err(DeviceError::UnsupportedCast { from: x.dtype, to });
        };
        let out = self.alloc_dev_dtype(x.len, to)?;
        if x.len == 0 {
            return Ok(out);
        }
        self.launch_groups(
            Kernel::new("convert", from_ty).alt(to_ty),
            || Ok(convert_source(from_ty, to_ty)),
            &[x, &out],
            &[count(op, x.len)?],
            groups_for(op, x.len)?,
        )?;
        Ok(out)
    }
}
