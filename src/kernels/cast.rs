use numina::DType;

use super::element::compute_buffer;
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

/// `i64` buffers are `u32` word pairs, low word first: narrowing keeps the low word, widening
/// sign-extends.
const NARROW_I64: &str = "push P { n: u32 }
@workgroup_size(256)
kernel narrow_i64(x: device buffer<u32>, out: device mut buffer<i32>, p: P, id: global_id) {
let i = id.x
if i < p.n {
out[i] = bitcast_i32(x[2u32 * i])
}
}
";

const WIDEN_I32: &str = "push P { n: u32 }
@workgroup_size(256)
kernel widen_i32(x: device buffer<i32>, out: device mut buffer<u32>, p: P, id: global_id) {
let i = id.x
if i < p.n {
let v = x[i]
out[2u32 * i] = bitcast_u32(v)
let hi = 0u32
if v < 0 {
hi = 4294967295u32
}
out[2u32 * i + 1u32] = hi
}
}
";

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
x[i] = x[i] + 1.0
}
}
";

impl Gpu {
    /// `Ok` when kernels on this device can read and write `f64` buffers; a device without
    /// `shaderFloat64` refuses the probe at pipeline creation.
    pub(crate) fn require_double(&self) -> DeviceResult<()> {
        self.pipeline(Kernel::new("double_probe", "f64"), || {
            Ok(DOUBLE_PROBE.to_owned())
        })
        .map(|_| ())
        .map_err(|_| DeviceError::UnsupportedDType { dtype: DType::F64 })
    }

    /// `Ok` when kernels on this device can read and write `f16` buffers; Vulkan needs
    /// 16-bit storage and `shaderFloat16`, so building a small kernel decides.
    pub(crate) fn require_half(&self) -> DeviceResult<()> {
        self.pipeline(Kernel::new("half_probe", "f16"), || {
            Ok(HALF_PROBE.to_owned())
        })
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
        let index_cast = match (x.dtype, to) {
            (DType::I64, DType::I32) => Some(("narrow_i64", NARROW_I64)),
            (DType::I32, DType::I64) => Some(("widen_i32", WIDEN_I32)),
            _ => None,
        };
        if let Some((name, source)) = index_cast {
            let out = self.alloc_dev_dtype(x.len, to)?;
            if x.len > 0 {
                self.launch_groups(
                    Kernel::new(name, "i32"),
                    || Ok(source.to_owned()),
                    &[x, &out],
                    &[count(op, x.len)?],
                    groups_for(op, x.len)?,
                )?;
            }
            return Ok(out);
        }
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
