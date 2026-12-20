use numina::DType;

use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, Gpu, Kernel, Result, elem_bytes};

fn convert_source(from: &str, to: &str) -> String {
    format!(
        "push P {{ n: u32 }}
@workgroup_size(256)
kernel convert(x: device buffer<{from}>, out: device mut buffer<{to}>, p: P, id: global_id) {{
let i = id.x
if i < p.n {{
out[i] = x[i]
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

impl Gpu {
    /// `Ok` when kernels on this device can read and write `f16` buffers; Vulkan needs
    /// 16-bit storage and `shaderFloat16`, so building a small kernel decides.
    pub(crate) fn require_half(&self) -> Result<()> {
        self.pipeline_text(
            Kernel::new("half_probe", "f16"),
            || Ok(HALF_PROBE.to_owned()),
            [256, 1, 1],
        )
        .map(|_| ())
        .map_err(|_| DeviceError::UnsupportedDType { dtype: DType::F16 })
    }

    pub(crate) fn cast_dev(&self, x: &DeviceBuffer, to: DType) -> Result<DeviceBuffer> {
        elem_bytes(to)?;
        if to == DType::F16 {
            self.require_half()?;
        }
        let op = "cast_dev";
        let (Some(from_ty), Some(to_ty)) = (float_buffer(x.dtype), float_buffer(to)) else {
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
