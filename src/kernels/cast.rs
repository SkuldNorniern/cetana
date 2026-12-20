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

impl Gpu {
    pub(crate) fn cast_dev(&self, x: &DeviceBuffer, to: DType) -> Result<DeviceBuffer> {
        elem_bytes(to)?;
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
