use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{
    DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype, expect_len,
};

fn source(ty: &str) -> String {
    format!(
        "push P {{ total: u32, heads: u32, half: u32 }}
@workgroup_size(256)
kernel rope(x: device buffer<{ty}>, c: device buffer<{ty}>, s: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
let i = id.x
if i < p.total {{
let row = i / p.half
let f = i - row * p.half
let d = 2u32 * p.half
let a = (row / p.heads) * d + f
let lo = row * d + f
let hi = lo + p.half
let xl = x[lo]
let xh = x[hi]
out[lo] = xl * c[a] - xh * s[a]
out[hi] = xh * c[a + p.half] + xl * s[a + p.half]
}}
}}
"
    )
}

impl Gpu {
    /// Rotary embedding of `x`, `[positions, heads, dim]` row-major, by the angles of
    /// `cos` and `sin`, `[positions, dim]`, in the half-split layout; forward only.
    pub(crate) fn rope_dev(
        &self,
        x: &DeviceBuffer,
        cos: &DeviceBuffer,
        sin: &DeviceBuffer,
        heads: usize,
        dim: usize,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "rope";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, cos.dtype(), dtype)?;
        expect_dtype(op, sin.dtype(), dtype)?;
        if dim % 2 != 0 || heads == 0 || x.len() % (heads * dim.max(1)) != 0 {
            return Err(DeviceError::InvalidShape { op });
        }
        let positions = x.len() / (heads * dim.max(1));
        expect_len(op, cos.len(), positions * dim)?;
        expect_len(op, sin.len(), positions * dim)?;
        let out = self.alloc_dev_dtype(x.len(), dtype)?;
        let total = x.len() / 2;
        if total == 0 {
            return Ok(out);
        }
        self.launch_groups(
            Kernel::new("rope", ty),
            || Ok(source(ty)),
            &[x, cos, sin, &out],
            &[count(op, total)?, count(op, heads)?, count(op, dim / 2)?],
            groups_for(op, total)?,
        )?;
        Ok(out)
    }
}
