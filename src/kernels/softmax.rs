use zengpu::{Bindings, Scalar};

use super::double::{compute_buffer, kernel_text};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

const NAN_BITS: &str = "bitcast_f32(2143289344u32)";

fn rows_source(ty: &str, log: bool) -> String {
    let write = if log {
        "(v - m) - log(total)"
    } else {
        "exp(v - m) / total"
    };
    format!(
        "push P {{ rows: u32, n: u32, base: u32 }}\n@workgroup_size(256)\nkernel softmax_rows(x: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet r = group_id().x\nlet lane = local_id().x\nlet row = p.base + r * p.n\nlet chunks = (p.n + 255u32) / 256u32\nlet local_m: f32 = bitcast_f32(4286578688u32)\nlet nan: f32 = 0.0\nfor c in 0..chunks {{\nlet j = lane + c * 256u32\nif j < p.n {{\nlet v = x[row + j]\nlocal_m = select(v > local_m, v, local_m)\nnan = select(isnan(v), 1.0, nan)\n}}\n}}\nlet top = workgroup_reduce_max(local_m)\nlet bad = workgroup_reduce_max(nan)\nlet m = select(bad > 0.5, {NAN_BITS}, top)\nlet local_sum: f32 = 0.0\nfor c in 0..chunks {{\nlet j = lane + c * 256u32\nif j < p.n {{\nlocal_sum = local_sum + exp(x[row + j] - m)\n}}\n}}\nlet total = workgroup_reduce_add(local_sum)\nfor c in 0..chunks {{\nlet j = lane + c * 256u32\nif j < p.n {{\nlet v = x[row + j]\nout[r * p.n + j] = {write}\n}}\n}}\n}}\n"
    )
}

impl Gpu {
    /// Softmax or log-softmax of each of `rows` rows of `n` elements starting at `base` of `x`.
    pub(crate) fn softmax_rows_dev(
        &self,
        x: &DeviceBuffer,
        base: usize,
        rows: usize,
        n: usize,
        log: bool,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "softmax_rows";
        let dtype = x.dtype();
        let ty = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let end = rows.checked_mul(n).and_then(|e| e.checked_add(base));
        if end.is_none_or(|end| end > x.len() || end > u32::MAX as usize) {
            return Err(DeviceError::InvalidShape { op });
        }
        let out = self.alloc_dev_dtype(rows * n, dtype)?;
        if rows * n == 0 {
            return Ok(out);
        }
        let pipeline = self.pipeline_text(
            Kernel::new("softmax_rows", ty).with(u64::from(log)),
            || Ok(kernel_text(ty, rows_source(ty, log))),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(rows as u32),
                Scalar::U32(n as u32),
                Scalar::U32(base as u32),
            ],
        };
        self.dispatch_profiled(pipeline, bindings, [rows as u32, 1, 1])?;
        Ok(out)
    }
}
