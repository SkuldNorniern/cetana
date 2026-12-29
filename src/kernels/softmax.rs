use zengpu::hal::{Bindings, Scalar};
use zengpu::shader::{ZslShader, zsl_shader};

use super::element::{compute_buffer, typed};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

const ROWS: ZslShader = zsl_shader!(
    const LOG: u32 = 0
    type T = f32
    type ACC = f32
    push P { rows: u32, n: u32, base: u32 }
    @workgroup_size(256)
    kernel softmax_rows(x: device buffer<T>, out: device mut buffer<T>, p: P) {
        let r = group_id().x
        let lane = local_id().x
        let row = p.base + r * p.n
        let chunks = (p.n + 255) / 256
        let local_m = ACC(bitcast_f32(0xff800000))
        let nan: ACC = 0.0
        for c in 0..chunks {
            let j = lane + c * 256
            if j < p.n {
                let v = x[row + j]
                local_m = select(v > local_m, v, local_m)
                nan = select(isnan(v), 1.0, nan)
            }
        }
        let top = workgroup_reduce_max(local_m)
        let bad = workgroup_reduce_max(nan)
        let m = select(bad > 0.5, ACC(bitcast_f32(0x7fc00000)), top)
        let local_sum: ACC = 0.0
        for c in 0..chunks {
            let j = lane + c * 256
            if j < p.n { local_sum = local_sum + exp(x[row + j] - m) }
        }
        let total = workgroup_reduce_add(local_sum)
        for c in 0..chunks {
            let j = lane + c * 256
            if j < p.n {
                let v = x[row + j]
                if LOG == 1 {
                    out[r * p.n + j] = (v - m) - log(total)
                } else {
                    out[r * p.n + j] = exp(v - m) / total
                }
            }
        }
    }
);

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
        let pipeline = self
            .pipeline(Kernel::new("softmax_rows", ty).with(u64::from(log)), || {
                Ok(typed(ROWS, dtype).with("LOG", u32::from(log)))
            })?;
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
