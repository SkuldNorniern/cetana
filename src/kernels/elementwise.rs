use zengpu::shader::{ZslShader, zsl};
use zengpu::{Bindings, Scalar};

use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, Gpu, Result};
use numina::DType;

const COPY_ZSL: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel copy(x: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n {
            out[i] = x[i]
        }
    }
);

const ZERO_ZSL: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel zero(out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n {
            out[i] = 0.0
        }
    }
);

const COPY_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, float* __restrict__ out, unsigned int N) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = x[i];
}
"#;

const ZERO_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(float* __restrict__ out, unsigned int N) {
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<N)out[i]=0.f;
}
"#;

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
            &format!("place_{ty}"),
            &place_source(ty),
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
            &format!("fill_{ty}"),
            &fill_source(ty),
            &[&out],
            &[count(op, len)?, Scalar::F32(value)],
            groups_for(op, len)?,
        )?;
        Ok(out)
    }

    pub(crate) fn copy_dev(&self, x: &DeviceBuffer) -> Result<DeviceBuffer> {
        let out = self.alloc_dev(x.len)?;
        let pipeline = self.kernel_pipeline("copy", &COPY_ZSL, Some(COPY_HIP), [256, 1, 1])?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(x.len as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(x.len as u32).div_ceil(256), 1, 1])?;
        Ok(out)
    }

    pub(crate) fn zero_dev(&self, out: &DeviceBuffer) -> Result<()> {
        let pipeline = self.kernel_pipeline("zero", &ZERO_ZSL, Some(ZERO_HIP), [256, 1, 1])?;
        let bindings = Bindings {
            buffers: &[out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(out.len as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(out.len as u32).div_ceil(256), 1, 1])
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
