use zengpu::shader::{ZslShader, zsl};
use zengpu::{Bindings, Scalar};

use crate::device::{DeviceBuffer, Gpu, Result};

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

impl Gpu {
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
