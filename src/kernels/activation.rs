use zengpu::{Bindings, Scalar};
use zengpu::shader::{ZslShader, zsl};

use crate::device::{DevTensor, ZenEngine, Result, err};

const GELU_FWD_ZSL: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel gelu_fwd(
        x: device buffer<f32>,
        y: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let i = id.x
        if i < p.n {
            let v = x[i]
            let t = tanh(0.7978845608 * (v + 0.044715 * v * v * v))
            y[i] = 0.5 * v * (1.0 + t)
        }
    }
);

const GELU_BWD_ZSL: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel gelu_bwd(
        x: device buffer<f32>,
        g: device buffer<f32>,
        dx: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let i = id.x
        if i < p.n {
            let v = x[i]
            let inner = 0.7978845608 * (v + 0.044715 * v * v * v)
            let t = tanh(inner)
            let dinner = 0.7978845608 * (1.0 + 3.0 * 0.044715 * v * v)
            let dt = (1.0 - t * t) * dinner
            dx[i] = g[i] * (0.5 * (1.0 + t) + 0.5 * v * dt)
        }
    }
);

const GELU_FWD_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, float* __restrict__ y, unsigned int N){
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N)return;
  float v=x[i]; float t=tanhf(0.7978845608f*(v+0.044715f*v*v*v));
  y[i]=0.5f*v*(1.f+t);
}
"#;

const GELU_BWD_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, const float* __restrict__ g,
                float* __restrict__ dx, unsigned int N){
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N)return;
  float v=x[i]; float inner=0.7978845608f*(v+0.044715f*v*v*v); float t=tanhf(inner);
  float dinner=0.7978845608f*(1.f+3.f*0.044715f*v*v); float dt=(1.f-t*t)*dinner;
  dx[i]=g[i]*(0.5f*(1.f+t)+0.5f*v*dt);
}
"#;

impl ZenEngine {
    pub fn gelu_dev(&self, x: &DevTensor, n: usize) -> Result<DevTensor> {
        if x.len != n {
            return Err(err("gelu_dev input length mismatch"));
        }
        let y = self.alloc_dev(n)?;
        let pipeline = self.kernel_pipeline(
            "gelu_fwd",
            &GELU_FWD_ZSL,
            Some(GELU_FWD_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), y.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(n as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(n as u32 + 255) / 256, 1, 1])?;
        Ok(y)
    }

    pub fn gelu_bwd_dev(&self, x: &DevTensor, g: &DevTensor, n: usize) -> Result<DevTensor> {
        if x.len != n || g.len != n {
            return Err(err("gelu_bwd_dev input length mismatch"));
        }
        let dx = self.alloc_dev(n)?;
        let pipeline = self.kernel_pipeline(
            "gelu_bwd",
            &GELU_BWD_ZSL,
            Some(GELU_BWD_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), g.buf.index(), dx.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(n as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(n as u32 + 255) / 256, 1, 1])?;
        Ok(dx)
    }
}
