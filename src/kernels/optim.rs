use zengpu::{Bindings, Scalar};
use zengpu::shader::{ZslShader, zsl};

use crate::device::{DeviceBuffer, Result, Gpu, expect_len};

const ADAM_STEP_ZSL: ZslShader = zsl!(
    push P { lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, bc1: f32, bc2: f32, n: u32 }
    @workgroup_size(256)
    kernel adam_step(
        w: device mut buffer<f32>,
        g: device buffer<f32>,
        m: device mut buffer<f32>,
        v: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let i = id.x
        if i < p.n {
            let gi = g[i]
            let mi = p.b1 * m[i] + (1.0 - p.b1) * gi
            let vi = p.b2 * v[i] + (1.0 - p.b2) * gi * gi
            m[i] = mi
            v[i] = vi
            let wi = w[i]
            if p.wd != 0.0 {
                wi = wi - p.lr * p.wd * wi
            }
            wi = wi - p.lr * (mi / p.bc1) / (sqrt(vi / p.bc2) + p.eps)
            w[i] = wi
        }
    }
);

const ADAM_STEP_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(float* __restrict__ w, const float* __restrict__ g,
                float* __restrict__ m, float* __restrict__ v,
                float lr, float b1, float b2, float eps, float wd,
                float bc1, float bc2, unsigned int N) {
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N)return;
  float gi=g[i];
  float mi=b1*m[i]+(1.f-b1)*gi;
  float vi=b2*v[i]+(1.f-b2)*gi*gi;
  m[i]=mi; v[i]=vi;
  float wi=w[i];
  if(wd!=0.f)wi-=lr*wd*wi;
  wi-=lr*(mi/bc1)/(sqrtf(vi/bc2)+eps);
  w[i]=wi;
}
"#;

impl Gpu {
    #[allow(clippy::too_many_arguments)]
    pub fn adam_step_dev(
        &self,
        w: &DeviceBuffer,
        g: &DeviceBuffer,
        m: &mut DeviceBuffer,
        v: &mut DeviceBuffer,
        lr: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        wd: f32,
        bc1: f32,
        bc2: f32,
        n: usize,
    ) -> Result<()> {
        expect_len("adam_step_dev", w.len, n)?;
        expect_len("adam_step_dev", g.len, n)?;
        expect_len("adam_step_dev", m.len, n)?;
        expect_len("adam_step_dev", v.len, n)?;
        let pipeline = self.kernel_pipeline(
            "adam_step",
            &ADAM_STEP_ZSL,
            Some(ADAM_STEP_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[w.buf.index(), g.buf.index(), m.buf.index(), v.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::F32(lr),
                Scalar::F32(b1),
                Scalar::F32(b2),
                Scalar::F32(eps),
                Scalar::F32(wd),
                Scalar::F32(bc1),
                Scalar::F32(bc2),
                Scalar::U32(n as u32),
            ],
        };
        self.dispatch_profiled(pipeline, bindings, [(n as u32 + 255) / 256, 1, 1])
    }
}
