use zengpu::{Bindings, Scalar};
use zengpu::shader::{ZslShader, zsl};

use crate::device::{DevTensor, ZenEngine, Result, err};

const CE_FWD_ZSL: ZslShader = zsl!(
    push P { n: u32, v: u32 }
    @workgroup_size(256)
    kernel ce_fwd(
        logits: device buffer<f32>,
        tgt: device buffer<f32>,
        probs: device mut buffer<f32>,
        rowloss: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let r = id.x
        if r < p.n {
            let base = r * p.v
            let m: f32 = -3.402823e38
            for j in 0..p.v {
                m = max(m, logits[base + j])
            }
            let sum: f32 = 0.0
            for j in 0..p.v {
                let e = exp(logits[base + j] - m)
                probs[base + j] = e
                sum = sum + e
            }
            let inv = 1.0 / sum
            for j in 0..p.v {
                probs[base + j] = probs[base + j] * inv
            }
            let t = u32(tgt[r])
            rowloss[r] = -log(probs[base + t] + 1e-12)
        }
    }
);

const CE_BWD_ZSL: ZslShader = zsl!(
    push P { n: u32, v: u32, scale: f32 }
    @workgroup_size(256)
    kernel ce_bwd(
        probs: device buffer<f32>,
        tgt: device buffer<f32>,
        dlogits: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let r = id.x
        if r < p.n {
            let base = r * p.v
            let t = u32(tgt[r])
            for j in 0..p.v {
                let expected: f32 = 0.0
                if j == t {
                    expected = 1.0
                }
                dlogits[base + j] = (probs[base + j] - expected) * p.scale
            }
        }
    }
);

const CE_FWD_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ logits, const float* __restrict__ tgt,
                float* __restrict__ probs, float* __restrict__ rowloss,
                unsigned int N, unsigned int V) {
  unsigned int r=blockIdx.x*blockDim.x+threadIdx.x; if(r>=N)return;
  const float* x=logits+(size_t)r*V; float* p=probs+(size_t)r*V;
  float m=-3.402823e38f;
  for(unsigned int j=0;j<V;++j)m=fmaxf(m,x[j]);
  float sum=0.f;
  for(unsigned int j=0;j<V;++j){float e=__expf(x[j]-m);p[j]=e;sum+=e;}
  float inv=1.f/sum;
  for(unsigned int j=0;j<V;++j)p[j]*=inv;
  unsigned int t=(unsigned int)tgt[r];
  rowloss[r]=-logf(p[t]+1e-12f);
}
"#;

const CE_BWD_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ probs, const float* __restrict__ tgt,
                float* __restrict__ dlogits, unsigned int N, unsigned int V,
                float scale) {
  unsigned int r=blockIdx.x*blockDim.x+threadIdx.x; if(r>=N)return;
  unsigned int t=(unsigned int)tgt[r];
  const float* p=probs+(size_t)r*V; float* d=dlogits+(size_t)r*V;
  for(unsigned int j=0;j<V;++j)d[j]=(p[j]-(j==t?1.f:0.f))*scale;
}
"#;

impl ZenEngine {
    pub fn cross_entropy_dev(
        &self,
        logits: &DevTensor,
        targets: &DevTensor,
        n: usize,
        v: usize,
    ) -> Result<(DevTensor, DevTensor)> {
        if logits.len != n * v || targets.len != n {
            return Err(err("cross_entropy_dev input length mismatch"));
        }
        let probs = self.alloc_dev(logits.len)?;
        let rowloss = self.alloc_dev(n)?;
        let pipeline =
            self.kernel_pipeline("ce_fwd", &CE_FWD_ZSL, Some(CE_FWD_HIP), [256, 1, 1])?;
        let bindings = Bindings {
            buffers: &[
                logits.buf.index(),
                targets.buf.index(),
                probs.buf.index(),
                rowloss.buf.index(),
            ],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(n as u32), Scalar::U32(v as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(n as u32 + 255) / 256, 1, 1])?;
        Ok((probs, rowloss))
    }

    pub fn cross_entropy_bwd_dev(
        &self,
        probs: &DevTensor,
        targets: &DevTensor,
        n: usize,
        v: usize,
        scale: f32,
    ) -> Result<DevTensor> {
        if probs.len != n * v || targets.len != n {
            return Err(err("cross_entropy_bwd_dev input length mismatch"));
        }
        let dlogits = self.alloc_dev(probs.len)?;
        let pipeline =
            self.kernel_pipeline("ce_bwd", &CE_BWD_ZSL, Some(CE_BWD_HIP), [256, 1, 1])?;
        let bindings = Bindings {
            buffers: &[probs.buf.index(), targets.buf.index(), dlogits.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(n as u32),
                Scalar::U32(v as u32),
                Scalar::F32(scale),
            ],
        };
        self.dispatch_profiled(pipeline, bindings, [(n as u32 + 255) / 256, 1, 1])?;
        Ok(dlogits)
    }
}
