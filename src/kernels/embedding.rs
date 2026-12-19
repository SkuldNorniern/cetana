use zengpu::{Bindings, Scalar};
use zengpu::shader::{ZslShader, zsl};

use crate::device::{DevTensor, ZenEngine, Result, err};

const EMB_GATHER_ZSL: ZslShader = zsl!(
    push P { n: u32, c: u32 }
    @workgroup_size(256)
    kernel emb_gather(
        weight: device buffer<f32>,
        idx: device buffer<f32>,
        out: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let i = id.x
        if i < p.n * p.c {
            let r = i / p.c
            let col = i - r * p.c
            let row = u32(idx[r])
            out[i] = weight[row * p.c + col]
        }
    }
);

const EMB_SCATTER_ZSL: ZslShader = zsl!(
    push P { n: u32, c: u32 }
    @workgroup_size(256)
    kernel emb_scatter(
        g: device buffer<f32>,
        idx: device buffer<f32>,
        dw: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let i = id.x
        if i < p.n * p.c {
            let r = i / p.c
            let col = i - r * p.c
            let row = u32(idx[r])
            atomic_add(dw, row * p.c + col, g[i])
        }
    }
);

const EMB_GATHER_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ weight, const float* __restrict__ idx,
                float* __restrict__ out, unsigned int N, unsigned int C) {
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned int total=N*C; if(i>=total)return;
  unsigned int r=i/C, c=i-r*C, row=(unsigned int)idx[r];
  out[i]=weight[(size_t)row*C+c];
}
"#;

const EMB_SCATTER_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ g, const float* __restrict__ idx,
                float* __restrict__ dw, unsigned int N, unsigned int C) {
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned int total=N*C; if(i>=total)return;
  unsigned int r=i/C, c=i-r*C, row=(unsigned int)idx[r];
  atomicAdd(&dw[(size_t)row*C+c],g[i]);
}
"#;

impl ZenEngine {
    pub fn embedding_dev(
        &self,
        weight: &DevTensor,
        idx: &DevTensor,
        vocab: usize,
        n: usize,
        c: usize,
    ) -> Result<DevTensor> {
        if weight.len != vocab * c || idx.len != n {
            return Err(err("embedding_dev input length mismatch"));
        }
        let out = self.alloc_dev(n * c)?;
        let pipeline = self.kernel_pipeline(
            "emb_gather",
            &EMB_GATHER_ZSL,
            Some(EMB_GATHER_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[weight.buf.index(), idx.buf.index(), out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(n as u32), Scalar::U32(c as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [((n * c) as u32 + 255) / 256, 1, 1])?;
        Ok(out)
    }

    pub fn embedding_bwd_dev(
        &self,
        g: &DevTensor,
        idx: &DevTensor,
        vocab: usize,
        n: usize,
        c: usize,
    ) -> Result<DevTensor> {
        if g.len != n * c || idx.len != n {
            return Err(err("embedding_bwd_dev input length mismatch"));
        }
        let dw = self.alloc_dev(vocab * c)?;
        self.zero_dev(&dw)?;
        let pipeline = self.kernel_pipeline(
            "emb_scatter",
            &EMB_SCATTER_ZSL,
            Some(EMB_SCATTER_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[g.buf.index(), idx.buf.index(), dw.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(n as u32), Scalar::U32(c as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [((n * c) as u32 + 255) / 256, 1, 1])?;
        Ok(dw)
    }
}
