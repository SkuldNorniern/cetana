use zengpu::shader::{ZslShader, zsl};
use zengpu::{Bindings, Scalar};

use crate::device::{DeviceBuffer, DeviceError, Gpu, Result, expect_len};

const TRANSPOSE2D_ZSL: ZslShader = zsl!(
    push P { rows: u32, cols: u32 }
    @workgroup_size(256)
    kernel transpose2d(x: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.rows * p.cols {
            let r = i / p.cols
            let c = i - r * p.cols
            out[c * p.rows + r] = x[i]
        }
    }
);

const TRANSPOSE_LAST2_ZSL: ZslShader = zsl!(
    push P { batch: u32, rows: u32, cols: u32 }
    @workgroup_size(256)
    kernel transpose_last2(x: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        let plane = p.rows * p.cols
        if i < p.batch * plane {
            let b = i / plane
            let q = i - b * plane
            let r = q / p.cols
            let c = q - r * p.cols
            out[b * plane + c * p.rows + r] = x[i]
        }
    }
);

const BIAS_ADD_ZSL: ZslShader = zsl!(
    push P { n: u32, c: u32 }
    @workgroup_size(256)
    kernel bias_add(
        x: device buffer<f32>,
        bias: device buffer<f32>,
        out: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let i = id.x
        if i < p.n {
            let col = i - (i / p.c) * p.c
            out[i] = x[i] + bias[col]
        }
    }
);

const BIAS_ROWSUM_ZSL: ZslShader = zsl!(
    push P { rows: u32, c: u32 }
    @workgroup_size(256)
    kernel bias_rowsum(
        g: device buffer<f32>,
        dbias: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let col = id.x
        if col < p.c {
            let sum: f32 = 0.0
            for r in 0..p.rows {
                sum = sum + g[r * p.c + col]
            }
            dbias[col] = sum
        }
    }
);

const SLICE_COLS_ZSL: ZslShader = zsl!(
    push P { rows: u32, cols: u32, len: u32, start: u32 }
    @workgroup_size(256)
    kernel slice_cols(x: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.rows * p.len {
            let r = i / p.len
            let l = i - r * p.len
            out[i] = x[r * p.cols + p.start + l]
        }
    }
);

const SLICE_COLS_BWD_ZSL: ZslShader = zsl!(
    push P { rows: u32, cols: u32, len: u32, start: u32 }
    @workgroup_size(256)
    kernel slice_cols_bwd(
        g: device buffer<f32>,
        dx: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let i = id.x
        if i < p.rows * p.len {
            let r = i / p.len
            let l = i - r * p.len
            dx[r * p.cols + p.start + l] = g[i]
        }
    }
);

const TRANSPOSE2D_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, float* __restrict__ out,
                unsigned int rows, unsigned int cols) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int n = rows * cols;
    if (i < n) {
        unsigned int r = i / cols, c = i - r * cols;
        out[c * rows + r] = x[i];
    }
}
"#;

const TRANSPOSE_LAST2_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, float* __restrict__ out,
                unsigned int batch, unsigned int rows, unsigned int cols) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int plane = rows * cols, n = batch * plane;
    if (i < n) {
        unsigned int b = i / plane, p = i - b * plane;
        unsigned int r = p / cols, c = p - r * cols;
        out[b * plane + c * rows + r] = x[i];
    }
}
"#;

const BIAS_ADD_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                float* __restrict__ out, unsigned int N, unsigned int C) {
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<N)out[i]=x[i]+bias[i%C];
}
"#;

const BIAS_ROWSUM_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ g, float* __restrict__ dbias,
                unsigned int rows, unsigned int C) {
  unsigned int c=blockIdx.x*blockDim.x+threadIdx.x; if(c>=C)return;
  float sum=0.f; for(unsigned int r=0;r<rows;++r)sum+=g[(size_t)r*C+c];
  dbias[c]=sum;
}
"#;

const SLICE_COLS_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, float* __restrict__ out,
                unsigned int R, unsigned int C, unsigned int L, unsigned int start) {
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned int total=R*L; if(i>=total)return;
  unsigned int r=i/L, l=i-r*L; out[i]=x[(size_t)r*C+start+l];
}
"#;

const SLICE_COLS_BWD_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ g, float* __restrict__ dx,
                unsigned int R, unsigned int C, unsigned int L, unsigned int start) {
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned int total=R*L; if(i>=total)return;
  unsigned int r=i/L, l=i-r*L; dx[(size_t)r*C+start+l]=g[i];
}
"#;

impl Gpu {
    pub fn transpose2d_dev(
        &self,
        x: &DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<DeviceBuffer> {
        expect_len("transpose2d_dev", x.len, rows * cols)?;
        let out = self.alloc_dev(x.len)?;
        let pipeline = self.kernel_pipeline(
            "transpose2d",
            &TRANSPOSE2D_ZSL,
            Some(TRANSPOSE2D_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(rows as u32), Scalar::U32(cols as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(x.len as u32 + 255) / 256, 1, 1])?;
        Ok(out)
    }

    pub fn transpose_last2_dev(
        &self,
        x: &DeviceBuffer,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<DeviceBuffer> {
        expect_len("transpose_last2_dev", x.len, batch * rows * cols)?;
        let out = self.alloc_dev(x.len)?;
        let pipeline = self.kernel_pipeline(
            "transpose_last2",
            &TRANSPOSE_LAST2_ZSL,
            Some(TRANSPOSE_LAST2_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(batch as u32),
                Scalar::U32(rows as u32),
                Scalar::U32(cols as u32),
            ],
        };
        self.dispatch_profiled(pipeline, bindings, [(x.len as u32 + 255) / 256, 1, 1])?;
        Ok(out)
    }

    pub fn bias_add_dev(
        &self,
        x: &DeviceBuffer,
        bias: &DeviceBuffer,
        c: usize,
    ) -> Result<DeviceBuffer> {
        if c == 0 || x.len % c != 0 {
            return Err(DeviceError::InvalidShape { op: "bias_add_dev" });
        }
        expect_len("bias_add_dev", bias.len, c)?;
        let out = self.alloc_dev(x.len)?;
        let pipeline =
            self.kernel_pipeline("bias_add", &BIAS_ADD_ZSL, Some(BIAS_ADD_HIP), [256, 1, 1])?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), bias.buf.index(), out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(x.len as u32), Scalar::U32(c as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(x.len as u32 + 255) / 256, 1, 1])?;
        Ok(out)
    }

    pub fn bias_rowsum_dev(&self, g: &DeviceBuffer, rows: usize, c: usize) -> Result<DeviceBuffer> {
        expect_len("bias_rowsum_dev", g.len, rows * c)?;
        let dbias = self.alloc_dev(c)?;
        let pipeline = self.kernel_pipeline(
            "bias_rowsum",
            &BIAS_ROWSUM_ZSL,
            Some(BIAS_ROWSUM_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[g.buf.index(), dbias.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(rows as u32), Scalar::U32(c as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(c as u32 + 255) / 256, 1, 1])?;
        Ok(dbias)
    }

    pub fn slice_cols_dev(
        &self,
        x: &DeviceBuffer,
        r: usize,
        c: usize,
        len: usize,
        start: usize,
    ) -> Result<DeviceBuffer> {
        expect_len("slice_cols_dev", x.len, r * c)?;
        if start + len > c {
            return Err(DeviceError::InvalidShape {
                op: "slice_cols_dev",
            });
        }
        let out = self.alloc_dev(r * len)?;
        let pipeline = self.kernel_pipeline(
            "slice_cols",
            &SLICE_COLS_ZSL,
            Some(SLICE_COLS_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(r as u32),
                Scalar::U32(c as u32),
                Scalar::U32(len as u32),
                Scalar::U32(start as u32),
            ],
        };
        self.dispatch_profiled(pipeline, bindings, [((r * len) as u32 + 255) / 256, 1, 1])?;
        Ok(out)
    }

    pub fn slice_cols_bwd_dev(
        &self,
        g: &DeviceBuffer,
        r: usize,
        c: usize,
        len: usize,
        start: usize,
    ) -> Result<DeviceBuffer> {
        expect_len("slice_cols_bwd_dev", g.len, r * len)?;
        if start + len > c {
            return Err(DeviceError::InvalidShape {
                op: "slice_cols_bwd_dev",
            });
        }
        let dx = self.alloc_dev(r * c)?;
        self.zero_dev(&dx)?;
        let pipeline = self.kernel_pipeline(
            "slice_cols_bwd",
            &SLICE_COLS_BWD_ZSL,
            Some(SLICE_COLS_BWD_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[g.buf.index(), dx.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(r as u32),
                Scalar::U32(c as u32),
                Scalar::U32(len as u32),
                Scalar::U32(start as u32),
            ],
        };
        self.dispatch_profiled(pipeline, bindings, [((r * len) as u32 + 255) / 256, 1, 1])?;
        Ok(dx)
    }
}
