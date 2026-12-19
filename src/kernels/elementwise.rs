use std::time::Instant;
use std::sync::atomic::Ordering;
use zengpu::{Bindings, Scalar};
use zengpu::shader::{ZslShader, zsl};

use crate::device::{DevTensor, ZenEngine, Result, err, prof, DISPATCH_NS, N_DISPATCH};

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

const SCALE_ZSL: ZslShader = zsl!(
    push P { n: u32, scale: f32 }
    @workgroup_size(256)
    kernel scale(x: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
        let i = id.x
        if i < p.n {
            out[i] = x[i] * p.scale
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

const SCALE_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, float* __restrict__ out,
                unsigned int N, float scale) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = x[i] * scale;
}
"#;

const ZERO_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(float* __restrict__ out, unsigned int N) {
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<N)out[i]=0.f;
}
"#;

pub(super) const ADD: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel add(
        id: global_id,
        a: device buffer<f32>,
        b: device buffer<f32>,
        c: device mut buffer<f32>,
        p: P,
    ) {
        let i = id.x
        if i < p.n {
            c[i] = a[i] + b[i]
        }
    }
);

const SUB: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel sub(
        id: global_id,
        a: device buffer<f32>,
        b: device buffer<f32>,
        c: device mut buffer<f32>,
        p: P,
    ) {
        let i = id.x
        if i < p.n {
            c[i] = a[i] + b[i] * -1.0
        }
    }
);

const MUL: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel mul(
        id: global_id,
        a: device buffer<f32>,
        b: device buffer<f32>,
        c: device mut buffer<f32>,
        p: P,
    ) {
        let i = id.x
        if i < p.n {
            c[i] = a[i] * b[i]
        }
    }
);

const DIV: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel div(
        id: global_id,
        a: device buffer<f32>,
        b: device buffer<f32>,
        c: device mut buffer<f32>,
        p: P,
    ) {
        let i = id.x
        if i < p.n {
            c[i] = a[i] / b[i]
        }
    }
);

const EXP: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel exp_k(
        id: global_id,
        a: device buffer<f32>,
        b: device mut buffer<f32>,
        p: P,
    ) {
        let i = id.x
        if i < p.n {
            b[i] = exp(a[i])
        }
    }
);

const LOG: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel log_k(
        id: global_id,
        a: device buffer<f32>,
        b: device mut buffer<f32>,
        p: P,
    ) {
        let i = id.x
        if i < p.n {
            b[i] = log(a[i])
        }
    }
);

const SQRT: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel sqrt_k(
        id: global_id,
        a: device buffer<f32>,
        b: device mut buffer<f32>,
        p: P,
    ) {
        let i = id.x
        if i < p.n {
            b[i] = sqrt(a[i])
        }
    }
);

const POW: ZslShader = zsl!(
    push P { n: u32, power: f32 }
    @workgroup_size(256)
    kernel pow_k(
        id: global_id,
        a: device buffer<f32>,
        b: device mut buffer<f32>,
        p: P,
    ) {
        let i = id.x
        if i < p.n {
            b[i] = pow(a[i], p.power)
        }
    }
);

impl ZenEngine {
    fn run_binary_dev(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        shader: &ZslShader,
        name: &'static str,
    ) -> Result<DevTensor> {
        if a.len != b.len {
            return Err(err(format!(
                "device tensor length mismatch: {} != {}",
                a.len, b.len
            )));
        }

        let c = self.alloc_dev(a.len)?;
        let pipeline = self.kernel_pipeline(name, shader, None, [256, 1, 1])?;
        let bindings = Bindings {
            buffers: &[a.buf.index(), b.buf.index(), c.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(a.len as u32)],
        };
        let grid = [(a.len as u32 + 255) / 256, 1, 1];
        self.device
            .dispatch(pipeline, bindings, grid)
            .map_err(|e| err(e.to_string()))?;

        Ok(c)
    }

    pub fn add_dev(&self, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        self.run_binary_dev(a, b, &ADD, "add")
    }

    pub fn sub_dev(&self, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        self.run_binary_dev(a, b, &SUB, "sub")
    }

    pub fn mul_dev(&self, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        self.run_binary_dev(a, b, &MUL, "mul")
    }

    pub fn div_dev(&self, a: &DevTensor, b: &DevTensor) -> Result<DevTensor> {
        self.run_binary_dev(a, b, &DIV, "div")
    }

    pub fn copy_dev(&self, x: &DevTensor) -> Result<DevTensor> {
        let out = self.alloc_dev(x.len)?;
        let pipeline = self.kernel_pipeline("copy", &COPY_ZSL, Some(COPY_HIP), [256, 1, 1])?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(x.len as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(x.len as u32 + 255) / 256, 1, 1])?;
        Ok(out)
    }

    pub fn scale_dev(&self, x: &DevTensor, scale: f32) -> Result<DevTensor> {
        let out = self.alloc_dev(x.len)?;
        let pipeline = self.kernel_pipeline("scale", &SCALE_ZSL, Some(SCALE_HIP), [256, 1, 1])?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(x.len as u32), Scalar::F32(scale)],
        };
        self.dispatch_profiled(pipeline, bindings, [(x.len as u32 + 255) / 256, 1, 1])?;
        Ok(out)
    }

    pub(crate) fn zero_dev(&self, out: &DevTensor) -> Result<()> {
        let pipeline = self.kernel_pipeline("zero", &ZERO_ZSL, Some(ZERO_HIP), [256, 1, 1])?;
        let bindings = Bindings {
            buffers: &[out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(out.len as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(out.len as u32 + 255) / 256, 1, 1])
    }

    pub fn zeros_dev(&self, len: usize) -> Result<DevTensor> {
        let out = self.alloc_dev(len)?;
        if let Err(error) = self.zero_dev(&out) {
            self.free_dev(out);
            return Err(error);
        }
        Ok(out)
    }

    fn run_binary(
        &self,
        a: &[f32],
        b: &[f32],
        shader: &ZslShader,
        name: &'static str,
        extra_scalars: &[Scalar],
    ) -> Result<Vec<f32>> {
        let n = a.len();
        let ba = self.upload(a).map_err(|e| err(e.to_string()))?;
        let bb = self.upload(b).map_err(|e| err(e.to_string()))?;
        let bc = self.alloc(n * 4).map_err(|e| err(e.to_string()))?;

        let pipeline = self.kernel_pipeline(name, shader, None, [256, 1, 1])?;

        let mut scalars = vec![Scalar::U32(n as u32)];
        scalars.extend_from_slice(extra_scalars);

        let bindings = Bindings {
            buffers: &[ba.index(), bb.index(), bc.index()],
            textures: &[],
            images: &[],
            scalars: &scalars,
        };
        let grid = [(n as u32 + 255) / 256, 1, 1];
        let start = prof().then(Instant::now);
        let result = self.device.dispatch(pipeline, bindings, grid);
        if let Some(start) = start {
            DISPATCH_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            N_DISPATCH.fetch_add(1, Ordering::Relaxed);
        }
        result.map_err(|e| err(e.to_string()))?;

        let out = self.download(bc, n).map_err(|e| err(e.to_string()))?;

        self.recycle(ba, n * 4);
        self.recycle(bb, n * 4);
        self.recycle(bc, n * 4);
        Ok(out)
    }

    fn run_unary(
        &self,
        a: &[f32],
        shader: &ZslShader,
        name: &'static str,
        extra_scalars: &[Scalar],
    ) -> Result<Vec<f32>> {
        let n = a.len();
        let ba = self.upload(a).map_err(|e| err(e.to_string()))?;
        let bb = self.alloc(n * 4).map_err(|e| err(e.to_string()))?;

        let pipeline = self.kernel_pipeline(name, shader, None, [256, 1, 1])?;

        let mut scalars = vec![Scalar::U32(n as u32)];
        scalars.extend_from_slice(extra_scalars);

        let bindings = Bindings {
            buffers: &[ba.index(), bb.index()],
            textures: &[],
            images: &[],
            scalars: &scalars,
        };
        let grid = [(n as u32 + 255) / 256, 1, 1];
        let start = prof().then(Instant::now);
        let result = self.device.dispatch(pipeline, bindings, grid);
        if let Some(start) = start {
            DISPATCH_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            N_DISPATCH.fetch_add(1, Ordering::Relaxed);
        }
        result.map_err(|e| err(e.to_string()))?;

        let out = self.download(bb, n).map_err(|e| err(e.to_string()))?;

        self.recycle(ba, n * 4);
        self.recycle(bb, n * 4);
        Ok(out)
    }

    pub fn add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        self.run_binary(a, b, &ADD, "add", &[])
    }

    pub fn sub(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        self.run_binary(a, b, &SUB, "sub", &[])
    }

    pub fn mul(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        self.run_binary(a, b, &MUL, "mul", &[])
    }

    pub fn div(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        self.run_binary(a, b, &DIV, "div", &[])
    }

    pub fn exp(&self, a: &[f32]) -> Result<Vec<f32>> {
        self.run_unary(a, &EXP, "exp", &[])
    }

    pub fn log(&self, a: &[f32]) -> Result<Vec<f32>> {
        self.run_unary(a, &LOG, "log", &[])
    }

    pub fn sqrt(&self, a: &[f32]) -> Result<Vec<f32>> {
        self.run_unary(a, &SQRT, "sqrt", &[])
    }

    pub fn pow(&self, a: &[f32], power: f32) -> Result<Vec<f32>> {
        self.run_unary(a, &POW, "pow", &[Scalar::F32(power)])
    }

    pub fn sum(&self, a: &[f32]) -> Result<f32> {
        Ok(a.iter().sum())
    }

    pub fn mean(&self, a: &[f32]) -> Result<f32> {
        if a.is_empty() {
            return Ok(0.0);
        }
        Ok(a.iter().sum::<f32>() / a.len() as f32)
    }
}
