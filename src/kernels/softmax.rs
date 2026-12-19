use zengpu::shader::{ZslShader, zsl};
use zengpu::{Bindings, Scalar};

use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, Gpu, Result, expect_len};

const SOFTMAX_FWD_ZSL: ZslShader = zsl!(
    push P { rows: u32, d: u32 }
    @workgroup_size(256)
    kernel softmax_fwd(
        x: device buffer<f32>,
        y: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let r = group_id().x
        if r < p.rows {
            let base = r * p.d
            let lane = local_id().x
            let chunks = (p.d + 255u32) / 256u32
            let local_m: f32 = -3.402823e38
            for c in 0..chunks {
                let j = lane + c * 256u32
                if j < p.d {
                    local_m = max(local_m, x[base + j])
                }
            }
            let m = workgroup_reduce_max(local_m)
            let local_sum: f32 = 0.0
            for c in 0..chunks {
                let j = lane + c * 256u32
                if j < p.d {
                    let e = exp(x[base + j] - m)
                    y[base + j] = e
                    local_sum = local_sum + e
                }
            }
            let sum = workgroup_reduce_add(local_sum)
            let inv = 1.0 / sum
            for c in 0..chunks {
                let j = lane + c * 256u32
                if j < p.d {
                    y[base + j] = y[base + j] * inv
                }
            }
        }
    }
);

const SOFTMAX_BWD_ZSL: ZslShader = zsl!(
    push P { rows: u32, d: u32 }
    @workgroup_size(256)
    kernel softmax_bwd(
        y: device buffer<f32>,
        g: device buffer<f32>,
        dx: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let r = group_id().x
        if r < p.rows {
            let base = r * p.d
            let lane = local_id().x
            let chunks = (p.d + 255u32) / 256u32
            let local_dot: f32 = 0.0
            for c in 0..chunks {
                let j = lane + c * 256u32
                if j < p.d {
                    local_dot = local_dot + g[base + j] * y[base + j]
                }
            }
            let dot = workgroup_reduce_add(local_dot)
            for c in 0..chunks {
                let j = lane + c * 256u32
                if j < p.d {
                    dx[base + j] = y[base + j] * (g[base + j] - dot)
                }
            }
        }
    }
);

const SOFTMAX_FWD_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, float* __restrict__ y,
                unsigned int R, unsigned int D) {
    unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const float* xr = x + (size_t)r * D; float* yr = y + (size_t)r * D;
    float m = -3.402823e38f;
    for (unsigned int j=0;j<D;++j) m = fmaxf(m, xr[j]);
    float s = 0.f;
    for (unsigned int j=0;j<D;++j) { float e = __expf(xr[j]-m); yr[j]=e; s+=e; }
    float inv = 1.f/s;
    for (unsigned int j=0;j<D;++j) yr[j]*=inv;
}
"#;

const SOFTMAX_BWD_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ y, const float* __restrict__ g,
                float* __restrict__ dx, unsigned int R, unsigned int D) {
    unsigned int r = blockIdx.x*blockDim.x+threadIdx.x; if (r>=R) return;
    const float* yr=y+(size_t)r*D; const float* gr=g+(size_t)r*D; float* o=dx+(size_t)r*D;
    float dot=0.f; for (unsigned int j=0;j<D;++j) dot+=gr[j]*yr[j];
    for (unsigned int j=0;j<D;++j) o[j]=yr[j]*(gr[j]-dot);
}
"#;

impl Gpu {
    pub fn softmax_dev(&self, x: &DeviceBuffer, rows: usize, d: usize) -> Result<DeviceBuffer> {
        expect_len("softmax_dev", x.len, rows * d)?;
        let y = self.alloc_dev(x.len)?;
        let pipeline = self.kernel_pipeline(
            "softmax_fwd",
            &SOFTMAX_FWD_ZSL,
            Some(SOFTMAX_FWD_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), y.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(rows as u32), Scalar::U32(d as u32)],
        };
        let grid_x = if self.raw_hip_enabled() {
            (rows as u32 + 255) / 256
        } else {
            rows as u32
        };
        self.dispatch_profiled(pipeline, bindings, [grid_x, 1, 1])?;
        Ok(y)
    }

    pub fn softmax_bwd_dev(
        &self,
        y: &DeviceBuffer,
        g: &DeviceBuffer,
        rows: usize,
        d: usize,
    ) -> Result<DeviceBuffer> {
        expect_len("softmax_bwd_dev", y.len, rows * d)?;
        expect_len("softmax_bwd_dev", g.len, y.len)?;
        let dx = self.alloc_dev(y.len)?;
        let pipeline = self.kernel_pipeline(
            "softmax_bwd",
            &SOFTMAX_BWD_ZSL,
            Some(SOFTMAX_BWD_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[y.buf.index(), g.buf.index(), dx.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(rows as u32), Scalar::U32(d as u32)],
        };
        let grid_x = if self.raw_hip_enabled() {
            (rows as u32 + 255) / 256
        } else {
            rows as u32
        };
        self.dispatch_profiled(pipeline, bindings, [grid_x, 1, 1])?;
        Ok(dx)
    }
}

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
    ) -> Result<DeviceBuffer> {
        let op = "softmax_rows";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let end = rows.checked_mul(n).and_then(|e| e.checked_add(base));
        if end.is_none_or(|end| end > x.len() || end > u32::MAX as usize) {
            return Err(DeviceError::InvalidShape { op });
        }
        let out = self.alloc_dev_dtype(rows * n, dtype)?;
        if rows * n == 0 {
            return Ok(out);
        }
        let key = format!("softmax_rows_{ty}_{log}");
        let pipeline = self.pipeline_text(&key, &rows_source(ty, log), [256, 1, 1])?;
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

#[cfg(test)]
mod tests {
    use zengpu::BackendPreference;

    use crate::device::{Gpu, Result};

    #[test]
    fn softmax_zsl_workgroup_reduce_matches_cpu_reference() -> Result<()> {
        unsafe {
            std::env::set_var("ZEN_FORCE_ZSL", "1");
        }
        let engine = match Gpu::new() {
            Ok(engine) => engine,
            Err(error) => {
                println!("skipping softmax_zsl_workgroup_reduce_matches_cpu_reference: {error}");
                return Ok(());
            }
        };
        if engine.backend() != BackendPreference::Hip {
            println!(
                "skipping softmax_zsl_workgroup_reduce_matches_cpu_reference: HIP backend unavailable"
            );
            return Ok(());
        }

        const ROWS: usize = 37;
        const D: usize = 200;
        let x: Vec<f32> = (0..ROWS * D)
            .map(|i| (i as f32 * 0.013).sin() * 5.0)
            .collect();
        let mut expected = vec![0.0; x.len()];
        for r in 0..ROWS {
            let base = r * D;
            let m = x[base..base + D]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for j in 0..D {
                let e = (x[base + j] - m).exp();
                expected[base + j] = e;
                sum += e;
            }
            for j in 0..D {
                expected[base + j] /= sum;
            }
        }

        let x_dev = engine.upload_dev(&x)?;
        let y_dev = engine.softmax_dev(&x_dev, ROWS, D)?;
        let actual = engine.download_dev(&y_dev)?;
        let max_err = actual
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        println!("softmax ZSL workgroup max err: {max_err}");

        drop(x_dev);
        drop(y_dev);
        assert!(max_err < 1e-4, "max error {max_err} exceeded tolerance");
        Ok(())
    }

    #[test]
    fn softmax_bwd_zsl_workgroup_reduce_matches_cpu_reference() -> Result<()> {
        unsafe {
            std::env::set_var("ZEN_FORCE_ZSL", "1");
        }
        let engine = match Gpu::new() {
            Ok(engine) => engine,
            Err(error) => {
                println!(
                    "skipping softmax_bwd_zsl_workgroup_reduce_matches_cpu_reference: {error}"
                );
                return Ok(());
            }
        };
        if engine.backend() != BackendPreference::Hip {
            println!(
                "skipping softmax_bwd_zsl_workgroup_reduce_matches_cpu_reference: HIP backend unavailable"
            );
            return Ok(());
        }

        const ROWS: usize = 37;
        const D: usize = 200;
        let x: Vec<f32> = (0..ROWS * D)
            .map(|i| (i as f32 * 0.013).sin() * 5.0)
            .collect();
        let g: Vec<f32> = (0..ROWS * D)
            .map(|i| (i as f32 * 0.017).cos() * 1.75)
            .collect();
        let mut y = vec![0.0; x.len()];
        let mut expected = vec![0.0; x.len()];
        for r in 0..ROWS {
            let base = r * D;
            let m = x[base..base + D]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for j in 0..D {
                y[base + j] = (x[base + j] - m).exp();
                sum += y[base + j];
            }
            for j in 0..D {
                y[base + j] /= sum;
            }
            let mut dot = 0.0;
            for j in 0..D {
                dot += g[base + j] * y[base + j];
            }
            for j in 0..D {
                expected[base + j] = y[base + j] * (g[base + j] - dot);
            }
        }

        let y_dev = engine.upload_dev(&y)?;
        let g_dev = engine.upload_dev(&g)?;
        let dx_dev = engine.softmax_bwd_dev(&y_dev, &g_dev, ROWS, D)?;
        let actual = engine.download_dev(&dx_dev)?;
        let max_err = actual
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        println!("softmax backward ZSL workgroup max err: {max_err}");

        drop(y_dev);
        drop(g_dev);
        drop(dx_dev);
        assert!(max_err < 1e-4, "max error {max_err} exceeded tolerance");
        Ok(())
    }
}
