use zengpu::{Bindings, Scalar};
use zengpu::shader::{ZslShader, zsl};

use crate::device::{DeviceBuffer, Result, Gpu, expect_len};

const LAYERNORM_FWD_ZSL: ZslShader = zsl!(
    push P { rows: u32, d: u32, eps: f32 }
    @workgroup_size(256)
    kernel layernorm_fwd(
        x: device buffer<f32>,
        gamma: device buffer<f32>,
        beta: device buffer<f32>,
        out: device mut buffer<f32>,
        xhat: device mut buffer<f32>,
        invstd: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let r = group_id().x
        if r < p.rows {
            let base = r * p.d
            let lane = local_id().x
            let chunks = (p.d + 255u32) / 256u32
            let local_sum: f32 = 0.0
            for c in 0..chunks {
                let j = lane + c * 256u32
                if j < p.d {
                    local_sum = local_sum + x[base + j]
                }
            }
            let mean = workgroup_reduce_add(local_sum) / p.d
            let local_var: f32 = 0.0
            for c in 0..chunks {
                let j = lane + c * 256u32
                if j < p.d {
                    let delta = x[base + j] - mean
                    local_var = local_var + delta * delta
                }
            }
            let var = workgroup_reduce_add(local_var) / p.d
            let is = 1.0 / sqrt(var + p.eps)
            if lane < 1u32 {
                invstd[r] = is
            }
            for c in 0..chunks {
                let j = lane + c * 256u32
                if j < p.d {
                    let h = (x[base + j] - mean) * is
                    xhat[base + j] = h
                    out[base + j] = h * gamma[j] + beta[j]
                }
            }
        }
    }
);

const LAYERNORM_BWD_ZSL: ZslShader = zsl!(
    push P { rows: u32, d: u32 }
    @workgroup_size(256)
    kernel layernorm_bwd(
        g: device buffer<f32>,
        xhat: device buffer<f32>,
        invstd: device buffer<f32>,
        gamma: device buffer<f32>,
        dx: device mut buffer<f32>,
        dgamma: device mut buffer<f32>,
        dbeta: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let r = group_id().x
        if r < p.rows {
            let base = r * p.d
            let lane = local_id().x
            let chunks = (p.d + 255u32) / 256u32
            let local_md: f32 = 0.0
            let local_mdx: f32 = 0.0
            for c in 0..chunks {
                let j = lane + c * 256u32
                if j < p.d {
                    let dh = g[base + j] * gamma[j]
                    local_md = local_md + dh
                    local_mdx = local_mdx + dh * xhat[base + j]
                }
            }
            let md = workgroup_reduce_add(local_md) / p.d
            let mdx = workgroup_reduce_add(local_mdx) / p.d
            let is = invstd[r]
            for c in 0..chunks {
                let j = lane + c * 256u32
                if j < p.d {
                    let dh = g[base + j] * gamma[j]
                    dx[base + j] = is * (dh - md - xhat[base + j] * mdx)
                    atomic_add(dgamma, j, g[base + j] * xhat[base + j])
                    atomic_add(dbeta, j, g[base + j])
                }
            }
        }
    }
);

const ZERO_PAIR_ZSL: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel zero_pair(
        a: device mut buffer<f32>,
        b: device mut buffer<f32>,
        p: P,
        id: global_id,
    ) {
        let i = id.x
        if i < p.n {
            a[i] = 0.0
            b[i] = 0.0
        }
    }
);

const LAYERNORM_FWD_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                const float* __restrict__ beta, float* __restrict__ out,
                float* __restrict__ xhat, float* __restrict__ invstd,
                unsigned int R, unsigned int D, float eps){
  unsigned int r=blockIdx.x*blockDim.x+threadIdx.x; if(r>=R)return;
  const float* xr=x+(size_t)r*D; float* o=out+(size_t)r*D; float* xh=xhat+(size_t)r*D;
  float mean=0.f; for(unsigned int j=0;j<D;++j) mean+=xr[j]; mean/=D;
  float var=0.f; for(unsigned int j=0;j<D;++j){float d=xr[j]-mean; var+=d*d;} var/=D;
  float is=rsqrtf(var+eps); invstd[r]=is;
  for(unsigned int j=0;j<D;++j){float h=(xr[j]-mean)*is; xh[j]=h; o[j]=h*gamma[j]+beta[j];}
}
"#;

const LAYERNORM_BWD_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ g, const float* __restrict__ xhat,
                const float* __restrict__ invstd, const float* __restrict__ gamma,
                float* __restrict__ dx, float* __restrict__ dgamma,
                float* __restrict__ dbeta, unsigned int R, unsigned int D){
  unsigned int r=blockIdx.x*blockDim.x+threadIdx.x; if(r>=R)return;
  const float* gr=g+(size_t)r*D; const float* xh=xhat+(size_t)r*D; float* o=dx+(size_t)r*D;
  float is=invstd[r];
  float md=0.f, mdx=0.f;
  for(unsigned int j=0;j<D;++j){float dh=gr[j]*gamma[j]; md+=dh; mdx+=dh*xh[j];}
  md/=D; mdx/=D;
  for(unsigned int j=0;j<D;++j){
    float dh=gr[j]*gamma[j];
    o[j]=is*(dh-md-xh[j]*mdx);
    atomicAdd(&dgamma[j], gr[j]*xh[j]);
    atomicAdd(&dbeta[j],  gr[j]);
  }
}
"#;

const ZERO_PAIR_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(float* __restrict__ a, float* __restrict__ b, unsigned int N) {
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N)return;
  a[i]=0.f; b[i]=0.f;
}
"#;

impl Gpu {
    pub fn layernorm_dev(
        &self,
        x: &DeviceBuffer,
        gamma: &DeviceBuffer,
        beta: &DeviceBuffer,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(DeviceBuffer, DeviceBuffer, DeviceBuffer)> {
        expect_len("layernorm_dev", x.len, rows * d)?;
        expect_len("layernorm_dev", gamma.len, d)?;
        expect_len("layernorm_dev", beta.len, d)?;
        let out = self.alloc_dev(x.len)?;
        let xhat = self.alloc_dev(x.len)?;
        let invstd = self.alloc_dev(rows)?;
        let pipeline = self.kernel_pipeline(
            "layernorm_fwd",
            &LAYERNORM_FWD_ZSL,
            Some(LAYERNORM_FWD_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[
                x.buf.index(),
                gamma.buf.index(),
                beta.buf.index(),
                out.buf.index(),
                xhat.buf.index(),
                invstd.buf.index(),
            ],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(rows as u32),
                Scalar::U32(d as u32),
                Scalar::F32(eps),
            ],
        };
        let grid_x = if self.raw_hip_enabled() {
            (rows as u32 + 255) / 256
        } else {
            rows as u32
        };
        self.dispatch_profiled(pipeline, bindings, [grid_x, 1, 1])?;
        Ok((out, xhat, invstd))
    }

    pub fn layernorm_bwd_dev(
        &self,
        g: &DeviceBuffer,
        xhat: &DeviceBuffer,
        invstd: &DeviceBuffer,
        gamma: &DeviceBuffer,
        rows: usize,
        d: usize,
    ) -> Result<(DeviceBuffer, DeviceBuffer, DeviceBuffer)> {
        expect_len("layernorm_bwd_dev", g.len, rows * d)?;
        expect_len("layernorm_bwd_dev", xhat.len, g.len)?;
        expect_len("layernorm_bwd_dev", invstd.len, rows)?;
        expect_len("layernorm_bwd_dev", gamma.len, d)?;
        let dx = self.alloc_dev(g.len)?;
        // The backward kernel atomically accumulates these cross-row reductions.
        let dgamma = self.alloc_dev(d)?;
        let dbeta = self.alloc_dev(d)?;
        let zero_pipeline = self.kernel_pipeline(
            "zero_pair",
            &ZERO_PAIR_ZSL,
            Some(ZERO_PAIR_HIP),
            [256, 1, 1],
        )?;
        let zero_bindings = Bindings {
            buffers: &[dgamma.buf.index(), dbeta.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(d as u32)],
        };
        self.dispatch_profiled(zero_pipeline, zero_bindings, [(d as u32 + 255) / 256, 1, 1])?;
        let pipeline = self.kernel_pipeline(
            "layernorm_bwd",
            &LAYERNORM_BWD_ZSL,
            Some(LAYERNORM_BWD_HIP),
            [256, 1, 1],
        )?;
        let bindings = Bindings {
            buffers: &[
                g.buf.index(),
                xhat.buf.index(),
                invstd.buf.index(),
                gamma.buf.index(),
                dx.buf.index(),
                dgamma.buf.index(),
                dbeta.buf.index(),
            ],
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
        Ok((dx, dgamma, dbeta))
    }
}

#[cfg(test)]
mod tests {
    use zengpu::{BackendPreference};

    use crate::device::{Gpu, Result};

    #[test]
    fn layernorm_zsl_workgroup_reduce_matches_cpu_reference() -> Result<()> {
        unsafe {
            std::env::set_var("ZEN_FORCE_ZSL", "1");
        }
        let engine = match Gpu::new() {
            Ok(engine) => engine,
            Err(error) => {
                println!("skipping layernorm_zsl_workgroup_reduce_matches_cpu_reference: {error}");
                return Ok(());
            }
        };
        if engine.backend() != BackendPreference::Hip {
            println!(
                "skipping layernorm_zsl_workgroup_reduce_matches_cpu_reference: HIP backend unavailable"
            );
            return Ok(());
        }

        const ROWS: usize = 37;
        const D: usize = 200;
        const EPS: f32 = 1e-5;
        let x: Vec<f32> = (0..ROWS * D)
            .map(|i| (i as f32 * 0.019).sin() * 2.5 + (i % 11) as f32 * 0.03)
            .collect();
        let gamma: Vec<f32> = (0..D)
            .map(|j| 0.75 + (j as f32 * 0.023).cos() * 0.2)
            .collect();
        let beta: Vec<f32> = (0..D).map(|j| (j as f32 * 0.031).sin() * 0.15).collect();
        let mut expected_out = vec![0.0; x.len()];
        let mut expected_xhat = vec![0.0; x.len()];
        let mut expected_invstd = vec![0.0; ROWS];
        for r in 0..ROWS {
            let base = r * D;
            let mut mean = 0.0;
            for j in 0..D {
                mean += x[base + j];
            }
            mean /= D as f32;
            let mut var = 0.0;
            for j in 0..D {
                let delta = x[base + j] - mean;
                var += delta * delta;
            }
            var /= D as f32;
            let invstd = 1.0 / (var + EPS).sqrt();
            expected_invstd[r] = invstd;
            for j in 0..D {
                let h = (x[base + j] - mean) * invstd;
                expected_xhat[base + j] = h;
                expected_out[base + j] = h * gamma[j] + beta[j];
            }
        }

        let x_dev = engine.upload_dev(&x)?;
        let gamma_dev = engine.upload_dev(&gamma)?;
        let beta_dev = engine.upload_dev(&beta)?;
        let (out_dev, xhat_dev, invstd_dev) =
            engine.layernorm_dev(&x_dev, &gamma_dev, &beta_dev, ROWS, D, EPS)?;
        let actual_out = engine.download_dev(&out_dev)?;
        let actual_xhat = engine.download_dev(&xhat_dev)?;
        let actual_invstd = engine.download_dev(&invstd_dev)?;
        let out_max_err = actual_out
            .iter()
            .zip(&expected_out)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        let xhat_max_err = actual_xhat
            .iter()
            .zip(&expected_xhat)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        let invstd_max_err = actual_invstd
            .iter()
            .zip(&expected_invstd)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "layernorm ZSL workgroup max errs: out={out_max_err}, xhat={xhat_max_err}, invstd={invstd_max_err}"
        );

        engine.free_dev(x_dev);
        engine.free_dev(gamma_dev);
        engine.free_dev(beta_dev);
        engine.free_dev(out_dev);
        engine.free_dev(xhat_dev);
        engine.free_dev(invstd_dev);
        assert!(
            out_max_err < 1e-4,
            "out max error {out_max_err} exceeded tolerance"
        );
        assert!(
            xhat_max_err < 1e-4,
            "xhat max error {xhat_max_err} exceeded tolerance"
        );
        assert!(
            invstd_max_err < 1e-4,
            "invstd max error {invstd_max_err} exceeded tolerance"
        );
        Ok(())
    }

    #[test]
    fn layernorm_bwd_zsl_workgroup_reduce_matches_cpu_reference() -> Result<()> {
        unsafe {
            std::env::set_var("ZEN_FORCE_ZSL", "1");
        }
        let engine = match Gpu::new() {
            Ok(engine) => engine,
            Err(error) => {
                println!(
                    "skipping layernorm_bwd_zsl_workgroup_reduce_matches_cpu_reference: {error}"
                );
                return Ok(());
            }
        };
        if engine.backend() != BackendPreference::Hip {
            println!(
                "skipping layernorm_bwd_zsl_workgroup_reduce_matches_cpu_reference: HIP backend unavailable"
            );
            return Ok(());
        }

        const ROWS: usize = 37;
        const D: usize = 200;
        const EPS: f32 = 1e-5;
        let x: Vec<f32> = (0..ROWS * D)
            .map(|i| (i as f32 * 0.019).sin() * 2.5 + (i % 11) as f32 * 0.03)
            .collect();
        let gamma: Vec<f32> = (0..D)
            .map(|j| 0.75 + (j as f32 * 0.023).cos() * 0.2)
            .collect();
        let g: Vec<f32> = (0..ROWS * D)
            .map(|i| (i as f32 * 0.029).cos() * 1.3)
            .collect();
        let mut xhat = vec![0.0; x.len()];
        let mut invstd = vec![0.0; ROWS];
        for r in 0..ROWS {
            let base = r * D;
            let mut mean = 0.0;
            for j in 0..D {
                mean += x[base + j];
            }
            mean /= D as f32;
            let mut var = 0.0;
            for j in 0..D {
                let delta = x[base + j] - mean;
                var += delta * delta;
            }
            var /= D as f32;
            invstd[r] = 1.0 / (var + EPS).sqrt();
            for j in 0..D {
                xhat[base + j] = (x[base + j] - mean) * invstd[r];
            }
        }

        let mut expected_dx = vec![0.0; x.len()];
        let mut expected_dgamma = vec![0.0; D];
        let mut expected_dbeta = vec![0.0; D];
        for r in 0..ROWS {
            let base = r * D;
            let mut md = 0.0;
            let mut mdx = 0.0;
            for j in 0..D {
                let dh = g[base + j] * gamma[j];
                md += dh;
                mdx += dh * xhat[base + j];
            }
            md /= D as f32;
            mdx /= D as f32;
            for j in 0..D {
                let dh = g[base + j] * gamma[j];
                expected_dx[base + j] = invstd[r] * (dh - md - xhat[base + j] * mdx);
                expected_dgamma[j] += g[base + j] * xhat[base + j];
                expected_dbeta[j] += g[base + j];
            }
        }

        let g_dev = engine.upload_dev(&g)?;
        let xhat_dev = engine.upload_dev(&xhat)?;
        let invstd_dev = engine.upload_dev(&invstd)?;
        let gamma_dev = engine.upload_dev(&gamma)?;
        let (dx_dev, dgamma_dev, dbeta_dev) =
            engine.layernorm_bwd_dev(&g_dev, &xhat_dev, &invstd_dev, &gamma_dev, ROWS, D)?;
        let actual_dx = engine.download_dev(&dx_dev)?;
        let actual_dgamma = engine.download_dev(&dgamma_dev)?;
        let actual_dbeta = engine.download_dev(&dbeta_dev)?;
        let dx_max_err = actual_dx
            .iter()
            .zip(&expected_dx)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        let dgamma_max_err = actual_dgamma
            .iter()
            .zip(&expected_dgamma)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        let dbeta_max_err = actual_dbeta
            .iter()
            .zip(&expected_dbeta)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "layernorm backward ZSL workgroup max errs: dx={dx_max_err}, dgamma={dgamma_max_err}, dbeta={dbeta_max_err}"
        );

        engine.free_dev(g_dev);
        engine.free_dev(xhat_dev);
        engine.free_dev(invstd_dev);
        engine.free_dev(gamma_dev);
        engine.free_dev(dx_dev);
        engine.free_dev(dgamma_dev);
        engine.free_dev(dbeta_dev);
        assert!(
            dx_max_err < 1e-4,
            "dx max error {dx_max_err} exceeded tolerance"
        );
        assert!(
            dgamma_max_err < 1e-3,
            "dgamma max error {dgamma_max_err} exceeded tolerance"
        );
        assert!(
            dbeta_max_err < 1e-3,
            "dbeta max error {dbeta_max_err} exceeded tolerance"
        );
        Ok(())
    }
}
