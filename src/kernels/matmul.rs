use numina::DType;
use zengpu::shader::{ZslShader, zsl};
use zengpu::{Bindings, Scalar};

use super::Gemm;
use crate::device::{DeviceBuffer, Gpu, Result, expect_dtype};

const TILED_SGEMM_ZSL: ZslShader = zsl!(
    push P { m: u32, n: u32, k: u32 }
    @workgroup_size(16, 16)
    kernel tiled_sgemm(
        a: device buffer<f32>,
        b: device buffer<f32>,
        c: device mut buffer<f32>,
        p: P,
    ) {
        shared as_tile: array<f32, 256>
        shared bs_tile: array<f32, 256>
        let lx = local_id().x
        let ly = local_id().y
        let row = group_id().y * 16 + ly
        let col = group_id().x * 16 + lx
        let sum: f32 = 0.0
        let tile_count = (p.k + 15) / 16
        for tile in 0..tile_count {
            let ak = tile * 16 + lx
            let bk = tile * 16 + ly
            if row < p.m && ak < p.k {
                as_tile[ly * 16 + lx] = a[row * p.k + ak]
            } else {
                as_tile[ly * 16 + lx] = 0.0
            }
            if bk < p.k && col < p.n {
                bs_tile[ly * 16 + lx] = b[bk * p.n + col]
            } else {
                bs_tile[ly * 16 + lx] = 0.0
            }
            barrier()
            for q in 0..16 {
                sum = sum + as_tile[ly * 16 + q] * bs_tile[q * 16 + lx]
            }
            barrier()
        }
        if row < p.m && col < p.n {
            c[row * p.n + col] = sum
        }
    }
);

const TILED_BGEMM_ZSL: ZslShader = zsl!(
    push P { m: u32, n: u32, k: u32 }
    @workgroup_size(16, 16)
    kernel tiled_bgemm(
        a: device buffer<f32>,
        b: device buffer<f32>,
        c: device mut buffer<f32>,
        p: P,
    ) {
        shared as_tile: array<f32, 256>
        shared bs_tile: array<f32, 256>
        let lx = local_id().x
        let ly = local_id().y
        let row = group_id().y * 16 + ly
        let col = group_id().x * 16 + lx
        let batch = group_id().z
        let ao = batch * p.m * p.k
        let bo = batch * p.k * p.n
        let sum: f32 = 0.0
        let tile_count = (p.k + 15) / 16
        for tile in 0..tile_count {
            let ak = tile * 16 + lx
            let bk = tile * 16 + ly
            if row < p.m && ak < p.k {
                as_tile[ly * 16 + lx] = a[ao + row * p.k + ak]
            } else {
                as_tile[ly * 16 + lx] = 0.0
            }
            if bk < p.k && col < p.n {
                bs_tile[ly * 16 + lx] = b[bo + bk * p.n + col]
            } else {
                bs_tile[ly * 16 + lx] = 0.0
            }
            barrier()
            for q in 0..16 {
                sum = sum + as_tile[ly * 16 + q] * bs_tile[q * 16 + lx]
            }
            barrier()
        }
        if row < p.m && col < p.n {
            c[batch * p.m * p.n + row * p.n + col] = sum
        }
    }
);

impl Gpu {
    pub(crate) fn matmul_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<DeviceBuffer> {
        if self.raw_hip_enabled() {
            let shape = Gemm {
                batch: 1,
                m,
                n,
                k,
                ta: false,
                tb: false,
            };
            return self.gemm_dev(a, b, shape);
        }
        let c = self.alloc_dev(m * n)?;
        let pipeline = self.pipeline_for(&TILED_SGEMM_ZSL, "sgemm_tiled_zsl", [16, 16, 1])?;
        let bindings = Bindings {
            buffers: &[a.buf.index(), b.buf.index(), c.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(m as u32),
                Scalar::U32(n as u32),
                Scalar::U32(k as u32),
            ],
        };
        let grid = [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        Ok(c)
    }

    pub(crate) fn matmul_bf16_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<DeviceBuffer> {
        expect_dtype("matmul_bf16_dev", a.dtype, DType::BF16)?;
        expect_dtype("matmul_bf16_dev", b.dtype, DType::BF16)?;
        let shape = Gemm {
            batch: 1,
            m,
            n,
            k,
            ta: false,
            tb: false,
        };
        self.gemm_dev(a, b, shape)
    }

    pub(crate) fn matmul_batched_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<DeviceBuffer> {
        if self.raw_hip_enabled() {
            let shape = Gemm {
                batch,
                m,
                n,
                k,
                ta: false,
                tb: false,
            };
            return self.gemm_dev(a, b, shape);
        }
        let c = self.alloc_dev(batch * m * n)?;
        let pipeline = self.pipeline_for(&TILED_BGEMM_ZSL, "bgemm_tiled_zsl", [16, 16, 1])?;
        let bindings = Bindings {
            buffers: &[a.buf.index(), b.buf.index(), c.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(m as u32),
                Scalar::U32(n as u32),
                Scalar::U32(k as u32),
            ],
        };
        let grid = [
            (n as u32).div_ceil(16),
            (m as u32).div_ceil(16),
            batch as u32,
        ];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        Ok(c)
    }

    pub(crate) fn matmul_batched_bf16_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<DeviceBuffer> {
        expect_dtype("matmul_batched_bf16_dev", a.dtype, DType::BF16)?;
        expect_dtype("matmul_batched_bf16_dev", b.dtype, DType::BF16)?;
        let shape = Gemm {
            batch,
            m,
            n,
            k,
            ta: false,
            tb: false,
        };
        self.gemm_dev(a, b, shape)
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;
    use zengpu::BackendPreference;

    use crate::device::{Gpu, Result};

    #[test]
    fn dev_resident_matmul() -> Result<()> {
        let engine = match Gpu::new() {
            Ok(engine) => engine,
            Err(error) => {
                println!("skipping dev_resident_matmul: {error}");
                return Ok(());
            }
        };

        const SIZE: usize = 64;
        let a: Vec<f32> = (0..SIZE * SIZE)
            .map(|i| ((i * 17 + 3) % 101) as f32 / 101.0)
            .collect();
        let b: Vec<f32> = (0..SIZE * SIZE)
            .map(|i| ((i * 29 + 7) % 103) as f32 / 103.0)
            .collect();
        let mut expected = vec![0.0; SIZE * SIZE];
        for row in 0..SIZE {
            for col in 0..SIZE {
                for inner in 0..SIZE {
                    expected[row * SIZE + col] += a[row * SIZE + inner] * b[inner * SIZE + col];
                }
            }
        }

        let da = engine.upload_dev(&a)?;
        let db = engine.upload_dev(&b)?;
        let dc = engine.matmul_dev(&da, &db, SIZE, SIZE, SIZE)?;
        let actual = engine.download_dev(&dc)?;
        let max_err = actual
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        println!("dev_resident max err: {max_err}");

        drop(da);
        drop(db);
        drop(dc);

        assert!(max_err < 1e-3, "max error {max_err} exceeded tolerance");
        Ok(())
    }

    #[test]
    fn bf16_upload_roundtrip_and_gemm() -> Result<()> {
        let engine = match Gpu::new() {
            Ok(engine) => engine,
            Err(error) => {
                println!("skipping bf16_upload_roundtrip_and_gemm: {error}");
                return Ok(());
            }
        };
        if engine.backend() != BackendPreference::Hip {
            println!("skipping bf16_upload_roundtrip_and_gemm: HIP backend unavailable");
            return Ok(());
        }

        let roundtrip_input = [-3.3125, -0.1251, 0.0, 0.33333334, 1.001, 127.75];
        let roundtrip_dev = engine.upload_dev_bf16(&roundtrip_input)?;
        assert_eq!(roundtrip_dev.dtype(), DType::BF16);
        let roundtrip = engine.download_dev_f32(&roundtrip_dev)?;
        let roundtrip_err = roundtrip
            .iter()
            .zip(roundtrip_input)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        let roundtrip_rel_err = roundtrip
            .iter()
            .zip(roundtrip_input)
            .filter(|(_, expected)| *expected != 0.0)
            .map(|(actual, expected)| (actual - expected).abs() / expected.abs())
            .fold(0.0_f32, f32::max);
        println!("bf16 round-trip max abs err: {roundtrip_err}, max rel err: {roundtrip_rel_err}");
        drop(roundtrip_dev);
        assert!(
            roundtrip_rel_err < 8e-3,
            "bf16 round-trip error {roundtrip_rel_err}"
        );

        let cast_src = engine.upload_dev(&roundtrip_input)?;
        let cast_bf16 = engine.cast_dev(&cast_src, DType::BF16)?;
        let cast_f32 = engine.cast_dev(&cast_bf16, DType::F32)?;
        let cast_roundtrip = engine.download_dev_f32(&cast_f32)?;
        let cast_rel_err = cast_roundtrip
            .iter()
            .zip(roundtrip_input)
            .filter(|(_, expected)| *expected != 0.0)
            .map(|(actual, expected)| (actual - expected).abs() / expected.abs())
            .fold(0.0_f32, f32::max);
        println!("bf16 device cast round-trip max rel err: {cast_rel_err}");
        drop(cast_src);
        drop(cast_bf16);
        drop(cast_f32);
        assert!(cast_rel_err < 8e-3, "bf16 device cast error {cast_rel_err}");

        const M: usize = 37;
        const N: usize = 29;
        const K: usize = 41;
        let a: Vec<f32> = (0..M * K)
            .map(|i| ((i * 17 + 3) % 101) as f32 / 101.0)
            .collect();
        let b: Vec<f32> = (0..K * N)
            .map(|i| ((i * 29 + 7) % 103) as f32 / 103.0)
            .collect();
        let mut expected = vec![0.0; M * N];
        for row in 0..M {
            for col in 0..N {
                for inner in 0..K {
                    expected[row * N + col] += a[row * K + inner] * b[inner * N + col];
                }
            }
        }

        let da = engine.upload_dev_bf16(&a)?;
        let db = engine.upload_dev_bf16(&b)?;
        let dc = engine.matmul_bf16_dev(&da, &db, M, N, K)?;
        assert_eq!(dc.dtype(), DType::BF16);
        let actual = engine.download_dev_f32(&dc)?;
        let max_rel_err = actual
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| (actual - expected).abs() / expected.abs().max(1e-6))
            .fold(0.0_f32, f32::max);
        println!("bf16 GEMM max rel err: {max_rel_err}");

        drop(da);
        drop(db);
        drop(dc);
        assert!(max_rel_err < 2e-2, "bf16 GEMM relative error {max_rel_err}");
        Ok(())
    }
}
