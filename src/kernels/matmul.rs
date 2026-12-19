use std::time::Instant;
use std::sync::atomic::Ordering;
use zengpu::{BackendPreference, Bindings, Scalar};
use zengpu::shader::{ZslShader, zsl};
use numina::{DType};

use crate::device::{DevTensor, ZenEngine, Result, err, prof, DISPATCH_NS, N_DISPATCH};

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

const SGEMM_BIAS_ZSL: ZslShader = zsl!(
    push P { m: u32, n: u32, k: u32 }
    @workgroup_size(16, 16)
    kernel sgemm_bias(
        a: device buffer<f32>,
        b: device buffer<f32>,
        bias: device buffer<f32>,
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
            c[row * p.n + col] = sum + bias[col]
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

const TILED_SGEMM_HIP: &str = r#"
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ A, const float* __restrict__ B,
                float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];
    unsigned int tx = threadIdx.x, ty = threadIdx.y;
    unsigned int tid = ty * 16 + tx;
    unsigned int blockRow = blockIdx.y * BM;
    unsigned int blockCol = blockIdx.x * BN;
    float acc[TM][TN] = {{0.0f}};
    for (unsigned int tileK = 0; tileK < K; tileK += BK) {
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK) / 256; ++load) {
            unsigned int i = tid + load * 256;
            unsigned int row = i / BK;
            unsigned int col = i % BK;
            unsigned int globalRow = blockRow + row;
            unsigned int globalCol = tileK + col;
            As[row][col] = (globalRow < M && globalCol < K)
                ? A[(size_t)globalRow * K + globalCol] : 0.0f;
        }
        #pragma unroll
        for (unsigned int load = 0; load < (BK * BN) / 256; ++load) {
            unsigned int i = tid + load * 256;
            unsigned int row = i / BN;
            unsigned int col = i % BN;
            unsigned int globalRow = tileK + row;
            unsigned int globalCol = blockCol + col;
            Bs[row][col] = (globalRow < K && globalCol < N)
                ? B[(size_t)globalRow * N + globalCol] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int q = 0; q < BK; ++q) {
            float ar[TM], br[TN];
            #pragma unroll
            for (unsigned int i = 0; i < TM; ++i) ar[i] = As[ty + i * 16][q];
            #pragma unroll
            for (unsigned int j = 0; j < TN; ++j) br[j] = Bs[q][tx + j * 16];
            #pragma unroll
            for (unsigned int i = 0; i < TM; ++i) {
                #pragma unroll
                for (unsigned int j = 0; j < TN; ++j) acc[i][j] += ar[i] * br[j];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned int i = 0; i < TM; ++i) {
        unsigned int row = blockRow + ty + i * 16;
        #pragma unroll
        for (unsigned int j = 0; j < TN; ++j) {
            unsigned int col = blockCol + tx + j * 16;
            if (row < M && col < N) C[(size_t)row * N + col] = acc[i][j];
        }
    }
}
"#;

const SGEMM_BIAS_HIP: &str = r#"
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ A, const float* __restrict__ B,
                const float* __restrict__ bias, float* __restrict__ C,
                unsigned int M, unsigned int N, unsigned int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];
    unsigned int tx = threadIdx.x, ty = threadIdx.y;
    unsigned int tid = ty * 16 + tx;
    unsigned int blockRow = blockIdx.y * BM;
    unsigned int blockCol = blockIdx.x * BN;
    float acc[TM][TN] = {{0.0f}};
    for (unsigned int tileK = 0; tileK < K; tileK += BK) {
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK) / 256; ++load) {
            unsigned int i = tid + load * 256;
            unsigned int row = i / BK;
            unsigned int col = i % BK;
            unsigned int globalRow = blockRow + row;
            unsigned int globalCol = tileK + col;
            As[row][col] = (globalRow < M && globalCol < K)
                ? A[(size_t)globalRow * K + globalCol] : 0.0f;
        }
        #pragma unroll
        for (unsigned int load = 0; load < (BK * BN) / 256; ++load) {
            unsigned int i = tid + load * 256;
            unsigned int row = i / BN;
            unsigned int col = i % BN;
            unsigned int globalRow = tileK + row;
            unsigned int globalCol = blockCol + col;
            Bs[row][col] = (globalRow < K && globalCol < N)
                ? B[(size_t)globalRow * N + globalCol] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int q = 0; q < BK; ++q) {
            float ar[TM], br[TN];
            #pragma unroll
            for (unsigned int i = 0; i < TM; ++i) ar[i] = As[ty + i * 16][q];
            #pragma unroll
            for (unsigned int j = 0; j < TN; ++j) br[j] = Bs[q][tx + j * 16];
            #pragma unroll
            for (unsigned int i = 0; i < TM; ++i) {
                #pragma unroll
                for (unsigned int j = 0; j < TN; ++j) acc[i][j] += ar[i] * br[j];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned int i = 0; i < TM; ++i) {
        unsigned int row = blockRow + ty + i * 16;
        #pragma unroll
        for (unsigned int j = 0; j < TN; ++j) {
            unsigned int col = blockCol + tx + j * 16;
            if (row < M && col < N)
                C[(size_t)row * N + col] = acc[i][j] + bias[col];
        }
    }
}
"#;

const TILED_BGEMM_HIP: &str = r#"
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ A, const float* __restrict__ B,
                float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];
    unsigned int tx = threadIdx.x, ty = threadIdx.y;
    unsigned int tid = ty * 16 + tx;
    unsigned int blockRow = blockIdx.y * BM;
    unsigned int blockCol = blockIdx.x * BN;
    unsigned int batch = blockIdx.z;
    const float* Ab = A + (size_t)batch * M * K;
    const float* Bb = B + (size_t)batch * K * N;
    float acc[TM][TN] = {{0.0f}};
    for (unsigned int tileK = 0; tileK < K; tileK += BK) {
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK) / 256; ++load) {
            unsigned int i = tid + load * 256;
            unsigned int row = i / BK;
            unsigned int col = i % BK;
            unsigned int globalRow = blockRow + row;
            unsigned int globalCol = tileK + col;
            As[row][col] = (globalRow < M && globalCol < K)
                ? Ab[(size_t)globalRow * K + globalCol] : 0.0f;
        }
        #pragma unroll
        for (unsigned int load = 0; load < (BK * BN) / 256; ++load) {
            unsigned int i = tid + load * 256;
            unsigned int row = i / BN;
            unsigned int col = i % BN;
            unsigned int globalRow = tileK + row;
            unsigned int globalCol = blockCol + col;
            Bs[row][col] = (globalRow < K && globalCol < N)
                ? Bb[(size_t)globalRow * N + globalCol] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int q = 0; q < BK; ++q) {
            float ar[TM], br[TN];
            #pragma unroll
            for (unsigned int i = 0; i < TM; ++i) ar[i] = As[ty + i * 16][q];
            #pragma unroll
            for (unsigned int j = 0; j < TN; ++j) br[j] = Bs[q][tx + j * 16];
            #pragma unroll
            for (unsigned int i = 0; i < TM; ++i) {
                #pragma unroll
                for (unsigned int j = 0; j < TN; ++j) acc[i][j] += ar[i] * br[j];
            }
        }
        __syncthreads();
    }
    float* Cb = C + (size_t)batch * M * N;
    #pragma unroll
    for (unsigned int i = 0; i < TM; ++i) {
        unsigned int row = blockRow + ty + i * 16;
        #pragma unroll
        for (unsigned int j = 0; j < TN; ++j) {
            unsigned int col = blockCol + tx + j * 16;
            if (row < M && col < N) Cb[(size_t)row * N + col] = acc[i][j];
        }
    }
}
"#;

const TILED_SGEMM_BF16_HIP: &str = r#"
#define TILE 16
__device__ __forceinline__ float bf16_to_f32(unsigned short x) {
    return __uint_as_float(((unsigned int)x) << 16);
}
__device__ __forceinline__ unsigned short f32_to_bf16(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int bias = 0x7fffu + ((bits >> 16) & 1u);
    return (unsigned short)((bits + bias) >> 16);
}
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const unsigned short* __restrict__ A,
                const unsigned short* __restrict__ B,
                unsigned short* __restrict__ C,
                unsigned int M, unsigned int N, unsigned int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    unsigned int tx = threadIdx.x, ty = threadIdx.y;
    unsigned int row = blockIdx.y * TILE + ty;
    unsigned int col = blockIdx.x * TILE + tx;
    float acc = 0.0f;
    unsigned int tiles = (K + TILE - 1) / TILE;
    for (unsigned int t = 0; t < tiles; ++t) {
        unsigned int aCol = t * TILE + tx;
        unsigned int bRow = t * TILE + ty;
        As[ty][tx] = (row < M && aCol < K) ? bf16_to_f32(A[row * K + aCol]) : 0.0f;
        Bs[ty][tx] = (bRow < K && col < N) ? bf16_to_f32(B[bRow * N + col]) : 0.0f;
        __syncthreads();
        for (unsigned int i = 0; i < TILE; ++i) acc += As[ty][i] * Bs[i][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = f32_to_bf16(acc);
}
"#;

const TILED_BGEMM_BF16_HIP: &str = r#"
#define TILE 16
__device__ __forceinline__ float bf16_to_f32(unsigned short x) {
    return __uint_as_float(((unsigned int)x) << 16);
}
__device__ __forceinline__ unsigned short f32_to_bf16(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int bias = 0x7fffu + ((bits >> 16) & 1u);
    return (unsigned short)((bits + bias) >> 16);
}
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const unsigned short* __restrict__ A,
                const unsigned short* __restrict__ B,
                unsigned short* __restrict__ C,
                unsigned int M, unsigned int N, unsigned int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    unsigned int tx = threadIdx.x, ty = threadIdx.y;
    unsigned int row = blockIdx.y * TILE + ty;
    unsigned int col = blockIdx.x * TILE + tx;
    unsigned int batch = blockIdx.z;
    const unsigned short* Ab = A + (size_t)batch * M * K;
    const unsigned short* Bb = B + (size_t)batch * K * N;
    float acc = 0.0f;
    unsigned int tiles = (K + TILE - 1) / TILE;
    for (unsigned int t = 0; t < tiles; ++t) {
        unsigned int aCol = t * TILE + tx;
        unsigned int bRow = t * TILE + ty;
        As[ty][tx] = (row < M && aCol < K) ? bf16_to_f32(Ab[row * K + aCol]) : 0.0f;
        Bs[ty][tx] = (bRow < K && col < N) ? bf16_to_f32(Bb[bRow * N + col]) : 0.0f;
        __syncthreads();
        for (unsigned int i = 0; i < TILE; ++i) acc += As[ty][i] * Bs[i][tx];
        __syncthreads();
    }
    if (row < M && col < N)
        C[(size_t)batch * M * N + row * N + col] = f32_to_bf16(acc);
}
"#;

impl ZenEngine {
    pub fn matmul_dev(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<DevTensor> {
        let c = self.alloc_dev(m * n)?;

        let pipeline = self.kernel_pipeline(
            "sgemm_tiled",
            &TILED_SGEMM_ZSL,
            Some(TILED_SGEMM_HIP),
            [16, 16, 1],
        )?;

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
        let tile = if self.raw_hip_enabled() { 64 } else { 16 };
        let grid = [(n as u32 + tile - 1) / tile, (m as u32 + tile - 1) / tile, 1];
        self.device
            .dispatch(pipeline, bindings, grid)
            .map_err(|e| err(e.to_string()))?;

        Ok(c)
    }

    pub fn matmul_bias_dev(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        bias: &DevTensor,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<DevTensor> {
        if a.dtype != DType::F32 || b.dtype != DType::F32 || bias.dtype != DType::F32 {
            return Err(err("matmul_bias_dev requires f32 operands"));
        }
        if a.len != m * k || b.len != k * n || bias.len != n {
            return Err(err("matmul_bias_dev input length mismatch"));
        }
        let c = self.alloc_dev(m * n)?;
        let pipeline = self.kernel_pipeline(
            "sgemm_bias",
            &SGEMM_BIAS_ZSL,
            Some(SGEMM_BIAS_HIP),
            [16, 16, 1],
        )?;
        let bindings = Bindings {
            buffers: &[a.buf.index(), b.buf.index(), bias.buf.index(), c.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(m as u32),
                Scalar::U32(n as u32),
                Scalar::U32(k as u32),
            ],
        };
        let tile = if self.raw_hip_enabled() { 64 } else { 16 };
        let grid = [(n as u32 + tile - 1) / tile, (m as u32 + tile - 1) / tile, 1];
        self.device
            .dispatch(pipeline, bindings, grid)
            .map_err(|e| err(e.to_string()))?;
        Ok(c)
    }

    /// HIP-only bf16 GEMM foundation. Inputs and output are bf16; tile loads and accumulation
    /// are f32. A portable ZSL variant can be added once ZSL has a bf16 element type.
    pub fn matmul_bf16_dev(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<DevTensor> {
        if a.dtype != DType::BF16 || b.dtype != DType::BF16 {
            return Err(err("matmul_bf16_dev requires bf16 operands"));
        }
        if self.backend != BackendPreference::Hip {
            return Err(err("bf16 device GEMM currently requires the HIP backend"));
        }
        if a.len != m * k || b.len != k * n {
            return Err(err(format!(
                "bf16 GEMM shape mismatch: A={}, B={}, expected {} and {}",
                a.len,
                b.len,
                m * k,
                k * n
            )));
        }
        let c = self.alloc_dev_dtype(m * n, DType::BF16)?;
        let pipeline = self.pipeline_hip(
            "sgemm_bf16_tiled",
            TILED_SGEMM_BF16_HIP,
            [16, 16, 1],
        )?;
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
        self.dispatch_profiled(
            pipeline,
            bindings,
            [(n as u32 + 15) / 16, (m as u32 + 15) / 16, 1],
        )?;
        Ok(c)
    }

    pub fn matmul_batched_dev(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<DevTensor> {
        let c = self.alloc_dev(batch * m * n)?;

        let pipeline = self.kernel_pipeline(
            "bgemm_tiled",
            &TILED_BGEMM_ZSL,
            Some(TILED_BGEMM_HIP),
            [16, 16, 1],
        )?;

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
        let tile = if self.raw_hip_enabled() { 64 } else { 16 };
        let grid = [
            (n as u32 + tile - 1) / tile,
            (m as u32 + tile - 1) / tile,
            batch as u32,
        ];
        self.device
            .dispatch(pipeline, bindings, grid)
            .map_err(|e| err(e.to_string()))?;

        Ok(c)
    }

    /// HIP-only batched bf16 GEMM. Inputs and output are bf16; tile loads and
    /// accumulation are f32.
    pub fn matmul_batched_bf16_dev(
        &self,
        a: &DevTensor,
        b: &DevTensor,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<DevTensor> {
        if a.dtype != DType::BF16 || b.dtype != DType::BF16 {
            return Err(err("matmul_batched_bf16_dev requires bf16 operands"));
        }
        if self.backend != BackendPreference::Hip {
            return Err(err("bf16 device batched GEMM currently requires the HIP backend"));
        }
        if a.len != batch * m * k || b.len != batch * k * n {
            return Err(err(format!(
                "bf16 batched GEMM shape mismatch: A={}, B={}, expected {} and {}",
                a.len,
                b.len,
                batch * m * k,
                batch * k * n
            )));
        }
        let c = self.alloc_dev_dtype(batch * m * n, DType::BF16)?;
        let pipeline = self.pipeline_hip(
            "bgemm_bf16_tiled",
            TILED_BGEMM_BF16_HIP,
            [16, 16, 1],
        )?;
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
        self.dispatch_profiled(
            pipeline,
            bindings,
            [(n as u32 + 15) / 16, (m as u32 + 15) / 16, batch as u32],
        )?;
        Ok(c)
    }

    pub fn matmul(&self, a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
        let ba = self.upload(a).map_err(|e| err(e.to_string()))?;
        let bb = self.upload(b).map_err(|e| err(e.to_string()))?;
        let bc = self.alloc(m * n * 4).map_err(|e| err(e.to_string()))?;

        let pipeline = self.kernel_pipeline(
            "sgemm_tiled",
            &TILED_SGEMM_ZSL,
            Some(TILED_SGEMM_HIP),
            [16, 16, 1],
        )?;

        let bindings = Bindings {
            buffers: &[ba.index(), bb.index(), bc.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(m as u32),
                Scalar::U32(n as u32),
                Scalar::U32(k as u32),
            ],
        };
        let tile = if self.raw_hip_enabled() { 64 } else { 16 };
        let grid = [(n as u32 + tile - 1) / tile, (m as u32 + tile - 1) / tile, 1];
        let start = prof().then(Instant::now);
        let result = self.device.dispatch(pipeline, bindings, grid);
        if let Some(start) = start {
            DISPATCH_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            N_DISPATCH.fetch_add(1, Ordering::Relaxed);
        }
        result.map_err(|e| err(e.to_string()))?;

        let out = self.download(bc, m * n).map_err(|e| err(e.to_string()))?;

        self.recycle(ba, a.len() * 4);
        self.recycle(bb, b.len() * 4);
        self.recycle(bc, m * n * 4);
        Ok(out)
    }

    /// Batched GEMM: `batch` back-to-back `[m,k] @ [k,n]` products in one dispatch
    /// (grid z = batch index). `a` is `batch*m*k` elements, `b` is `batch*k*n`.
    pub fn matmul_batched(
        &self,
        a: &[f32],
        b: &[f32],
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let ba = self.upload(a).map_err(|e| err(e.to_string()))?;
        let bb = self.upload(b).map_err(|e| err(e.to_string()))?;
        let bc = self.alloc(batch * m * n * 4).map_err(|e| err(e.to_string()))?;

        let pipeline = self.kernel_pipeline(
            "bgemm_tiled",
            &TILED_BGEMM_ZSL,
            Some(TILED_BGEMM_HIP),
            [16, 16, 1],
        )?;

        let bindings = Bindings {
            buffers: &[ba.index(), bb.index(), bc.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(m as u32),
                Scalar::U32(n as u32),
                Scalar::U32(k as u32),
            ],
        };
        let tile = if self.raw_hip_enabled() { 64 } else { 16 };
        let grid = [
            (n as u32 + tile - 1) / tile,
            (m as u32 + tile - 1) / tile,
            batch as u32,
        ];
        let start = prof().then(Instant::now);
        let result = self.device.dispatch(pipeline, bindings, grid);
        if let Some(start) = start {
            DISPATCH_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            N_DISPATCH.fetch_add(1, Ordering::Relaxed);
        }
        result.map_err(|e| err(e.to_string()))?;

        let out = self
            .download(bc, batch * m * n)
            .map_err(|e| err(e.to_string()))?;

        self.recycle(ba, a.len() * 4);
        self.recycle(bb, b.len() * 4);
        self.recycle(bc, batch * m * n * 4);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use zengpu::{BackendPreference};
    use numina::{DType};

    use crate::device::{Result, ZenEngine};

    #[test]
    fn dev_resident_matmul() -> Result<()> {
        let engine = match ZenEngine::new() {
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

        engine.free_dev(da);
        engine.free_dev(db);
        engine.free_dev(dc);

        assert!(max_err < 1e-3, "max error {max_err} exceeded tolerance");
        Ok(())
    }

    #[test]
    fn bf16_upload_roundtrip_and_gemm() -> Result<()> {
        let engine = match ZenEngine::new() {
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

        let roundtrip_input = [-3.1415927, -0.1251, 0.0, 0.33333334, 1.001, 127.75];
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
        println!(
            "bf16 round-trip max abs err: {roundtrip_err}, max rel err: {roundtrip_rel_err}"
        );
        engine.free_dev(roundtrip_dev);
        assert!(roundtrip_rel_err < 8e-3, "bf16 round-trip error {roundtrip_rel_err}");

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
        engine.free_dev(cast_src);
        engine.free_dev(cast_bf16);
        engine.free_dev(cast_f32);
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

        engine.free_dev(da);
        engine.free_dev(db);
        engine.free_dev(dc);
        assert!(max_rel_err < 2e-2, "bf16 GEMM relative error {max_rel_err}");
        Ok(())
    }
}
