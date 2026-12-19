use numina::DType;
use zengpu::{BackendPreference, Bindings, Scalar};

use crate::device::{DeviceBuffer, DeviceError, Gpu, Result, expect_dtype, expect_len};

/// Shape of a batched `[m, k] x [k, n]` product whose operands may be stored transposed:
/// `ta` means `a` is stored `[k, m]` and `tb` means `b` is stored `[n, k]`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Gemm {
    pub batch: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub ta: bool,
    pub tb: bool,
}

const F32_PRELUDE: &str = r#"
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
#if TA
            unsigned int row = i % BM;
            unsigned int col = i / BM;
#else
            unsigned int row = i / BK;
            unsigned int col = i % BK;
#endif
            unsigned int gr = blockRow + row;
            unsigned int gk = tileK + col;
#if TA
            As[row][col] = (gr < M && gk < K) ? Ab[(size_t)gk * M + gr] : 0.0f;
#else
            As[row][col] = (gr < M && gk < K) ? Ab[(size_t)gr * K + gk] : 0.0f;
#endif
        }
        #pragma unroll
        for (unsigned int load = 0; load < (BK * BN) / 256; ++load) {
            unsigned int i = tid + load * 256;
#if TB
            unsigned int row = i % BK;
            unsigned int col = i / BK;
#else
            unsigned int row = i / BN;
            unsigned int col = i % BN;
#endif
            unsigned int gk = tileK + row;
            unsigned int gc = blockCol + col;
#if TB
            Bs[row][col] = (gk < K && gc < N) ? Bb[(size_t)gc * K + gk] : 0.0f;
#else
            Bs[row][col] = (gk < K && gc < N) ? Bb[(size_t)gk * N + gc] : 0.0f;
#endif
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

const BF16_PRELUDE: &str = r#"
#define BK 32
#define PAD 8
#define THREADS (32 * WAVES_M * WAVES_N)
#define MI (BM / (16 * WAVES_M))
#define NI (BN / (16 * WAVES_N))
__device__ __forceinline__ float bf16_to_f32(unsigned short x) {
    return __uint_as_float(((unsigned int)x) << 16);
}
__device__ __forceinline__ unsigned short f32_to_bf16(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int bias = 0x7fffu + ((bits >> 16) & 1u);
    return (unsigned short)((bits + bias) >> 16);
}
#if defined(__GFX12__)
typedef __bf16 bf8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
#endif
extern "C" __global__ __launch_bounds__(THREADS)
void zsl_kernel(const unsigned short* __restrict__ A, const unsigned short* __restrict__ B,
                unsigned short* __restrict__ C, unsigned int M, unsigned int N, unsigned int K) {
    __shared__ __attribute__((aligned(16))) unsigned short As[BM][BK + PAD];
    __shared__ __attribute__((aligned(16))) unsigned short Bs[BN][BK + PAD];
    unsigned int tid = threadIdx.x;
    unsigned int blockRow = blockIdx.y * BM;
    unsigned int blockCol = blockIdx.x * BN;
    unsigned int batch = blockIdx.z;
    const unsigned short* Ab = A + (size_t)batch * M * K;
    const unsigned short* Bb = B + (size_t)batch * K * N;
    unsigned short* Cb = C + (size_t)batch * M * N;
#if defined(__GFX12__)
    unsigned int wave = tid >> 5, lane = tid & 31u;
    unsigned int wm = wave / WAVES_N, wn = wave % WAVES_N;
    f8 acc[MI][NI];
    for (int i = 0; i < MI; ++i)
        for (int j = 0; j < NI; ++j)
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
#else
    float acc[(BM * BN) / THREADS];
    for (int e = 0; e < (BM * BN) / THREADS; ++e) acc[e] = 0.0f;
#endif
    for (unsigned int tileK = 0; tileK < K; tileK += BK) {
#if TA
        const bool vecA = (M & 7u) == 0;
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK / 8) / THREADS; ++load) {
            unsigned int v = tid + load * THREADS;
            unsigned int k = v / (BM / 8), m0 = (v % (BM / 8)) * 8;
            unsigned int gk = tileK + k, gr = blockRow + m0;
            unsigned short t[8];
            if (gk < K && vecA && gr + 8 <= M) {
                *(uint4*)t = *(const uint4*)&Ab[(size_t)gk * M + gr];
            } else {
                for (int e = 0; e < 8; ++e)
                    t[e] = (gk < K && gr + e < M) ? Ab[(size_t)gk * M + gr + e] : (unsigned short)0;
            }
            for (int e = 0; e < 8; ++e) As[m0 + e][k] = t[e];
        }
#else
        const bool vecA = (K & 7u) == 0;
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK / 8) / THREADS; ++load) {
            unsigned int v = tid + load * THREADS;
            unsigned int row = v / (BK / 8), k0 = (v % (BK / 8)) * 8;
            unsigned int gr = blockRow + row, gk = tileK + k0;
            uint4 t;
            if (gr < M && vecA && gk + 8 <= K) {
                t = *(const uint4*)&Ab[(size_t)gr * K + gk];
            } else {
                unsigned short s[8];
                for (int e = 0; e < 8; ++e)
                    s[e] = (gr < M && gk + e < K) ? Ab[(size_t)gr * K + gk + e] : (unsigned short)0;
                t = *(uint4*)s;
            }
            *(uint4*)&As[row][k0] = t;
        }
#endif
#if TB
        const bool vecB = (K & 7u) == 0;
        #pragma unroll
        for (unsigned int load = 0; load < (BN * BK / 8) / THREADS; ++load) {
            unsigned int v = tid + load * THREADS;
            unsigned int n = v / (BK / 8), k0 = (v % (BK / 8)) * 8;
            unsigned int gc = blockCol + n, gk = tileK + k0;
            uint4 t;
            if (gc < N && vecB && gk + 8 <= K) {
                t = *(const uint4*)&Bb[(size_t)gc * K + gk];
            } else {
                unsigned short s[8];
                for (int e = 0; e < 8; ++e)
                    s[e] = (gc < N && gk + e < K) ? Bb[(size_t)gc * K + gk + e] : (unsigned short)0;
                t = *(uint4*)s;
            }
            *(uint4*)&Bs[n][k0] = t;
        }
#else
        const bool vecB = (N & 7u) == 0;
        #pragma unroll
        for (unsigned int load = 0; load < (BN * BK / 8) / THREADS; ++load) {
            unsigned int v = tid + load * THREADS;
            unsigned int k = v / (BN / 8), n0 = (v % (BN / 8)) * 8;
            unsigned int gk = tileK + k, gc = blockCol + n0;
            unsigned short t[8];
            if (gk < K && vecB && gc + 8 <= N) {
                *(uint4*)t = *(const uint4*)&Bb[(size_t)gk * N + gc];
            } else {
                for (int e = 0; e < 8; ++e)
                    t[e] = (gk < K && gc + e < N) ? Bb[(size_t)gk * N + gc + e] : (unsigned short)0;
            }
            for (int e = 0; e < 8; ++e) Bs[n0 + e][k] = t[e];
        }
#endif
        __syncthreads();
#if defined(__GFX12__)
        #pragma unroll
        for (unsigned int kk = 0; kk < BK; kk += 16) {
            bf8 a[MI], b[NI];
            #pragma unroll
            for (unsigned int mi = 0; mi < MI; ++mi) {
                const uint4* src = (const uint4*)&As[wm * (MI * 16) + mi * 16 + (lane & 15u)][kk + 8u * (lane >> 4)];
                a[mi] = __builtin_bit_cast(bf8, *src);
            }
            #pragma unroll
            for (unsigned int ni = 0; ni < NI; ++ni) {
                const uint4* src = (const uint4*)&Bs[wn * (NI * 16) + ni * 16 + (lane & 15u)][kk + 8u * (lane >> 4)];
                b[ni] = __builtin_bit_cast(bf8, *src);
            }
            #pragma unroll
            for (unsigned int mi = 0; mi < MI; ++mi)
                #pragma unroll
                for (unsigned int ni = 0; ni < NI; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[mi], b[ni], acc[mi][ni]);
        }
#else
        for (unsigned int e = 0; e < (BM * BN) / THREADS; ++e) {
            unsigned int o = tid + e * THREADS;
            unsigned int r = o / BN, c = o % BN;
            float s = acc[e];
            for (unsigned int q = 0; q < BK; ++q) s += bf16_to_f32(As[r][q]) * bf16_to_f32(Bs[c][q]);
            acc[e] = s;
        }
#endif
        __syncthreads();
    }
#if defined(__GFX12__)
    #pragma unroll
    for (unsigned int mi = 0; mi < MI; ++mi)
        #pragma unroll
        for (unsigned int ni = 0; ni < NI; ++ni)
            #pragma unroll
            for (unsigned int e = 0; e < 8; ++e) {
                unsigned int row = blockRow + wm * (MI * 16) + mi * 16 + 8u * (lane >> 4) + e;
                unsigned int col = blockCol + wn * (NI * 16) + ni * 16 + (lane & 15u);
                if (row < M && col < N) Cb[(size_t)row * N + col] = f32_to_bf16(acc[mi][ni][e]);
            }
#else
    for (unsigned int e = 0; e < (BM * BN) / THREADS; ++e) {
        unsigned int o = tid + e * THREADS;
        unsigned int row = blockRow + o / BN, col = blockCol + o % BN;
        if (row < M && col < N) Cb[(size_t)row * N + col] = f32_to_bf16(acc[e]);
    }
#endif
}
"#;

/// Output tile edge of the bf16 kernel: the large tile fills the device when the product
/// has enough tiles, the small one keeps small products spread over every core.
fn big_tile(shape: &Gemm) -> bool {
    shape.batch * shape.m.div_ceil(128) * shape.n.div_ceil(128) >= 96
}

fn source(dtype: DType, ta: bool, tb: bool, big: bool) -> String {
    let defines = format!("#define TA {}\n#define TB {}\n", ta as u8, tb as u8);
    if dtype != DType::BF16 {
        return format!("{defines}{F32_PRELUDE}");
    }
    let tile = if big {
        "#define BM 128\n#define BN 128\n#define WAVES_M 2\n#define WAVES_N 4\n"
    } else {
        "#define BM 64\n#define BN 64\n#define WAVES_M 2\n#define WAVES_N 2\n"
    };
    format!("{defines}{tile}{BF16_PRELUDE}")
}

impl Gpu {
    /// Whether [`Gpu::gemm_dev`] can read operands stored transposed for `dtype`.
    pub(crate) fn gemm_reads_transposed(&self, dtype: DType) -> bool {
        match dtype {
            DType::BF16 => self.backend == BackendPreference::Hip,
            _ => self.raw_hip_enabled(),
        }
    }

    /// Raw HIP batched product with `f32` accumulation. `f32` operands compute in `f32`;
    /// `bf16` operands use wave matrix instructions where the device has them.
    pub(crate) fn gemm_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        shape: Gemm,
    ) -> Result<DeviceBuffer> {
        let op = "gemm";
        let Gemm {
            batch,
            m,
            n,
            k,
            ta,
            tb,
        } = shape;
        let dtype = a.dtype();
        expect_dtype(op, b.dtype(), dtype)?;
        if !self.gemm_reads_transposed(dtype) || !matches!(dtype, DType::F32 | DType::BF16) {
            return Err(DeviceError::Unsupported {
                op,
                backend: self.backend,
            });
        }
        let too_big = || DeviceError::SizeOverflow { op };
        let a_len = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(k))
            .ok_or_else(too_big)?;
        let b_len = batch
            .checked_mul(k)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(too_big)?;
        let c_len = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(too_big)?;
        expect_len(op, a.len(), a_len)?;
        expect_len(op, b.len(), b_len)?;
        let c = self.alloc_dev_dtype(c_len, dtype)?;
        if c_len == 0 || k == 0 {
            if k == 0 && c_len != 0 {
                self.zero_dev(&c)?;
            }
            return Ok(c);
        }
        let tag = if dtype == DType::BF16 { "bf16" } else { "f32" };
        let big = dtype == DType::BF16 && big_tile(&shape);
        let name = format!(
            "gemm_{tag}_{}{}{}",
            ta as u8,
            tb as u8,
            if big { "_big" } else { "" }
        );
        let block = match (dtype, big) {
            (DType::BF16, true) => [256, 1, 1],
            (DType::BF16, false) => [128, 1, 1],
            _ => [16, 16, 1],
        };
        let tile = if big { 128 } else { 64 };
        let pipeline = match self.cached_pipeline(&name) {
            Some(pipeline) => pipeline,
            None => self.pipeline_hip(&name, &source(dtype, ta, tb, big), block)?,
        };
        let bindings = Bindings {
            buffers: &[a.buf.index(), b.buf.index(), c.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[
                Scalar::U32(u32::try_from(m).map_err(|_| too_big())?),
                Scalar::U32(u32::try_from(n).map_err(|_| too_big())?),
                Scalar::U32(u32::try_from(k).map_err(|_| too_big())?),
            ],
        };
        let grid = [
            u32::try_from(n.div_ceil(tile)).map_err(|_| too_big())?,
            u32::try_from(m.div_ceil(tile)).map_err(|_| too_big())?,
            u32::try_from(batch).map_err(|_| too_big())?,
        ];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        Ok(c)
    }
}
