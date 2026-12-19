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
#define BK 16
#define TM (BM / 16)
#define TN (BN / 16)
#define APAD 4
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ A, const float* __restrict__ B,
                float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K) {
    __shared__ __attribute__((aligned(16))) float As[BK][BM + APAD];
    __shared__ __attribute__((aligned(16))) float Bs[BK][BN + APAD];
    unsigned int tx = threadIdx.x, ty = threadIdx.y;
    unsigned int tid = ty * 16 + tx;
    unsigned int blockRow = blockIdx.y * BM;
    unsigned int blockCol = blockIdx.x * BN;
    unsigned int batch = blockIdx.z;
    const float* Ab = A + (size_t)batch * M * K;
    const float* Bb = B + (size_t)batch * K * N;
    float acc[TM][TN];
    #pragma unroll
    for (unsigned int i = 0; i < TM; ++i)
        #pragma unroll
        for (unsigned int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    for (unsigned int tileK = 0; tileK < K; tileK += BK) {
#if TA
        const bool vecA = (M & 3u) == 0;
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK / 4) / 256; ++load) {
            unsigned int v = tid + load * 256;
            unsigned int k = v / (BM / 4), m0 = (v % (BM / 4)) * 4;
            unsigned int gk = tileK + k, gr = blockRow + m0;
            float4 t;
            if (gk < K && vecA && gr + 4 <= M) {
                t = *(const float4*)&Ab[(size_t)gk * M + gr];
            } else {
                float s[4];
                for (int e = 0; e < 4; ++e) s[e] = (gk < K && gr + e < M) ? Ab[(size_t)gk * M + gr + e] : 0.0f;
                t = make_float4(s[0], s[1], s[2], s[3]);
            }
            *(float4*)&As[k][m0] = t;
        }
#else
        const bool vecA = (K & 3u) == 0;
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK / 4) / 256; ++load) {
            unsigned int v = tid + load * 256;
            unsigned int row = v / (BK / 4), k0 = (v % (BK / 4)) * 4;
            unsigned int gr = blockRow + row, gk = tileK + k0;
            float s[4];
            if (gr < M && vecA && gk + 4 <= K) {
                float4 t = *(const float4*)&Ab[(size_t)gr * K + gk];
                s[0] = t.x; s[1] = t.y; s[2] = t.z; s[3] = t.w;
            } else {
                for (int e = 0; e < 4; ++e) s[e] = (gr < M && gk + e < K) ? Ab[(size_t)gr * K + gk + e] : 0.0f;
            }
            for (int e = 0; e < 4; ++e) As[k0 + e][row] = s[e];
        }
#endif
#if TB
        const bool vecB = (K & 3u) == 0;
        #pragma unroll
        for (unsigned int load = 0; load < (BN * BK / 4) / 256; ++load) {
            unsigned int v = tid + load * 256;
            unsigned int n = v / (BK / 4), k0 = (v % (BK / 4)) * 4;
            unsigned int gc = blockCol + n, gk = tileK + k0;
            float s[4];
            if (gc < N && vecB && gk + 4 <= K) {
                float4 t = *(const float4*)&Bb[(size_t)gc * K + gk];
                s[0] = t.x; s[1] = t.y; s[2] = t.z; s[3] = t.w;
            } else {
                for (int e = 0; e < 4; ++e) s[e] = (gc < N && gk + e < K) ? Bb[(size_t)gc * K + gk + e] : 0.0f;
            }
            for (int e = 0; e < 4; ++e) Bs[k0 + e][n] = s[e];
        }
#else
        const bool vecB = (N & 3u) == 0;
        #pragma unroll
        for (unsigned int load = 0; load < (BN * BK / 4) / 256; ++load) {
            unsigned int v = tid + load * 256;
            unsigned int k = v / (BN / 4), n0 = (v % (BN / 4)) * 4;
            unsigned int gk = tileK + k, gc = blockCol + n0;
            float4 t;
            if (gk < K && vecB && gc + 4 <= N) {
                t = *(const float4*)&Bb[(size_t)gk * N + gc];
            } else {
                float s[4];
                for (int e = 0; e < 4; ++e) s[e] = (gk < K && gc + e < N) ? Bb[(size_t)gk * N + gc + e] : 0.0f;
                t = make_float4(s[0], s[1], s[2], s[3]);
            }
            *(float4*)&Bs[k][n0] = t;
        }
#endif
        __syncthreads();
        #pragma unroll
        for (unsigned int q = 0; q < BK; ++q) {
            float ar[TM], br[TN];
            #pragma unroll
            for (unsigned int i = 0; i < TM; i += 4) *(float4*)&ar[i] = *(const float4*)&As[q][ty * TM + i];
            #pragma unroll
            for (unsigned int j = 0; j < TN; j += 4) *(float4*)&br[j] = *(const float4*)&Bs[q][tx * TN + j];
            #pragma unroll
            for (unsigned int i = 0; i < TM; ++i) {
                #pragma unroll
                for (unsigned int j = 0; j < TN; ++j) acc[i][j] += ar[i] * br[j];
            }
        }
        __syncthreads();
    }
    float* Cb = C + (size_t)batch * M * N;
    const bool vecC = (N & 3u) == 0;
    #pragma unroll
    for (unsigned int i = 0; i < TM; ++i) {
        unsigned int row = blockRow + ty * TM + i;
        if (row >= M) continue;
        #pragma unroll
        for (unsigned int j = 0; j < TN; j += 4) {
            unsigned int col = blockCol + tx * TN + j;
            if (vecC && col + 4 <= N) {
                *(float4*)&Cb[(size_t)row * N + col] = make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
            } else {
                for (unsigned int e = 0; e < 4; ++e)
                    if (col + e < N) Cb[(size_t)row * N + col + e] = acc[i][j + e];
            }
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
        let edge = if big { 128 } else { 64 };
        return format!("{defines}#define BM {edge}\n#define BN {edge}\n{F32_PRELUDE}");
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
        let big = big_tile(&shape);
        let name = format!(
            "gemm_{tag}_{}{}{}",
            ta as u8,
            tb as u8,
            if big { "_big" } else { "" }
        );
        let block = match (dtype, big) {
            (DType::BF16, true) => [256, 1, 1],
            (DType::BF16, false) => [128, 1, 1],
            (_, _) => [16, 16, 1],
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
