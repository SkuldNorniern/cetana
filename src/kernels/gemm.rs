use numina::DType;
use zengpu::{BackendPreference, Bindings, Scalar};

use crate::device::{DeviceBuffer, DeviceError, Gpu, Result, expect_dtype};

/// One operand of a [`Gemm`]: where it starts, how far apart its batch entries are along
/// each of the two batch axes, and the stride between the rows of the matrix as stored.
/// `transposed` means the logical `[rows, cols]` matrix is stored `[cols, rows]`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GemmOperand {
    pub offset: usize,
    pub batch_strides: [usize; 2],
    pub ld: usize,
    pub transposed: bool,
}

/// A product of `[m, k]` by `[k, n]` matrices over `batch[0] * batch[1]` entries.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Gemm {
    pub batch: [usize; 2],
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: GemmOperand,
    pub b: GemmOperand,
}

impl Gemm {
    /// Dense row-major operands, either of which may be stored transposed.
    pub(crate) fn dense(batch: usize, [m, n, k]: [usize; 3], ta: bool, tb: bool) -> Gemm {
        Gemm {
            batch: [batch, 1],
            m,
            n,
            k,
            a: GemmOperand {
                offset: 0,
                batch_strides: [m * k, 0],
                ld: if ta { m } else { k },
                transposed: ta,
            },
            b: GemmOperand {
                offset: 0,
                batch_strides: [k * n, 0],
                ld: if tb { k } else { n },
                transposed: tb,
            },
        }
    }

    fn entries(&self) -> Option<usize> {
        self.batch[0].checked_mul(self.batch[1])
    }
}

/// Whether every element the operand names, as a `[rows, cols]` matrix over `batch`
/// entries, lies inside a buffer of `len` elements.
fn operand_fits(op: &GemmOperand, batch: [usize; 2], rows: usize, cols: usize, len: usize) -> bool {
    let (outer, inner) = if op.transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let reach = || {
        let mut last = op.offset;
        for (&extent, &stride) in batch.iter().zip(&op.batch_strides) {
            last = last.checked_add((extent - 1).checked_mul(stride)?)?;
        }
        last = last.checked_add((outer - 1).checked_mul(op.ld)?)?;
        last.checked_add(inner - 1)
    };
    if rows == 0 || cols == 0 || batch.contains(&0) {
        return true;
    }
    reach().is_some_and(|last| last < len)
}

const F32_PRELUDE: &str = r#"
#define BK 16
#define TM (BM / 16)
#define TN (BN / 16)
#define APAD 4
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ A, const float* __restrict__ B,
                float* __restrict__ C,
#if BIAS
                const float* __restrict__ bias,
#endif
                unsigned int M, unsigned int N, unsigned int K,
                unsigned int n1, unsigned int aOff, unsigned int aS0, unsigned int aS1, unsigned int aLd,
                unsigned int bOff, unsigned int bS0, unsigned int bS1, unsigned int bLd) {
    __shared__ __attribute__((aligned(16))) float As[BK][BM + APAD];
    __shared__ __attribute__((aligned(16))) float Bs[BK][BN + APAD];
    unsigned int tx = threadIdx.x, ty = threadIdx.y;
    unsigned int tid = ty * 16 + tx;
    unsigned int blockRow = blockIdx.y * BM;
    unsigned int blockCol = blockIdx.x * BN;
    unsigned int batch = blockIdx.z;
    unsigned int z0 = batch / n1, z1 = batch % n1;
    const float* Ab = A + aOff + (size_t)z0 * aS0 + (size_t)z1 * aS1;
    const float* Bb = B + bOff + (size_t)z0 * bS0 + (size_t)z1 * bS1;
    const bool alignA = ((aOff | aS0 | aS1 | aLd) & 3u) == 0;
    const bool alignB = ((bOff | bS0 | bS1 | bLd) & 3u) == 0;
    float acc[TM][TN];
    #pragma unroll
    for (unsigned int i = 0; i < TM; ++i)
        #pragma unroll
        for (unsigned int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    for (unsigned int tileK = 0; tileK < K; tileK += BK) {
#if TA
        const bool vecA = alignA;
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK / 4) / 256; ++load) {
            unsigned int v = tid + load * 256;
            unsigned int k = v / (BM / 4), m0 = (v % (BM / 4)) * 4;
            unsigned int gk = tileK + k, gr = blockRow + m0;
            float4 t;
            if (gk < K && vecA && gr + 4 <= M) {
                t = *(const float4*)&Ab[(size_t)gk * aLd + gr];
            } else {
                float s[4];
                for (int e = 0; e < 4; ++e) s[e] = (gk < K && gr + e < M) ? Ab[(size_t)gk * aLd + gr + e] : 0.0f;
                t = make_float4(s[0], s[1], s[2], s[3]);
            }
            *(float4*)&As[k][m0] = t;
        }
#else
        const bool vecA = alignA;
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK / 4) / 256; ++load) {
            unsigned int v = tid + load * 256;
            unsigned int row = v / (BK / 4), k0 = (v % (BK / 4)) * 4;
            unsigned int gr = blockRow + row, gk = tileK + k0;
            float s[4];
            if (gr < M && vecA && gk + 4 <= K) {
                float4 t = *(const float4*)&Ab[(size_t)gr * aLd + gk];
                s[0] = t.x; s[1] = t.y; s[2] = t.z; s[3] = t.w;
            } else {
                for (int e = 0; e < 4; ++e) s[e] = (gr < M && gk + e < K) ? Ab[(size_t)gr * aLd + gk + e] : 0.0f;
            }
            for (int e = 0; e < 4; ++e) As[k0 + e][row] = s[e];
        }
#endif
#if TB
        const bool vecB = alignB;
        #pragma unroll
        for (unsigned int load = 0; load < (BN * BK / 4) / 256; ++load) {
            unsigned int v = tid + load * 256;
            unsigned int n = v / (BK / 4), k0 = (v % (BK / 4)) * 4;
            unsigned int gc = blockCol + n, gk = tileK + k0;
            float s[4];
            if (gc < N && vecB && gk + 4 <= K) {
                float4 t = *(const float4*)&Bb[(size_t)gc * bLd + gk];
                s[0] = t.x; s[1] = t.y; s[2] = t.z; s[3] = t.w;
            } else {
                for (int e = 0; e < 4; ++e) s[e] = (gc < N && gk + e < K) ? Bb[(size_t)gc * bLd + gk + e] : 0.0f;
            }
            for (int e = 0; e < 4; ++e) Bs[k0 + e][n] = s[e];
        }
#else
        const bool vecB = alignB;
        #pragma unroll
        for (unsigned int load = 0; load < (BN * BK / 4) / 256; ++load) {
            unsigned int v = tid + load * 256;
            unsigned int k = v / (BN / 4), n0 = (v % (BN / 4)) * 4;
            unsigned int gk = tileK + k, gc = blockCol + n0;
            float4 t;
            if (gk < K && vecB && gc + 4 <= N) {
                t = *(const float4*)&Bb[(size_t)gk * bLd + gc];
            } else {
                float s[4];
                for (int e = 0; e < 4; ++e) s[e] = (gk < K && gc + e < N) ? Bb[(size_t)gk * bLd + gc + e] : 0.0f;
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
#if BIAS
    #pragma unroll
    for (unsigned int j = 0; j < TN; ++j) {
        unsigned int col = blockCol + tx * TN + j;
        float bv = col < N ? bias[col] : 0.0f;
        #pragma unroll
        for (unsigned int i = 0; i < TM; ++i) acc[i][j] += bv;
    }
#endif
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
                unsigned short* __restrict__ C,
#if BIAS
                const unsigned short* __restrict__ bias,
#endif
                unsigned int M, unsigned int N, unsigned int K,
                unsigned int n1, unsigned int aOff, unsigned int aS0, unsigned int aS1, unsigned int aLd,
                unsigned int bOff, unsigned int bS0, unsigned int bS1, unsigned int bLd) {
    __shared__ __attribute__((aligned(16))) unsigned short As[BM][BK + PAD];
    __shared__ __attribute__((aligned(16))) unsigned short Bs[BN][BK + PAD];
    unsigned int tid = threadIdx.x;
    unsigned int blockRow = blockIdx.y * BM;
    unsigned int blockCol = blockIdx.x * BN;
    unsigned int batch = blockIdx.z;
    unsigned int z0 = batch / n1, z1 = batch % n1;
    const unsigned short* Ab = A + aOff + (size_t)z0 * aS0 + (size_t)z1 * aS1;
    const unsigned short* Bb = B + bOff + (size_t)z0 * bS0 + (size_t)z1 * bS1;
    const bool alignA = ((aOff | aS0 | aS1 | aLd) & 7u) == 0;
    const bool alignB = ((bOff | bS0 | bS1 | bLd) & 7u) == 0;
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
        const bool vecA = alignA;
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK / 8) / THREADS; ++load) {
            unsigned int v = tid + load * THREADS;
            unsigned int k = v / (BM / 8), m0 = (v % (BM / 8)) * 8;
            unsigned int gk = tileK + k, gr = blockRow + m0;
            unsigned short t[8];
            if (gk < K && vecA && gr + 8 <= M) {
                *(uint4*)t = *(const uint4*)&Ab[(size_t)gk * aLd + gr];
            } else {
                for (int e = 0; e < 8; ++e)
                    t[e] = (gk < K && gr + e < M) ? Ab[(size_t)gk * aLd + gr + e] : (unsigned short)0;
            }
            for (int e = 0; e < 8; ++e) As[m0 + e][k] = t[e];
        }
#else
        const bool vecA = alignA;
        #pragma unroll
        for (unsigned int load = 0; load < (BM * BK / 8) / THREADS; ++load) {
            unsigned int v = tid + load * THREADS;
            unsigned int row = v / (BK / 8), k0 = (v % (BK / 8)) * 8;
            unsigned int gr = blockRow + row, gk = tileK + k0;
            uint4 t;
            if (gr < M && vecA && gk + 8 <= K) {
                t = *(const uint4*)&Ab[(size_t)gr * aLd + gk];
            } else {
                unsigned short s[8];
                for (int e = 0; e < 8; ++e)
                    s[e] = (gr < M && gk + e < K) ? Ab[(size_t)gr * aLd + gk + e] : (unsigned short)0;
                t = *(uint4*)s;
            }
            *(uint4*)&As[row][k0] = t;
        }
#endif
#if TB
        const bool vecB = alignB;
        #pragma unroll
        for (unsigned int load = 0; load < (BN * BK / 8) / THREADS; ++load) {
            unsigned int v = tid + load * THREADS;
            unsigned int n = v / (BK / 8), k0 = (v % (BK / 8)) * 8;
            unsigned int gc = blockCol + n, gk = tileK + k0;
            uint4 t;
            if (gc < N && vecB && gk + 8 <= K) {
                t = *(const uint4*)&Bb[(size_t)gc * bLd + gk];
            } else {
                unsigned short s[8];
                for (int e = 0; e < 8; ++e)
                    s[e] = (gc < N && gk + e < K) ? Bb[(size_t)gc * bLd + gk + e] : (unsigned short)0;
                t = *(uint4*)s;
            }
            *(uint4*)&Bs[n][k0] = t;
        }
#else
        const bool vecB = alignB;
        #pragma unroll
        for (unsigned int load = 0; load < (BN * BK / 8) / THREADS; ++load) {
            unsigned int v = tid + load * THREADS;
            unsigned int k = v / (BN / 8), n0 = (v % (BN / 8)) * 8;
            unsigned int gk = tileK + k, gc = blockCol + n0;
            unsigned short t[8];
            if (gk < K && vecB && gc + 8 <= N) {
                *(uint4*)t = *(const uint4*)&Bb[(size_t)gk * bLd + gc];
            } else {
                for (int e = 0; e < 8; ++e)
                    t[e] = (gk < K && gc + e < N) ? Bb[(size_t)gk * bLd + gc + e] : (unsigned short)0;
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
                if (row < M && col < N) {
                    float v = acc[mi][ni][e];
#if BIAS
                    v += bf16_to_f32(bias[col]);
#endif
                    Cb[(size_t)row * N + col] = f32_to_bf16(v);
                }
            }
#else
    for (unsigned int e = 0; e < (BM * BN) / THREADS; ++e) {
        unsigned int o = tid + e * THREADS;
        unsigned int row = blockRow + o / BN, col = blockCol + o % BN;
        if (row < M && col < N) {
            float v = acc[e];
#if BIAS
            v += bf16_to_f32(bias[col]);
#endif
            Cb[(size_t)row * N + col] = f32_to_bf16(v);
        }
    }
#endif
}
"#;

fn source(dtype: DType, ta: bool, tb: bool, big: bool, bias: bool) -> String {
    let defines = format!(
        "#define TA {}\n#define TB {}\n#define BIAS {}\n",
        ta as u8, tb as u8, bias as u8
    );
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
    /// Whether [`Gpu::gemm_dev`] reads strided and transposed operands for `dtype`.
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
        self.gemm_bias_dev(a, b, shape, None)
    }

    /// [`Gpu::gemm_dev`] with `bias`, one value per column, added to each result in the
    /// accumulator type before it is rounded to the output dtype.
    pub(crate) fn gemm_bias_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        shape: Gemm,
        bias: Option<&DeviceBuffer>,
    ) -> Result<DeviceBuffer> {
        let op = "gemm";
        let Gemm { m, n, k, .. } = shape;
        let dtype = a.dtype();
        expect_dtype(op, b.dtype(), dtype)?;
        if let Some(bias) = bias {
            expect_dtype(op, bias.dtype(), dtype)?;
            if bias.len() != n {
                return Err(DeviceError::InvalidShape { op });
            }
        }
        if !self.gemm_reads_transposed(dtype) || !matches!(dtype, DType::F32 | DType::BF16) {
            return Err(DeviceError::Unsupported {
                op,
                backend: self.backend,
            });
        }
        let too_big = || DeviceError::SizeOverflow { op };
        let entries = shape.entries().ok_or_else(too_big)?;
        let c_len = entries
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(too_big)?;
        if !operand_fits(&shape.a, shape.batch, m, k, a.len())
            || !operand_fits(&shape.b, shape.batch, k, n, b.len())
        {
            return Err(DeviceError::InvalidShape { op });
        }
        let c = self.alloc_dev_dtype(c_len, dtype)?;
        if c_len == 0 || k == 0 {
            if k == 0 && c_len != 0 {
                if bias.is_some() {
                    return Err(DeviceError::InvalidShape { op });
                }
                self.zero_dev(&c)?;
            }
            return Ok(c);
        }
        let word = |v: usize| u32::try_from(v).map(Scalar::U32).map_err(|_| too_big());
        let tag = if dtype == DType::BF16 { "bf16" } else { "f32" };
        let (ta, tb) = (shape.a.transposed, shape.b.transposed);
        let big = shape.batch[0] * shape.batch[1] * m.div_ceil(128) * n.div_ceil(128) >= 96;
        let name = format!(
            "gemm_{tag}_{}{}{}{}",
            ta as u8,
            tb as u8,
            if big { "_big" } else { "" },
            if bias.is_some() { "_bias" } else { "" }
        );
        let block = match (dtype, big) {
            (DType::BF16, true) => [256, 1, 1],
            (DType::BF16, false) => [128, 1, 1],
            (_, _) => [16, 16, 1],
        };
        let tile = if big { 128 } else { 64 };
        let pipeline = match self.cached_pipeline(&name) {
            Some(pipeline) => pipeline,
            None => self.pipeline_hip(&name, &source(dtype, ta, tb, big, bias.is_some()), block)?,
        };
        let scalars = [
            word(m)?,
            word(n)?,
            word(k)?,
            word(shape.batch[1])?,
            word(shape.a.offset)?,
            word(shape.a.batch_strides[0])?,
            word(shape.a.batch_strides[1])?,
            word(shape.a.ld)?,
            word(shape.b.offset)?,
            word(shape.b.batch_strides[0])?,
            word(shape.b.batch_strides[1])?,
            word(shape.b.ld)?,
        ];
        let mut indices = vec![a.buf.index(), b.buf.index(), c.buf.index()];
        indices.extend(bias.map(|bias| bias.buf.index()));
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &scalars,
        };
        let grid = [
            u32::try_from(n.div_ceil(tile)).map_err(|_| too_big())?,
            u32::try_from(m.div_ceil(tile)).map_err(|_| too_big())?,
            u32::try_from(entries).map_err(|_| too_big())?,
        ];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        Ok(c)
    }
}
