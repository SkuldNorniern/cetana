use numina::DType;
use zengpu::{Bindings, Scalar};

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

fn hip_bf16_source(ta: bool, tb: bool, big: bool, bias: bool) -> String {
    let defines = format!(
        "#define TA {}\n#define TB {}\n#define BIAS {}\n",
        ta as u8, tb as u8, bias as u8
    );
    let tile = if big {
        "#define BM 128\n#define BN 128\n#define WAVES_M 2\n#define WAVES_N 4\n"
    } else {
        "#define BM 64\n#define BN 64\n#define WAVES_M 2\n#define WAVES_N 2\n"
    };
    format!("{defines}{tile}{BF16_PRELUDE}")
}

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
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((bits >> 16) | 0x40u);
    return (unsigned short)((bits + bias) >> 16);
}
typedef __bf16 bf8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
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
    unsigned int wave = tid >> 5, lane = tid & 31u;
    unsigned int wm = wave / WAVES_N, wn = wave % WAVES_N;
    f8 acc[MI][NI];
    for (int i = 0; i < MI; ++i)
        for (int j = 0; j < NI; ++j)
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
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
        __syncthreads();
    }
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
}
"#;

const BK: usize = 16;
const THREADS: usize = 256;

fn zsl_source(ty: &str, ta: bool, tb: bool, tile: usize, bias: bool) -> String {
    let reg = tile / 16;
    let pitch = tile + 1;
    let loads = tile * BK / THREADS;
    let (a_k, a_m, a_at) = if ta {
        (
            format!("v / {tile}u32"),
            format!("v % {tile}u32"),
            "gk * p.a_ld + gr",
        )
    } else {
        (
            format!("v % {BK}u32"),
            format!("v / {BK}u32"),
            "gr * p.a_ld + gk",
        )
    };
    let (b_k, b_n, b_at) = if tb {
        (
            format!("v % {BK}u32"),
            format!("v / {BK}u32"),
            "gc * p.b_ld + gkb",
        )
    } else {
        (
            format!("v / {tile}u32"),
            format!("v % {tile}u32"),
            "gkb * p.b_ld + gc",
        )
    };
    let bias_param = if bias {
        format!("bias: device buffer<{ty}>, ")
    } else {
        String::new()
    };
    let bias_add = if bias { "v = v + bias[col]\n" } else { "" };
    format!(
        "push P {{ m: u32, n: u32, k: u32, n1: u32, a_off: u32, a_s0: u32, a_s1: u32, a_ld: u32, b_off: u32, b_s0: u32, b_s1: u32, b_ld: u32 }}
@workgroup_size({THREADS})
kernel gemm(a: device buffer<{ty}>, b: device buffer<{ty}>, c: device mut buffer<{ty}>, {bias_param}p: P) {{
shared a_tile: array<f32, {}>
shared b_tile: array<f32, {}>
let tid = local_id().x
let tx = tid % 16u32
let ty = tid / 16u32
let row0 = group_id().y * {tile}u32
let col0 = group_id().x * {tile}u32
let batch = group_id().z
let z0 = batch / p.n1
let z1 = batch - z0 * p.n1
let a_base = p.a_off + z0 * p.a_s0 + z1 * p.a_s1
let b_base = p.b_off + z0 * p.b_s0 + z1 * p.b_s1
let acc: array<f32, {}>
let tiles = (p.k + {BK}u32 - 1u32) / {BK}u32
for t in 0..tiles {{
let k0 = t * {BK}u32
for l in 0..{loads}u32 {{
let v = tid + l * {THREADS}u32
let kk = {a_k}
let mm = {a_m}
let gr = row0 + mm
let gk = k0 + kk
let x: f32 = 0.0
if gr < p.m && gk < p.k {{
x = a[a_base + {a_at}]
}}
a_tile[kk * {pitch}u32 + mm] = x
let kb = {b_k}
let nn = {b_n}
let gc = col0 + nn
let gkb = k0 + kb
let y: f32 = 0.0
if gc < p.n && gkb < p.k {{
y = b[b_base + {b_at}]
}}
b_tile[kb * {pitch}u32 + nn] = y
}}
barrier()
for q in 0..{BK}u32 {{
let ar: array<f32, {reg}>
let br: array<f32, {reg}>
for i in 0..{reg}u32 {{
ar[i] = a_tile[q * {pitch}u32 + ty + 16u32 * i]
br[i] = b_tile[q * {pitch}u32 + tx + 16u32 * i]
}}
for i in 0..{reg}u32 {{
for j in 0..{reg}u32 {{
acc[i * {reg}u32 + j] = acc[i * {reg}u32 + j] + ar[i] * br[j]
}}
}}
}}
barrier()
}}
for i in 0..{reg}u32 {{
let row = row0 + ty + 16u32 * i
for j in 0..{reg}u32 {{
let col = col0 + tx + 16u32 * j
if row < p.m && col < p.n {{
let v = acc[i * {reg}u32 + j]
{bias_add}c[batch * p.m * p.n + row * p.n + col] = v
}}
}}
}}
}}
",
        BK * pitch,
        BK * pitch,
        reg * reg,
    )
}

impl Gpu {
    /// Batched product with `f32` accumulation over `f32` or `bf16` operands, with `bias`,
    /// one value per column, added to each result in the accumulator type before it is
    /// rounded to the output dtype. `bf16` runs on wave matrix instructions where
    /// [`Gpu::bf16_wmma`] holds.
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
        if !matches!(dtype, DType::F32 | DType::BF16) {
            return Err(DeviceError::UnsupportedDType { dtype });
        }
        let too_big = || DeviceError::SizeOverflow { op };
        let entries = shape.entries().ok_or_else(too_big)?;
        let c_len = entries
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(too_big)?;
        if [a.len(), b.len(), c_len]
            .iter()
            .any(|&len| u32::try_from(len).is_err())
        {
            return Err(too_big());
        }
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
        let tile = if big { 128 } else { 64 };
        let pipeline = match self.cached_pipeline(&name) {
            Some(pipeline) => pipeline,
            None if dtype == DType::BF16 && self.bf16_wmma() => self.pipeline_hip(
                &name,
                &hip_bf16_source(ta, tb, big, bias.is_some()),
                if big { [256, 1, 1] } else { [128, 1, 1] },
            )?,
            None => self.pipeline_text(
                &name,
                &zsl_source(tag, ta, tb, tile, bias.is_some()),
                [THREADS as u32, 1, 1],
            )?,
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

#[cfg(test)]
mod tests {
    use numina::{BFloat16, DType};

    use super::{Gemm, GemmOperand};
    use crate::device::{DeviceBuffer, Gpu, Result};

    fn bf16_round(x: f32) -> f32 {
        BFloat16::from_f32(x).to_f32()
    }

    fn values(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 37 + seed * 11) % 211) as f32 / 53.0 - 2.0)
            .collect()
    }

    fn upload(gpu: &Gpu, dtype: DType, data: &[f32]) -> Result<DeviceBuffer> {
        match dtype {
            DType::BF16 => gpu.upload_dev_bf16(data),
            _ => gpu.upload_dev(data),
        }
    }

    #[test]
    fn gemm_matches_cpu_reference() -> Result<()> {
        let gpu = match Gpu::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                println!("skipping gemm_matches_cpu_reference: {error}");
                return Ok(());
            }
        };
        let (batch, m, n, k) = (3, 37, 29, 41);
        for dtype in [DType::F32, DType::BF16] {
            let quant = |x: &f32| {
                if dtype == DType::BF16 {
                    bf16_round(*x)
                } else {
                    *x
                }
            };
            for (ta, tb, with_bias) in [
                (false, false, false),
                (true, false, true),
                (false, true, true),
                (true, true, false),
            ] {
                let a: Vec<f32> = values(batch * m * k, 1).iter().map(quant).collect();
                let b: Vec<f32> = values(batch * k * n, 2).iter().map(quant).collect();
                let bias: Vec<f32> = values(n, 3).iter().map(quant).collect();
                let da = upload(&gpu, dtype, &a)?;
                let db = upload(&gpu, dtype, &b)?;
                let dbias = upload(&gpu, dtype, &bias)?;
                let shape = Gemm::dense(batch, [m, n, k], ta, tb);
                let out = gpu.gemm_bias_dev(&da, &db, shape, with_bias.then_some(&dbias))?;
                assert_eq!(out.dtype(), dtype);
                let got = gpu.download_dev_f32(&out)?;
                for z in 0..batch {
                    for r in 0..m {
                        for c in 0..n {
                            let mut sum = if with_bias { f64::from(bias[c]) } else { 0.0 };
                            for q in 0..k {
                                let av = if ta {
                                    a[z * m * k + q * m + r]
                                } else {
                                    a[z * m * k + r * k + q]
                                };
                                let bv = if tb {
                                    b[z * k * n + c * k + q]
                                } else {
                                    b[z * k * n + q * n + c]
                                };
                                sum += f64::from(av) * f64::from(bv);
                            }
                            let want = sum as f32;
                            let want = if dtype == DType::BF16 {
                                bf16_round(want)
                            } else {
                                want
                            };
                            let at = z * m * n + r * n + c;
                            let tol = if dtype == DType::BF16 { 1.6e-2 } else { 1e-4 };
                            assert!(
                                (got[at] - want).abs() <= tol * want.abs().max(1.0),
                                "{dtype:?} ta={ta} tb={tb} bias={with_bias} at {at}: {} vs {want}",
                                got[at]
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn gemm_reads_strided_batches() -> Result<()> {
        let gpu = match Gpu::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                println!("skipping gemm_reads_strided_batches: {error}");
                return Ok(());
            }
        };
        let (m, n, k, ld) = (9, 7, 5, 11);
        let a = values(2 * 3 * 100, 4);
        let b = values(2 * 3 * 100, 5);
        let shape = Gemm {
            batch: [2, 3],
            m,
            n,
            k,
            a: GemmOperand {
                offset: 3,
                batch_strides: [300, 100],
                ld,
                transposed: false,
            },
            b: GemmOperand {
                offset: 2,
                batch_strides: [300, 100],
                ld,
                transposed: false,
            },
        };
        let out = gpu.gemm_bias_dev(&gpu.upload_dev(&a)?, &gpu.upload_dev(&b)?, shape, None)?;
        let got = gpu.download_dev(&out)?;
        for z in 0..6 {
            for r in 0..m {
                for c in 0..n {
                    let sum: f32 = (0..k)
                        .map(|q| a[3 + z * 100 + r * ld + q] * b[2 + z * 100 + q * ld + c])
                        .sum();
                    let got = got[z * m * n + r * n + c];
                    assert!(
                        (got - sum).abs() <= 1e-4 * sum.abs().max(1.0),
                        "{got} vs {sum}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cast_matches_numina_rounding() -> Result<()> {
        let gpu = match Gpu::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                println!("skipping cast_matches_numina_rounding: {error}");
                return Ok(());
            }
        };
        let mut input: Vec<f32> = (0..4099u32)
            .map(|i| f32::from_bits(i.wrapping_mul(0x9e37_79b1)))
            .collect();
        input.extend([
            0.0,
            -0.0,
            1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x3f80_8000),
            f32::from_bits(0x3f81_8000),
            f32::from_bits(0x3f80_8001),
            f32::from_bits(0x7f7f_ffff),
            f32::from_bits(1),
        ]);
        let src = gpu.upload_dev(&input)?;
        let narrow = gpu.cast_dev(&src, DType::BF16)?;
        let copy = gpu.cast_dev(&narrow, DType::BF16)?;
        let wide = gpu.cast_dev(&copy, DType::F32)?;
        let got = gpu.download_dev_f32(&wide)?;
        for (at, (&x, &y)) in input.iter().zip(&got).enumerate() {
            let want = BFloat16::from_f32(x).to_f32();
            assert!(
                want.to_bits() == y.to_bits() || (want.is_nan() && y.is_nan()),
                "{at}: {x:e} gave {y:e}, want {want:e}"
            );
        }
        let zeroed = gpu.fill_dev(5, 1.0, DType::BF16)?;
        gpu.zero_dev(&zeroed)?;
        assert!(gpu.download_dev_f32(&zeroed)?.iter().all(|&v| v == 0.0));
        Ok(())
    }
}
