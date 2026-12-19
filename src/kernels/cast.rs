use zengpu::{BackendPreference, Bindings, Scalar};
use numina::{DType};

use crate::device::{DevTensor, DeviceError, Result, ZenEngine, elem_bytes};

// Raw HIP only for now: ZSL does not yet have a bf16 element type.
const CAST_F32_TO_BF16_HIP: &str = r#"
__device__ __forceinline__ unsigned short f32_to_bf16(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int bias = 0x7fffu + ((bits >> 16) & 1u);
    return (unsigned short)((bits + bias) >> 16);
}
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const float* __restrict__ x, unsigned short* __restrict__ out,
                unsigned int N) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = f32_to_bf16(x[i]);
}
"#;

const CAST_BF16_TO_F32_HIP: &str = r#"
__device__ __forceinline__ float bf16_to_f32(unsigned short x) {
    return __uint_as_float(((unsigned int)x) << 16);
}
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const unsigned short* __restrict__ x, float* __restrict__ out,
                unsigned int N) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = bf16_to_f32(x[i]);
}
"#;

const COPY_BF16_HIP: &str = r#"
extern "C" __global__ __launch_bounds__(256)
void zsl_kernel(const unsigned short* __restrict__ x, unsigned short* __restrict__ out,
                unsigned int N) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = x[i];
}
"#;

impl ZenEngine {
    pub fn cast_dev(&self, x: &DevTensor, to: DType) -> Result<DevTensor> {
        elem_bytes(to)?;
        if x.dtype == to {
            if to == DType::F32 {
                return self.copy_dev(x);
            }
            if self.backend != BackendPreference::Hip {
                return Err(DeviceError::Unsupported {
                    op: "cast_dev",
                    backend: self.backend,
                });
            }
            let out = self.alloc_dev_dtype(x.len, to)?;
            let pipeline = self.pipeline_hip("copy_bf16", COPY_BF16_HIP, [256, 1, 1])?;
            let bindings = Bindings {
                buffers: &[x.buf.index(), out.buf.index()],
                textures: &[],
                images: &[],
                scalars: &[Scalar::U32(x.len as u32)],
            };
            self.dispatch_profiled(pipeline, bindings, [(x.len as u32 + 255) / 256, 1, 1])?;
            return Ok(out);
        }
        if self.backend != BackendPreference::Hip {
            return Err(DeviceError::Unsupported {
                    op: "cast_dev",
                    backend: self.backend,
                });
        }
        let (name, source) = match (x.dtype, to) {
            (DType::F32, DType::BF16) => ("cast_f32_to_bf16", CAST_F32_TO_BF16_HIP),
            (DType::BF16, DType::F32) => ("cast_bf16_to_f32", CAST_BF16_TO_F32_HIP),
            _ => {
                return Err(DeviceError::UnsupportedCast {
                    from: x.dtype,
                    to,
                });
            }
        };
        let out = self.alloc_dev_dtype(x.len, to)?;
        let pipeline = self.pipeline_hip(name, source, [256, 1, 1])?;
        let bindings = Bindings {
            buffers: &[x.buf.index(), out.buf.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(x.len as u32)],
        };
        self.dispatch_profiled(pipeline, bindings, [(x.len as u32 + 255) / 256, 1, 1])?;
        Ok(out)
    }
}
