use numina::DType;
use zengpu::shader::{ZslShader, ZslVariant};

/// ZSL buffer element type for dtypes the kernels compute in `f32` or, for `f64`, in `f64`.
pub(crate) fn compute_buffer(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::F64 => Some("f64"),
        other => super::walk::float_buffer(other),
    }
}

/// Element type of a `dtype` buffer for a `type` parameter.
pub(crate) fn stored(dtype: DType) -> zengpu::DType {
    match dtype {
        DType::F64 => zengpu::DType::F64,
        DType::F16 => zengpu::DType::F16,
        DType::BF16 => zengpu::DType::Bf16,
        _ => zengpu::DType::F32,
    }
}

/// What kernels over `dtype` buffers compute in: `f64` for `f64`, `f32` otherwise.
pub(crate) fn computed(dtype: DType) -> DType {
    match dtype {
        DType::F64 => DType::F64,
        _ => DType::F32,
    }
}

/// `kernel` over `dtype` buffers: they store its `T`, and it computes in its `ACC`.
pub(crate) fn typed(kernel: ZslShader, dtype: DType) -> ZslVariant<'static> {
    kernel
        .with("T", stored(dtype))
        .with("ACC", stored(computed(dtype)))
}
