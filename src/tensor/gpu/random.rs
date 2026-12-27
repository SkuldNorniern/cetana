use numina::DType;

use super::{buffer, dense, wrap};
use crate::device::Gpu;
use crate::kernels::{RandomKey, RandomMode};
use crate::tensor::random::mask_scale;
use crate::tensor::{RandomKind, Tensor, TensorResult};

fn mode(kind: RandomKind) -> RandomMode {
    match kind {
        RandomKind::Uniform => RandomMode::Uniform,
        RandomKind::Normal => RandomMode::Normal,
        RandomKind::Mask { p } => RandomMode::Mask {
            p,
            scale: mask_scale(p),
        },
    }
}

pub(in crate::tensor) fn random(
    kind: RandomKind,
    dims: &[usize],
    dtype: DType,
    key: &Tensor,
) -> TensorResult<Tensor> {
    let key_buf = buffer(key)?;
    let len = dims.iter().product();
    let out = key_buf
        .gpu()
        .random_dev(mode(kind), len, dtype, RandomKey::Buffer(key_buf))?;
    wrap(out, dims)
}

pub(in crate::tensor) fn fold_in(key: &Tensor, data: u32, tag: u32) -> TensorResult<Tensor> {
    let key = dense(key)?;
    let buf = buffer(&key)?;
    let out = buf.gpu().fold_key_dev(buf, data, tag)?;
    wrap(out, &[4])
}

pub(in crate::tensor) fn random_seeded(
    gpu: &Gpu,
    kind: RandomKind,
    dims: &[usize],
    dtype: DType,
    seed: u64,
    offset: u64,
) -> TensorResult<Tensor> {
    numina::Shape::try_from(dims)?;
    let len = dims.iter().product();
    let out = gpu.random_dev(mode(kind), len, dtype, RandomKey::Scalars { seed, offset })?;
    wrap(out, dims)
}

pub(in crate::tensor) fn stochastic_round_bf16(
    x: &Tensor,
    seed: u64,
    offset: u64,
) -> TensorResult<Tensor> {
    let x = dense(x)?;
    let buf = buffer(&x)?;
    let out = buf.gpu().dither_bf16_dev(buf, seed, offset)?;
    wrap(out, x.dims())
}
