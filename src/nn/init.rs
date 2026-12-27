use numina::DType;

use crate::device::Device;
use crate::tensor::{Tensor, TensorResult, fold_words};

/// A seed that depends on `seed` and `data` alone. Layers give every parameter and
/// sublayer its own `data`, so neighbouring seeds share no stream. It is the seed of
/// [`Tensor::random_fold_in`] on the key of `seed`.
pub fn fold_seed(seed: u64, data: u32) -> u64 {
    let [lo, hi, ..] = fold_words([seed as u32, (seed >> 32) as u32, 0, 0], data);
    u64::from(lo) | u64::from(hi) << 32
}

/// Seeded parameter initialisation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Init {
    Zeros,
    Ones,
    Uniform {
        low: f64,
        high: f64,
    },
    Normal {
        mean: f64,
        std: f64,
    },
    /// Uniform in `±sqrt(6 / fan_in)`.
    KaimingUniform {
        fan_in: usize,
    },
    /// Uniform in `±sqrt(6 / (fan_in + fan_out))`.
    XavierUniform {
        fan_in: usize,
        fan_out: usize,
    },
}

impl Init {
    /// Draw a tensor of `shape`; sampling happens in f32 on the host, then converts.
    pub fn tensor(
        &self,
        shape: &[usize],
        dtype: DType,
        seed: u64,
        device: &Device,
    ) -> TensorResult<Tensor> {
        let cpu = Device::cpu();
        let uniform = |low: f64, high: f64| -> TensorResult<Tensor> {
            Tensor::rand_uniform(shape, DType::F32, seed, &cpu)?
                .mul_scalar(high - low)?
                .add_scalar(low)
        };
        let value = match *self {
            Init::Zeros => Tensor::zeros(shape, DType::F32, &cpu)?,
            Init::Ones => Tensor::ones(shape, DType::F32, &cpu)?,
            Init::Uniform { low, high } => uniform(low, high)?,
            Init::Normal { mean, std } => Tensor::randn(shape, DType::F32, seed, &cpu)?
                .mul_scalar(std)?
                .add_scalar(mean)?,
            Init::KaimingUniform { fan_in } => {
                let bound = (6.0 / fan_in.max(1) as f64).sqrt();
                uniform(-bound, bound)?
            }
            Init::XavierUniform { fan_in, fan_out } => {
                let bound = (6.0 / (fan_in + fan_out).max(1) as f64).sqrt();
                uniform(-bound, bound)?
            }
        };
        value.to_dtype(dtype)?.to(device)
    }
}
