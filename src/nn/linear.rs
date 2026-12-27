use numina::DType;
use std::hash::Hasher;

use super::error::NnResult;
use super::functional;
use super::init::{Init, fold_seed};
use super::module::Module;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Mapper, Tree, TreeResult};

/// `x @ weight^T + bias` with `weight` shaped `[out, in]`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    /// Weights and bias drawn uniformly from `±1 / sqrt(in_features)`.
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Linear> {
        let bound = 1.0 / (in_features.max(1) as f64).sqrt();
        let init = Init::Uniform {
            low: -bound,
            high: bound,
        };
        let weight = init.tensor(
            &[out_features, in_features],
            dtype,
            fold_seed(seed, 0),
            device,
        )?;
        let bias = if bias {
            Some(init.tensor(&[out_features], dtype, fold_seed(seed, 1), device)?)
        } else {
            None
        };
        Ok(Linear { weight, bias })
    }
}

impl Tree for Linear {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<Linear> {
        Ok(Linear {
            weight: m.field("weight", &self.weight)?,
            bias: m.field("bias", &self.bias)?,
        })
    }

    fn statics(&self, state: &mut dyn Hasher) {
        self.bias.statics(state);
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        functional::linear(x, &self.weight, self.bias.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::names;

    #[test]
    fn forward_matches_hand_values_and_names() {
        let cpu = Device::cpu();
        let weight = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2], &cpu).unwrap();
        let bias = Tensor::from_vec(vec![0.5f32, -0.5], &[2], &cpu).unwrap();
        let layer = Linear {
            weight,
            bias: Some(bias),
        };
        let x = Tensor::from_vec(vec![1.0f32, 1.0], &[1, 2], &cpu).unwrap();
        let y = layer.forward(&x).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(y, vec![3.5, 6.5]);
        assert_eq!(names(&layer), ["weight", "bias"]);
    }

    #[test]
    fn neighbouring_layers_share_no_stream() {
        let cpu = Device::cpu();
        let values = |seed| {
            let layer = Linear::new(16, 16, true, seed, DType::F32, &cpu).unwrap();
            let bias = layer.bias.unwrap().to_vec::<f32>().unwrap();
            (layer.weight.to_vec::<f32>().unwrap(), bias)
        };
        let all: Vec<Vec<f32>> = (0..4)
            .flat_map(|seed| {
                let (weight, bias) = values(seed);
                [weight[..16].to_vec(), bias]
            })
            .collect();
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert!(a.iter().all(|v| !b.contains(v)));
            }
        }
    }

    #[test]
    fn init_is_seeded_and_bounded() {
        let cpu = Device::cpu();
        let a = Linear::new(16, 4, true, 7, DType::F32, &cpu).unwrap();
        let b = Linear::new(16, 4, true, 7, DType::F32, &cpu).unwrap();
        let wa = a.weight.to_vec::<f32>().unwrap();
        assert_eq!(wa, b.weight.to_vec::<f32>().unwrap());
        assert!(wa.iter().all(|w| w.abs() <= 0.25));
    }
}
