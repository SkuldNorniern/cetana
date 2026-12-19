use numina::DType;

use super::error::NnResult;
use super::init::Init;
use super::module::{Module, moved};
use crate::autodiff::{Var, functional};
use crate::device::Device;

/// `x @ weight^T + bias` with `weight` shaped `[out, in]`.
#[derive(Debug)]
pub struct Linear {
    weight: Var,
    bias: Option<Var>,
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
        let weight = init.tensor(&[out_features, in_features], dtype, seed, device)?;
        let bias = if bias {
            let value = init.tensor(&[out_features], dtype, seed.wrapping_add(1), device)?;
            Some(Var::parameter(value))
        } else {
            None
        };
        Ok(Linear::from_parts(Var::parameter(weight), bias))
    }

    /// Build from existing parameters.
    pub fn from_parts(weight: Var, bias: Option<Var>) -> Linear {
        Linear { weight, bias }
    }

    /// The `[out, in]` weight.
    pub fn weight(&self) -> &Var {
        &self.weight
    }

    /// The bias, when present.
    pub fn bias(&self) -> Option<&Var> {
        self.bias.as_ref()
    }
}

impl Module for Linear {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        Ok(functional::linear(x, &self.weight, self.bias.as_ref())?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        let mut parameters = vec![("weight".to_string(), self.weight.clone())];
        if let Some(bias) = &self.bias {
            parameters.push(("bias".to_string(), bias.clone()));
        }
        parameters
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.weight = moved(&self.weight, device)?;
        if let Some(bias) = &self.bias {
            self.bias = Some(moved(bias, device)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::gpu_device;
    use crate::tensor::Tensor;

    #[test]
    fn forward_matches_hand_values_and_names() {
        let cpu = Device::cpu();
        let weight = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2], &cpu).unwrap();
        let bias = Tensor::from_vec(vec![0.5f32, -0.5], &[2], &cpu).unwrap();
        let layer = Linear::from_parts(Var::parameter(weight), Some(Var::parameter(bias)));
        let x = Var::new(Tensor::from_vec(vec![1.0f32, 1.0], &[1, 2], &cpu).unwrap());
        let y = layer.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        assert_eq!(y, vec![3.5, 6.5]);
        let names: Vec<String> = layer.parameters().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["weight", "bias"]);
    }

    #[test]
    fn init_is_seeded_and_bounded() {
        let cpu = Device::cpu();
        let a = Linear::new(16, 4, true, 7, DType::F32, &cpu).unwrap();
        let b = Linear::new(16, 4, true, 7, DType::F32, &cpu).unwrap();
        let wa = a.weight().value().to_vec::<f32>().unwrap();
        assert_eq!(wa, b.weight().value().to_vec::<f32>().unwrap());
        assert!(wa.iter().all(|w| w.abs() <= 0.25));
    }

    #[test]
    fn to_gpu_moves_parameters() {
        let Some(gpu) = gpu_device() else { return };
        let mut layer = Linear::new(3, 2, true, 1, DType::F32, &Device::cpu()).unwrap();
        layer.to(&gpu).unwrap();
        assert!(layer.parameters().iter().all(|(_, v)| v.device() == gpu));
    }
}
