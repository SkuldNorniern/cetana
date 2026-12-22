use numina::DType;

use super::error::{NnError, NnResult};
use super::init::Init;
use super::module::{Module, moved};
use crate::autodiff::{Var, functional};
use crate::device::Device;
use crate::tensor::{Conv2dSpec, TensorError};

/// Shape and options of a [`Conv2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
    pub bias: bool,
}

/// 2-D cross-correlation over `[n, c, h, w]` with a `[out, in / groups, kh, kw]` weight.
#[derive(Debug)]
pub struct Conv2d {
    weight: Var,
    bias: Option<Var>,
    spec: Conv2dSpec,
}

impl Conv2d {
    /// Weights and bias drawn uniformly from `±1 / sqrt(fan_in)`, where `fan_in` is
    /// `in_channels / groups * kh * kw`.
    pub fn new(
        config: &Conv2dConfig,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Conv2d> {
        let Conv2dConfig {
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            dilation,
            groups,
            bias,
        } = *config;
        let spec = Conv2dSpec {
            stride,
            padding,
            dilation,
            groups,
        };
        if groups == 0 || in_channels % groups != 0 || out_channels % groups != 0 {
            return Err(TensorError::InvalidWindow {
                op: "Conv2d",
                input: vec![in_channels, out_channels],
                kernel: vec![groups],
            }
            .into());
        }
        let per_group = in_channels / groups;
        let bound = 1.0 / ((per_group * kernel[0] * kernel[1]).max(1) as f64).sqrt();
        let init = Init::Uniform {
            low: -bound,
            high: bound,
        };
        let shape = [out_channels, per_group, kernel[0], kernel[1]];
        let weight = Var::parameter(init.tensor(&shape, dtype, seed, device)?);
        let bias = if bias {
            let value = init.tensor(&[out_channels], dtype, seed.wrapping_add(1), device)?;
            Some(Var::parameter(value))
        } else {
            None
        };
        Ok(Conv2d::from_parts(weight, bias, spec))
    }

    /// Build from existing parameters.
    pub fn from_parts(weight: Var, bias: Option<Var>, spec: Conv2dSpec) -> Conv2d {
        Conv2d { weight, bias, spec }
    }

    /// The `[out, in / groups, kh, kw]` weight.
    pub fn weight(&self) -> &Var {
        &self.weight
    }

    /// The bias, when present.
    pub fn bias(&self) -> Option<&Var> {
        self.bias.as_ref()
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        Ok(functional::conv2d(
            x,
            &self.weight,
            self.bias.as_ref(),
            &self.spec,
        )?)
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

/// Shape and options of a [`Conv1d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv1dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub bias: bool,
}

/// 1-D cross-correlation over `[n, c, l]` with a `[out, in / groups, k]` weight.
#[derive(Debug)]
pub struct Conv1d {
    weight: Var,
    bias: Option<Var>,
    spec: Conv2dSpec,
}

impl Conv1d {
    /// Weights and bias drawn uniformly from `±1 / sqrt(fan_in)`, where `fan_in` is
    /// `in_channels / groups * k`.
    pub fn new(
        config: &Conv1dConfig,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Conv1d> {
        let lifted = Conv2dConfig {
            in_channels: config.in_channels,
            out_channels: config.out_channels,
            kernel: [1, config.kernel],
            stride: [1, config.stride],
            padding: [0, config.padding],
            dilation: [1, config.dilation],
            groups: config.groups,
            bias: config.bias,
        };
        let inner = Conv2d::new(&lifted, seed, dtype, device)?;
        let weight = Var::parameter(inner.weight.value().squeeze(2)?);
        Ok(Conv1d {
            weight,
            bias: inner.bias,
            spec: inner.spec,
        })
    }

    /// The `[out, in / groups, k]` weight.
    pub fn weight(&self) -> &Var {
        &self.weight
    }
}

impl Module for Conv1d {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let dims = x.dims();
        if dims.len() != 3 {
            return Err(NnError::InvalidInput {
                module: "Conv1d",
                dims,
            });
        }
        let y = functional::conv2d(
            &x.unsqueeze(2)?,
            &self.weight.unsqueeze(2)?,
            self.bias.as_ref(),
            &self.spec,
        )?;
        Ok(y.squeeze(2)?)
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
    fn forward_adds_bias_and_validates_groups() {
        let cpu = Device::cpu();
        let weight = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], &[1, 1, 2, 2], &cpu).unwrap();
        let bias = Tensor::from_vec(vec![0.5f32], &[1], &cpu).unwrap();
        let layer = Conv2d::from_parts(
            Var::parameter(weight),
            Some(Var::parameter(bias)),
            Conv2dSpec::default(),
        );
        let x = Tensor::from_vec((0..9).map(|i| i as f32).collect(), &[1, 1, 3, 3], &cpu).unwrap();
        let y = layer.forward(&Var::new(x)).unwrap().value();
        assert_eq!(y.to_vec::<f32>().unwrap(), [4.5, 6.5, 10.5, 12.5]);
        let names: Vec<String> = layer.parameters().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["weight", "bias"]);
        let config = Conv2dConfig {
            in_channels: 3,
            out_channels: 4,
            kernel: [3, 3],
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 2,
            bias: true,
        };
        assert!(Conv2d::new(&config, 1, DType::F32, &cpu).is_err());
        let config = Conv2dConfig {
            in_channels: 4,
            out_channels: 6,
            ..config
        };
        let ok = Conv2d::new(&config, 1, DType::F32, &cpu).unwrap();
        assert_eq!(ok.weight().dims(), [6, 2, 3, 3]);
    }

    #[test]
    fn to_gpu_moves_parameters() {
        let Some(gpu) = gpu_device() else { return };
        let config = Conv2dConfig {
            in_channels: 2,
            out_channels: 3,
            kernel: [3, 3],
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
            bias: true,
        };
        let mut layer = Conv2d::new(&config, 1, DType::F32, &Device::cpu()).unwrap();
        layer.to(&gpu).unwrap();
        assert!(layer.parameters().iter().all(|(_, v)| v.device() == gpu));
    }

    #[test]
    fn conv1d_matches_a_hand_computed_correlation() {
        let cpu = Device::cpu();
        let config = Conv1dConfig {
            in_channels: 1,
            out_channels: 1,
            kernel: 2,
            stride: 2,
            padding: 1,
            dilation: 1,
            groups: 1,
            bias: false,
        };
        let mut layer = Conv1d::new(&config, 1, DType::F32, &cpu).unwrap();
        let w = Tensor::from_vec(vec![1.0f32, 10.0], &[1, 1, 2], &cpu).unwrap();
        layer.weight = Var::parameter(w);
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 1, 4], &cpu).unwrap();
        let y = layer.forward(&Var::new(x)).unwrap().value();
        assert_eq!(y.dims(), [1, 1, 3]);
        assert_eq!(y.to_vec::<f32>().unwrap(), [10.0, 32.0, 4.0]);
    }
}
