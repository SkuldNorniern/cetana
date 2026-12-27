use numina::DType;
use std::hash::{Hash, Hasher};

use super::error::{NnError, NnResult};
use super::functional;
use super::init::{Init, fold_seed};
use super::module::Module;
use crate::device::Device;
use crate::tensor::{Conv2dSpec, Tensor, TensorError};
use crate::tree::{Tree, TreeResult, join};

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
#[derive(Debug, Clone)]
pub struct Conv2d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub spec: Conv2dSpec,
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
        let weight = init.tensor(&shape, dtype, fold_seed(seed, 0), device)?;
        let bias = if bias {
            Some(init.tensor(&[out_channels], dtype, fold_seed(seed, 1), device)?)
        } else {
            None
        };
        Ok(Conv2d { weight, bias, spec })
    }
}

impl Tree for Conv2d {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
        self.bias.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Conv2d> {
        Ok(Conv2d {
            weight: self.weight.rebuild(leaves)?,
            bias: self.bias.rebuild(leaves)?,
            spec: self.spec,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "weight"));
        self.bias.names(&join(prefix, "bias"), out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.bias.statics(state);
        let s = self.spec;
        (s.stride, s.padding, s.dilation, s.groups).hash(&mut state);
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        functional::conv2d(x, &self.weight, self.bias.as_ref(), &self.spec)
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
#[derive(Debug, Clone)]
pub struct Conv1d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    /// The spec of the lifted 2-D convolution over `[n, c, 1, l]`.
    pub spec: Conv2dSpec,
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
        Ok(Conv1d {
            weight: inner.weight.squeeze(2)?,
            bias: inner.bias,
            spec: inner.spec,
        })
    }
}

impl Tree for Conv1d {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
        self.bias.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Conv1d> {
        Ok(Conv1d {
            weight: self.weight.rebuild(leaves)?,
            bias: self.bias.rebuild(leaves)?,
            spec: self.spec,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "weight"));
        self.bias.names(&join(prefix, "bias"), out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.bias.statics(state);
        let s = self.spec;
        (s.stride, s.padding, s.dilation, s.groups).hash(&mut state);
    }
}

impl Module for Conv1d {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        if x.rank() != 3 {
            return Err(NnError::InvalidInput {
                module: "Conv1d",
                dims: x.dims().to_vec(),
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::check::{check_device, check_numeric, input};
    use crate::tree::names;

    #[test]
    fn forward_adds_bias_and_validates_groups() {
        let cpu = Device::cpu();
        let weight = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], &[1, 1, 2, 2], &cpu).unwrap();
        let bias = Tensor::from_vec(vec![0.5f32], &[1], &cpu).unwrap();
        let layer = Conv2d {
            weight,
            bias: Some(bias),
            spec: Conv2dSpec::default(),
        };
        let x = Tensor::from_vec((0..9).map(|i| i as f32).collect(), &[1, 1, 3, 3], &cpu).unwrap();
        let y = layer.forward(&x).unwrap();
        assert_eq!(y.to_vec::<f32>().unwrap(), [4.5, 6.5, 10.5, 12.5]);
        assert_eq!(names(&layer), ["weight", "bias"]);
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
        assert_eq!(ok.weight.dims(), [6, 2, 3, 3]);
    }

    #[test]
    fn conv1d_matches_a_hand_computed_correlation_and_finite_differences() {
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
        layer.weight = Tensor::from_vec(vec![1.0f32, 10.0], &[1, 1, 2], &cpu).unwrap();
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 1, 4], &cpu).unwrap();
        let y = layer.forward(&x).unwrap();
        assert_eq!(y.dims(), [1, 1, 3]);
        assert_eq!(y.to_vec::<f32>().unwrap(), [10.0, 32.0, 4.0]);
        let spec = layer.spec;
        let op = |v: &[Tensor]| {
            let layer = Conv1d {
                weight: v[1].clone(),
                bias: Some(v[2].clone()),
                spec,
            };
            layer.forward(&v[0])
        };
        let inputs = [
            input(&[2, 1, 5], 1, -1.0, 1.0),
            input(&[1, 1, 2], 2, -1.0, 1.0),
            input(&[1], 3, -1.0, 1.0),
        ];
        check_numeric(&op, &inputs, 1e-5);
        check_device(&op, &inputs, DType::F32, 2e-3);
    }
}
