use numina::DType;
use std::hash::{Hash, Hasher};

use super::error::{NnError, NnResult};
use super::functional;
use super::init::{Init, fold_seed};
use super::module::Module;
use crate::device::Device;
use crate::tensor::{Conv2dSpec, PadMode, Tensor};
use crate::tree::{Tree, TreeResult, join};

/// Shape and options of a [`ConvTranspose2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvTranspose2dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    /// Extra size added to the bottom and right of the output; below the stride.
    pub output_padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
    pub bias: bool,
}

impl ConvTranspose2dConfig {
    fn validate(&self) -> NnResult<()> {
        let invalid = |field| NnError::InvalidConfig {
            module: "ConvTranspose2d",
            field,
        };
        let groups = self.groups;
        if groups == 0 || self.in_channels % groups != 0 || self.out_channels % groups != 0 {
            return Err(invalid("groups"));
        }
        for axis in 0..2 {
            if self.kernel[axis] == 0 || self.stride[axis] == 0 || self.dilation[axis] == 0 {
                return Err(invalid("kernel, stride or dilation"));
            }
            if self.output_padding[axis] >= self.stride[axis].max(self.dilation[axis]) {
                return Err(invalid("output_padding"));
            }
        }
        Ok(())
    }
}

fn dilate_axis(x: &Tensor, axis: usize, stride: usize) -> NnResult<Tensor> {
    if stride == 1 {
        return Ok(x.clone());
    }
    let dims = x.dims().to_vec();
    let len = dims[axis];
    let mut zero_dims = dims.clone();
    zero_dims.insert(axis + 1, stride - 1);
    let mut one_dims = dims.clone();
    one_dims.insert(axis + 1, 1);
    let zeros = Tensor::zeros(&zero_dims, x.dtype(), &x.device())?;
    let spread = Tensor::cat(&[x.reshape(&one_dims)?, zeros], axis + 1)?;
    let mut merged = dims;
    merged[axis] = len * stride;
    Ok(spread
        .reshape(&merged)?
        .narrow(axis, 0, (len - 1) * stride + 1)?)
}

/// Transposed 2-D convolution of `[n, c, h, w]` `x` with a `[in, out / groups, kh, kw]`
/// `weight`, plus `bias` per output channel when given.
pub fn conv_transpose2d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    config: &ConvTranspose2dConfig,
) -> NnResult<Tensor> {
    config.validate()?;
    let expected = [
        config.in_channels,
        config.out_channels / config.groups,
        config.kernel[0],
        config.kernel[1],
    ];
    if weight.dims() != expected {
        return Err(NnError::ShapeMismatch {
            name: "weight".to_string(),
            expected: expected.to_vec(),
            got: weight.dims().to_vec(),
        });
    }
    let dims = x.dims();
    if dims.len() != 4 || dims[1] != config.in_channels {
        return Err(NnError::InvalidInput {
            module: "ConvTranspose2d",
            dims: dims.to_vec(),
        });
    }
    let mut spread = x.clone();
    let mut before = [0usize; 2];
    let mut after = [0usize; 2];
    let mut crop = [[0usize; 2]; 2];
    for axis in 0..2 {
        spread = dilate_axis(&spread, axis + 2, config.stride[axis])?;
        let full = config.dilation[axis] * (config.kernel[axis] - 1);
        let padding = config.padding[axis];
        let extra = config.output_padding[axis];
        before[axis] = full.saturating_sub(padding);
        after[axis] = (full + extra).saturating_sub(padding);
        crop[axis] = [
            padding.saturating_sub(full),
            padding.saturating_sub(full + extra),
        ];
    }
    let widths = [[before[0], after[0]], [before[1], after[1]]];
    if widths.iter().flatten().any(|&w| w > 0) {
        spread = spread.pad(&widths, PadMode::Constant(0.0))?;
    }
    for (axis, [lo, hi]) in crop.into_iter().enumerate() {
        if lo + hi > 0 {
            let len = spread.dims()[axis + 2];
            spread = spread.narrow(axis + 2, lo, len - lo - hi)?;
        }
    }
    let groups = config.groups;
    let [kh, kw] = config.kernel;
    let per_in = config.in_channels / groups;
    let per_out = config.out_channels / groups;
    let kernel = weight
        .flip(&[2, 3])?
        .reshape(&[groups, per_in, per_out, kh, kw])?
        .transpose(1, 2)?
        .reshape(&[config.out_channels, per_in, kh, kw])?;
    let spec = Conv2dSpec {
        stride: [1, 1],
        padding: [0, 0],
        dilation: config.dilation,
        groups,
    };
    functional::conv2d(&spread, &kernel, bias, &spec)
}

/// Transposed 2-D convolution over `[n, c, h, w]` with a `[in, out / groups, kh, kw]`
/// weight: the gradient of [`Conv2d`](super::Conv2d) with respect to its input.
#[derive(Debug, Clone)]
pub struct ConvTranspose2d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub config: ConvTranspose2dConfig,
}

impl ConvTranspose2d {
    /// Weights and bias drawn uniformly from `±1 / sqrt(fan_in)`, where `fan_in` is
    /// `out_channels / groups * kh * kw`.
    pub fn new(
        config: &ConvTranspose2dConfig,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<ConvTranspose2d> {
        config.validate()?;
        let per_out = config.out_channels / config.groups;
        let bound = 1.0 / ((per_out * config.kernel[0] * config.kernel[1]).max(1) as f64).sqrt();
        let init = Init::Uniform {
            low: -bound,
            high: bound,
        };
        let shape = [
            config.in_channels,
            per_out,
            config.kernel[0],
            config.kernel[1],
        ];
        let weight = init.tensor(&shape, dtype, fold_seed(seed, 0), device)?;
        let bias = if config.bias {
            Some(init.tensor(&[config.out_channels], dtype, fold_seed(seed, 1), device)?)
        } else {
            None
        };
        Ok(ConvTranspose2d {
            weight,
            bias,
            config: *config,
        })
    }
}

impl Tree for ConvTranspose2d {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
        self.bias.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<ConvTranspose2d> {
        Ok(ConvTranspose2d {
            weight: self.weight.rebuild(leaves)?,
            bias: self.bias.rebuild(leaves)?,
            config: self.config,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "weight"));
        self.bias.names(&join(prefix, "bias"), out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.bias.statics(state);
        self.config.hash(&mut state);
    }
}

impl Module for ConvTranspose2d {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        conv_transpose2d(x, &self.weight, self.bias.as_ref(), &self.config)
    }
}

/// Shape and options of a [`ConvTranspose1d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvTranspose1dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub bias: bool,
}

impl ConvTranspose1dConfig {
    fn lifted(&self) -> ConvTranspose2dConfig {
        ConvTranspose2dConfig {
            in_channels: self.in_channels,
            out_channels: self.out_channels,
            kernel: [1, self.kernel],
            stride: [1, self.stride],
            padding: [0, self.padding],
            output_padding: [0, self.output_padding],
            dilation: [1, self.dilation],
            groups: self.groups,
            bias: self.bias,
        }
    }
}

/// Transposed 1-D convolution over `[n, c, l]` with a `[in, out / groups, k]` weight.
#[derive(Debug, Clone)]
pub struct ConvTranspose1d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub config: ConvTranspose1dConfig,
}

impl ConvTranspose1d {
    /// Weights and bias drawn as in [`ConvTranspose2d::new`].
    pub fn new(
        config: &ConvTranspose1dConfig,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<ConvTranspose1d> {
        let inner = ConvTranspose2d::new(&config.lifted(), seed, dtype, device)?;
        Ok(ConvTranspose1d {
            weight: inner.weight.squeeze(2)?,
            bias: inner.bias,
            config: *config,
        })
    }
}

impl Tree for ConvTranspose1d {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
        self.bias.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<ConvTranspose1d> {
        Ok(ConvTranspose1d {
            weight: self.weight.rebuild(leaves)?,
            bias: self.bias.rebuild(leaves)?,
            config: self.config,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "weight"));
        self.bias.names(&join(prefix, "bias"), out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.bias.statics(state);
        self.config.hash(&mut state);
    }
}

impl Module for ConvTranspose1d {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        if x.rank() != 3 {
            return Err(NnError::InvalidInput {
                module: "ConvTranspose1d",
                dims: x.dims().to_vec(),
            });
        }
        let y = conv_transpose2d(
            &x.unsqueeze(2)?,
            &self.weight.unsqueeze(2)?,
            self.bias.as_ref(),
            &self.config.lifted(),
        )?;
        Ok(y.squeeze(2)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::check::{check_device, check_numeric, input, tensor};
    use crate::tree::names;

    fn config(
        stride: usize,
        padding: usize,
        output_padding: usize,
        dilation: usize,
    ) -> ConvTranspose2dConfig {
        ConvTranspose2dConfig {
            in_channels: 4,
            out_channels: 3,
            kernel: [3, 3],
            stride: [stride, stride],
            padding: [padding, padding],
            output_padding: [output_padding, output_padding],
            dilation: [dilation, dilation],
            groups: 1,
            bias: false,
        }
    }

    fn dot(a: &Tensor, b: &Tensor) -> f64 {
        a.mul(b).unwrap().sum_all().unwrap().item::<f64>().unwrap()
    }

    #[test]
    fn transposed_convolution_is_the_adjoint_of_convolution() {
        let cpu = Device::cpu();
        for (size, stride, padding, output_padding, dilation) in [
            (7, 2, 1, 0, 1),
            (8, 2, 1, 1, 1),
            (9, 3, 2, 2, 2),
            (6, 1, 3, 0, 1),
        ] {
            let cfg = config(stride, padding, output_padding, dilation);
            let w = tensor(&input(&[4, 3, 3, 3], 5, -1.0, 1.0), DType::F64, &cpu);
            let x = tensor(&input(&[2, 3, size, size], 6, -1.0, 1.0), DType::F64, &cpu);
            let spec = Conv2dSpec {
                stride: cfg.stride,
                padding: cfg.padding,
                dilation: cfg.dilation,
                groups: 1,
            };
            let forward = functional::conv2d(&x, &w, None, &spec).unwrap();
            let y = tensor(&input(forward.dims(), 7, -1.0, 1.0), DType::F64, &cpu);
            let layer = ConvTranspose2d {
                weight: w.clone(),
                bias: None,
                config: cfg,
            };
            let up = layer.forward(&y).unwrap();
            assert_eq!(up.dims(), x.dims());
            let (lhs, rhs) = (dot(&forward, &y), dot(&x, &up));
            assert!((lhs - rhs).abs() < 1e-9 * (1.0 + lhs.abs()), "{lhs} {rhs}");
        }
        let mut bad = config(2, 0, 2, 1);
        assert!(matches!(
            ConvTranspose2d::new(&bad, 1, DType::F32, &cpu),
            Err(NnError::InvalidConfig { .. })
        ));
        bad = config(1, 0, 0, 1);
        bad.groups = 3;
        assert!(ConvTranspose2d::new(&bad, 1, DType::F32, &cpu).is_err());
        let layer = ConvTranspose2d::new(&config(1, 0, 0, 1), 1, DType::F32, &cpu).unwrap();
        assert_eq!(names(&layer), ["weight"]);
        let wrong = ConvTranspose2d {
            weight: Tensor::zeros(&[4, 3, 2, 2], DType::F32, &cpu).unwrap(),
            ..layer
        };
        let x = Tensor::zeros(&[1, 4, 3, 3], DType::F32, &cpu).unwrap();
        assert!(matches!(
            wrong.forward(&x),
            Err(NnError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn gradients_match_finite_differences() {
        let cfg = ConvTranspose2dConfig {
            out_channels: 4,
            groups: 2,
            bias: true,
            ..config(2, 1, 1, 1)
        };
        let op = |v: &[Tensor]| {
            let layer = ConvTranspose2d {
                weight: v[1].clone(),
                bias: Some(v[2].clone()),
                config: cfg,
            };
            layer.forward(&v[0])
        };
        let inputs = [
            input(&[1, 4, 3, 3], 1, -1.0, 1.0),
            input(&[4, 2, 3, 3], 2, -1.0, 1.0),
            input(&[4], 3, -1.0, 1.0),
        ];
        check_numeric(&op, &inputs, 1e-5);
        check_device(&op, &inputs, DType::F32, 2e-3);
    }
}
