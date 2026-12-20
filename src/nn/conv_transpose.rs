use numina::DType;

use super::error::{NnError, NnResult};
use super::init::Init;
use super::module::{Module, moved};
use crate::autodiff::{Var, functional};
use crate::device::Device;
use crate::tensor::{Conv2dSpec, PadMode, Tensor};

/// Shape and options of a [`ConvTranspose2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

fn dilate_axis(x: &Var, axis: usize, stride: usize) -> NnResult<Var> {
    if stride == 1 {
        return Ok(x.clone());
    }
    let dims = x.dims();
    let len = dims[axis];
    let mut zero_dims = dims.clone();
    zero_dims.insert(axis + 1, stride - 1);
    let mut one_dims = dims.clone();
    one_dims.insert(axis + 1, 1);
    let zeros = Var::new(Tensor::zeros(&zero_dims, x.dtype(), &x.device())?);
    let spread = Var::cat(&[x.reshape(&one_dims)?, zeros], axis + 1)?;
    let mut merged = dims;
    merged[axis] = len * stride;
    Ok(spread
        .reshape(&merged)?
        .narrow(axis, 0, (len - 1) * stride + 1)?)
}

fn conv_transpose2d(
    x: &Var,
    weight: &Var,
    bias: Option<&Var>,
    config: &ConvTranspose2dConfig,
) -> NnResult<Var> {
    let dims = x.dims();
    if dims.len() != 4 || dims[1] != config.in_channels {
        return Err(NnError::InvalidInput {
            module: "ConvTranspose2d",
            dims,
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
    Ok(functional::conv2d(&spread, &kernel, bias, &spec)?)
}

/// Transposed 2-D convolution over `[n, c, h, w]` with a `[in, out / groups, kh, kw]`
/// weight: the gradient of [`Conv2d`](super::Conv2d) with respect to its input.
#[derive(Debug)]
pub struct ConvTranspose2d {
    weight: Var,
    bias: Option<Var>,
    config: ConvTranspose2dConfig,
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
        let weight = Var::parameter(init.tensor(&shape, dtype, seed, device)?);
        let bias = if config.bias {
            let value = init.tensor(&[config.out_channels], dtype, seed.wrapping_add(1), device)?;
            Some(Var::parameter(value))
        } else {
            None
        };
        Ok(ConvTranspose2d {
            weight,
            bias,
            config: *config,
        })
    }

    /// Build from existing parameters; the weight must be shaped as in the config.
    pub fn from_parts(
        weight: Var,
        bias: Option<Var>,
        config: &ConvTranspose2dConfig,
    ) -> NnResult<ConvTranspose2d> {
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
                got: weight.dims(),
            });
        }
        Ok(ConvTranspose2d {
            weight,
            bias,
            config: *config,
        })
    }

    /// The `[in, out / groups, kh, kw]` weight.
    pub fn weight(&self) -> &Var {
        &self.weight
    }
}

impl Module for ConvTranspose2d {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        conv_transpose2d(x, &self.weight, self.bias.as_ref(), &self.config)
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

/// Shape and options of a [`ConvTranspose1d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
#[derive(Debug)]
pub struct ConvTranspose1d {
    weight: Var,
    bias: Option<Var>,
    lifted: ConvTranspose2dConfig,
}

impl ConvTranspose1d {
    /// Weights and bias drawn as in [`ConvTranspose2d::new`].
    pub fn new(
        config: &ConvTranspose1dConfig,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<ConvTranspose1d> {
        let lifted = config.lifted();
        let inner = ConvTranspose2d::new(&lifted, seed, dtype, device)?;
        let weight = Var::parameter(inner.weight.value().squeeze(2)?);
        Ok(ConvTranspose1d {
            weight,
            bias: inner.bias,
            lifted,
        })
    }
}

impl Module for ConvTranspose1d {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let dims = x.dims();
        if dims.len() != 3 {
            return Err(NnError::InvalidInput {
                module: "ConvTranspose1d",
                dims,
            });
        }
        let y = conv_transpose2d(
            &x.unsqueeze(2)?,
            &self.weight.unsqueeze(2)?,
            self.bias.as_ref(),
            &self.lifted,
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
    use crate::autodiff::check::{check_device, check_numeric, input, tensor};
    use crate::nn::autodiff_result;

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

    fn dot(a: &Var, b: &Var) -> f64 {
        let product = a.mul(b).unwrap().sum_all().unwrap().value();
        product.item::<f64>().unwrap()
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
            let w = Var::new(tensor(
                &input(&[4, 3, 3, 3], 5, -1.0, 1.0),
                DType::F64,
                &cpu,
            ));
            let x = Var::new(tensor(
                &input(&[2, 3, size, size], 6, -1.0, 1.0),
                DType::F64,
                &cpu,
            ));
            let spec = Conv2dSpec {
                stride: cfg.stride,
                padding: cfg.padding,
                dilation: cfg.dilation,
                groups: 1,
            };
            let y_dims = functional::conv2d(&x, &w, None, &spec).unwrap().dims();
            let y = Var::new(tensor(&input(&y_dims, 7, -1.0, 1.0), DType::F64, &cpu));
            let layer = ConvTranspose2d::from_parts(w.clone(), None, &cfg).unwrap();
            let up = layer.forward(&y).unwrap();
            assert_eq!(up.dims(), x.dims());
            let forward = functional::conv2d(&x, &w, None, &spec).unwrap();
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
    }

    #[test]
    fn gradients_match_finite_differences() {
        let cfg = ConvTranspose2dConfig {
            out_channels: 4,
            groups: 2,
            bias: true,
            ..config(2, 1, 1, 1)
        };
        let op = |v: &[Var]| {
            let layer =
                ConvTranspose2d::from_parts(v[1].clone(), Some(v[2].clone()), &cfg).unwrap();
            autodiff_result(layer.forward(&v[0]))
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
