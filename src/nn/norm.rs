use numina::DType;

use super::error::NnResult;
use super::functional;
use super::init::Init;
use super::module::Module;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeResult, join};

/// Normalisation over the last axis with learned scale and shift.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl LayerNorm {
    /// Scale one, shift zero.
    pub fn new(dim: usize, eps: f64, dtype: DType, device: &Device) -> NnResult<LayerNorm> {
        Ok(LayerNorm {
            weight: Init::Ones.tensor(&[dim], dtype, 0, device)?,
            bias: Init::Zeros.tensor(&[dim], dtype, 0, device)?,
            eps,
        })
    }
}

impl Tree for LayerNorm {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
        out.push(self.bias.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<LayerNorm> {
        Ok(LayerNorm {
            weight: self.weight.rebuild(leaves)?,
            bias: self.bias.rebuild(leaves)?,
            eps: self.eps,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "weight"));
        out.push(join(prefix, "bias"));
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        functional::layer_norm(x, &self.weight, &self.bias, self.eps)
    }
}

/// Root-mean-square normalisation over the last axis with a learned scale, computed in the
/// dtype of the input.
#[derive(Debug, Clone)]
pub struct RMSNorm {
    pub weight: Tensor,
    pub eps: f64,
    /// Mixed precision: normalise in `f32` and cast back to the input dtype before the
    /// scale, as Hugging Face Llama models do. Outside a gradient on a device one fused
    /// kernel applies the scale in `f32` too and rounds once.
    pub f32_statistics: bool,
}

impl RMSNorm {
    /// Scale one.
    pub fn new(dim: usize, eps: f64, dtype: DType, device: &Device) -> NnResult<RMSNorm> {
        Ok(RMSNorm {
            weight: Init::Ones.tensor(&[dim], dtype, 0, device)?,
            eps,
            f32_statistics: false,
        })
    }
}

impl Tree for RMSNorm {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<RMSNorm> {
        Ok(RMSNorm {
            weight: self.weight.rebuild(leaves)?,
            eps: self.eps,
            f32_statistics: self.f32_statistics,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "weight"));
    }
}

impl Module for RMSNorm {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        if self.f32_statistics && x.device() != Device::cpu() {
            return Ok(x.rms_norm(&self.weight, self.eps)?);
        }
        let last = x.rank().saturating_sub(1);
        let dtype = x.dtype();
        let wide = self.f32_statistics && dtype != DType::F32;
        let x = if wide { &x.to_dtype(DType::F32)? } else { x };
        let mean_square = x.mul(x)?.mean(&[last], true)?;
        let scale = mean_square.add_scalar(self.eps)?.rsqrt()?;
        let normalised = x.mul(&scale)?;
        let normalised = if wide {
            normalised.to_dtype(dtype)?
        } else {
            normalised
        };
        Ok(normalised.mul(&self.weight)?)
    }
}

/// Normalisation of each channel of each row of `[n, c, ..]` over the trailing axes, with
/// an optional learned per-channel scale and shift. Keeps no running statistics, so
/// training and evaluation compute the same thing.
#[derive(Debug, Clone)]
pub struct InstanceNorm {
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub eps: f64,
}

/// [`InstanceNorm`] of `[n, c, l]`.
pub type InstanceNorm1d = InstanceNorm;

/// [`InstanceNorm`] of `[n, c, h, w]`.
pub type InstanceNorm2d = InstanceNorm;

impl InstanceNorm {
    /// With `affine`, scale one and shift zero; otherwise no parameters.
    pub fn new(
        channels: usize,
        eps: f64,
        affine: bool,
        dtype: DType,
        device: &Device,
    ) -> NnResult<InstanceNorm> {
        let make = |init: Init| {
            affine
                .then(|| init.tensor(&[channels], dtype, 0, device))
                .transpose()
        };
        Ok(InstanceNorm {
            weight: make(Init::Ones)?,
            bias: make(Init::Zeros)?,
            eps,
        })
    }
}

impl Tree for InstanceNorm {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.weight.leaves(out);
        self.bias.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<InstanceNorm> {
        Ok(InstanceNorm {
            weight: self.weight.rebuild(leaves)?,
            bias: self.bias.rebuild(leaves)?,
            eps: self.eps,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.weight.names(&join(prefix, "weight"), out);
        self.bias.names(&join(prefix, "bias"), out);
    }
}

impl Module for InstanceNorm {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        functional::instance_norm(x, self.weight.as_ref(), self.bias.as_ref(), self.eps)
    }
}

/// [`BatchNorm2d`] under the name for `[n, c]` and `[n, c, l]` inputs; the statistics
/// run over every axis but the channels for any rank.
pub type BatchNorm1d = BatchNorm2d;

/// Per-channel normalisation of `[n, c, ..]` over the batch and spatial axes, with
/// running statistics that evaluation uses instead of the batch's own. The running
/// statistics are leaves like the scale and shift; keep them out of the optimizer.
#[derive(Debug, Clone)]
pub struct BatchNorm2d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub eps: f64,
    /// How far the running statistics move towards each training batch.
    pub momentum: f64,
}

impl BatchNorm2d {
    /// Scale one, shift zero, running mean zero and running variance one.
    pub fn new(
        channels: usize,
        eps: f64,
        momentum: f64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<BatchNorm2d> {
        let make = |init: Init| init.tensor(&[channels], dtype, 0, device);
        Ok(BatchNorm2d {
            weight: make(Init::Ones)?,
            bias: make(Init::Zeros)?,
            running_mean: make(Init::Zeros)?,
            running_var: make(Init::Ones)?,
            eps,
            momentum,
        })
    }

    /// Normalise `x`. In training the batch's own statistics normalise it and the layer
    /// comes back with its running statistics moved towards them; in evaluation the
    /// running statistics normalise it and the layer comes back unchanged.
    pub fn forward(&self, x: &Tensor, train: bool) -> NnResult<(Tensor, BatchNorm2d)> {
        if !train {
            let y = functional::batch_norm_eval(
                x,
                &self.weight,
                &self.bias,
                &self.running_mean,
                &self.running_var,
                self.eps,
            )?;
            return Ok((y, self.clone()));
        }
        let batch = functional::batch_norm_train(x, &self.weight, &self.bias, self.eps)?;
        let keep = 1.0 - self.momentum;
        let moved = |running: &Tensor, seen: &Tensor| -> NnResult<Tensor> {
            Ok(running
                .mul_scalar(keep)?
                .add(&seen.mul_scalar(self.momentum)?)?)
        };
        let next = BatchNorm2d {
            running_mean: moved(&self.running_mean, &batch.mean)?,
            running_var: moved(&self.running_var, &batch.var)?,
            ..self.clone()
        };
        Ok((batch.output, next))
    }
}

impl Tree for BatchNorm2d {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
        out.push(self.bias.clone());
        out.push(self.running_mean.clone());
        out.push(self.running_var.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<BatchNorm2d> {
        Ok(BatchNorm2d {
            weight: self.weight.rebuild(leaves)?,
            bias: self.bias.rebuild(leaves)?,
            running_mean: self.running_mean.rebuild(leaves)?,
            running_var: self.running_var.rebuild(leaves)?,
            eps: self.eps,
            momentum: self.momentum,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for name in ["weight", "bias", "running_mean", "running_var"] {
            out.push(join(prefix, name));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::check::{check_device, check_numeric, input};
    use crate::nn::gpu_device;
    use crate::tree::names;

    #[test]
    fn fused_device_rms_norm_matches_the_host() {
        let Some(gpu) = gpu_device() else { return };
        let cpu = Device::cpu();
        let n = 600;
        let data: Vec<f32> = (0..3 * n).map(|i| (i as f32 * 0.71).sin() * 3.0).collect();
        let scale: Vec<f32> = (0..n).map(|i| 0.5 + (i as f32 * 0.13).cos()).collect();
        for dtype in [DType::F32, DType::BF16] {
            let make = |v: &[f32], dims: &[usize], device: &Device| {
                let t = Tensor::from_vec(v.to_vec(), dims, &Device::cpu()).unwrap();
                t.to_dtype(dtype).unwrap().to(device).unwrap()
            };
            let run = |device: &Device| {
                let norm = RMSNorm {
                    weight: make(&scale, &[n], device),
                    eps: 1e-6,
                    f32_statistics: true,
                };
                let y = norm.forward(&make(&data, &[3, n], device)).unwrap();
                let y = y.to(&cpu).unwrap().to_dtype(DType::F32).unwrap();
                y.to_vec::<f32>().unwrap()
            };
            let (want, got) = (run(&cpu), run(&gpu));
            let tol = if dtype == DType::BF16 { 1e-2 } else { 1e-5 };
            assert!(
                want.iter()
                    .zip(&got)
                    .all(|(w, g)| (w - g).abs() <= tol * (1.0 + w.abs())),
                "{dtype:?}"
            );
        }
    }

    fn batch(device: &Device) -> Tensor {
        let data: Vec<f32> = (0..2 * 2 * 3 * 3)
            .map(|i| ((i * 5) % 11) as f32 - 4.0 + (i % 2) as f32 * 3.0)
            .collect();
        Tensor::from_vec(data, &[2, 2, 3, 3], device).unwrap()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap()
    }

    fn run(device: &Device) {
        let layer = BatchNorm2d::new(2, 1e-5, 0.1, DType::F32, device).unwrap();
        let x = batch(device);
        let (y, layer) = layer.forward(&x, true).unwrap();
        let values = host(&y);
        for c in 0..2 {
            let channel: Vec<f32> = (0..2)
                .flat_map(|n| values[(n * 2 + c) * 9..(n * 2 + c + 1) * 9].to_vec())
                .collect();
            let mean = channel.iter().sum::<f32>() / 18.0;
            let var = channel.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 18.0;
            assert!(mean.abs() < 1e-5 && (var - 1.0).abs() < 1e-3);
        }
        let batch_mean = host(&x.mean(&[0, 2, 3], false).unwrap());
        let running = host(&layer.running_mean);
        for (r, b) in running.iter().zip(&batch_mean) {
            assert!((r - 0.1 * b).abs() < 1e-5);
        }
        let var_before = host(&layer.running_var);
        assert!(var_before.iter().all(|&v| v != 1.0));
        let (eval, after) = layer.forward(&x, false).unwrap();
        assert_eq!(var_before, host(&after.running_var));
        let (rm, rv) = (running, var_before);
        let input = host(&x);
        for (i, got) in host(&eval).iter().enumerate() {
            let c = (i / 9) % 2;
            let want = (input[i] - rm[c]) / (rv[c] + 1e-5).sqrt();
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }
    }

    #[test]
    fn instance_norm_matches_finite_differences_and_device() {
        for dims in [&[2usize, 3, 4][..], &[2, 3, 2, 3]] {
            let inputs = [
                input(dims, 1, -1.0, 1.0),
                input(&[3], 2, 0.5, 1.5),
                input(&[3], 3, -0.5, 0.5),
            ];
            let affine =
                |v: &[Tensor]| functional::instance_norm(&v[0], Some(&v[1]), Some(&v[2]), 1e-5);
            check_numeric(&affine, &inputs, 1e-5);
            check_device(&affine, &inputs, DType::F32, 2e-3);
            let plain = |v: &[Tensor]| functional::instance_norm(&v[0], None, None, 1e-5);
            check_numeric(&plain, &inputs[..1], 1e-5);
        }
        let x = Tensor::from_slice(&[1.0f32, 3.0, 10.0, 14.0], &[1, 2, 2], &Device::cpu()).unwrap();
        let layer = InstanceNorm1d::new(2, 0.0, false, DType::F32, &Device::cpu()).unwrap();
        assert_eq!(host(&layer.forward(&x).unwrap()), [-1.0, 1.0, -1.0, 1.0]);
        assert!(names(&layer).is_empty());
    }

    #[test]
    fn batch_norm_1d_moves_running_statistics_on_flat_rows() {
        let cpu = Device::cpu();
        let layer = BatchNorm1d::new(2, 0.0, 0.5, DType::F32, &cpu).unwrap();
        let x = Tensor::from_slice(&[1.0f32, 3.0, 10.0, 14.0], &[2, 2], &cpu).unwrap();
        let (y, next) = layer.forward(&x, true).unwrap();
        assert_eq!(host(&y), [-1.0, -1.0, 1.0, 1.0]);
        assert_eq!(host(&next.running_mean), [2.75, 4.25]);
        assert_eq!(host(&next.running_var), [20.75, 30.75]);
    }

    #[test]
    fn running_statistics_follow_training_and_drive_evaluation() {
        run(&Device::cpu());
        if let Some(gpu) = gpu_device() {
            run(&gpu);
        }
    }
}
