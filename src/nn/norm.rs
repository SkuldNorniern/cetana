use std::sync::{Mutex, MutexGuard, PoisonError};

use numina::DType;

use super::error::{NnError, NnResult};
use super::init::Init;
use super::module::{Module, moved};
use crate::autodiff::{Var, functional, with_no_grad};
use crate::device::Device;
use crate::tensor::Tensor;
use crate::trace::recording;

/// Normalisation over the last axis with learned scale and shift.
#[derive(Debug)]
pub struct LayerNorm {
    gamma: Var,
    beta: Var,
    eps: f64,
}

impl LayerNorm {
    /// Scale one, shift zero.
    pub fn new(dim: usize, eps: f64, dtype: DType, device: &Device) -> NnResult<LayerNorm> {
        let gamma = Init::Ones.tensor(&[dim], dtype, 0, device)?;
        let beta = Init::Zeros.tensor(&[dim], dtype, 0, device)?;
        Ok(LayerNorm {
            gamma: Var::parameter(gamma),
            beta: Var::parameter(beta),
            eps,
        })
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        Ok(functional::layer_norm(
            x,
            &self.gamma,
            &self.beta,
            self.eps,
        )?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("weight".to_string(), self.gamma.clone()),
            ("bias".to_string(), self.beta.clone()),
        ]
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.gamma = moved(&self.gamma, device)?;
        self.beta = moved(&self.beta, device)?;
        Ok(())
    }
}

/// Root-mean-square normalisation over the last axis with a learned scale, computed in the
/// dtype of the input.
#[derive(Debug)]
pub struct RMSNorm {
    gamma: Var,
    eps: f64,
    f32_statistics: bool,
}

impl RMSNorm {
    /// Scale one.
    pub fn new(dim: usize, eps: f64, dtype: DType, device: &Device) -> NnResult<RMSNorm> {
        let gamma = Init::Ones.tensor(&[dim], dtype, 0, device)?;
        Ok(RMSNorm::from_weight(Var::parameter(gamma), eps))
    }

    /// Norm with an existing scale.
    pub fn from_weight(gamma: Var, eps: f64) -> RMSNorm {
        RMSNorm {
            gamma,
            eps,
            f32_statistics: false,
        }
    }

    /// Mixed precision: normalise in `f32` and cast back to the input dtype before the
    /// scale, as Hugging Face Llama models do. Where nothing needs gradients on a device,
    /// one fused kernel applies the scale in `f32` too and rounds once.
    pub fn with_f32_statistics(mut self) -> RMSNorm {
        self.f32_statistics = true;
        self
    }
}

impl Module for RMSNorm {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let fused = self.f32_statistics
            && x.device() != Device::cpu()
            && !x.requires_grad()
            && !self.gamma.requires_grad()
            && !recording();
        if fused {
            return Ok(Var::new(x.value().rms_norm(&self.gamma.value(), self.eps)?));
        }
        let last = x.dims().len().saturating_sub(1);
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
        Ok(normalised.mul(&self.gamma)?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        vec![("weight".to_string(), self.gamma.clone())]
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.gamma = moved(&self.gamma, device)?;
        Ok(())
    }
}

#[derive(Debug)]
struct RunningStats {
    mean: Tensor,
    var: Tensor,
}

/// Per-channel normalisation of `[n, c, ..]` over the batch and spatial axes, with
/// running statistics that evaluation mode uses instead of the batch's own.
#[derive(Debug)]
pub struct BatchNorm2d {
    gamma: Var,
    beta: Var,
    eps: f64,
    momentum: f64,
    running: Mutex<RunningStats>,
    training: bool,
}

impl BatchNorm2d {
    /// Scale one, shift zero, running mean zero and running variance one. Running
    /// statistics move by `momentum` towards each training batch.
    pub fn new(
        channels: usize,
        eps: f64,
        momentum: f64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<BatchNorm2d> {
        let make = |init: Init| init.tensor(&[channels], dtype, 0, device);
        Ok(BatchNorm2d {
            gamma: Var::parameter(make(Init::Ones)?),
            beta: Var::parameter(make(Init::Zeros)?),
            eps,
            momentum,
            running: Mutex::new(RunningStats {
                mean: make(Init::Zeros)?,
                var: make(Init::Ones)?,
            }),
            training: true,
        })
    }

    /// Running mean per channel.
    pub fn running_mean(&self) -> Tensor {
        self.stats().mean.clone()
    }

    /// Running variance per channel.
    pub fn running_var(&self) -> Tensor {
        self.stats().var.clone()
    }

    fn stats(&self) -> MutexGuard<'_, RunningStats> {
        self.running.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Module for BatchNorm2d {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        if !self.training {
            let stats = self.stats();
            return Ok(functional::batch_norm_eval(
                x,
                &self.gamma,
                &self.beta,
                &stats.mean,
                &stats.var,
                self.eps,
            )?);
        }
        let batch = functional::batch_norm_train(x, &self.gamma, &self.beta, self.eps)?;
        let keep = 1.0 - self.momentum;
        let mut stats = self.stats();
        let (mean, var) = with_no_grad(|| -> NnResult<(Tensor, Tensor)> {
            let mean = stats
                .mean
                .mul_scalar(keep)?
                .add(&batch.mean.mul_scalar(self.momentum)?)?;
            let var = stats
                .var
                .mul_scalar(keep)?
                .add(&batch.var.mul_scalar(self.momentum)?)?;
            Ok((mean, var))
        })?;
        *stats = RunningStats { mean, var };
        Ok(batch.output)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("weight".to_string(), self.gamma.clone()),
            ("bias".to_string(), self.beta.clone()),
        ]
    }

    fn buffers(&self) -> Vec<(String, Tensor)> {
        let stats = self.stats();
        vec![
            ("running_mean".to_string(), stats.mean.clone()),
            ("running_var".to_string(), stats.var.clone()),
        ]
    }

    fn set_buffer(&self, name: &str, value: Tensor) -> NnResult<()> {
        let mut stats = self.stats();
        match name {
            "running_mean" => stats.mean = value,
            "running_var" => stats.var = value,
            _ => {
                return Err(NnError::UnexpectedParameter {
                    name: name.to_string(),
                });
            }
        }
        Ok(())
    }

    fn train(&mut self, training: bool) {
        self.training = training;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.gamma = moved(&self.gamma, device)?;
        self.beta = moved(&self.beta, device)?;
        let stats = self.stats();
        let moved = RunningStats {
            mean: stats.mean.to(device)?,
            var: stats.var.to(device)?,
        };
        drop(stats);
        *self.stats() = moved;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::gpu_device;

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
                let norm = RMSNorm::from_weight(Var::new(make(&scale, &[n], device)), 1e-6)
                    .with_f32_statistics();
                let y = norm
                    .forward(&Var::new(make(&data, &[3, n], device)))
                    .unwrap();
                let y = y.value().to(&cpu).unwrap().to_dtype(DType::F32).unwrap();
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

    fn batch(device: &Device) -> Var {
        let data: Vec<f32> = (0..2 * 2 * 3 * 3)
            .map(|i| ((i * 5) % 11) as f32 - 4.0 + (i % 2) as f32 * 3.0)
            .collect();
        Var::new(Tensor::from_vec(data, &[2, 2, 3, 3], device).unwrap())
    }

    fn run(device: &Device) {
        let mut layer = BatchNorm2d::new(2, 1e-5, 0.1, DType::F32, &Device::cpu()).unwrap();
        layer.to(device).unwrap();
        let x = batch(device);
        let y = layer
            .forward(&x)
            .unwrap()
            .value()
            .to(&Device::cpu())
            .unwrap();
        let values = y.to_vec::<f32>().unwrap();
        for c in 0..2 {
            let channel: Vec<f32> = (0..2)
                .flat_map(|n| values[(n * 2 + c) * 9..(n * 2 + c + 1) * 9].to_vec())
                .collect();
            let mean = channel.iter().sum::<f32>() / 18.0;
            let var = channel.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 18.0;
            assert!(mean.abs() < 1e-5 && (var - 1.0).abs() < 1e-3);
        }
        let batch_mean = x
            .value()
            .mean(&[0, 2, 3], false)
            .unwrap()
            .to(&Device::cpu())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let running = layer
            .running_mean()
            .to(&Device::cpu())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        for (r, b) in running.iter().zip(&batch_mean) {
            assert!((r - 0.1 * b).abs() < 1e-5);
        }
        let var_before = layer
            .running_var()
            .to(&Device::cpu())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(var_before.iter().all(|&v| v != 1.0));
        layer.train(false);
        assert!(!layer.is_training());
        let eval = layer
            .forward(&x)
            .unwrap()
            .value()
            .to(&Device::cpu())
            .unwrap();
        let var_after = layer
            .running_var()
            .to(&Device::cpu())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(var_before, var_after);
        let (rm, rv) = (running, var_after);
        let input = x
            .value()
            .to(&Device::cpu())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        for (i, got) in eval.to_vec::<f32>().unwrap().iter().enumerate() {
            let c = (i / 9) % 2;
            let want = (input[i] - rm[c]) / (rv[c] + 1e-5).sqrt();
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }
    }

    fn trained(seed: f32, device: &Device) -> BatchNorm2d {
        let mut layer = BatchNorm2d::new(2, 1e-5, 0.1, DType::F32, &Device::cpu()).unwrap();
        layer.to(device).unwrap();
        for step in 0..3 {
            let data: Vec<f32> = (0..36)
                .map(|i| ((i * 7) % 13) as f32 * seed + step as f32)
                .collect();
            let x = Var::new(Tensor::from_vec(data, &[2, 2, 3, 3], device).unwrap());
            layer.forward(&x).unwrap();
        }
        layer.train(false);
        layer
    }

    fn eval_output(layer: &BatchNorm2d, device: &Device) -> Vec<f32> {
        layer
            .forward(&batch(device))
            .unwrap()
            .value()
            .to(&Device::cpu())
            .unwrap()
            .to_vec()
            .unwrap()
    }

    fn check_state_round_trip(device: &Device) {
        let source = trained(0.5, device);
        let mut target = trained(2.0, device);
        target.train(false);
        assert_ne!(eval_output(&source, device), eval_output(&target, device));
        let state = source.state_dict();
        assert!(state.contains_key("running_mean") && state.contains_key("running_var"));
        assert!(
            source
                .parameters()
                .iter()
                .all(|(name, _)| !name.starts_with("running"))
        );
        target.load_state_dict(&state).unwrap();
        assert_eq!(eval_output(&source, device), eval_output(&target, device));

        let before = eval_output(&target, device);
        let mut missing = state.clone();
        missing.remove("running_var");
        assert!(matches!(
            target.load_state_dict(&missing),
            Err(NnError::MissingParameter { .. })
        ));
        let mut bad = state;
        bad.insert(
            "running_mean".to_string(),
            Tensor::zeros(&[3], DType::F32, device).unwrap(),
        );
        assert!(matches!(
            target.load_state_dict(&bad),
            Err(NnError::ShapeMismatch { .. })
        ));
        assert_eq!(eval_output(&target, device), before);
    }

    #[test]
    fn buffers_travel_with_state_dict() {
        check_state_round_trip(&Device::cpu());
        if let Some(gpu) = gpu_device() {
            check_state_round_trip(&gpu);
        }
    }

    #[test]
    fn running_statistics_follow_training_and_drive_evaluation() {
        run(&Device::cpu());
        if let Some(gpu) = gpu_device() {
            run(&gpu);
        }
    }
}
