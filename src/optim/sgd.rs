use std::collections::BTreeMap;

use numina::DType;

use super::Optimizer;
use super::error::{OptimResult, reject_row_grads, require};
use super::group::{Hyper, ParamGroup, flatten};
use crate::autodiff::Var;
use crate::tensor::{SgdUpdate, Tensor};

/// Hyperparameters for [`Sgd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgdConfig {
    pub lr: f64,
    pub momentum: f64,
    pub nesterov: bool,
    /// L2 penalty added to the gradient.
    pub weight_decay: f64,
}

impl Default for SgdConfig {
    fn default() -> Self {
        SgdConfig {
            lr: 1e-2,
            momentum: 0.0,
            nesterov: false,
            weight_decay: 0.0,
        }
    }
}

mod state;

/// Stochastic gradient descent with optional momentum, Nesterov and L2 decay.
#[derive(Debug)]
pub struct Sgd {
    params: Vec<Var>,
    hyper: Vec<Hyper>,
    config: SgdConfig,
    buffers: Vec<Option<Tensor>>,
}

impl Sgd {
    /// Validates the configuration.
    pub fn new(params: Vec<Var>, config: SgdConfig) -> OptimResult<Sgd> {
        let hyper = Hyper::uniform(config.weight_decay, params.len());
        Sgd::build(params, hyper, config)
    }

    /// Like `new` with the weight decay of each group in place of `config.weight_decay`
    /// and the learning rate scaled by each group's `lr_scale`.
    pub fn with_groups(groups: Vec<ParamGroup>, config: SgdConfig) -> OptimResult<Sgd> {
        let (params, hyper) = flatten(groups)?;
        Sgd::build(params, hyper, config)
    }

    fn build(params: Vec<Var>, hyper: Vec<Hyper>, config: SgdConfig) -> OptimResult<Sgd> {
        require(config.lr >= 0.0 && config.lr.is_finite(), "lr", config.lr)?;
        require(config.momentum >= 0.0, "momentum", config.momentum)?;
        require(
            !config.nesterov || config.momentum > 0.0,
            "momentum (nesterov needs it positive)",
            config.momentum,
        )?;
        require(
            config.weight_decay >= 0.0,
            "weight_decay",
            config.weight_decay,
        )?;
        let buffers = vec![None; params.len()];
        Ok(Sgd {
            params,
            hyper,
            config,
            buffers,
        })
    }

    fn update(&mut self, index: usize, w: &Tensor, grad: &Tensor) -> OptimResult<Tensor> {
        let config = self.config;
        let mut g = grad.clone();
        let decay = self.hyper[index].decay;
        if decay != 0.0 {
            g = g.add(&w.mul_scalar(decay)?)?;
        }
        if config.momentum != 0.0 {
            let buffer = match &self.buffers[index] {
                Some(previous) => previous.mul_scalar(config.momentum)?.add(&g)?,
                None => g.clone(),
            };
            self.buffers[index] = Some(buffer.clone());
            g = if config.nesterov {
                g.add(&buffer.mul_scalar(config.momentum)?)?
            } else {
                buffer
            };
        }
        Ok(w.sub(&g.mul_scalar(config.lr * self.hyper[index].lr_scale)?)?)
    }
}

impl Sgd {
    fn update_in_place(&mut self, index: usize, w: &Tensor, grad: &Tensor) -> OptimResult<()> {
        let config = self.config;
        let first = self.buffers[index].is_none();
        let buffer = match self.buffers[index].take() {
            Some(buffer) => buffer,
            None => Tensor::zeros(w.dims(), DType::F32, &w.device())?,
        };
        let update = SgdUpdate {
            lr: config.lr * self.hyper[index].lr_scale,
            momentum: config.momentum,
            nesterov: config.nesterov,
            weight_decay: self.hyper[index].decay,
            first,
        };
        let result = w.sgd_update_(grad, &buffer, &update);
        if result.is_ok() || !first {
            self.buffers[index] = Some(buffer);
        }
        Ok(result?)
    }
}

impl Optimizer for Sgd {
    fn step(&mut self) -> OptimResult<()> {
        reject_row_grads(&self.params)?;
        for index in 0..self.params.len() {
            let param = self.params[index].clone();
            let Some(grad) = param.grad() else { continue };
            let w = param.value();
            if self.config.momentum != 0.0
                && w.updates_in_place()
                && grad.device() == w.device()
                && grad.dims() == w.dims()
            {
                self.update_in_place(index, &w, &grad)?;
                continue;
            }
            let next = self.update(index, &w.to_dtype(DType::F32)?, &grad.to_dtype(DType::F32)?)?;
            param.set_value(next.to_dtype(w.dtype())?)?;
        }
        Ok(())
    }

    fn step_unless_inf(&mut self, found_inf: &Tensor) -> OptimResult<()> {
        if found_inf.item::<f32>()? != 0.0 {
            return Ok(());
        }
        self.step()
    }

    fn zero_grad(&self) {
        self.params.iter().for_each(Var::zero_grad);
    }

    fn lr(&self) -> f64 {
        self.config.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.config.lr = lr;
    }

    fn state_dict(&self, names: &[String]) -> OptimResult<BTreeMap<String, Tensor>> {
        Sgd::state_dict(self, names)
    }

    fn load_state_dict(
        &mut self,
        names: &[String],
        state: &BTreeMap<String, Tensor>,
    ) -> OptimResult<()> {
        Sgd::load_state_dict(self, names, state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::nn::gpu_device;

    fn param(values: &[f32], grad: &[f32], dtype: DType) -> Var {
        let cpu = Device::cpu();
        let n = values.len();
        let w = Tensor::from_slice(values, &[n], &cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let var = Var::parameter(w);
        let g = Tensor::from_slice(grad, &[n], &cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        var.set_grad(Some(g));
        var
    }

    fn read(var: &Var) -> Vec<f32> {
        let value = var.value().to_dtype(DType::F32).unwrap();
        value.to_vec::<f32>().unwrap()
    }

    fn close(got: &[f32], want: &[f32], tol: f32) {
        assert!(
            got.iter().zip(want).all(|(a, b)| (a - b).abs() <= tol),
            "{got:?} vs {want:?}"
        );
    }

    #[test]
    fn momentum_with_weight_decay_follows_hand_formula() {
        let w = param(&[1.0, 2.0], &[0.5, -1.0], DType::F32);
        let config = SgdConfig {
            lr: 0.1,
            momentum: 0.9,
            weight_decay: 0.1,
            ..SgdConfig::default()
        };
        let mut sgd = Sgd::new(vec![w.clone()], config).unwrap();
        sgd.step().unwrap();
        close(&read(&w), &[0.94, 2.08], 1e-6);
        sgd.step().unwrap();
        close(&read(&w), &[0.8266, 2.2312], 1e-5);
    }

    #[test]
    fn groups_decay_separately_and_state_travels_through_the_trait() {
        let decayed = param(&[1.0, 2.0], &[0.5, -1.0], DType::F32);
        let plain = param(&[1.0, 2.0], &[0.5, -1.0], DType::F32);
        let slow = param(&[1.0, 2.0], &[0.5, -1.0], DType::F32);
        let config = SgdConfig {
            lr: 0.1,
            momentum: 0.9,
            ..SgdConfig::default()
        };
        let groups = vec![
            ParamGroup::new(vec![decayed.clone()], 0.1),
            ParamGroup::new(vec![plain.clone()], 0.0),
            ParamGroup::new(vec![slow.clone()], 0.0).with_lr_scale(0.5),
        ];
        let mut sgd = Sgd::with_groups(groups, config).unwrap();
        sgd.step().unwrap();
        close(&read(&decayed), &[0.94, 2.08], 1e-6);
        close(&read(&plain), &[0.95, 2.1], 1e-6);
        close(&read(&slow), &[0.975, 2.05], 1e-6);
        let names = ["a", "b", "c"].map(str::to_string);
        let optimizer: &mut dyn Optimizer = &mut sgd;
        let state = optimizer.state_dict(&names).unwrap();
        assert_eq!(state.len(), 3);
        optimizer.load_state_dict(&names, &state).unwrap();
    }

    #[test]
    fn nesterov_and_bf16_keep_dtype() {
        let w = param(&[1.0, 2.0], &[0.5, -1.0], DType::F32);
        let config = SgdConfig {
            lr: 0.1,
            momentum: 0.9,
            nesterov: true,
            ..SgdConfig::default()
        };
        let mut sgd = Sgd::new(vec![w.clone()], config).unwrap();
        sgd.step().unwrap();
        close(&read(&w), &[0.905, 2.19], 1e-6);

        let half = param(&[1.0, 2.0], &[0.5, -1.0], DType::BF16);
        let mut sgd = Sgd::new(vec![half.clone()], SgdConfig::default()).unwrap();
        sgd.step().unwrap();
        assert_eq!(half.dtype(), DType::BF16);
        close(&read(&half), &[0.995, 2.01], 1e-2);
    }

    #[test]
    fn rejects_bad_hyperparameters() {
        let bad = SgdConfig {
            nesterov: true,
            ..SgdConfig::default()
        };
        assert!(Sgd::new(Vec::new(), bad).is_err());
        let bad = SgdConfig {
            lr: f64::NAN,
            ..SgdConfig::default()
        };
        assert!(Sgd::new(Vec::new(), bad).is_err());
    }

    #[test]
    fn skips_parameters_without_grad_and_zeroes() {
        let w = param(&[1.0], &[1.0], DType::F32);
        let idle = Var::parameter(Tensor::ones(&[1], DType::F32, &Device::cpu()).unwrap());
        let mut sgd = Sgd::new(vec![w.clone(), idle.clone()], SgdConfig::default()).unwrap();
        sgd.step().unwrap();
        assert_eq!(read(&idle), vec![1.0]);
        sgd.zero_grad();
        assert!(w.grad().is_none());
    }

    #[test]
    fn fused_update_matches_cpu_reference() {
        let Some(gpu) = gpu_device() else {
            return;
        };
        let values: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        for dtype in [DType::F32, DType::BF16] {
            for nesterov in [false, true] {
                let config = SgdConfig {
                    lr: 0.05,
                    momentum: 0.9,
                    nesterov,
                    weight_decay: 0.1,
                };
                let make = |device: &Device| {
                    let w = Tensor::from_slice(&values, &[37], &Device::cpu())
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap()
                        .to(device)
                        .unwrap();
                    let var = Var::parameter(w);
                    (var.clone(), Sgd::new(vec![var], config).unwrap())
                };
                let (on_cpu, mut cpu_sgd) = make(&Device::cpu());
                let (on_gpu, mut gpu_sgd) = make(&gpu);
                for step in 0..6 {
                    let g: Vec<f32> = (0..37)
                        .map(|i| ((i + step) as f32 * 0.91).cos() * 0.5)
                        .collect();
                    for (var, device) in [(&on_cpu, Device::cpu()), (&on_gpu, gpu.clone())] {
                        let grad = Tensor::from_slice(&g, &[37], &Device::cpu())
                            .unwrap()
                            .to_dtype(dtype)
                            .unwrap()
                            .to(&device)
                            .unwrap();
                        var.set_grad(Some(grad));
                    }
                    cpu_sgd.step().unwrap();
                    gpu_sgd.step().unwrap();
                }
                let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
                close(&read(&on_gpu), &read(&on_cpu), tol);
            }
        }
    }
}
