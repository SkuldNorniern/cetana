use std::collections::BTreeMap;

use numina::DType;

use super::Optimizer;
use super::error::{OptimResult, require};
use super::group::{Hyper, ParamGroup, flatten};
use crate::autodiff::Var;
use crate::tensor::{AdamTensors, AdamUpdate, Tensor, adam_update_many};

/// Hyperparameters for [`Adam`] and [`AdamW`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    /// L2 penalty for [`Adam`]; decoupled decay for [`AdamW`].
    pub weight_decay: f64,
}

impl Default for AdamConfig {
    fn default() -> Self {
        AdamConfig {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }
}

mod state;

#[derive(Debug)]
struct Moments {
    m: Tensor,
    v: Tensor,
    steps: i32,
}

#[derive(Debug)]
struct AdamCore {
    params: Vec<Var>,
    hyper: Vec<Hyper>,
    config: AdamConfig,
    decoupled: bool,
    state: Vec<Option<Moments>>,
}

impl AdamCore {
    fn new(params: Vec<Var>, config: AdamConfig, decoupled: bool) -> OptimResult<AdamCore> {
        let hyper = Hyper::uniform(config.weight_decay, params.len());
        AdamCore::build(params, hyper, config, decoupled)
    }

    fn grouped(
        groups: Vec<ParamGroup>,
        config: AdamConfig,
        decoupled: bool,
    ) -> OptimResult<AdamCore> {
        let (params, hyper) = flatten(groups)?;
        AdamCore::build(params, hyper, config, decoupled)
    }

    fn build(
        params: Vec<Var>,
        hyper: Vec<Hyper>,
        config: AdamConfig,
        decoupled: bool,
    ) -> OptimResult<AdamCore> {
        require(config.lr >= 0.0 && config.lr.is_finite(), "lr", config.lr)?;
        require((0.0..1.0).contains(&config.beta1), "beta1", config.beta1)?;
        require((0.0..1.0).contains(&config.beta2), "beta2", config.beta2)?;
        require(config.eps > 0.0, "eps", config.eps)?;
        require(
            config.weight_decay >= 0.0,
            "weight_decay",
            config.weight_decay,
        )?;
        let state = params.iter().map(|_| None).collect();
        Ok(AdamCore {
            params,
            hyper,
            config,
            decoupled,
            state,
        })
    }

    fn update(&mut self, index: usize, w: &Tensor, grad: &Tensor) -> OptimResult<Tensor> {
        let c = self.config;
        let Hyper { decay, lr_scale } = self.hyper[index];
        let lr = c.lr * lr_scale;
        let mut g = grad.clone();
        let mut w = w.clone();
        if decay != 0.0 {
            if self.decoupled {
                w = w.mul_scalar(1.0 - lr * decay)?;
            } else {
                g = g.add(&w.mul_scalar(decay)?)?;
            }
        }
        let (m_prev, v_prev, steps) = match self.state[index].as_ref() {
            Some(s) => (s.m.clone(), s.v.clone(), s.steps),
            None => {
                let zeros = Tensor::zeros(g.dims(), DType::F32, &g.device())?;
                (zeros.clone(), zeros, 0)
            }
        };
        let steps = steps + 1;
        let m = m_prev
            .mul_scalar(c.beta1)?
            .add(&g.mul_scalar(1.0 - c.beta1)?)?;
        let v = v_prev
            .mul_scalar(c.beta2)?
            .add(&g.mul(&g)?.mul_scalar(1.0 - c.beta2)?)?;
        let bias1 = 1.0 - c.beta1.powi(steps);
        let bias2 = 1.0 - c.beta2.powi(steps);
        let denom = v.div_scalar(bias2)?.sqrt()?.add_scalar(c.eps)?;
        let step = m.div_scalar(bias1)?.div(&denom)?.mul_scalar(lr)?;
        self.state[index] = Some(Moments { m, v, steps });
        Ok(w.sub(&step)?)
    }

    fn collect(
        &mut self,
        fused: &mut Vec<(Tensor, Tensor, Moments)>,
        fused_at: &mut Vec<usize>,
    ) -> OptimResult<()> {
        for index in 0..self.params.len() {
            let param = self.params[index].clone();
            let Some(grad) = param.grad() else { continue };
            let w = param.value();
            if w.updates_in_place() && grad.device() == w.device() && grad.dims() == w.dims() {
                let (m, v, steps) = match self.state[index].take() {
                    Some(s) => (s.m, s.v, s.steps),
                    None => {
                        let m = Tensor::zeros(w.dims(), DType::F32, &w.device())?;
                        let v = Tensor::zeros(w.dims(), DType::F32, &w.device())?;
                        (m, v, 0)
                    }
                };
                fused.push((
                    w,
                    grad,
                    Moments {
                        m,
                        v,
                        steps: steps + 1,
                    },
                ));
                fused_at.push(index);
                continue;
            }
            let next = self.update(index, &w.to_dtype(DType::F32)?, &grad.to_dtype(DType::F32)?)?;
            param.set_value(next.to_dtype(w.dtype())?)?;
        }
        Ok(())
    }

    fn step(&mut self) -> OptimResult<()> {
        let c = self.config;
        let mut fused: Vec<(Tensor, Tensor, Moments)> = Vec::new();
        let mut fused_at: Vec<usize> = Vec::new();
        if let Err(error) = self.collect(&mut fused, &mut fused_at) {
            self.restore(fused_at, fused, 1);
            return Err(error);
        }
        if fused.is_empty() {
            return Ok(());
        }
        let mut launches: Vec<Hyper> = Vec::new();
        for &index in &fused_at {
            if !launches.contains(&self.hyper[index]) {
                launches.push(self.hyper[index]);
            }
        }
        let mut failed: Vec<Hyper> = Vec::new();
        let mut result = Ok(());
        for hyper in launches {
            let update = AdamUpdate {
                lr: c.lr * hyper.lr_scale,
                beta1: c.beta1,
                beta2: c.beta2,
                eps: c.eps,
                weight_decay: hyper.decay,
                decoupled: self.decoupled,
            };
            let items: Vec<AdamTensors<'_>> = fused
                .iter()
                .zip(&fused_at)
                .filter(|(_, index)| self.hyper[**index] == hyper)
                .map(|((w, grad, s), _)| AdamTensors {
                    weight: w,
                    grad,
                    m: &s.m,
                    v: &s.v,
                    step: s.steps,
                })
                .collect();
            if let Err(error) = adam_update_many(&items, &update) {
                failed.push(hyper);
                result = Err(error);
            }
        }
        for (index, (_, _, mut moments)) in fused_at.into_iter().zip(fused) {
            if failed.contains(&self.hyper[index]) {
                moments.steps -= 1;
            }
            self.state[index] = Some(moments);
        }
        Ok(result?)
    }

    fn restore(&mut self, at: Vec<usize>, taken: Vec<(Tensor, Tensor, Moments)>, undo: i32) {
        for (index, (_, _, mut moments)) in at.into_iter().zip(taken) {
            moments.steps -= undo;
            self.state[index] = Some(moments);
        }
    }
}

/// Adam with weight decay applied as an L2 penalty on the gradient.
#[derive(Debug)]
pub struct Adam(AdamCore);

impl Adam {
    /// Validates the configuration.
    pub fn new(params: Vec<Var>, config: AdamConfig) -> OptimResult<Adam> {
        Ok(Adam(AdamCore::new(params, config, false)?))
    }

    /// Like `new` with the weight decay of each group in place of `config.weight_decay`
    /// and the learning rate scaled by each group's `lr_scale`.
    pub fn with_groups(groups: Vec<ParamGroup>, config: AdamConfig) -> OptimResult<Adam> {
        Ok(Adam(AdamCore::grouped(groups, config, false)?))
    }
}

impl Optimizer for Adam {
    fn step(&mut self) -> OptimResult<()> {
        self.0.step()
    }

    fn zero_grad(&self) {
        self.0.params.iter().for_each(Var::zero_grad);
    }

    fn lr(&self) -> f64 {
        self.0.config.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.0.config.lr = lr;
    }

    fn state_dict(&self, names: &[String]) -> OptimResult<BTreeMap<String, Tensor>> {
        Adam::state_dict(self, names)
    }

    fn load_state_dict(
        &mut self,
        names: &[String],
        state: &BTreeMap<String, Tensor>,
    ) -> OptimResult<()> {
        Adam::load_state_dict(self, names, state)
    }
}

/// Adam with weight decay decoupled from the gradient.
#[derive(Debug)]
pub struct AdamW(AdamCore);

impl AdamW {
    /// Validates the configuration.
    pub fn new(params: Vec<Var>, config: AdamConfig) -> OptimResult<AdamW> {
        Ok(AdamW(AdamCore::new(params, config, true)?))
    }

    /// Like `new` with the weight decay of each group in place of `config.weight_decay`
    /// and the learning rate scaled by each group's `lr_scale`.
    pub fn with_groups(groups: Vec<ParamGroup>, config: AdamConfig) -> OptimResult<AdamW> {
        Ok(AdamW(AdamCore::grouped(groups, config, true)?))
    }
}

impl Optimizer for AdamW {
    fn step(&mut self) -> OptimResult<()> {
        self.0.step()
    }

    fn zero_grad(&self) {
        self.0.params.iter().for_each(Var::zero_grad);
    }

    fn lr(&self) -> f64 {
        self.0.config.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.0.config.lr = lr;
    }

    fn state_dict(&self, names: &[String]) -> OptimResult<BTreeMap<String, Tensor>> {
        AdamW::state_dict(self, names)
    }

    fn load_state_dict(
        &mut self,
        names: &[String],
        state: &BTreeMap<String, Tensor>,
    ) -> OptimResult<()> {
        AdamW::load_state_dict(self, names, state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::nn::gpu_device;

    fn param(values: &[f32]) -> Var {
        let w = Tensor::from_slice(values, &[values.len()], &Device::cpu()).unwrap();
        Var::parameter(w)
    }

    fn feed(var: &Var, grad: &[f32]) {
        let g = Tensor::from_slice(grad, &[grad.len()], &Device::cpu()).unwrap();
        var.set_grad(Some(g));
    }

    fn read(var: &Var) -> Vec<f64> {
        let values = var.value().to_vec::<f32>().unwrap();
        values.into_iter().map(f64::from).collect()
    }

    fn reference(w0: f64, grads: &[f64], c: AdamConfig, decoupled: bool) -> f64 {
        let (mut w, mut m, mut v) = (w0, 0.0, 0.0);
        for (i, &raw) in grads.iter().enumerate() {
            let t = (i + 1) as i32;
            let mut g = raw;
            if decoupled {
                w *= 1.0 - c.lr * c.weight_decay;
            } else {
                g += c.weight_decay * w;
            }
            m = c.beta1 * m + (1.0 - c.beta1) * g;
            v = c.beta2 * v + (1.0 - c.beta2) * g * g;
            let mhat = m / (1.0 - c.beta1.powi(t));
            let vhat = v / (1.0 - c.beta2.powi(t));
            w -= c.lr * mhat / (vhat.sqrt() + c.eps);
        }
        w
    }

    #[test]
    fn adam_and_adamw_match_hand_formulas_over_steps() {
        let config = AdamConfig {
            lr: 0.05,
            weight_decay: 0.1,
            ..AdamConfig::default()
        };
        let grads = [[0.5f32, -1.0], [0.2, 0.3], [-0.4, 2.0]];
        for decoupled in [false, true] {
            let w = param(&[1.0, 2.0]);
            let mut optimizer: Box<dyn Optimizer> = if decoupled {
                Box::new(AdamW::new(vec![w.clone()], config).unwrap())
            } else {
                Box::new(Adam::new(vec![w.clone()], config).unwrap())
            };
            for g in &grads {
                feed(&w, g);
                optimizer.step().unwrap();
            }
            let got = read(&w);
            for (lane, start) in [1.0, 2.0].into_iter().enumerate() {
                let history: Vec<f64> = grads.iter().map(|g| f64::from(g[lane])).collect();
                let want = reference(start, &history, config, decoupled);
                assert!(
                    (got[lane] - want).abs() < 1e-5,
                    "{decoupled} {got:?} {want}"
                );
            }
        }
    }

    #[test]
    fn first_step_is_signed_lr_and_decay_differs() {
        let config = AdamConfig {
            lr: 0.01,
            weight_decay: 0.1,
            ..AdamConfig::default()
        };
        let w = param(&[1.0, 2.0]);
        feed(&w, &[0.5, -1.0]);
        AdamW::new(vec![w.clone()], config).unwrap().step().unwrap();
        let got = read(&w);
        assert!((got[0] - 0.989).abs() < 1e-6 && (got[1] - 2.008).abs() < 1e-6);
        let w = param(&[1.0, 2.0]);
        feed(&w, &[0.5, -1.0]);
        Adam::new(vec![w.clone()], config).unwrap().step().unwrap();
        let got = read(&w);
        assert!((got[0] - 0.99).abs() < 1e-6 && (got[1] - 2.01).abs() < 1e-6);
    }

    #[test]
    fn failed_step_keeps_moments_and_step_count() {
        let w = param(&[1.0, 2.0]);
        let mut adam = Adam::new(vec![w.clone()], AdamConfig::default()).unwrap();
        feed(&w, &[0.5, -0.5]);
        adam.step().unwrap();
        feed(&w, &[1.0, 2.0, 3.0]);
        assert!(adam.step().is_err());
        assert_eq!(adam.0.state[0].as_ref().map(|s| s.steps), Some(1));
    }

    #[test]
    fn groups_decay_and_step_at_their_own_rates() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        let config = AdamConfig {
            lr: 0.05,
            ..AdamConfig::default()
        };
        let starts = [[1.0f32, 2.0], [-1.0, 0.5], [3.0, -2.0]];
        let decays = [0.1, 0.0, 0.1];
        let scales = [1.0, 0.5, 2.0];
        let grads = [[0.5f32, -1.0], [0.2, 0.3], [-0.4, 2.0]];
        for device in &devices {
            for decoupled in [false, true] {
                let vars: Vec<Var> = starts
                    .iter()
                    .map(|v| Var::parameter(Tensor::from_slice(v, &[2], device).unwrap()))
                    .collect();
                let groups = vec![
                    ParamGroup::new(vec![vars[0].clone()], 0.1),
                    ParamGroup::new(vec![vars[1].clone()], 0.0).with_lr_scale(0.5),
                    ParamGroup::new(vec![vars[2].clone()], 0.1).with_lr_scale(2.0),
                ];
                let mut optimizer: Box<dyn Optimizer> = if decoupled {
                    Box::new(AdamW::with_groups(groups, config).unwrap())
                } else {
                    Box::new(Adam::with_groups(groups, config).unwrap())
                };
                for g in &grads {
                    for var in &vars {
                        var.set_grad(Some(Tensor::from_slice(g, &[2], device).unwrap()));
                    }
                    optimizer.step().unwrap();
                }
                for (index, var) in vars.iter().enumerate() {
                    let got = var
                        .value()
                        .to(&Device::cpu())
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    let own = AdamConfig {
                        lr: config.lr * scales[index],
                        weight_decay: decays[index],
                        ..config
                    };
                    for lane in 0..2 {
                        let history: Vec<f64> = grads.iter().map(|g| f64::from(g[lane])).collect();
                        let want =
                            reference(f64::from(starts[index][lane]), &history, own, decoupled);
                        assert!(
                            (f64::from(got[lane]) - want).abs() < 1e-4,
                            "{device:?} {decoupled} {index} {got:?} {want}"
                        );
                    }
                }
            }
        }
        let bad = vec![ParamGroup::new(Vec::new(), -1.0)];
        assert!(Adam::with_groups(bad, config).is_err());
        let bad = vec![ParamGroup::new(Vec::new(), 0.0).with_lr_scale(f64::NAN)];
        assert!(Adam::with_groups(bad, config).is_err());
    }

    #[test]
    fn rejects_bad_betas() {
        let config = AdamConfig {
            beta2: 1.0,
            ..AdamConfig::default()
        };
        assert!(Adam::new(Vec::new(), config).is_err());
    }

    #[test]
    fn fused_update_matches_cpu_reference() {
        let Some(gpu) = gpu_device() else {
            return;
        };
        let sizes = [37usize, 1, 300, 5, 4096, 12, 77, 3, 260, 9, 40, 2];
        for (dtype, tol) in [(DType::F32, 1e-5), (DType::BF16, 2e-2)] {
            for decoupled in [false, true] {
                let config = AdamConfig {
                    lr: 0.05,
                    weight_decay: 0.1,
                    ..AdamConfig::default()
                };
                let make = |device: &Device| {
                    let vars: Vec<Var> = sizes
                        .iter()
                        .map(|&n| {
                            let values: Vec<f32> =
                                (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
                            let w = Tensor::from_slice(&values, &[n], &Device::cpu())
                                .unwrap()
                                .to_dtype(dtype)
                                .unwrap()
                                .to(device)
                                .unwrap();
                            Var::parameter(w)
                        })
                        .collect();
                    let core = AdamCore::new(vars.clone(), config, decoupled).unwrap();
                    (vars, core)
                };
                let (on_cpu, mut cpu_core) = make(&Device::cpu());
                let (on_gpu, mut gpu_core) = make(&gpu);
                for step in 0..6 {
                    for (vars, device) in [(&on_cpu, Device::cpu()), (&on_gpu, gpu.clone())] {
                        for (var, &n) in vars.iter().zip(&sizes) {
                            let g: Vec<f32> = (0..n)
                                .map(|i| ((i + step) as f32 * 0.91).cos() * 0.5)
                                .collect();
                            let grad = Tensor::from_slice(&g, &[n], &Device::cpu())
                                .unwrap()
                                .to_dtype(dtype)
                                .unwrap()
                                .to(&device)
                                .unwrap();
                            var.set_grad(Some(grad));
                        }
                    }
                    cpu_core.step().unwrap();
                    gpu_core.step().unwrap();
                }
                let widen =
                    |var: &Var| read(&Var::parameter(var.value().to_dtype(DType::F32).unwrap()));
                for (cpu_var, gpu_var) in on_cpu.iter().zip(&on_gpu) {
                    let want = widen(cpu_var);
                    let got = widen(gpu_var);
                    assert!(
                        got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= tol),
                        "{dtype:?} decoupled={decoupled}: {got:?} vs {want:?}"
                    );
                }
            }
        }
    }
}
