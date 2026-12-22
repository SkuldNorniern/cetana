use std::collections::BTreeMap;

use numina::DType;

use super::Optimizer;
use super::error::{OptimError, OptimResult};
use super::group::{Hyper, ParamGroup, flatten};
use super::state::{check_names, reject_unknown, step_tensor, take_step};
use crate::autodiff::{AutodiffError, RowGrad, Var};
use crate::tensor::Tensor;

/// What one step does to one parameter: a per-parameter update in `f32` over tensors of the
/// parameter's device, with state slots the engine keeps, saves and restores.
pub trait UpdateRule {
    /// Reject hyperparameters out of range.
    fn validate(&self) -> OptimResult<()>;

    /// Base learning rate.
    fn lr(&self) -> f64;

    /// Replace the base learning rate.
    fn set_lr(&mut self, lr: f64);

    /// Names of the state slots, as in the keys of the state dict (`<slot>.<parameter>`).
    fn slots(&self) -> &'static [&'static str];

    /// Shape of `slot` for a parameter of shape `param`, or `None` when this parameter
    /// keeps no such slot.
    fn slot_dims(&self, slot: usize, param: &[usize]) -> Option<Vec<usize>>;

    /// New `f32` weights from `w` and `grad`. `state[slot]` is `None` on a parameter's first
    /// step and must be `Some` afterwards for every slot the parameter keeps. `lr` already
    /// carries the group's scale and `step` counts from one.
    fn update(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<Tensor>;

    /// Weights of `dtype` from the `f32` result of [`update`](Self::update), rounded to
    /// nearest unless the rule rounds otherwise.
    fn store(&self, next: &Tensor, dtype: DType, _hyper: &StepHyper) -> OptimResult<Tensor> {
        Ok(next.to_dtype(dtype)?)
    }

    /// Like [`update`](Self::update) but writes the new weights into `w`, which holds
    /// device storage in its own dtype, and updates `state` in place with one fused kernel.
    /// Returns `false` when the rule has no such kernel.
    fn update_in_place(
        &self,
        _w: &Tensor,
        _grad: &Tensor,
        _state: &mut [Option<Tensor>],
        _hyper: &StepHyper,
    ) -> OptimResult<bool> {
        Ok(false)
    }

    /// Step only the rows a row-list `grad` names, writing `w` in place; `w` may be swapped
    /// for an owned copy when its storage is shared. Returns `false` when the rule has no
    /// such step.
    fn update_rows(
        &self,
        _w: &mut Tensor,
        _grad: &RowGrad,
        _state: &mut [Option<Tensor>],
        _hyper: &StepHyper,
    ) -> OptimResult<bool> {
        Ok(false)
    }
}

/// `state[slot]`, created with `make` when the parameter has none yet. The tensor shares
/// storage with the slot.
pub(super) fn slot_or(
    state: &mut [Option<Tensor>],
    slot: usize,
    make: impl FnOnce() -> OptimResult<Tensor>,
) -> OptimResult<Tensor> {
    let tensor = match &mut state[slot] {
        Some(tensor) => tensor,
        empty => empty.insert(make()?),
    };
    Ok(tensor.clone())
}

/// Learning rate, weight decay and step count of one parameter's update.
#[derive(Debug, Clone, Copy)]
pub struct StepHyper {
    pub lr: f64,
    pub weight_decay: f64,
    pub step: i32,
    /// Position of the parameter in the optimizer.
    pub param: usize,
}

const STEP: &str = "step";

#[derive(Debug)]
struct ParamState {
    slots: Vec<Option<Tensor>>,
    step: i32,
}

/// An optimizer defined by an [`UpdateRule`]: [`RmsProp`](super::RmsProp),
/// [`Adagrad`](super::Adagrad), [`RowAdagrad`](super::RowAdagrad), [`Lion`](super::Lion),
/// [`Muon`](super::Muon) and [`Adafactor`](super::Adafactor).
/// State is kept in `f32` on each parameter's device and parameters are updated in their own
/// dtype.
#[derive(Debug)]
pub struct RuleOptimizer<R> {
    params: Vec<Var>,
    hyper: Vec<Hyper>,
    rule: R,
    state: Vec<Option<ParamState>>,
}

impl<R: UpdateRule> RuleOptimizer<R> {
    /// Validates the rule; every parameter decays by the rule's own default of zero.
    pub fn new(params: Vec<Var>, rule: R) -> OptimResult<RuleOptimizer<R>> {
        let hyper = Hyper::uniform(0.0, params.len());
        RuleOptimizer::build(params, hyper, rule)
    }

    /// Like `new` with the weight decay of each group and the learning rate scaled by each
    /// group's `lr_scale`.
    pub fn with_groups(groups: Vec<ParamGroup>, rule: R) -> OptimResult<RuleOptimizer<R>> {
        let (params, hyper) = flatten(groups)?;
        RuleOptimizer::build(params, hyper, rule)
    }

    fn build(params: Vec<Var>, hyper: Vec<Hyper>, rule: R) -> OptimResult<RuleOptimizer<R>> {
        rule.validate()?;
        let state = params.iter().map(|_| None).collect();
        Ok(RuleOptimizer {
            params,
            hyper,
            rule,
            state,
        })
    }
}

impl<R: UpdateRule> Optimizer for RuleOptimizer<R> {
    fn step(&mut self) -> OptimResult<()> {
        for index in 0..self.params.len() {
            let param = self.params[index].clone();
            let rows = param.row_grad();
            let grad = param.grad();
            if rows.is_none() && grad.is_none() {
                continue;
            }
            let mut state = match self.state[index].take() {
                Some(state) => state,
                None => ParamState {
                    slots: vec![None; self.rule.slots().len()],
                    step: 0,
                },
            };
            let hyper = StepHyper {
                lr: self.rule.lr() * self.hyper[index].lr_scale,
                weight_decay: self.hyper[index].decay,
                step: state.step + 1,
                param: index,
            };
            let grad = match (grad, rows) {
                (Some(grad), None) => grad,
                (grad, Some(rows)) => {
                    let result = match grad {
                        Some(_) => Err(AutodiffError::MixedGrad.into()),
                        None => param.with_value_mut(|w| {
                            self.rule.update_rows(w, &rows, &mut state.slots, &hyper)
                        }),
                    };
                    let result = match result {
                        Ok(true) => {
                            state.step += 1;
                            Ok(())
                        }
                        Ok(false) => Err(OptimError::RowGradUnsupported { param: index }),
                        Err(error) => Err(error),
                    };
                    if state.step > 0 {
                        self.state[index] = Some(state);
                    }
                    result?;
                    continue;
                }
                (None, None) => continue,
            };
            let w = param.value();
            if w.updates_in_place() && grad.device() == w.device() && grad.dims() == w.dims() {
                match self
                    .rule
                    .update_in_place(&w, &grad, &mut state.slots, &hyper)
                {
                    Ok(true) => {
                        state.step += 1;
                        self.state[index] = Some(state);
                        continue;
                    }
                    Ok(false) => {}
                    Err(error) => {
                        if state.step > 0 {
                            self.state[index] = Some(state);
                        }
                        return Err(error);
                    }
                }
            }
            let result = self.rule.update(
                &w.to_dtype(DType::F32)?,
                &grad.to_dtype(DType::F32)?,
                &mut state.slots,
                &hyper,
            );
            match result {
                Ok(next) => {
                    param.set_value(self.rule.store(&next, w.dtype(), &hyper)?)?;
                    state.step += 1;
                    self.state[index] = Some(state);
                }
                Err(error) => {
                    if state.step > 0 {
                        self.state[index] = Some(state);
                    }
                    return Err(error);
                }
            }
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
        self.rule.lr()
    }

    fn set_lr(&mut self, lr: f64) {
        self.rule.set_lr(lr);
    }

    fn state_dict(&self, names: &[String]) -> OptimResult<BTreeMap<String, Tensor>> {
        check_names(&self.params, names)?;
        let mut out = BTreeMap::new();
        for (name, state) in names.iter().zip(&self.state) {
            let Some(state) = state else { continue };
            for (slot, value) in self.rule.slots().iter().zip(&state.slots) {
                if let Some(value) = value {
                    out.insert(format!("{slot}.{name}"), value.copy()?);
                }
            }
            out.insert(format!("{STEP}.{name}"), step_tensor(state.step)?);
        }
        Ok(out)
    }

    fn load_state_dict(
        &mut self,
        names: &[String],
        state: &BTreeMap<String, Tensor>,
    ) -> OptimResult<()> {
        check_names(&self.params, names)?;
        let slots = self.rule.slots();
        let mut known = Vec::new();
        let mut next = Vec::with_capacity(names.len());
        for (name, param) in names.iter().zip(&self.params) {
            let step_key = format!("{STEP}.{name}");
            known.push(step_key.clone());
            let mut values = Vec::with_capacity(slots.len());
            let mut any = false;
            for (index, slot) in slots.iter().enumerate() {
                let key = format!("{slot}.{name}");
                known.push(key.clone());
                let Some(tensor) = state.get(&key) else {
                    values.push(None);
                    continue;
                };
                let expected = self.rule.slot_dims(index, &param.dims());
                if expected.as_deref() != Some(tensor.dims()) {
                    return Err(match expected {
                        Some(expected) => OptimError::StateShape {
                            key,
                            expected,
                            got: tensor.dims().to_vec(),
                        },
                        None => OptimError::StateUnexpected { key },
                    });
                }
                if tensor.dtype() != DType::F32 {
                    return Err(OptimError::StateDType {
                        key,
                        expected: DType::F32,
                        got: tensor.dtype(),
                    });
                }
                any = true;
                values.push(Some(tensor.to(&param.device())?.copy()?));
            }
            next.push(if any || state.contains_key(&step_key) {
                let steps = take_step(state, &step_key)?;
                let complete = (0..slots.len()).all(|index| {
                    values[index].is_some() == self.rule.slot_dims(index, &param.dims()).is_some()
                });
                if !complete {
                    return Err(OptimError::StateMissing { key: step_key });
                }
                Some(ParamState {
                    slots: values,
                    step: steps,
                })
            } else {
                None
            });
        }
        reject_unknown(state, &known)?;
        self.state = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::nn::gpu_device;
    use crate::optim::{
        Adafactor, AdafactorConfig, Adagrad, AdagradConfig, Lion, LionConfig, Muon, MuonConfig,
        MuonLr, OptimError, ParamGroup, RmsProp, RmsPropConfig, RowAdagrad, RowAdagradConfig,
    };

    fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                out[i * n + j] = (0..k).map(|l| a[i * k + l] * b[l * n + j]).sum();
            }
        }
        out
    }

    fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
        (0..m * n).map(|k| a[(k % m) * n + k / m]).collect()
    }

    fn grad_at(step: usize, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i + 3 * step) as f32 * 0.77).sin() * 0.6 + 0.1)
            .collect()
    }

    fn feed(var: &Var, step: usize, device: &Device) {
        let n = var.value().numel();
        let g = Tensor::from_slice(&grad_at(step, n), &var.dims(), &Device::cpu())
            .unwrap()
            .to(device)
            .unwrap();
        var.set_grad(Some(g));
    }

    fn make(values: &[f32], dims: &[usize], device: &Device) -> Var {
        let w = Tensor::from_slice(values, dims, &Device::cpu())
            .unwrap()
            .to(device)
            .unwrap();
        Var::parameter(w)
    }

    fn read(var: &Var) -> Vec<f32> {
        var.value().to(&Device::cpu()).unwrap().to_vec().unwrap()
    }

    fn close(got: &[f32], want: &[f64], tol: f64) {
        for (a, b) in got.iter().zip(want) {
            assert!((f64::from(*a) - b).abs() <= tol, "{got:?} vs {want:?}");
        }
    }

    fn run<R: UpdateRule>(rule: R, values: &[f32], dims: &[usize], steps: usize) -> Vec<f32> {
        let var = make(values, dims, &Device::cpu());
        let mut optimizer = RuleOptimizer::new(vec![var.clone()], rule).unwrap();
        for step in 0..steps {
            feed(&var, step, &Device::cpu());
            optimizer.step().unwrap();
        }
        read(&var)
    }

    #[test]
    fn rules_follow_their_scalar_recurrences() {
        let w0 = [0.5f32, -0.3, 1.2];
        let n = w0.len();
        let g = |t: usize| -> Vec<f64> { grad_at(t, n).into_iter().map(f64::from).collect() };

        let rms = RmsPropConfig {
            lr: 0.05,
            alpha: 0.9,
            eps: 1e-8,
            momentum: 0.5,
            centered: true,
        };
        let got = run(rms, &w0, &[n], 4);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let (mut sq, mut avg, mut buf) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for t in 0..4 {
            for i in 0..n {
                let gi = g(t)[i];
                sq[i] = 0.9 * sq[i] + 0.1 * gi * gi;
                avg[i] = 0.9 * avg[i] + 0.1 * gi;
                let d = (sq[i] - avg[i] * avg[i]).sqrt() + 1e-8;
                buf[i] = 0.5 * buf[i] + gi / d;
                w[i] -= 0.05 * buf[i];
            }
        }
        close(&got, &w, 1e-4);

        let ada = AdagradConfig {
            lr: 0.1,
            lr_decay: 0.2,
            eps: 1e-10,
            initial_accumulator: 0.3,
        };
        let got = run(ada, &w0, &[n], 4);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let mut sum = vec![0.3; n];
        for t in 0..4 {
            let rate = 0.1 / (1.0 + t as f64 * 0.2);
            for i in 0..n {
                let gi = g(t)[i];
                sum[i] += gi * gi;
                w[i] -= rate * gi / (sum[i].sqrt() + 1e-10);
            }
        }
        close(&got, &w, 1e-5);

        let lion = LionConfig {
            lr: 0.01,
            beta1: 0.9,
            beta2: 0.99,
        };
        let got = run(lion, &w0, &[n], 4);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let mut m = vec![0.0; n];
        for t in 0..4 {
            for i in 0..n {
                let gi = g(t)[i];
                let c: f64 = 0.9 * m[i] + 0.1 * gi;
                w[i] -= 0.01 * c.signum();
                m[i] = 0.99 * m[i] + 0.01 * gi;
            }
        }
        close(&got, &w, 1e-6);

        let factor = AdafactorConfig {
            lr: 0.02,
            ..AdafactorConfig::default()
        };
        let w0 = [0.5f32, -0.3, 1.2, 0.1, 0.9, -0.7];
        let got = run(factor, &w0, &[2, 3], 3);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let (mut row, mut col) = (vec![0.0; 2], vec![0.0; 3]);
        for t in 0..3 {
            let g: Vec<f64> = grad_at(t, 6).into_iter().map(f64::from).collect();
            let beta = 1.0 - ((t + 1) as f64).powf(-0.8);
            let sq: Vec<f64> = g.iter().map(|x| x * x + 1e-30).collect();
            for r in 0..2 {
                let mean = (0..3).map(|c| sq[r * 3 + c]).sum::<f64>() / 3.0;
                row[r] = if t == 0 {
                    mean
                } else {
                    beta * row[r] + (1.0 - beta) * mean
                };
            }
            for c in 0..3 {
                let mean = (0..2).map(|r| sq[r * 3 + c]).sum::<f64>() / 2.0;
                col[c] = if t == 0 {
                    mean
                } else {
                    beta * col[c] + (1.0 - beta) * mean
                };
            }
            let row_mean = (row[0] + row[1]) / 2.0;
            let u: Vec<f64> = (0..6)
                .map(|k| g[k] / (row[k / 3] / row_mean).sqrt() / col[k % 3].sqrt())
                .collect();
            let rms = (u.iter().map(|x| x * x).sum::<f64>() / 6.0).sqrt();
            let divisor = rms.max(1.0);
            for k in 0..6 {
                w[k] -= 0.02 * u[k] / divisor;
            }
        }
        close(&got, &w, 1e-5);

        let row = RowAdagradConfig {
            lr: 0.1,
            initial_accumulator: 0.3,
            ..RowAdagradConfig::default()
        };
        let got = run(row, &w0, &[2, 3], 4);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let mut sum = [0.3; 2];
        for t in 0..4 {
            let g: Vec<f64> = grad_at(t, 6).into_iter().map(f64::from).collect();
            for r in 0..2 {
                sum[r] += (0..3).map(|c| g[r * 3 + c].powi(2)).sum::<f64>() / 3.0;
                for c in 0..3 {
                    w[r * 3 + c] -= 0.1 * g[r * 3 + c] / (sum[r].sqrt() + 1e-10);
                }
            }
        }
        close(&got, &w, 1e-5);

        let muon = MuonConfig {
            lr: 0.02,
            adjust_lr: MuonLr::MatchRmsAdamW,
            ..MuonConfig::default()
        };
        let w0: Vec<f32> = (0..12).map(|i| (i as f32 * 0.9).cos()).collect();
        let got = run(muon, &w0, &[4, 3], 3);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let mut buf = [0.0; 12];
        let (a, b, c) = muon.ns_coefficients;
        for t in 0..3 {
            let g: Vec<f64> = grad_at(t, 12).into_iter().map(f64::from).collect();
            for k in 0..12 {
                buf[k] = 0.95 * buf[k] + 0.05 * g[k];
            }
            let u: Vec<f64> = (0..12).map(|k| 0.05 * g[k] + 0.95 * buf[k]).collect();
            let mut x = transpose(&u, 4, 3);
            let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-7);
            x.iter_mut().for_each(|v| *v /= norm);
            for _ in 0..5 {
                let gram = matmul(&x, &transpose(&x, 3, 4), 3, 4, 3);
                let sq = matmul(&gram, &gram, 3, 3, 3);
                let poly: Vec<f64> = (0..9).map(|k| b * gram[k] + c * sq[k]).collect();
                let px = matmul(&poly, &x, 3, 3, 4);
                x = (0..12).map(|k| a * x[k] + px[k]).collect();
            }
            let o = transpose(&x, 3, 4);
            let rate = 0.02 * 0.2 * 4f64.sqrt();
            for k in 0..12 {
                w[k] -= rate * o[k];
            }
        }
        close(&got, &w, 1e-4);
    }

    #[test]
    fn muon_rejects_vectors_and_row_adagrad_rounds_bf16_stochastically() {
        let cpu = Device::cpu();
        let var = make(&[1.0, 2.0], &[2], &cpu);
        let mut muon = Muon::new(vec![var.clone()], MuonConfig::default()).unwrap();
        feed(&var, 0, &cpu);
        assert!(matches!(muon.step(), Err(OptimError::ParamRank { .. })));

        let n = 4096;
        let drift = |stochastic_rounding: bool| {
            let w = Tensor::ones(&[n, 1], DType::BF16, &cpu).unwrap();
            let var = Var::parameter(w);
            let rule = RowAdagradConfig {
                lr: 1e-3,
                stochastic_rounding,
                seed: 9,
                ..RowAdagradConfig::default()
            };
            let mut optimizer = RowAdagrad::new(vec![var.clone()], rule).unwrap();
            var.set_grad(Some(Tensor::ones(&[n, 1], DType::BF16, &cpu).unwrap()));
            optimizer.step().unwrap();
            let after = var
                .value()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            1.0 - after.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64
        };
        assert_eq!(drift(false), 0.0);
        assert!((drift(true) - 1e-3).abs() < 2e-4, "{}", drift(true));
    }

    #[test]
    fn state_resumes_identically_and_stray_keys_are_rejected() {
        let cpu = Device::cpu();
        let names = vec!["w".to_owned()];
        let w0 = [0.5f32, -0.3, 1.2, 0.1, 0.9, -0.7];
        let config = AdafactorConfig {
            lr: 0.02,
            ..AdafactorConfig::default()
        };
        let a_var = make(&w0, &[2, 3], &cpu);
        let mut a = Adafactor::new(vec![a_var.clone()], config).unwrap();
        assert!(a.state_dict(&names).unwrap().is_empty());
        for step in 0..2 {
            feed(&a_var, step, &cpu);
            a.step().unwrap();
        }
        let state = a.state_dict(&names).unwrap();
        assert_eq!(state["exp_avg_sq_row.w"].dims(), [2]);
        assert_eq!(state["exp_avg_sq_col.w"].dims(), [3]);
        assert!(!state.contains_key("exp_avg_sq.w"));

        let b_var = Var::parameter(a_var.value().copy().unwrap());
        let mut b = Adafactor::new(vec![b_var.clone()], config).unwrap();
        b.load_state_dict(&names, &state).unwrap();
        feed(&a_var, 2, &cpu);
        feed(&b_var, 2, &cpu);
        a.step().unwrap();
        b.step().unwrap();
        assert_eq!(read(&a_var), read(&b_var));

        let mut stray = state.clone();
        stray.insert(
            "exp_avg_sq.w".to_owned(),
            Tensor::zeros(&[2, 3], DType::F32, &cpu).unwrap(),
        );
        assert!(b.load_state_dict(&names, &stray).is_err());
        let mut wrong = state.clone();
        wrong.insert(
            "exp_avg_sq_row.w".to_owned(),
            Tensor::zeros(&[3], DType::F32, &cpu).unwrap(),
        );
        assert!(b.load_state_dict(&names, &wrong).is_err());
        let mut partial = state;
        partial.remove("exp_avg_sq_col.w");
        assert!(b.load_state_dict(&names, &partial).is_err());
        assert!(b.load_state_dict(&[], &stray).is_err());
        assert!(
            RmsProp::new(
                Vec::new(),
                RmsPropConfig {
                    alpha: 1.0,
                    ..RmsPropConfig::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn device_updates_match_the_host() {
        let Some(gpu) = gpu_device() else { return };
        let values: Vec<f32> = (0..24).map(|i| (i as f32 * 0.37).sin()).collect();
        let check = |build: &dyn Fn(Vec<Var>) -> Box<dyn Optimizer>| {
            let mut results = Vec::new();
            for device in [Device::cpu(), gpu.clone()] {
                let var = make(&values, &[4, 6], &device);
                let mut optimizer = build(vec![var.clone()]);
                for step in 0..5 {
                    feed(&var, step, &device);
                    optimizer.step().unwrap();
                }
                results.push(read(&var));
            }
            for (a, b) in results[0].iter().zip(&results[1]) {
                assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            }
        };
        check(&|p| {
            let rule = RmsPropConfig {
                momentum: 0.5,
                centered: true,
                ..RmsPropConfig::default()
            };
            Box::new(RmsProp::new(p, rule).unwrap())
        });
        check(&|p| Box::new(Adagrad::new(p, AdagradConfig::default()).unwrap()));
        check(&|p| Box::new(Lion::new(p, LionConfig::default()).unwrap()));
        check(&|p| Box::new(Adafactor::new(p, AdafactorConfig::default()).unwrap()));
        let decayed = |p: Vec<Var>| vec![ParamGroup::new(p, 0.05)];
        check(&|p| {
            let rule = RmsPropConfig::default();
            Box::new(RmsProp::with_groups(decayed(p), rule).unwrap())
        });
        check(&|p| {
            let rule = AdagradConfig {
                lr_decay: 0.1,
                initial_accumulator: 0.2,
                ..AdagradConfig::default()
            };
            Box::new(Adagrad::with_groups(decayed(p), rule).unwrap())
        });
        check(&|p| Box::new(Lion::with_groups(decayed(p), LionConfig::default()).unwrap()));
        check(&|p| {
            let rule = RowAdagradConfig::default();
            Box::new(RowAdagrad::with_groups(decayed(p), rule).unwrap())
        });
        check(&|p| Box::new(Muon::with_groups(decayed(p), MuonConfig::default()).unwrap()));
    }
}
