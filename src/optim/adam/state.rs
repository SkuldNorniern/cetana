use std::collections::BTreeMap;

use super::{Adam, AdamCore, AdamW, Moments};
use crate::optim::error::OptimResult;
use crate::optim::state::{check_names, reject_unknown, step_tensor, take_buffer, take_step};
use crate::tensor::Tensor;

const EXP_AVG: &str = "exp_avg";
const EXP_AVG_SQ: &str = "exp_avg_sq";
const STEP: &str = "step";
const MASTER: &str = "master";

impl AdamCore {
    fn state_dict(&self, names: &[String]) -> OptimResult<BTreeMap<String, Tensor>> {
        check_names(&self.params, names)?;
        let mut out = BTreeMap::new();
        for (name, moments) in names.iter().zip(&self.state) {
            let Some(moments) = moments else { continue };
            out.insert(format!("{EXP_AVG}.{name}"), moments.m.copy()?);
            out.insert(format!("{EXP_AVG_SQ}.{name}"), moments.v.copy()?);
            out.insert(
                format!("{STEP}.{name}"),
                step_tensor(moments.applied_steps()?)?,
            );
            if let Some(master) = &moments.master {
                out.insert(format!("{MASTER}.{name}"), master.copy()?);
            }
        }
        Ok(out)
    }

    fn load_state_dict(
        &mut self,
        names: &[String],
        state: &BTreeMap<String, Tensor>,
    ) -> OptimResult<()> {
        check_names(&self.params, names)?;
        let mut known = Vec::new();
        let mut next = Vec::with_capacity(names.len());
        for (name, param) in names.iter().zip(&self.params) {
            let keys = [EXP_AVG, EXP_AVG_SQ, STEP].map(|kind| format!("{kind}.{name}"));
            let present = keys.iter().filter(|key| state.contains_key(*key)).count();
            known.extend(keys.iter().cloned());
            let master_key = format!("{MASTER}.{name}");
            if self.master_weights {
                known.push(master_key.clone());
            }
            next.push(if present == 0 {
                None
            } else {
                Some(Moments {
                    m: take_buffer(state, &keys[0], param)?,
                    v: take_buffer(state, &keys[1], param)?,
                    master: if self.master_weights && state.contains_key(&master_key) {
                        Some(take_buffer(state, &master_key, param)?)
                    } else {
                        None
                    },
                    steps: take_step(state, &keys[2])?,
                    skipped: None,
                })
            });
        }
        reject_unknown(state, &known)?;
        self.state = next;
        Ok(())
    }
}

impl Adam {
    /// Moments as `exp_avg.<name>` and `exp_avg_sq.<name>` plus an i32 scalar
    /// `step.<name>` for every parameter that has been stepped, and the `f32` master copy
    /// as `master.<name>` where the optimizer keeps one. `names` pairs with the
    /// parameters the optimizer was built from, for example from `Module::parameters`.
    /// Hyperparameters and the learning rate are not stored.
    pub fn state_dict(&self, names: &[String]) -> OptimResult<BTreeMap<String, Tensor>> {
        self.0.state_dict(names)
    }

    /// Replace the moments from a [`state_dict`](Self::state_dict). A parameter has all of
    /// its three entries or none; shapes must match and no other keys may be present. The
    /// optimizer is untouched on error.
    pub fn load_state_dict(
        &mut self,
        names: &[String],
        state: &BTreeMap<String, Tensor>,
    ) -> OptimResult<()> {
        self.0.load_state_dict(names, state)
    }
}

impl AdamW {
    /// Moments as `exp_avg.<name>` and `exp_avg_sq.<name>` plus an i32 scalar
    /// `step.<name>` for every parameter that has been stepped, and the `f32` master copy
    /// as `master.<name>` where the optimizer keeps one. `names` pairs with the
    /// parameters the optimizer was built from, for example from `Module::parameters`.
    /// Hyperparameters and the learning rate are not stored.
    pub fn state_dict(&self, names: &[String]) -> OptimResult<BTreeMap<String, Tensor>> {
        self.0.state_dict(names)
    }

    /// Replace the moments from a [`state_dict`](Self::state_dict). A parameter has all of
    /// its three entries or none; shapes must match and no other keys may be present. The
    /// optimizer is untouched on error.
    pub fn load_state_dict(
        &mut self,
        names: &[String],
        state: &BTreeMap<String, Tensor>,
    ) -> OptimResult<()> {
        self.0.load_state_dict(names, state)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::autodiff::Var;
    use crate::checkpoint::{self, temp_path};
    use crate::device::Device;
    use crate::nn::gpu_device;
    use crate::optim::{AdamConfig, OptimError, Optimizer};
    use numina::DType;

    fn params(device: &Device) -> Vec<Var> {
        let t = |v: &[f32], dims: &[usize]| Tensor::from_slice(v, dims, device).unwrap();
        vec![
            Var::parameter(t(&[1.0, -2.0, 0.5], &[3])),
            Var::parameter(t(&[0.1, 0.2, 0.3, 0.4], &[2, 2])),
        ]
    }

    fn feed(params: &[Var], round: usize) {
        for (i, p) in params.iter().enumerate() {
            let n = p.value().numel();
            let g: Vec<f32> = (0..n)
                .map(|k| ((k + i + round) as f32 * 0.37).sin())
                .collect();
            let g = Tensor::from_slice(&g, &p.dims(), &Device::cpu()).unwrap();
            p.set_grad(Some(g.to(&p.device()).unwrap()));
        }
    }

    fn values(params: &[Var]) -> Vec<Vec<f32>> {
        params
            .iter()
            .map(|p| p.value().to_vec::<f32>().unwrap())
            .collect()
    }

    fn copies(params: &[Var]) -> Vec<Var> {
        params
            .iter()
            .map(|p| Var::parameter(p.value().copy().unwrap()))
            .collect()
    }

    fn names() -> Vec<String> {
        vec!["w".to_owned(), "layer.b".to_owned()]
    }

    fn resume_matches(device: &Device, decoupled: bool, label: &str) {
        let config = AdamConfig {
            lr: 0.05,
            weight_decay: 0.1,
            ..AdamConfig::default()
        };
        let a_params = params(device);
        let mut a = AdamCore::new(a_params.clone(), config, decoupled).unwrap();
        for round in 0..3 {
            feed(&a_params, round);
            a.run(None).unwrap();
        }
        let path = temp_path(label);
        let saved = a.state_dict(&names()).unwrap();
        checkpoint::save(&path, &saved, None).unwrap();
        let before: Vec<Vec<f32>> = saved
            .values()
            .filter(|t| t.dtype() == DType::F32)
            .map(|t| t.to_vec().unwrap())
            .collect();

        let b_params = copies(&a_params);
        let mut b = AdamCore::new(b_params.clone(), config, decoupled).unwrap();
        let (state, _) = checkpoint::load(&path, device).unwrap();
        let _ = fs::remove_file(&path);
        b.load_state_dict(&names(), &state).unwrap();
        for round in 3..6 {
            feed(&a_params, round);
            feed(&b_params, round);
            a.run(None).unwrap();
            b.run(None).unwrap();
            assert_eq!(values(&a_params), values(&b_params));
        }
        let fresh_params = copies(&a_params);
        let mut fresh = AdamCore::new(fresh_params.clone(), config, decoupled).unwrap();
        feed(&a_params, 6);
        feed(&fresh_params, 6);
        a.run(None).unwrap();
        fresh.run(None).unwrap();
        assert_ne!(values(&a_params), values(&fresh_params));
        let after: Vec<Vec<f32>> = saved
            .values()
            .filter(|t| t.dtype() == DType::F32)
            .map(|t| t.to_vec().unwrap())
            .collect();
        assert_eq!(before, after);
    }

    #[test]
    fn resumed_adam_continues_identically() {
        for decoupled in [false, true] {
            resume_matches(&Device::cpu(), decoupled, &format!("adam-cpu-{decoupled}"));
            if let Some(gpu) = gpu_device() {
                resume_matches(&gpu, decoupled, &format!("adam-gpu-{decoupled}"));
            }
        }
    }

    #[test]
    fn load_rejects_inconsistent_state() {
        let cpu = Device::cpu();
        let p = params(&cpu);
        let mut adam = Adam::new(p.clone(), AdamConfig::default()).unwrap();
        feed(&p, 0);
        adam.step().unwrap();
        let state = adam.state_dict(&names()).unwrap();
        assert_eq!(state.len(), 6);
        assert!(matches!(
            adam.load_state_dict(&names()[..1], &state),
            Err(OptimError::StateNameCount { .. })
        ));
        let mut partial = state.clone();
        partial.remove("step.w");
        assert!(matches!(
            adam.load_state_dict(&names(), &partial),
            Err(OptimError::StateMissing { .. })
        ));
        let mut stray = state.clone();
        stray.insert("exp_avg.other".to_owned(), state["exp_avg.w"].clone());
        assert!(matches!(
            adam.load_state_dict(&names(), &stray),
            Err(OptimError::StateUnexpected { .. })
        ));
        let mut shaped = state.clone();
        shaped.insert("exp_avg.w".to_owned(), state["exp_avg.layer.b"].clone());
        assert!(matches!(
            adam.load_state_dict(&names(), &shaped),
            Err(OptimError::StateShape { .. })
        ));
        let mut negative = state.clone();
        negative.insert("step.w".to_owned(), step_tensor(-1).unwrap());
        assert!(matches!(
            adam.load_state_dict(&names(), &negative),
            Err(OptimError::StateStep { .. })
        ));
        assert_eq!(adam.state_dict(&names()).unwrap().len(), 6);
        adam.load_state_dict(&names(), &BTreeMap::new()).unwrap();
        assert!(adam.state_dict(&names()).unwrap().is_empty());
    }
}
