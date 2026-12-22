use std::collections::BTreeMap;

use crate::tensor::Tensor;

mod adafactor;
mod adagrad;
mod adam;
mod clip;
mod ema;
mod error;
mod group;
mod lion;
mod muon;
mod rmsprop;
mod row_adagrad;
mod rule;
mod scaler;
mod schedule;
mod sgd;
mod state;

pub use adafactor::{Adafactor, AdafactorConfig};
pub use adagrad::{Adagrad, AdagradConfig};
pub use adam::{Adam, AdamConfig};
pub use clip::{clip_grad_norm, clip_grad_value};
pub use ema::Ema;
pub(crate) use error::reject_row_grads;
pub use error::{OptimError, OptimResult};
pub use group::ParamGroup;
pub use lion::{Lion, LionConfig};
pub use muon::{Muon, MuonConfig, MuonLr};
pub use rmsprop::{RmsProp, RmsPropConfig};
pub use row_adagrad::{RowAdagrad, RowAdagradConfig};
pub use rule::{RuleOptimizer, StepHyper, UpdateRule};
pub use scaler::{GradScaler, ScalerConfig};
pub use schedule::{
    Constant, Cosine, CosineWarmRestarts, LinearWarmup, LrSchedule, OneCycle, Polynomial, StepDecay,
};
pub use sgd::{Sgd, SgdConfig};

/// Updates parameters from their accumulated gradients.
///
/// State is kept in f32 on each parameter's device and parameters are updated in their
/// own dtype, so bf16 and f16 parameters round after every step unless the optimizer is
/// built with master weights, which keep an f32 copy to accumulate in. Parameters without
/// a gradient are skipped.
pub trait Optimizer {
    /// Apply one update to every parameter that has a gradient.
    fn step(&mut self) -> OptimResult<()>;

    /// Like [`step`](Optimizer::step) but changing nothing when the one-element `f32`
    /// tensor `found_inf` is not zero, as left by [`GradScaler::unscale_`]. Adam
    /// reads the flag inside its fused kernels, with no host read, and still counts the
    /// step for bias correction; parameters it updates unfused and every SGD parameter
    /// read the flag on the host.
    fn step_unless_inf(&mut self, found_inf: &Tensor) -> OptimResult<()>;

    /// Drop the gradient of every parameter.
    fn zero_grad(&self);

    /// Current base learning rate; a group steps at this times its `lr_scale`.
    fn lr(&self) -> f64;

    /// Replace the base learning rate, which every group's `lr_scale` still multiplies.
    fn set_lr(&mut self, lr: f64);

    /// Per-parameter state keyed by kind and name, `names` pairing with the parameters the
    /// optimizer was built from, for example from `Module::parameters`. Hyperparameters and
    /// the learning rate are not stored.
    fn state_dict(&self, names: &[String]) -> OptimResult<BTreeMap<String, Tensor>>;

    /// Replace the per-parameter state from a [`state_dict`](Optimizer::state_dict); the
    /// optimizer is untouched on error.
    fn load_state_dict(
        &mut self,
        names: &[String],
        state: &BTreeMap<String, Tensor>,
    ) -> OptimResult<()>;
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::autodiff::{Var, functional};
    use crate::device::Device;
    use crate::nn::{Activation, Linear, Module, Sequential, gpu_device};
    use crate::tensor::Tensor;

    fn train_xor(device: &Device) -> (f64, f64) {
        let mut net = Sequential::new()
            .push(Linear::new(2, 16, true, 3, DType::F32, &Device::cpu()).unwrap())
            .push(Activation::Tanh)
            .push(Linear::new(16, 1, true, 4, DType::F32, &Device::cpu()).unwrap())
            .push(Activation::Sigmoid);
        net.to(device).unwrap();
        let cpu = Device::cpu();
        let x = Tensor::from_vec(
            vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            &[4, 2],
            &cpu,
        )
        .unwrap()
        .to(device)
        .unwrap();
        let y = Tensor::from_vec(vec![0.0f32, 1.0, 1.0, 0.0], &[4, 1], &cpu)
            .unwrap()
            .to(device)
            .unwrap();
        let (x, y) = (Var::new(x), Var::new(y));
        let params = net.parameter_vars();
        let mut adam = Adam::new(params.clone(), AdamConfig::default()).unwrap();
        let schedule = Cosine {
            base: 0.05,
            min: 0.001,
            warmup_steps: 10,
            total_steps: 300,
        };
        let loss_of = |net: &Sequential| {
            let out = net.forward(&x).unwrap();
            functional::mse(&out, &y, functional::Reduction::Mean).unwrap()
        };
        let first = loss_of(&net).value().item::<f32>().unwrap();
        for step in 0..300 {
            schedule.apply(&mut adam, step);
            adam.zero_grad();
            loss_of(&net).backward().unwrap();
            clip_grad_norm(&params, 5.0).unwrap();
            adam.step().unwrap();
        }
        let last = loss_of(&net).value().item::<f32>().unwrap();
        println!("xor on {device:?}: loss {first:.4} -> {last:.5}");
        (f64::from(first), f64::from(last))
    }

    #[test]
    fn mlp_learns_xor_on_cpu() {
        let (first, last) = train_xor(&Device::cpu());
        assert!(last < 0.01 && last < first);
    }

    #[test]
    fn mlp_learns_xor_on_gpu() {
        let Some(gpu) = gpu_device() else { return };
        let (first, last) = train_xor(&gpu);
        assert!(last < 0.01 && last < first);
    }
}
