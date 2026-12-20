use super::error::{OptimResult, require};
use super::rule::{RuleOptimizer, StepHyper, UpdateRule, slot_or};
use crate::tensor::{RuleUpdate, Tensor};

/// Hyperparameters for [`Lion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LionConfig {
    pub lr: f64,
    /// Interpolation between momentum and gradient for the update direction.
    pub beta1: f64,
    /// Decay of the momentum.
    pub beta2: f64,
}

impl Default for LionConfig {
    fn default() -> Self {
        LionConfig {
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.99,
        }
    }
}

/// Lion: the sign of an interpolated momentum, with decoupled weight decay from the
/// parameter groups.
pub type Lion = RuleOptimizer<LionConfig>;

const SLOTS: [&str; 1] = ["exp_avg"];

impl UpdateRule for LionConfig {
    fn validate(&self) -> OptimResult<()> {
        require(self.lr >= 0.0 && self.lr.is_finite(), "lr", self.lr)?;
        require((0.0..1.0).contains(&self.beta1), "beta1", self.beta1)?;
        require((0.0..1.0).contains(&self.beta2), "beta2", self.beta2)
    }

    fn lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn slots(&self) -> &'static [&'static str] {
        &SLOTS
    }

    fn slot_dims(&self, _slot: usize, param: &[usize]) -> Option<Vec<usize>> {
        Some(param.to_vec())
    }

    fn update(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<Tensor> {
        let momentum = match state[0].take() {
            Some(momentum) => momentum,
            None => Tensor::zeros(w.dims(), numina::DType::F32, &w.device())?,
        };
        let direction = momentum
            .mul_scalar(self.beta1)?
            .add(&grad.mul_scalar(1.0 - self.beta1)?)?
            .sign()?;
        let decayed = w.mul_scalar(1.0 - hyper.lr * hyper.weight_decay)?;
        let next = decayed.sub(&direction.mul_scalar(hyper.lr)?)?;
        state[0] = Some(
            momentum
                .mul_scalar(self.beta2)?
                .add(&grad.mul_scalar(1.0 - self.beta2)?)?,
        );
        Ok(next)
    }

    fn update_in_place(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<bool> {
        let momentum = slot_or(state, 0, || {
            Ok(Tensor::zeros(w.dims(), numina::DType::F32, &w.device())?)
        })?;
        let update = RuleUpdate::Lion {
            lr: hyper.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            keep: 1.0 - hyper.lr * hyper.weight_decay,
        };
        w.rule_update_(grad, &[&momentum], &update)?;
        Ok(true)
    }
}
