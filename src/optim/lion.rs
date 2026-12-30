use super::error::{OptimResult, require};
use super::rule::{
    ElementRule, HostRule, HostStep, RuleOptimizer, StepHyper, UpdateRule, decay_keep, slot,
};
use crate::tensor::{RuleUpdate, Tensor};

/// Hyperparameters for [`Lion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LionConfig {
    /// Interpolation between momentum and gradient for the update direction.
    pub beta1: f64,
    /// Decay of the momentum.
    pub beta2: f64,
}

impl Default for LionConfig {
    fn default() -> Self {
        LionConfig {
            beta1: 0.9,
            beta2: 0.99,
        }
    }
}

/// Lion: the sign of an interpolated momentum, with decoupled weight decay from
/// [`Hyper`](super::Hyper).
pub type Lion = RuleOptimizer<LionConfig>;

const SLOTS: [&str; 1] = ["exp_avg"];

impl UpdateRule for LionConfig {
    fn validate(&self) -> OptimResult<()> {
        require((0.0..1.0).contains(&self.beta1), "beta1", self.beta1)?;
        require((0.0..1.0).contains(&self.beta2), "beta2", self.beta2)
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
        let momentum = slot(state, 0, SLOTS[0])?;
        let direction = momentum
            .mul_scalar(self.beta1)?
            .add(&grad.mul_scalar(1.0 - self.beta1)?)?
            .sign()?;
        let decayed = w.mul(&decay_keep(hyper)?)?;
        let next = decayed.sub(&direction.mul(&hyper.lr)?)?;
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
        state: &[Option<Tensor>],
        hyper: &HostStep,
    ) -> OptimResult<bool> {
        let momentum = slot(state, 0, SLOTS[0])?;
        let update = RuleUpdate::Lion {
            lr: hyper.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            keep: 1.0 - hyper.lr * hyper.weight_decay,
        };
        w.rule_update_(grad, &[&momentum], &update)?;
        Ok(true)
    }

    fn host_rule(&self, hyper: &HostStep) -> Option<HostRule> {
        let lr = hyper.lr as f32;
        Some(HostRule(ElementRule::Lion {
            lr,
            keep: lr * -hyper.weight_decay as f32 + 1.0,
            beta1: self.beta1 as f32,
            rest1: (1.0 - self.beta1) as f32,
            beta2: self.beta2 as f32,
            rest2: (1.0 - self.beta2) as f32,
        }))
    }
}
