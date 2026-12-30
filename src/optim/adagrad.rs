use numina::DType;

use super::error::{OptimResult, require};
use super::rule::{ElementRule, HostRule, HostStep, RuleOptimizer, StepHyper, UpdateRule, slot};
use crate::device::Device;
use crate::tensor::{RuleUpdate, Tensor};

/// Hyperparameters for [`Adagrad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdagradConfig {
    /// The rate becomes `lr / (1 + (step - 1) * lr_decay)`.
    pub lr_decay: f64,
    pub eps: f64,
    pub initial_accumulator: f64,
}

impl Default for AdagradConfig {
    fn default() -> Self {
        AdagradConfig {
            lr_decay: 0.0,
            eps: 1e-10,
            initial_accumulator: 0.0,
        }
    }
}

/// Adagrad with L2 weight decay from [`Hyper`](super::Hyper).
pub type Adagrad = RuleOptimizer<AdagradConfig>;

const SLOTS: [&str; 1] = ["sum"];

impl UpdateRule for AdagradConfig {
    fn validate(&self) -> OptimResult<()> {
        require(self.lr_decay >= 0.0, "lr_decay", self.lr_decay)?;
        require(self.eps > 0.0, "eps", self.eps)?;
        require(
            self.initial_accumulator >= 0.0,
            "initial_accumulator",
            self.initial_accumulator,
        )
    }

    fn slots(&self) -> &'static [&'static str] {
        &SLOTS
    }

    fn slot_dims(&self, _slot: usize, param: &[usize]) -> Option<Vec<usize>> {
        Some(param.to_vec())
    }

    fn slot_init(&self, _slot: usize, dims: &[usize], device: &Device) -> OptimResult<Tensor> {
        Ok(Tensor::full(
            dims,
            self.initial_accumulator,
            DType::F32,
            device,
        )?)
    }

    fn update(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<Tensor> {
        let mut g = grad.clone();
        if hyper.weight_decay != 0.0 {
            g = g.add(&w.mul_scalar(hyper.weight_decay)?)?;
        }
        let sum = slot(state, 0, SLOTS[0])?.add(&g.mul(&g)?)?;
        let slowdown = hyper
            .step
            .add_scalar(-1.0)?
            .mul_scalar(self.lr_decay)?
            .add_scalar(1.0)?;
        let rate = hyper.lr.div(&slowdown)?;
        let step = g.div(&sum.sqrt()?.add_scalar(self.eps)?)?.mul(&rate)?;
        state[0] = Some(sum);
        Ok(w.sub(&step)?)
    }

    fn update_in_place(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &[Option<Tensor>],
        hyper: &HostStep,
    ) -> OptimResult<bool> {
        let sum = slot(state, 0, SLOTS[0])?;
        let update = RuleUpdate::Adagrad {
            rate: hyper.lr / (1.0 + f64::from(hyper.step - 1) * self.lr_decay),
            eps: self.eps,
            l2: hyper.weight_decay,
        };
        w.rule_update_(grad, &[&sum], &update)?;
        Ok(true)
    }

    fn host_rule(&self, hyper: &HostStep) -> Option<HostRule> {
        let slowdown = (hyper.step as f32 + -1.0) * self.lr_decay as f32 + 1.0;
        Some(HostRule(ElementRule::Adagrad {
            rate: hyper.lr as f32 / slowdown,
            l2: (hyper.weight_decay != 0.0).then_some(hyper.weight_decay as f32),
            eps: self.eps as f32,
        }))
    }
}
