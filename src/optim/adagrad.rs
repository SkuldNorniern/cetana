use super::error::{OptimResult, require};
use super::rule::{RuleOptimizer, StepHyper, UpdateRule, slot_or};
use crate::tensor::{RuleUpdate, Tensor};

/// Hyperparameters for [`Adagrad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdagradConfig {
    pub lr: f64,
    /// The rate becomes `lr / (1 + (step - 1) * lr_decay)`.
    pub lr_decay: f64,
    pub eps: f64,
    pub initial_accumulator: f64,
}

impl Default for AdagradConfig {
    fn default() -> Self {
        AdagradConfig {
            lr: 1e-2,
            lr_decay: 0.0,
            eps: 1e-10,
            initial_accumulator: 0.0,
        }
    }
}

/// Adagrad with L2 weight decay from the parameter groups.
pub type Adagrad = RuleOptimizer<AdagradConfig>;

const SLOTS: [&str; 1] = ["sum"];

impl UpdateRule for AdagradConfig {
    fn validate(&self) -> OptimResult<()> {
        require(self.lr >= 0.0 && self.lr.is_finite(), "lr", self.lr)?;
        require(self.lr_decay >= 0.0, "lr_decay", self.lr_decay)?;
        require(self.eps > 0.0, "eps", self.eps)?;
        require(
            self.initial_accumulator >= 0.0,
            "initial_accumulator",
            self.initial_accumulator,
        )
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
        let mut g = grad.clone();
        if hyper.weight_decay != 0.0 {
            g = g.add(&w.mul_scalar(hyper.weight_decay)?)?;
        }
        let sum = match state[0].take() {
            Some(sum) => sum,
            None => Tensor::full(
                w.dims(),
                self.initial_accumulator,
                numina::DType::F32,
                &w.device(),
            )?,
        };
        let sum = sum.add(&g.mul(&g)?)?;
        let rate = hyper.lr / (1.0 + f64::from(hyper.step - 1) * self.lr_decay);
        let step = g
            .div(&sum.sqrt()?.add_scalar(self.eps)?)?
            .mul_scalar(rate)?;
        let next = w.sub(&step)?;
        state[0] = Some(sum);
        Ok(next)
    }

    fn update_in_place(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<bool> {
        let sum = slot_or(state, 0, || {
            Ok(Tensor::full(
                w.dims(),
                self.initial_accumulator,
                numina::DType::F32,
                &w.device(),
            )?)
        })?;
        let update = RuleUpdate::Adagrad {
            rate: hyper.lr / (1.0 + f64::from(hyper.step - 1) * self.lr_decay),
            eps: self.eps,
            l2: hyper.weight_decay,
        };
        w.rule_update_(grad, &[&sum], &update)?;
        Ok(true)
    }
}
