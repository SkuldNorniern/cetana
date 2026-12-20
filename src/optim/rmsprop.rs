use super::error::{OptimResult, require};
use super::rule::{RuleOptimizer, StepHyper, UpdateRule, slot_or};
use crate::tensor::{RuleUpdate, Tensor};

/// Hyperparameters for [`RmsProp`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsPropConfig {
    pub lr: f64,
    /// Decay of the running average of squared gradients.
    pub alpha: f64,
    pub eps: f64,
    pub momentum: f64,
    /// Normalise by the variance of the gradient instead of its second moment.
    pub centered: bool,
}

impl Default for RmsPropConfig {
    fn default() -> Self {
        RmsPropConfig {
            lr: 1e-2,
            alpha: 0.99,
            eps: 1e-8,
            momentum: 0.0,
            centered: false,
        }
    }
}

/// RMSprop with optional momentum and centering, and L2 weight decay from the parameter
/// groups.
pub type RmsProp = RuleOptimizer<RmsPropConfig>;

const SLOTS: [&str; 3] = ["square_avg", "grad_avg", "momentum_buffer"];

impl UpdateRule for RmsPropConfig {
    fn validate(&self) -> OptimResult<()> {
        require(self.lr >= 0.0 && self.lr.is_finite(), "lr", self.lr)?;
        require((0.0..1.0).contains(&self.alpha), "alpha", self.alpha)?;
        require(self.eps > 0.0, "eps", self.eps)?;
        require(self.momentum >= 0.0, "momentum", self.momentum)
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

    fn slot_dims(&self, slot: usize, param: &[usize]) -> Option<Vec<usize>> {
        let used = match slot {
            0 => true,
            1 => self.centered,
            _ => self.momentum > 0.0,
        };
        used.then(|| param.to_vec())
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
        let keep = 1.0 - self.alpha;
        let zeros = || Tensor::zeros(w.dims(), numina::DType::F32, &w.device());
        let previous = match state[0].take() {
            Some(previous) => previous,
            None => zeros()?,
        };
        let square_avg = previous
            .mul_scalar(self.alpha)?
            .add(&g.mul(&g)?.mul_scalar(keep)?)?;
        let mut denominator = square_avg.clone();
        let mut grad_avg = None;
        if self.centered {
            let previous = match state[1].take() {
                Some(previous) => previous,
                None => zeros()?,
            };
            let mean = previous.mul_scalar(self.alpha)?.add(&g.mul_scalar(keep)?)?;
            denominator = denominator.sub(&mean.mul(&mean)?)?;
            grad_avg = Some(mean);
        }
        let scaled = g.div(&denominator.sqrt()?.add_scalar(self.eps)?)?;
        let (direction, buffer) = if self.momentum > 0.0 {
            let previous = match state[2].take() {
                Some(previous) => previous,
                None => zeros()?,
            };
            let buffer = previous.mul_scalar(self.momentum)?.add(&scaled)?;
            (buffer.clone(), Some(buffer))
        } else {
            (scaled, None)
        };
        let next = w.sub(&direction.mul_scalar(hyper.lr)?)?;
        state[0] = Some(square_avg);
        state[1] = grad_avg;
        state[2] = buffer;
        Ok(next)
    }

    fn update_in_place(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<bool> {
        let zeros = || Ok(Tensor::zeros(w.dims(), numina::DType::F32, &w.device())?);
        let mut slots = vec![slot_or(state, 0, zeros)?];
        if self.centered {
            slots.push(slot_or(state, 1, zeros)?);
        }
        if self.momentum > 0.0 {
            slots.push(slot_or(state, 2, zeros)?);
        }
        let refs: Vec<&Tensor> = slots.iter().collect();
        let update = RuleUpdate::RmsProp {
            lr: hyper.lr,
            alpha: self.alpha,
            eps: self.eps,
            momentum: self.momentum,
            l2: hyper.weight_decay,
            centered: self.centered,
        };
        w.rule_update_(grad, &refs, &update)?;
        Ok(true)
    }
}
