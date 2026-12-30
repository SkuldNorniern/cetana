use super::error::{OptimResult, require};
use super::rule::{ElementRule, HostRule, HostStep, RuleOptimizer, StepHyper, UpdateRule, slot};
use crate::tensor::{RuleUpdate, Tensor};

/// Hyperparameters for [`RmsProp`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsPropConfig {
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
            alpha: 0.99,
            eps: 1e-8,
            momentum: 0.0,
            centered: false,
        }
    }
}

/// RMSprop with optional momentum and centering, and L2 weight decay from [`Hyper`].
///
/// [`Hyper`]: super::Hyper
pub type RmsProp = RuleOptimizer<RmsPropConfig>;

const SLOTS: [&str; 3] = ["square_avg", "grad_avg", "momentum_buffer"];

impl UpdateRule for RmsPropConfig {
    fn validate(&self) -> OptimResult<()> {
        require((0.0..1.0).contains(&self.alpha), "alpha", self.alpha)?;
        require(self.eps > 0.0, "eps", self.eps)?;
        require(self.momentum >= 0.0, "momentum", self.momentum)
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
        let square_avg = slot(state, 0, SLOTS[0])?
            .mul_scalar(self.alpha)?
            .add(&g.mul(&g)?.mul_scalar(keep)?)?;
        let mut denominator = square_avg.clone();
        if self.centered {
            let mean = slot(state, 1, SLOTS[1])?
                .mul_scalar(self.alpha)?
                .add(&g.mul_scalar(keep)?)?;
            denominator = denominator.sub(&mean.mul(&mean)?)?;
            state[1] = Some(mean);
        }
        let mut direction = g.div(&denominator.sqrt()?.add_scalar(self.eps)?)?;
        if self.momentum > 0.0 {
            direction = slot(state, 2, SLOTS[2])?
                .mul_scalar(self.momentum)?
                .add(&direction)?;
            state[2] = Some(direction.clone());
        }
        state[0] = Some(square_avg);
        Ok(w.sub(&direction.mul(&hyper.lr)?)?)
    }

    fn update_in_place(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &[Option<Tensor>],
        hyper: &HostStep,
    ) -> OptimResult<bool> {
        let refs: Vec<&Tensor> = state.iter().flatten().collect();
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

    fn host_rule(&self, hyper: &HostStep) -> Option<HostRule> {
        Some(HostRule(ElementRule::RmsProp {
            lr: hyper.lr as f32,
            l2: (hyper.weight_decay != 0.0).then_some(hyper.weight_decay as f32),
            alpha: self.alpha as f32,
            rest: (1.0 - self.alpha) as f32,
            eps: self.eps as f32,
            centered: self.centered,
            momentum: (self.momentum > 0.0).then_some(self.momentum as f32),
        }))
    }
}
