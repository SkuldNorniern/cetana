use numina::DType;

use super::error::{OptimResult, require};
use super::rule::{HostStep, RuleOptimizer, StepHyper, UpdateRule, decay_keep, slot};
use crate::tensor::{RuleUpdate, Tensor};

/// Hyperparameters for [`Adafactor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdafactorConfig {
    /// Added to the squared gradient before it enters the second moment.
    pub eps: f64,
    /// The update is scaled down so its root mean square is at most this.
    pub clip_threshold: f64,
    /// The second moment decays by `1 - step^decay_rate`; negative.
    pub decay_rate: f64,
}

impl Default for AdafactorConfig {
    fn default() -> Self {
        AdafactorConfig {
            eps: 1e-30,
            clip_threshold: 1.0,
            decay_rate: -0.8,
        }
    }
}

/// Adafactor with an explicit learning rate and no first moment. Parameters of rank two or
/// more keep the second moment as row and column averages over their last two axes;
/// others keep it whole. Weight decay is decoupled and comes from [`Hyper`](super::Hyper).
pub type Adafactor = RuleOptimizer<AdafactorConfig>;

const SLOTS: [&str; 3] = ["exp_avg_sq_row", "exp_avg_sq_col", "exp_avg_sq"];

impl AdafactorConfig {
    /// `grad` over the root of the second moment factored into `row` and `col` averages.
    fn factored(grad: &Tensor, row: &Tensor, col: &Tensor) -> OptimResult<Tensor> {
        let rank = grad.rank();
        let row_mean = row.mean(&[rank - 2], true)?;
        let r_factor = row
            .unsqueeze(rank - 1)?
            .div(&row_mean.unsqueeze(rank - 1)?)?;
        let r_factor = r_factor.rsqrt()?;
        let c_factor = col.unsqueeze(rank - 2)?.rsqrt()?;
        Ok(grad.mul(&r_factor)?.mul(&c_factor)?)
    }

    /// `scaled` shrunk so its root mean square is at most `clip_threshold`.
    fn clipped(&self, scaled: &Tensor) -> OptimResult<Tensor> {
        let axes: Vec<usize> = (0..scaled.rank()).collect();
        let rms = scaled.mul(scaled)?.mean(&axes, false)?.sqrt()?;
        let divisor = rms.div_scalar(self.clip_threshold)?.maximum_scalar(1.0)?;
        Ok(scaled.div(&divisor)?)
    }
}

impl UpdateRule for AdafactorConfig {
    fn validate(&self) -> OptimResult<()> {
        require(self.eps > 0.0, "eps", self.eps)?;
        require(
            self.clip_threshold > 0.0,
            "clip_threshold",
            self.clip_threshold,
        )?;
        require(
            self.decay_rate < 0.0 && self.decay_rate.is_finite(),
            "decay_rate",
            self.decay_rate,
        )
    }

    fn slots(&self) -> &'static [&'static str] {
        &SLOTS
    }

    fn slot_dims(&self, slot: usize, param: &[usize]) -> Option<Vec<usize>> {
        let rank = param.len();
        if rank < 2 {
            return (slot == 2).then(|| param.to_vec());
        }
        let mut dims = param.to_vec();
        match slot {
            0 => {
                dims.remove(rank - 1);
                Some(dims)
            }
            1 => {
                dims.remove(rank - 2);
                Some(dims)
            }
            _ => None,
        }
    }

    fn update(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<Tensor> {
        let dims = w.dims().to_vec();
        let rank = dims.len();
        let beta = hyper
            .step
            .pow_scalar(self.decay_rate)?
            .mul_scalar(-1.0)?
            .add_scalar(1.0)?;
        let rest = beta.mul_scalar(-1.0)?.add_scalar(1.0)?;
        let squared = grad.mul(grad)?.add_scalar(self.eps)?;
        let blend = |old: Tensor, new: Tensor| -> OptimResult<Tensor> {
            Ok(old.mul(&beta)?.add(&new.mul(&rest)?)?)
        };
        let scaled = if rank >= 2 {
            let row = blend(slot(state, 0, SLOTS[0])?, squared.mean(&[rank - 1], false)?)?;
            let col = blend(slot(state, 1, SLOTS[1])?, squared.mean(&[rank - 2], false)?)?;
            let scaled = Self::factored(grad, &row, &col)?;
            state[0] = Some(row);
            state[1] = Some(col);
            scaled
        } else {
            let full = blend(slot(state, 2, SLOTS[2])?, squared)?;
            let scaled = grad.mul(&full.rsqrt()?)?;
            state[2] = Some(full);
            scaled
        };
        let update = self.clipped(&scaled)?;
        let decayed = w.mul(&decay_keep(hyper)?)?;
        Ok(decayed.sub(&update.mul(&hyper.lr)?)?)
    }

    fn update_in_place(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &[Option<Tensor>],
        hyper: &HostStep,
    ) -> OptimResult<bool> {
        let slots: Vec<&Tensor> = state.iter().flatten().collect();
        if !slots.iter().all(|t| t.updates_in_place()) {
            return Ok(false);
        }
        let rank = w.rank();
        let beta = 1.0 - f64::from(hyper.step).powf(self.decay_rate);
        let blend = RuleUpdate::Blend {
            keep: beta,
            rest: 1.0 - beta,
        };
        let grad = grad.to_dtype(DType::F32)?;
        let squared = grad.mul(&grad)?.add_scalar(self.eps)?;
        let scaled = if rank >= 2 {
            let (row, col) = (slot(state, 0, SLOTS[0])?, slot(state, 1, SLOTS[1])?);
            row.rule_update_(&squared.mean(&[rank - 1], false)?, &[], &blend)?;
            col.rule_update_(&squared.mean(&[rank - 2], false)?, &[], &blend)?;
            Self::factored(&grad, &row, &col)?
        } else {
            let full = slot(state, 2, SLOTS[2])?;
            full.rule_update_(&squared, &[], &blend)?;
            grad.mul(&full.rsqrt()?)?
        };
        let apply = RuleUpdate::Apply {
            lr: hyper.lr,
            keep: 1.0 - hyper.lr * hyper.weight_decay,
        };
        w.rule_update_(&self.clipped(&scaled)?, &[], &apply)?;
        Ok(true)
    }
}
