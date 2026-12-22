use super::error::{OptimResult, require};
use super::rule::{RuleOptimizer, StepHyper, UpdateRule, decay_keep, slot};
use crate::tensor::Tensor;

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
            let row_mean = row.mean(&[rank - 2], true)?;
            let r_factor = row
                .unsqueeze(rank - 1)?
                .div(&row_mean.unsqueeze(rank - 1)?)?;
            let r_factor = r_factor.rsqrt()?;
            let c_factor = col.unsqueeze(rank - 2)?.rsqrt()?;
            let scaled = grad.mul(&r_factor)?.mul(&c_factor)?;
            state[0] = Some(row);
            state[1] = Some(col);
            scaled
        } else {
            let full = blend(slot(state, 2, SLOTS[2])?, squared)?;
            let scaled = grad.mul(&full.rsqrt()?)?;
            state[2] = Some(full);
            scaled
        };
        let axes: Vec<usize> = (0..rank).collect();
        let rms = scaled.mul(&scaled)?.mean(&axes, false)?.sqrt()?;
        let divisor = rms.div_scalar(self.clip_threshold)?.maximum_scalar(1.0)?;
        let update = scaled.div(&divisor)?;
        let decayed = w.mul(&decay_keep(hyper)?)?;
        Ok(decayed.sub(&update.mul(&hyper.lr)?)?)
    }
}
