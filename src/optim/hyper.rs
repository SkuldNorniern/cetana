use std::hash::{Hash, Hasher};

use super::error::{OptimResult, require};

/// How one parameter trains, given per leaf to [`Optimizer::init_with`]: for example no
/// weight decay on biases and norm scales, a smaller rate for embeddings, and frozen
/// batch-norm running statistics.
///
/// [`Optimizer::init_with`]: super::Optimizer::init_with
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hyper {
    /// Multiplies the learning rate passed to each update.
    pub lr_scale: f64,
    /// Replaces the optimizer config's weight decay.
    pub weight_decay: f64,
    /// Never changed by an update and given no state.
    pub frozen: bool,
}

impl Default for Hyper {
    fn default() -> Self {
        Hyper {
            lr_scale: 1.0,
            weight_decay: 0.0,
            frozen: false,
        }
    }
}

impl Hyper {
    /// Trained at the full rate with `weight_decay`.
    pub fn decay(weight_decay: f64) -> Hyper {
        Hyper {
            weight_decay,
            ..Hyper::default()
        }
    }

    /// Left as it is.
    pub fn frozen() -> Hyper {
        Hyper {
            frozen: true,
            ..Hyper::default()
        }
    }

    pub(super) fn validate(&self) -> OptimResult<()> {
        require(
            self.weight_decay >= 0.0 && self.weight_decay.is_finite(),
            "weight_decay",
            self.weight_decay,
        )?;
        require(
            self.lr_scale >= 0.0 && self.lr_scale.is_finite(),
            "lr_scale",
            self.lr_scale,
        )
    }
}

/// Feed `state` the parameter names and hyperparameters an optimizer state was built for.
pub(super) fn feed_hyper(names: &[String], hyper: &[Hyper], mut state: &mut dyn Hasher) {
    names.hash(&mut state);
    for h in hyper {
        h.lr_scale.to_bits().hash(&mut state);
        h.weight_decay.to_bits().hash(&mut state);
        h.frozen.hash(&mut state);
    }
}
