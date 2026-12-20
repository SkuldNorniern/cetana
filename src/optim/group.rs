use std::iter::repeat_n;

use super::error::{OptimResult, require};
use crate::autodiff::Var;

/// Parameters that share a weight decay and a learning rate scale, such as the matrices
/// of a model while its biases and norm scales get no decay.
#[derive(Debug, Clone)]
pub struct ParamGroup {
    pub params: Vec<Var>,
    /// Replaces the optimizer config's `weight_decay` for these parameters.
    pub weight_decay: f64,
    /// Multiplies the optimizer's learning rate for these parameters. [`set_lr`] and
    /// schedulers change the base rate and the scale stays, so the group rate is always
    /// `lr * lr_scale`.
    ///
    /// [`set_lr`]: super::Optimizer::set_lr
    pub lr_scale: f64,
}

impl ParamGroup {
    /// Group of `params` decaying by `weight_decay` at the optimizer's learning rate.
    pub fn new(params: Vec<Var>, weight_decay: f64) -> ParamGroup {
        ParamGroup {
            params,
            weight_decay,
            lr_scale: 1.0,
        }
    }

    /// The same group with its learning rate multiplied by `lr_scale`.
    pub fn with_lr_scale(mut self, lr_scale: f64) -> ParamGroup {
        self.lr_scale = lr_scale;
        self
    }
}

/// Per-parameter hyperparameters taken from its group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Hyper {
    pub decay: f64,
    pub lr_scale: f64,
}

impl Hyper {
    pub(super) fn uniform(decay: f64, count: usize) -> Vec<Hyper> {
        vec![
            Hyper {
                decay,
                lr_scale: 1.0
            };
            count
        ]
    }
}

pub(super) fn flatten(groups: Vec<ParamGroup>) -> OptimResult<(Vec<Var>, Vec<Hyper>)> {
    let mut params = Vec::new();
    let mut hyper = Vec::new();
    for group in groups {
        require(
            group.weight_decay >= 0.0,
            "weight_decay",
            group.weight_decay,
        )?;
        require(
            group.lr_scale >= 0.0 && group.lr_scale.is_finite(),
            "lr_scale",
            group.lr_scale,
        )?;
        let each = Hyper {
            decay: group.weight_decay,
            lr_scale: group.lr_scale,
        };
        hyper.extend(repeat_n(each, group.params.len()));
        params.extend(group.params);
    }
    Ok((params, hyper))
}
