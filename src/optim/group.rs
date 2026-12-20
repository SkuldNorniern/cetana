use std::iter::repeat_n;

use super::error::{OptimResult, require};
use crate::autodiff::Var;

/// Parameters that share a weight decay, such as the matrices of a model while its biases
/// and norm scales get none.
#[derive(Debug, Clone)]
pub struct ParamGroup {
    pub params: Vec<Var>,
    /// Replaces the optimizer config's `weight_decay` for these parameters.
    pub weight_decay: f64,
}

impl ParamGroup {
    /// Group of `params` decaying by `weight_decay`.
    pub fn new(params: Vec<Var>, weight_decay: f64) -> ParamGroup {
        ParamGroup {
            params,
            weight_decay,
        }
    }
}

pub(super) fn flatten(groups: Vec<ParamGroup>) -> OptimResult<(Vec<Var>, Vec<f64>)> {
    let mut params = Vec::new();
    let mut decay = Vec::new();
    for group in groups {
        require(
            group.weight_decay >= 0.0,
            "weight_decay",
            group.weight_decay,
        )?;
        decay.extend(repeat_n(group.weight_decay, group.params.len()));
        params.extend(group.params);
    }
    Ok((params, decay))
}
