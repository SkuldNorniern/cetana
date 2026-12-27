use std::hash::Hasher;

use crate::optim::hyper::{Hyper, feed_hyper};
use crate::optim::state::{key, next_leaf, rebuild_slot};
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeError};

/// [`Sgd`](super::Sgd) state for one parameter tree, a tree whose leaves are named
/// `momentum_buffer.<param>` for every trained parameter when there is momentum, then
/// `step`.
#[derive(Debug, Clone)]
pub struct SgdState {
    pub(super) momentum_buffer: Vec<Option<Tensor>>,
    pub(super) step: Tensor,
    pub(super) names: Vec<String>,
    pub(super) hyper: Vec<Hyper>,
}

impl SgdState {
    /// Updates applied so far as one `f32`.
    pub fn step(&self) -> &Tensor {
        &self.step
    }

    /// How each parameter trains.
    pub fn hyper(&self) -> &[Hyper] {
        &self.hyper
    }
}

impl Tree for SgdState {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.extend(self.momentum_buffer.iter().flatten().cloned());
        out.push(self.step.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> Result<SgdState, TreeError> {
        let momentum_buffer = self
            .momentum_buffer
            .iter()
            .map(|slot| rebuild_slot(slot, leaves))
            .collect::<Result<_, _>>()?;
        Ok(SgdState {
            momentum_buffer,
            step: next_leaf(leaves)?,
            names: self.names.clone(),
            hyper: self.hyper.clone(),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for (name, slot) in self.names.iter().zip(&self.momentum_buffer) {
            if slot.is_some() {
                out.push(key(prefix, "momentum_buffer", name));
            }
        }
        out.push(key(prefix, "step", ""));
    }

    fn statics(&self, state: &mut dyn Hasher) {
        feed_hyper(&self.names, &self.hyper, state);
        self.momentum_buffer.statics(state);
    }
}
