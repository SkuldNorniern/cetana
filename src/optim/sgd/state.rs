use std::hash::Hasher;
use std::sync::Arc;

use crate::optim::hyper::{Hyper, feed_hyper};
use crate::optim::state::map_slot;
use crate::tensor::Tensor;
use crate::tree::{Mapper, Tree, TreeResult};

/// [`Sgd`](super::Sgd) state for one parameter tree, a tree whose leaves are named
/// `momentum_buffer.<param>` for every trained parameter when there is momentum, then
/// `step`.
#[derive(Debug, Clone)]
pub struct SgdState {
    pub(super) momentum_buffer: Vec<Option<Tensor>>,
    pub(super) step: Tensor,
    pub(super) names: Arc<[String]>,
    pub(super) hyper: Arc<[Hyper]>,
    pub(super) warned_shared: bool,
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
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<SgdState> {
        let momentum_buffer = self
            .names
            .iter()
            .zip(&self.momentum_buffer)
            .map(|(name, slot)| map_slot(m, "momentum_buffer", name, slot))
            .collect::<TreeResult<_>>()?;
        Ok(SgdState {
            momentum_buffer,
            step: m.field("step", &self.step)?,
            names: self.names.clone(),
            hyper: self.hyper.clone(),
            warned_shared: self.warned_shared,
        })
    }

    fn statics(&self, state: &mut dyn Hasher) {
        feed_hyper(&self.names, &self.hyper, state);
        self.momentum_buffer.statics(state);
    }
}
