use std::hash::Hasher;
use std::sync::Arc;

use crate::optim::hyper::{Hyper, feed_hyper};
use crate::optim::state::map_slot;
use crate::tensor::Tensor;
use crate::tree::{Mapper, Tree, TreeResult};

/// [`Adam`](super::Adam) state for one parameter tree, a tree whose leaves are named
/// `exp_avg.<param>`, `exp_avg_sq.<param>` and `master.<param>` for every trained
/// parameter (`master` only where master weights are kept), then `step` and `skipped`.
#[derive(Debug, Clone)]
pub struct AdamState {
    pub(super) exp_avg: Vec<Option<Tensor>>,
    pub(super) exp_avg_sq: Vec<Option<Tensor>>,
    pub(super) master: Vec<Option<Tensor>>,
    pub(super) step: Tensor,
    pub(super) skipped: Tensor,
    pub(super) names: Arc<[String]>,
    pub(super) hyper: Arc<[Hyper]>,
    pub(super) warned_shared: bool,
}

impl AdamState {
    /// Updates run so far, skipped ones included, as one `f32`.
    pub fn step(&self) -> &Tensor {
        &self.step
    }

    /// Updates among [`step`](Self::step) that an overflow flag turned into no-ops, as one
    /// `f32`; bias correction counts the others.
    pub fn skipped(&self) -> &Tensor {
        &self.skipped
    }

    /// How each parameter trains.
    pub fn hyper(&self) -> &[Hyper] {
        &self.hyper
    }
}

impl Tree for AdamState {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<AdamState> {
        let n = self.names.len();
        let (mut exp_avg, mut exp_avg_sq, mut master) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let slots = self.exp_avg.iter().zip(&self.exp_avg_sq).zip(&self.master);
        for (name, ((m1, v), w)) in self.names.iter().zip(slots) {
            exp_avg.push(map_slot(m, "exp_avg", name, m1)?);
            exp_avg_sq.push(map_slot(m, "exp_avg_sq", name, v)?);
            master.push(map_slot(m, "master", name, w)?);
        }
        Ok(AdamState {
            exp_avg,
            exp_avg_sq,
            master,
            step: m.field("step", &self.step)?,
            skipped: m.field("skipped", &self.skipped)?,
            names: self.names.clone(),
            hyper: self.hyper.clone(),
            warned_shared: self.warned_shared,
        })
    }

    fn statics(&self, state: &mut dyn Hasher) {
        feed_hyper(&self.names, &self.hyper, state);
        self.exp_avg.statics(state);
        self.exp_avg_sq.statics(state);
        self.master.statics(state);
    }
}
