use std::hash::Hasher;

use crate::optim::hyper::{Hyper, feed_hyper};
use crate::optim::state::{key, next_leaf, rebuild_slot};
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeError};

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
    pub(super) names: Vec<String>,
    pub(super) hyper: Vec<Hyper>,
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
    fn leaves(&self, out: &mut Vec<Tensor>) {
        for i in 0..self.names.len() {
            for slot in [&self.exp_avg[i], &self.exp_avg_sq[i], &self.master[i]] {
                out.extend(slot.iter().cloned());
            }
        }
        out.push(self.step.clone());
        out.push(self.skipped.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> Result<AdamState, TreeError> {
        let n = self.names.len();
        let (mut exp_avg, mut exp_avg_sq, mut master) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for i in 0..n {
            let m = rebuild_slot(&self.exp_avg[i], leaves)?;
            let v = rebuild_slot(&self.exp_avg_sq[i], leaves)?;
            let w = rebuild_slot(&self.master[i], leaves)?;
            exp_avg.push(m);
            exp_avg_sq.push(v);
            master.push(w);
        }
        Ok(AdamState {
            exp_avg,
            exp_avg_sq,
            master,
            step: next_leaf(leaves)?,
            skipped: next_leaf(leaves)?,
            names: self.names.clone(),
            hyper: self.hyper.clone(),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for (i, name) in self.names.iter().enumerate() {
            let slots = [
                ("exp_avg", &self.exp_avg[i]),
                ("exp_avg_sq", &self.exp_avg_sq[i]),
                ("master", &self.master[i]),
            ];
            for (kind, slot) in slots {
                if slot.is_some() {
                    out.push(key(prefix, kind, name));
                }
            }
        }
        out.push(key(prefix, "step", ""));
        out.push(key(prefix, "skipped", ""));
    }

    fn statics(&self, state: &mut dyn Hasher) {
        feed_hyper(&self.names, &self.hyper, state);
        self.exp_avg.statics(state);
        self.exp_avg_sq.statics(state);
        self.master.statics(state);
    }
}
