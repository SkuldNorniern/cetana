use numina::DType;
use std::hash::Hasher;

use super::error::NnResult;
use super::functional::swiglu;
use super::init::fold_seed;
use super::linear::Linear;
use super::module::Module;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeResult, join};

/// Gated feed-forward block of Llama: `down(silu(gate(x)) * up(x))`, all three
/// projections without bias.
#[derive(Debug, Clone)]
pub struct SwiGlu {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

impl SwiGlu {
    /// Block from `dim` features through `hidden` and back, each projection
    /// seeded with its own [`fold_seed`] of `seed`.
    pub fn new(
        dim: usize,
        hidden: usize,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<SwiGlu> {
        Ok(SwiGlu {
            gate: Linear::new(dim, hidden, false, fold_seed(seed, 0), dtype, device)?,
            up: Linear::new(dim, hidden, false, fold_seed(seed, 1), dtype, device)?,
            down: Linear::new(hidden, dim, false, fold_seed(seed, 2), dtype, device)?,
        })
    }
}

impl Tree for SwiGlu {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.gate.leaves(out);
        self.up.leaves(out);
        self.down.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<SwiGlu> {
        Ok(SwiGlu {
            gate: self.gate.rebuild(leaves)?,
            up: self.up.rebuild(leaves)?,
            down: self.down.rebuild(leaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.gate.names(&join(prefix, "gate_proj"), out);
        self.up.names(&join(prefix, "up_proj"), out);
        self.down.names(&join(prefix, "down_proj"), out);
    }

    fn statics(&self, state: &mut dyn Hasher) {
        self.gate.statics(state);
        self.up.statics(state);
        self.down.statics(state);
    }
}

impl Module for SwiGlu {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        let gated = swiglu(&self.gate.forward(x)?, &self.up.forward(x)?)?;
        self.down.forward(&gated)
    }
}
