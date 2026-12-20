use numina::DType;

use super::error::NnResult;
use super::linear::Linear;
use super::module::Module;
use crate::autodiff::Var;
use crate::device::Device;

/// Gated feed-forward block of Llama: `down(silu(gate(x)) * up(x))`, all three
/// projections without bias.
#[derive(Debug)]
pub struct SwiGlu {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl SwiGlu {
    /// Block from `dim` features through `hidden` and back, seeded with `seed`, `seed + 2`
    /// and `seed + 4`.
    pub fn new(
        dim: usize,
        hidden: usize,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<SwiGlu> {
        Ok(SwiGlu {
            gate: Linear::new(dim, hidden, false, seed, dtype, device)?,
            up: Linear::new(dim, hidden, false, seed + 2, dtype, device)?,
            down: Linear::new(hidden, dim, false, seed + 4, dtype, device)?,
        })
    }

    /// Block from existing projections.
    pub fn from_parts(gate: Linear, up: Linear, down: Linear) -> SwiGlu {
        SwiGlu { gate, up, down }
    }
}

impl Module for SwiGlu {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let gated = self.gate.forward(x)?.silu()?.mul(&self.up.forward(x)?)?;
        self.down.forward(&gated)
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("gate_proj".to_string(), &self.gate),
            ("up_proj".to_string(), &self.up),
            ("down_proj".to_string(), &self.down),
        ]
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![
            ("gate_proj".to_string(), &mut self.gate),
            ("up_proj".to_string(), &mut self.up),
            ("down_proj".to_string(), &mut self.down),
        ]
    }
}
