use numina::DType;

use super::error::NnResult;
use super::init::Init;
use super::module::{Module, moved};
use crate::autodiff::{Var, functional};
use crate::device::Device;
use crate::tensor::Tensor;

/// Lookup table of `num_embeddings` rows of width `dim`.
#[derive(Debug)]
pub struct Embedding {
    weight: Var,
}

impl Embedding {
    /// Rows drawn from the standard normal distribution.
    pub fn new(
        num_embeddings: usize,
        dim: usize,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Embedding> {
        let init = Init::Normal {
            mean: 0.0,
            std: 1.0,
        };
        let weight = init.tensor(&[num_embeddings, dim], dtype, seed, device)?;
        Ok(Embedding::from_weight(Var::parameter(weight)))
    }

    /// Build from an existing `[num_embeddings, dim]` weight.
    pub fn from_weight(weight: Var) -> Embedding {
        Embedding { weight }
    }

    /// The embedding table.
    pub fn weight(&self) -> &Var {
        &self.weight
    }

    /// Rows selected by an `I32` id tensor on the weight's device.
    pub fn lookup(&self, ids: &Tensor) -> NnResult<Var> {
        Ok(functional::embedding(&self.weight, ids)?)
    }
}

impl Module for Embedding {
    /// `x` holds `I32` ids; the result is shaped `x.dims() + [dim]`.
    fn forward(&self, x: &Var) -> NnResult<Var> {
        self.lookup(&x.value())
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        vec![("weight".to_string(), self.weight.clone())]
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.weight = moved(&self.weight, device)?;
        Ok(())
    }
}
