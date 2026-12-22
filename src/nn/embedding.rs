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
    sparse: bool,
    host: bool,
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
        Embedding {
            weight,
            sparse: false,
            host: false,
        }
    }

    /// Give the weight a row-list gradient of the looked-up rows instead of a dense one;
    /// see [`functional::embedding_sparse`].
    pub fn sparse(mut self, on: bool) -> Embedding {
        self.sparse = on;
        self
    }

    /// Keep the table in host memory, where [`Module::to`] leaves it, and look rows up
    /// sparsely: ids on a device are read back to the host and only the selected rows go to
    /// the device. Moves the table to the host when it is elsewhere.
    pub fn host_resident(mut self, on: bool) -> NnResult<Embedding> {
        self.host = on;
        if on {
            self.sparse = true;
            if self.weight.device() != Device::cpu() {
                self.weight = moved(&self.weight, &Device::cpu())?;
            }
        }
        Ok(self)
    }

    /// The embedding table.
    pub fn weight(&self) -> &Var {
        &self.weight
    }

    /// Rows selected by an `I32` id tensor, on the weight's device unless the lookup is
    /// sparse, which serves ids on any device.
    pub fn lookup(&self, ids: &Tensor) -> NnResult<Var> {
        self.lookup_skipping(ids, None)
    }

    /// [`lookup`](Self::lookup) where a sparse lookup gives entries equal to `skip` no
    /// gradient.
    pub(super) fn lookup_skipping(&self, ids: &Tensor, skip: Option<i32>) -> NnResult<Var> {
        if self.sparse {
            return Ok(functional::embedding_rows(&self.weight, ids, skip)?);
        }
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
        if !self.host {
            self.weight = moved(&self.weight, device)?;
        }
        Ok(())
    }
}
