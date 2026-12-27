use numina::DType;

use super::error::NnResult;
use super::functional;
use super::init::{Init, fold_seed};
use super::module::Module;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeResult, join};

/// Lookup table of `num_embeddings` rows of width `dim`. A table kept in host memory
/// serves ids on a device by uploading only the rows they select; see
/// [`functional::embedding`].
#[derive(Debug, Clone)]
pub struct Embedding {
    pub weight: Tensor,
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
        Ok(Embedding {
            weight: init.tensor(&[num_embeddings, dim], dtype, fold_seed(seed, 0), device)?,
        })
    }

    /// Rows selected by an `I32` id tensor, shaped `ids.dims() + [dim]`.
    pub fn lookup(&self, ids: &Tensor) -> NnResult<Tensor> {
        functional::embedding(&self.weight, ids)
    }
}

impl Tree for Embedding {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Embedding> {
        Ok(Embedding {
            weight: self.weight.rebuild(leaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "weight"));
    }
}

impl Module for Embedding {
    /// `x` holds `I32` ids; the result is shaped `x.dims() + [dim]`.
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        self.lookup(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::gpu_device;

    #[test]
    fn looks_up_rows_and_host_table_serves_device_ids() {
        let cpu = Device::cpu();
        let table =
            Tensor::from_vec(vec![0.0f32, 1.0, 10.0, 11.0, 20.0, 21.0], &[3, 2], &cpu).unwrap();
        let layer = Embedding { weight: table };
        let ids = Tensor::from_vec(vec![2i32, 0], &[2], &cpu).unwrap();
        let out = layer.forward(&ids).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(out, vec![20.0, 21.0, 0.0, 1.0]);
        let Some(device) = gpu_device() else { return };
        let out = layer.forward(&ids.to(&device).unwrap()).unwrap();
        assert_eq!((out.device(), out.dims()), (device, &[2usize, 2][..]));
        let out = out.to(&cpu).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(out, vec![20.0, 21.0, 0.0, 1.0]);
    }
}
