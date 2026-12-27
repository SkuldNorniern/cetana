use numina::DType;
use std::hash::{Hash, Hasher};

use super::embedding::Embedding;
use super::error::{NnError, NnResult};
use super::functional;
use super::module::Module;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeResult, join};

/// How an [`EmbeddingBag`] combines the rows of one bag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BagMode {
    Sum,
    Mean,
}

/// Lookup table of `[num_embeddings, dim]` whose rows are summed or averaged per bag of
/// ids. A table kept in host memory serves ids on a device; see [`functional::embedding`].
#[derive(Debug, Clone)]
pub struct EmbeddingBag {
    pub weight: Tensor,
    pub mode: BagMode,
    /// Entries equal to this id are left out of every bag: they add nothing, do not count
    /// in a mean and give their row no gradient.
    pub padding_idx: Option<i32>,
}

impl EmbeddingBag {
    /// Rows drawn from the standard normal distribution.
    pub fn new(
        num_embeddings: usize,
        dim: usize,
        mode: BagMode,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<EmbeddingBag> {
        Ok(EmbeddingBag {
            weight: Embedding::new(num_embeddings, dim, seed, dtype, device)?.weight,
            mode,
            padding_idx: None,
        })
    }

    fn rows(&self, ids: &Tensor) -> NnResult<Tensor> {
        functional::embedding(&self.weight, ids)
    }

    /// Per-entry factors: zero for padding ids and `per_sample` where given.
    fn entry_scale(
        &self,
        ids: &Tensor,
        per_sample: Option<&Tensor>,
        dtype: DType,
    ) -> NnResult<Option<Tensor>> {
        let mut scale = None;
        if let Some(pad) = self.padding_idx {
            let pad = Tensor::full(&[1], f64::from(pad), ids.dtype(), &ids.device())?;
            scale = Some(ids.ne(&pad)?.to_dtype(dtype)?);
        }
        if let Some(weights) = per_sample {
            if self.mode != BagMode::Sum {
                return Err(NnError::InvalidConfig {
                    module: "EmbeddingBag",
                    field: "per_sample_weights",
                });
            }
            if weights.dims() != ids.dims() {
                return Err(NnError::InvalidInput {
                    module: "EmbeddingBag",
                    dims: weights.dims().to_vec(),
                });
            }
            let weights = weights.to_dtype(dtype)?;
            scale = Some(match scale {
                Some(keep) => keep.mul(&weights)?,
                None => weights,
            });
        }
        Ok(scale)
    }

    /// Combined rows of the bags that `offsets` cut out of the flat `[n]` `I32` `ids`:
    /// bag `i` holds `ids[offsets[i]..offsets[i + 1]]`, the last one up to the end. An
    /// empty bag gives zeros. Result is `[offsets.len(), dim]`.
    pub fn lookup_bags(&self, ids: &Tensor, offsets: &[usize]) -> NnResult<Tensor> {
        self.lookup_bags_weighted(ids, offsets, None)
    }

    /// [`lookup_bags`](Self::lookup_bags) with each row scaled by its entry of
    /// `per_sample_weights`, shaped like `ids`. Only [`BagMode::Sum`] takes weights.
    pub fn lookup_bags_weighted(
        &self,
        ids: &Tensor,
        offsets: &[usize],
        per_sample_weights: Option<&Tensor>,
    ) -> NnResult<Tensor> {
        let n = ids.numel();
        let ordered = offsets.windows(2).all(|w| w[0] <= w[1]);
        if ids.dims().len() != 1 || !ordered || offsets.iter().any(|&o| o > n) {
            return Err(NnError::InvalidInput {
                module: "EmbeddingBag",
                dims: offsets.to_vec(),
            });
        }
        let mut rows = self.rows(ids)?;
        let weight = &self.weight;
        let scale = self.entry_scale(ids, per_sample_weights, weight.dtype())?;
        if let Some(scale) = &scale {
            rows = rows.mul(&scale.unsqueeze(1)?)?;
        }
        let keep = match self.padding_idx {
            Some(_) => scale.as_ref(),
            None => None,
        };
        let mut bags = Vec::with_capacity(offsets.len());
        for (i, &start) in offsets.iter().enumerate() {
            let end = offsets.get(i + 1).copied().unwrap_or(n);
            if start == end {
                let dim = rows.dims()[1];
                bags.push(Tensor::zeros(&[dim], weight.dtype(), &rows.device())?);
                continue;
            }
            let bag = rows.narrow(0, start, end - start)?;
            bags.push(match self.mode {
                BagMode::Sum => bag.sum(&[0], false)?,
                BagMode::Mean => match keep {
                    Some(keep) => {
                        let count = keep.narrow(0, start, end - start)?.sum_all()?;
                        bag.sum(&[0], false)?.div(&count.maximum_scalar(1.0)?)?
                    }
                    None => bag.mean(&[0], false)?,
                },
            });
        }
        Ok(Tensor::stack(&bags, 0)?)
    }
}

impl EmbeddingBag {
    /// [`forward`](Module::forward) on `[bags, per_bag]` ids with each row scaled by its
    /// entry of `per_sample_weights`, shaped like `ids`. Only [`BagMode::Sum`] takes weights.
    pub fn forward_weighted(
        &self,
        ids: &Tensor,
        per_sample_weights: Option<&Tensor>,
    ) -> NnResult<Tensor> {
        if ids.dims().len() != 2 {
            return Err(NnError::InvalidInput {
                module: "EmbeddingBag",
                dims: ids.dims().to_vec(),
            });
        }
        let mut rows = self.rows(ids)?;
        let scale = self.entry_scale(ids, per_sample_weights, self.weight.dtype())?;
        if let Some(scale) = &scale {
            rows = rows.mul(&scale.unsqueeze(2)?)?;
        }
        Ok(match (self.mode, &scale) {
            (BagMode::Sum, _) => rows.sum(&[1], false)?,
            (BagMode::Mean, Some(keep)) => {
                let count = keep.sum(&[1], false)?.maximum_scalar(1.0)?;
                rows.sum(&[1], false)?.div(&count.unsqueeze(1)?)?
            }
            (BagMode::Mean, None) => rows.mean(&[1], false)?,
        })
    }
}

impl Tree for EmbeddingBag {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<EmbeddingBag> {
        Ok(EmbeddingBag {
            weight: self.weight.rebuild(leaves)?,
            mode: self.mode,
            padding_idx: self.padding_idx,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "weight"));
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.mode.hash(&mut state);
        self.padding_idx.hash(&mut state);
    }
}

impl Module for EmbeddingBag {
    /// `x` holds `[bags, per_bag]` `I32` ids; the result is `[bags, dim]`.
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        self.forward_weighted(x, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::gpu_device;
    use crate::trace::grad;
    use crate::tree::names;

    fn table_grad(bag: &EmbeddingBag, run: impl Fn(&EmbeddingBag) -> NnResult<Tensor>) -> Vec<f32> {
        let loss =
            |layer: &EmbeddingBag, (): &()| -> NnResult<Tensor> { Ok(run(layer)?.sum_all()?) };
        let grads = grad(loss)(bag, &()).unwrap();
        grads.weight.to_vec::<f32>().unwrap()
    }

    #[test]
    fn bags_sum_and_average_rows_and_guard_offsets() {
        let cpu = Device::cpu();
        let weight =
            Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], &cpu).unwrap();
        let ids = Tensor::from_slice(&[0i32, 2, 1, 1], &[4], &cpu).unwrap();
        let sum = EmbeddingBag {
            weight: weight.clone(),
            mode: BagMode::Sum,
            padding_idx: None,
        };
        let y = sum.lookup_bags(&ids, &[0, 2, 2]).unwrap();
        assert_eq!(y.to_vec::<f32>().unwrap(), [6.0, 8.0, 0.0, 0.0, 6.0, 8.0]);
        let mean = EmbeddingBag {
            mode: BagMode::Mean,
            ..sum.clone()
        };
        let grid = Tensor::from_slice(&[0i32, 2, 1, 1], &[2, 2], &cpu).unwrap();
        let y = mean.forward(&grid).unwrap();
        assert_eq!(y.to_vec::<f32>().unwrap(), [3.0, 4.0, 3.0, 4.0]);
        let grad = table_grad(&mean, |layer| layer.forward(&grid));
        assert_eq!(grad, [0.5, 0.5, 1.0, 1.0, 0.5, 0.5]);
        assert!(sum.lookup_bags(&ids, &[3, 1]).is_err());
        assert!(sum.lookup_bags(&ids, &[0, 9]).is_err());
        assert_eq!(names(&sum), ["weight"]);
    }

    #[test]
    fn padding_and_sample_weights_shape_bags() {
        let cpu = Device::cpu();
        let weight =
            Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], &cpu).unwrap();
        let ids = Tensor::from_slice(&[0i32, 2, 2, 1], &[4], &cpu).unwrap();
        let mean = EmbeddingBag {
            weight: weight.clone(),
            mode: BagMode::Mean,
            padding_idx: Some(2),
        };
        let y = mean.lookup_bags(&ids, &[0, 3]).unwrap();
        assert_eq!(y.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
        let grad = table_grad(&mean, |layer| layer.lookup_bags(&ids, &[0, 3]));
        assert_eq!(grad, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]);
        let sum = EmbeddingBag {
            weight,
            mode: BagMode::Sum,
            padding_idx: None,
        };
        let w = Tensor::from_slice(&[1.0f32, 0.5, 2.0, 1.0], &[4], &cpu).unwrap();
        let y = sum.lookup_bags_weighted(&ids, &[0, 2], Some(&w)).unwrap();
        assert_eq!(y.to_vec::<f32>().unwrap(), [3.5, 5.0, 13.0, 16.0]);
        assert!(mean.lookup_bags_weighted(&ids, &[0], Some(&w)).is_err());

        let Some(device) = gpu_device() else { return };
        let on_device = sum.lookup_bags(&ids.to(&device).unwrap(), &[0, 2]).unwrap();
        assert_eq!(on_device.device(), device);
        let host = on_device.to(&cpu).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(host, [6.0, 8.0, 8.0, 10.0]);
    }
}
