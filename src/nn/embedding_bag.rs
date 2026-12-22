use numina::DType;

use super::embedding::Embedding;
use super::error::{NnError, NnResult};
use super::module::Module;
use crate::autodiff::Var;
use crate::device::Device;
use crate::tensor::Tensor;

/// How an [`EmbeddingBag`] combines the rows of one bag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BagMode {
    Sum,
    Mean,
}

/// Lookup table whose rows are summed or averaged per bag of ids.
#[derive(Debug)]
pub struct EmbeddingBag {
    table: Embedding,
    mode: BagMode,
    padding_idx: Option<i32>,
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
            table: Embedding::new(num_embeddings, dim, seed, dtype, device)?,
            mode,
            padding_idx: None,
        })
    }

    /// Build from an existing `[num_embeddings, dim]` weight.
    pub fn from_weight(weight: Var, mode: BagMode) -> EmbeddingBag {
        EmbeddingBag {
            table: Embedding::from_weight(weight),
            mode,
            padding_idx: None,
        }
    }

    /// Leave entries equal to `id` out of every bag: they add nothing, do not count in a
    /// mean and give their row no gradient.
    pub fn with_padding_idx(mut self, id: i32) -> EmbeddingBag {
        self.padding_idx = Some(id);
        self
    }

    /// Look rows up sparsely; see [`Embedding::sparse`]. Padding entries give their row no
    /// gradient.
    pub fn sparse(mut self, on: bool) -> EmbeddingBag {
        self.table = self.table.sparse(on);
        self
    }

    /// Keep the table in host memory; see [`Embedding::host_resident`].
    pub fn host_resident(mut self, on: bool) -> NnResult<EmbeddingBag> {
        self.table = self.table.host_resident(on)?;
        Ok(self)
    }

    /// Per-entry factors: zero for padding ids and `per_sample` where given.
    fn entry_scale(
        &self,
        ids: &Tensor,
        per_sample: Option<&Tensor>,
        dtype: DType,
    ) -> NnResult<Option<Var>> {
        let mut scale = None;
        if let Some(pad) = self.padding_idx {
            let pad = Tensor::full(&[1], f64::from(pad), ids.dtype(), &ids.device())?;
            scale = Some(Var::new(ids.ne(&pad)?.to_dtype(dtype)?));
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
            let weights = Var::new(weights.to_dtype(dtype)?);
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
    pub fn lookup_bags(&self, ids: &Tensor, offsets: &[usize]) -> NnResult<Var> {
        self.lookup_bags_weighted(ids, offsets, None)
    }

    /// [`lookup_bags`](Self::lookup_bags) with each row scaled by its entry of
    /// `per_sample_weights`, shaped like `ids`. Only [`BagMode::Sum`] takes weights.
    pub fn lookup_bags_weighted(
        &self,
        ids: &Tensor,
        offsets: &[usize],
        per_sample_weights: Option<&Tensor>,
    ) -> NnResult<Var> {
        let n = ids.numel();
        let ordered = offsets.windows(2).all(|w| w[0] <= w[1]);
        if ids.dims().len() != 1 || !ordered || offsets.iter().any(|&o| o > n) {
            return Err(NnError::InvalidInput {
                module: "EmbeddingBag",
                dims: offsets.to_vec(),
            });
        }
        let mut rows = self.table.lookup_skipping(ids, self.padding_idx)?;
        let weight = self.table.weight();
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
                let zeros = Tensor::zeros(&[weight.dims()[1]], weight.dtype(), &rows.device())?;
                bags.push(Var::new(zeros));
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
        Ok(Var::stack(&bags, 0)?)
    }
}

impl EmbeddingBag {
    /// [`forward`](Module::forward) on `[bags, per_bag]` ids with each row scaled by its
    /// entry of `per_sample_weights`, shaped like `ids`. Only [`BagMode::Sum`] takes weights.
    pub fn forward_weighted(
        &self,
        ids: &Tensor,
        per_sample_weights: Option<&Tensor>,
    ) -> NnResult<Var> {
        if ids.dims().len() != 2 {
            return Err(NnError::InvalidInput {
                module: "EmbeddingBag",
                dims: ids.dims().to_vec(),
            });
        }
        let mut rows = self.table.lookup_skipping(ids, self.padding_idx)?;
        let scale = self.entry_scale(ids, per_sample_weights, self.table.weight().dtype())?;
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

impl Module for EmbeddingBag {
    /// `x` holds `[bags, per_bag]` `I32` ids; the result is `[bags, dim]`.
    fn forward(&self, x: &Var) -> NnResult<Var> {
        self.forward_weighted(&x.value(), None)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        self.table.parameters()
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.table.to(device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bags_sum_and_average_rows_and_guard_offsets() {
        let cpu = Device::cpu();
        let weight =
            Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], &cpu).unwrap();
        let ids = Tensor::from_slice(&[0i32, 2, 1, 1], &[4], &cpu).unwrap();
        let sum = EmbeddingBag::from_weight(Var::parameter(weight.clone()), BagMode::Sum);
        let y = sum.lookup_bags(&ids, &[0, 2, 2]).unwrap();
        assert_eq!(
            y.value().to_vec::<f32>().unwrap(),
            [6.0, 8.0, 0.0, 0.0, 6.0, 8.0]
        );
        let mean = EmbeddingBag::from_weight(Var::parameter(weight), BagMode::Mean);
        let grid = Var::new(Tensor::from_slice(&[0i32, 2, 1, 1], &[2, 2], &cpu).unwrap());
        let y = mean.forward(&grid).unwrap();
        assert_eq!(y.value().to_vec::<f32>().unwrap(), [3.0, 4.0, 3.0, 4.0]);
        y.sum_all().unwrap().backward().unwrap();
        let grad = mean.parameters()[0]
            .1
            .grad()
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(grad, [0.5, 0.5, 1.0, 1.0, 0.5, 0.5]);
        assert!(sum.lookup_bags(&ids, &[3, 1]).is_err());
        assert!(sum.lookup_bags(&ids, &[0, 9]).is_err());
    }

    #[test]
    fn padding_and_sample_weights_shape_bags() {
        let cpu = Device::cpu();
        let weight =
            Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], &cpu).unwrap();
        let ids = Tensor::from_slice(&[0i32, 2, 2, 1], &[4], &cpu).unwrap();
        let mean = EmbeddingBag::from_weight(Var::parameter(weight.clone()), BagMode::Mean)
            .with_padding_idx(2);
        let y = mean.lookup_bags(&ids, &[0, 3]).unwrap();
        assert_eq!(y.value().to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
        y.sum_all().unwrap().backward().unwrap();
        let grad = mean.parameters()[0]
            .1
            .grad()
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(grad, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]);
        let sum = EmbeddingBag::from_weight(Var::parameter(weight), BagMode::Sum);
        let w = Tensor::from_slice(&[1.0f32, 0.5, 2.0, 1.0], &[4], &cpu).unwrap();
        let y = sum.lookup_bags_weighted(&ids, &[0, 2], Some(&w)).unwrap();
        assert_eq!(y.value().to_vec::<f32>().unwrap(), [3.5, 5.0, 13.0, 16.0]);
        assert!(mean.lookup_bags_weighted(&ids, &[0], Some(&w)).is_err());

        let table = Var::parameter(Tensor::from_vec(vec![1.0f32; 6], &[3, 2], &cpu).unwrap());
        let bag = EmbeddingBag::from_weight(table.clone(), BagMode::Sum)
            .with_padding_idx(2)
            .sparse(true);
        let y = bag.lookup_bags(&ids, &[0, 3]).unwrap();
        y.sum_all().unwrap().backward().unwrap();
        let grad = table.row_grad().unwrap();
        assert_eq!(grad.rows().to_vec::<i32>().unwrap(), [0, -1, -1, 1]);
        assert!(table.grad().is_none());
    }
}
