use numina::DType;

use super::embedding::Embedding;
use super::error::{NnError, NnResult};
use super::module::{Module, moved};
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
        })
    }

    /// Build from an existing `[num_embeddings, dim]` weight.
    pub fn from_weight(weight: Var, mode: BagMode) -> EmbeddingBag {
        EmbeddingBag {
            table: Embedding::from_weight(weight),
            mode,
        }
    }

    /// Combined rows of the bags that `offsets` cut out of the flat `[n]` `I32` `ids`:
    /// bag `i` holds `ids[offsets[i]..offsets[i + 1]]`, the last one up to the end. An
    /// empty bag gives zeros. Result is `[offsets.len(), dim]`.
    pub fn lookup_bags(&self, ids: &Tensor, offsets: &[usize]) -> NnResult<Var> {
        let n = ids.numel();
        let ordered = offsets.windows(2).all(|w| w[0] <= w[1]);
        if ids.dims().len() != 1 || !ordered || offsets.iter().any(|&o| o > n) {
            return Err(NnError::InvalidInput {
                module: "EmbeddingBag",
                dims: offsets.to_vec(),
            });
        }
        let rows = self.table.lookup(ids)?;
        let weight = self.table.weight();
        let mut bags = Vec::with_capacity(offsets.len());
        for (i, &start) in offsets.iter().enumerate() {
            let end = offsets.get(i + 1).copied().unwrap_or(n);
            if start == end {
                let zeros = Tensor::zeros(&[weight.dims()[1]], weight.dtype(), &weight.device())?;
                bags.push(Var::new(zeros));
                continue;
            }
            let bag = rows.narrow(0, start, end - start)?;
            bags.push(match self.mode {
                BagMode::Sum => bag.sum(&[0], false)?,
                BagMode::Mean => bag.mean(&[0], false)?,
            });
        }
        Ok(Var::stack(&bags, 0)?)
    }
}

impl Module for EmbeddingBag {
    /// `x` holds `[bags, per_bag]` `I32` ids; the result is `[bags, dim]`.
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let ids = x.value();
        if ids.dims().len() != 2 {
            return Err(NnError::InvalidInput {
                module: "EmbeddingBag",
                dims: ids.dims().to_vec(),
            });
        }
        let rows = self.table.lookup(&ids)?;
        Ok(match self.mode {
            BagMode::Sum => rows.sum(&[1], false)?,
            BagMode::Mean => rows.mean(&[1], false)?,
        })
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        self.table.parameters()
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        let weight = moved(self.table.weight(), device)?;
        self.table = Embedding::from_weight(weight);
        Ok(())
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
}
