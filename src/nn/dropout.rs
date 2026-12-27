use super::error::{NnError, NnResult};
use super::functional;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeResult};
use std::hash::{Hash, Hasher};

/// Zeroes elements with probability `p` and scales the rest by `1 / (1 - p)`. The mask
/// comes from a key, so the caller decides when it changes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dropout {
    pub p: f64,
}

impl Dropout {
    /// `p` must lie in `[0, 1)`.
    pub fn new(p: f64) -> NnResult<Dropout> {
        if !(0.0..1.0).contains(&p) {
            return Err(NnError::InvalidProbability { p });
        }
        Ok(Dropout { p })
    }

    /// `x` with a mask drawn from `key`, an `I32` tensor from [`Tensor::random_key`] on the
    /// device of `x`; without a key, as in evaluation, `x` itself.
    pub fn forward(&self, x: &Tensor, key: Option<&Tensor>) -> NnResult<Tensor> {
        match key {
            Some(key) => functional::dropout(x, self.p, key),
            None => Ok(x.clone()),
        }
    }
}

impl Tree for Dropout {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Dropout> {
        Ok(*self)
    }

    fn names(&self, _: &str, _: &mut Vec<String>) {}

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.p.to_bits().hash(&mut state);
    }
}
