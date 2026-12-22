use std::sync::atomic::{AtomicU64, Ordering};

use super::error::NnResult;
use super::module::Module;
use crate::autodiff::{AutodiffError, Var, functional};
use crate::device::Device;
use crate::tensor::Tensor;

/// Zeroes elements with probability `p` while training; each call draws a fresh mask
/// from `seed` plus a call counter.
#[derive(Debug)]
pub struct Dropout {
    p: f64,
    seed: u64,
    calls: AtomicU64,
    training: bool,
}

impl Dropout {
    /// `p` must lie in `[0, 1)`.
    pub fn new(p: f64, seed: u64) -> NnResult<Dropout> {
        if !(0.0..1.0).contains(&p) {
            return Err(AutodiffError::InvalidProbability { p }.into());
        }
        Ok(Dropout {
            p,
            seed,
            calls: AtomicU64::new(0),
            training: true,
        })
    }
}

impl Module for Dropout {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let seed = self
            .seed
            .wrapping_add(self.calls.fetch_add(1, Ordering::Relaxed));
        if !self.training || self.p == 0.0 {
            return Ok(x.clone());
        }
        let key = Tensor::random_key(seed, 0, &x.device())?;
        Ok(functional::dropout(x, self.p, &key, true)?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        Vec::new()
    }

    fn train(&mut self, training: bool) {
        self.training = training;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to(&mut self, _device: &Device) -> NnResult<()> {
        Ok(())
    }
}
