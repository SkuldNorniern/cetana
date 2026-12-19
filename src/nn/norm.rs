use numina::DType;

use super::error::NnResult;
use super::init::Init;
use super::module::{Module, moved};
use crate::autodiff::{Var, functional};
use crate::device::Device;

/// Normalisation over the last axis with learned scale and shift.
#[derive(Debug)]
pub struct LayerNorm {
    gamma: Var,
    beta: Var,
    eps: f64,
}

impl LayerNorm {
    /// Scale one, shift zero.
    pub fn new(dim: usize, eps: f64, dtype: DType, device: &Device) -> NnResult<LayerNorm> {
        let gamma = Init::Ones.tensor(&[dim], dtype, 0, device)?;
        let beta = Init::Zeros.tensor(&[dim], dtype, 0, device)?;
        Ok(LayerNorm {
            gamma: Var::parameter(gamma),
            beta: Var::parameter(beta),
            eps,
        })
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        Ok(functional::layer_norm(
            x,
            &self.gamma,
            &self.beta,
            self.eps,
        )?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("weight".to_string(), self.gamma.clone()),
            ("bias".to_string(), self.beta.clone()),
        ]
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.gamma = moved(&self.gamma, device)?;
        self.beta = moved(&self.beta, device)?;
        Ok(())
    }
}
