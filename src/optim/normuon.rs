use super::error::{OptimResult, require};
use super::muon::{MuonConfig, matrix_dims};
use super::rule::{RuleOptimizer, StepHyper, UpdateRule, decay_keep, slot};
use crate::tensor::Tensor;

/// Hyperparameters for [`NorMuon`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NorMuonConfig {
    /// Momentum and Newton–Schulz settings; `adjust_lr` is unused.
    pub muon: MuonConfig,
    /// Decay of the per-row second moment of the orthogonalized update.
    pub beta2: f64,
    /// Added to the row RMS before dividing by it.
    pub eps: f64,
}

impl Default for NorMuonConfig {
    fn default() -> Self {
        NorMuonConfig {
            muon: MuonConfig::default(),
            beta2: 0.95,
            eps: 1e-8,
        }
    }
}

/// NorMuon: [`Muon`](super::Muon) whose orthogonalized update `O` of an `[m, n]` matrix is
/// divided row by row by `sqrt(v) + eps`, where `v` is an exponential average of the row
/// means of `O^2`, then scaled to Frobenius norm `0.2 * sqrt(m * n)` times `lr`. Weight
/// decay is decoupled as in Muon.
pub type NorMuon = RuleOptimizer<NorMuonConfig>;

const SLOTS: [&str; 2] = ["momentum", "exp_avg_sq_row"];

impl UpdateRule for NorMuonConfig {
    fn validate(&self) -> OptimResult<()> {
        self.muon.validate()?;
        require((0.0..1.0).contains(&self.beta2), "beta2", self.beta2)?;
        require(self.eps > 0.0, "eps", self.eps)
    }

    fn slots(&self) -> &'static [&'static str] {
        &SLOTS
    }

    fn slot_dims(&self, slot: usize, param: &[usize]) -> Option<Vec<usize>> {
        match (slot, param) {
            (0, [_, _]) => Some(param.to_vec()),
            (1, &[m, _]) => Some(vec![m]),
            _ => None,
        }
    }

    fn update(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<Tensor> {
        let (m, n) = matrix_dims(w, "NorMuon")?;
        let o = self
            .muon
            .orthogonalize(&self.muon.momentum_direction(grad, state)?)?;
        let v = slot(state, 1, SLOTS[1])?
            .mul_scalar(self.beta2)?
            .add(&o.mul(&o)?.mean(&[1], false)?.mul_scalar(1.0 - self.beta2)?)?;
        let u = o.div(&v.sqrt()?.add_scalar(self.eps)?.unsqueeze(1)?)?;
        state[1] = Some(v);
        let norm = u.norm(2.0, &[0, 1], false)?.maximum_scalar(self.muon.eps)?;
        let rate = hyper
            .lr
            .mul_scalar(0.2 * ((m * n) as f64).sqrt())?
            .div(&norm)?;
        let decayed = w.mul(&decay_keep(hyper)?)?;
        Ok(decayed.sub(&u.mul(&rate)?)?)
    }
}
