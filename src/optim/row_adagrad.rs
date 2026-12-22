use numina::DType;

use super::error::{OptimResult, require};
use super::rule::{RuleOptimizer, StepHyper, UpdateRule};
use crate::tensor::Tensor;

/// Hyperparameters for [`RowAdagrad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowAdagradConfig {
    pub lr: f64,
    pub eps: f64,
    pub initial_accumulator: f64,
    /// Round `bf16` weights stochastically instead of to nearest, so updates smaller than half
    /// a `bf16` step still move the weights on average. Off by default; `f32` weights ignore
    /// it.
    pub stochastic_rounding: bool,
    /// Seed of the rounding noise. Each parameter and step draws its own stream.
    pub seed: u64,
}

impl Default for RowAdagradConfig {
    fn default() -> Self {
        RowAdagradConfig {
            lr: 1e-2,
            eps: 1e-10,
            initial_accumulator: 0.0,
            stochastic_rounding: false,
            seed: 0,
        }
    }
}

/// Adagrad keeping one `f32` sum per row (the first axis) instead of one per weight:
/// `sum[r] += mean(g[r]^2)`, then `w[r] -= lr * g[r] / (sqrt(sum[r]) + eps)`. Meant for
/// embedding tables, where per-weight state would double the memory. L2 weight decay comes
/// from the parameter groups.
pub type RowAdagrad = RuleOptimizer<RowAdagradConfig>;

const SLOTS: [&str; 1] = ["row_sum"];

impl UpdateRule for RowAdagradConfig {
    fn validate(&self) -> OptimResult<()> {
        require(self.lr >= 0.0 && self.lr.is_finite(), "lr", self.lr)?;
        require(self.eps > 0.0, "eps", self.eps)?;
        require(
            self.initial_accumulator >= 0.0,
            "initial_accumulator",
            self.initial_accumulator,
        )
    }

    fn lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn slots(&self) -> &'static [&'static str] {
        &SLOTS
    }

    fn slot_dims(&self, _slot: usize, param: &[usize]) -> Option<Vec<usize>> {
        Some(vec![param.first().copied().unwrap_or(1)])
    }

    fn update(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<Tensor> {
        let rows = w.dims().first().copied().unwrap_or(1);
        let w2 = w.reshape(&[rows, w.numel() / rows.max(1)])?;
        let mut g = grad.reshape(w2.dims())?;
        if hyper.weight_decay != 0.0 {
            g = g.add(&w2.mul_scalar(hyper.weight_decay)?)?;
        }
        let sum = match state[0].take() {
            Some(sum) => sum,
            None => Tensor::full(&[rows], self.initial_accumulator, DType::F32, &w.device())?,
        };
        let sum = sum.add(&g.mul(&g)?.mean(&[1], false)?)?;
        let scale = sum.sqrt()?.add_scalar(self.eps)?.reshape(&[rows, 1])?;
        let next = w2.sub(&g.div(&scale)?.mul_scalar(hyper.lr)?)?;
        state[0] = Some(sum);
        Ok(next.reshape(w.dims())?)
    }

    fn store(&self, next: &Tensor, dtype: DType, hyper: &StepHyper) -> OptimResult<Tensor> {
        if self.stochastic_rounding && dtype == DType::BF16 {
            let offset = (hyper.param as u64) << 32 | u64::from(hyper.step.unsigned_abs());
            return Ok(next.stochastic_round_bf16(self.seed, offset)?);
        }
        Ok(next.to_dtype(dtype)?)
    }
}
