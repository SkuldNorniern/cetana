use numina::DType;

use super::error::{OptimError, OptimResult, require};
use super::rule::{HostStep, RuleOptimizer, StepHyper, UpdateRule, decay_keep, slot};
use crate::tensor::{RuleUpdate, Tensor};

/// How [`Muon`] scales the learning rate for an `[a, b]` matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MuonLr {
    /// `lr * sqrt(max(1, a / b))`.
    Original,
    /// `lr * 0.2 * sqrt(max(a, b))`, which gives updates the RMS AdamW's have, so AdamW
    /// learning rates and weight decay carry over.
    MatchRmsAdamW,
}

/// Hyperparameters for [`Muon`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuonConfig {
    pub momentum: f64,
    pub nesterov: bool,
    /// `(a, b, c)` of the quintic Newton–Schulz step `a X + (b G + c G^2) X` with `G = X X^T`.
    pub ns_coefficients: (f64, f64, f64),
    pub ns_steps: usize,
    pub eps: f64,
    pub adjust_lr: MuonLr,
    /// Dtype the Newton–Schulz iterations run in. `F32` by default; PyTorch runs them in
    /// `BF16`, which is faster and less exact.
    pub ns_dtype: DType,
}

impl Default for MuonConfig {
    fn default() -> Self {
        MuonConfig {
            momentum: 0.95,
            nesterov: true,
            ns_coefficients: (3.4445, -4.775, 2.0315),
            ns_steps: 5,
            eps: 1e-7,
            adjust_lr: MuonLr::Original,
            ns_dtype: DType::F32,
        }
    }
}

/// Muon: momentum SGD whose update is orthogonalized by Newton–Schulz iterations, for 2-d
/// weight matrices only. Other parameters (embeddings, norms, biases) belong in another
/// optimizer such as AdamW. Weight decay from [`Hyper`](super::Hyper) is decoupled:
/// `w *= 1 - lr * weight_decay`, with the unadjusted `lr`.
pub type Muon = RuleOptimizer<MuonConfig>;

const SLOTS: [&str; 1] = ["momentum"];

impl MuonConfig {
    fn lr_factor(&self, a: usize, b: usize) -> f64 {
        let (a, b) = (a as f64, b as f64);
        match self.adjust_lr {
            MuonLr::Original => (a / b).max(1.0).sqrt(),
            MuonLr::MatchRmsAdamW => 0.2 * a.max(b).sqrt(),
        }
    }

    /// Updates the momentum in `state[0]` and returns the direction to orthogonalize.
    pub(super) fn momentum_direction(
        &self,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
    ) -> OptimResult<Tensor> {
        let buf = slot(state, 0, SLOTS[0])?
            .mul_scalar(self.momentum)?
            .add(&grad.mul_scalar(1.0 - self.momentum)?)?;
        let direction = if self.nesterov {
            grad.mul_scalar(1.0 - self.momentum)?
                .add(&buf.mul_scalar(self.momentum)?)?
        } else {
            buf.clone()
        };
        state[0] = Some(buf);
        Ok(direction)
    }

    /// Nearest semi-orthogonal matrix to `g` by `ns_steps` Newton–Schulz iterations.
    pub(super) fn orthogonalize(&self, g: &Tensor) -> OptimResult<Tensor> {
        let (a, b, c) = self.ns_coefficients;
        let tall = g.dims()[0] > g.dims()[1];
        let mut x = g.to_dtype(self.ns_dtype)?;
        if tall {
            x = x.transpose(0, 1)?.contiguous()?;
        }
        let norm = x
            .to_dtype(DType::F32)?
            .norm(2.0, &[0, 1], false)?
            .maximum_scalar(self.eps)?;
        x = x.div(&norm.to_dtype(self.ns_dtype)?)?;
        for _ in 0..self.ns_steps {
            let xt = x.transpose(0, 1)?;
            let gram = x.matmul(&xt)?;
            let poly = gram
                .mul_scalar(b)?
                .add(&gram.matmul(&gram)?.mul_scalar(c)?)?;
            x = x.mul_scalar(a)?.add(&poly.matmul(&x)?)?;
        }
        if tall {
            x = x.transpose(0, 1)?.contiguous()?;
        }
        Ok(x.to_dtype(DType::F32)?)
    }
}

pub(super) fn matrix_dims(w: &Tensor, optimizer: &'static str) -> OptimResult<(usize, usize)> {
    match *w.dims() {
        [a, b] => Ok((a, b)),
        _ => Err(OptimError::ParamRank {
            optimizer,
            rank: 2,
            dims: w.dims().to_vec(),
        }),
    }
}

impl UpdateRule for MuonConfig {
    fn validate(&self) -> OptimResult<()> {
        require(
            (0.0..1.0).contains(&self.momentum),
            "momentum",
            self.momentum,
        )?;
        require(self.eps > 0.0, "eps", self.eps)?;
        require(self.ns_steps > 0, "ns_steps", self.ns_steps as f64)?;
        let (a, b, c) = self.ns_coefficients;
        require(a.is_finite(), "ns_coefficients.0", a)?;
        require(b.is_finite(), "ns_coefficients.1", b)?;
        require(c.is_finite(), "ns_coefficients.2", c)?;
        let float = matches!(self.ns_dtype, DType::F32 | DType::BF16 | DType::F16);
        require(float, "ns_dtype", f64::NAN)
    }

    fn slots(&self) -> &'static [&'static str] {
        &SLOTS
    }

    fn slot_dims(&self, _slot: usize, param: &[usize]) -> Option<Vec<usize>> {
        (param.len() == 2).then(|| param.to_vec())
    }

    fn update(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<Tensor> {
        let (a, b) = matrix_dims(w, "Muon")?;
        let update = self.orthogonalize(&self.momentum_direction(grad, state)?)?;
        let decayed = w.mul(&decay_keep(hyper)?)?;
        let rate = hyper.lr.mul_scalar(self.lr_factor(a, b))?;
        Ok(decayed.sub(&update.mul(&rate)?)?)
    }

    fn update_in_place(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &[Option<Tensor>],
        hyper: &HostStep,
    ) -> OptimResult<bool> {
        let &[a, b] = w.dims() else {
            return Ok(false);
        };
        let momentum = slot(state, 0, SLOTS[0])?;
        if !momentum.updates_in_place() {
            return Ok(false);
        }
        let direction = Tensor::zeros(&[a, b], DType::F32, &w.device())?;
        let carry = RuleUpdate::MuonMomentum {
            momentum: self.momentum,
            nesterov: self.nesterov,
        };
        direction.rule_update_(grad, &[&momentum], &carry)?;
        let update = self.orthogonalize(&direction)?;
        let apply = RuleUpdate::Apply {
            lr: hyper.lr * self.lr_factor(a, b),
            keep: 1.0 - hyper.lr * hyper.weight_decay,
        };
        w.rule_update_(&update, &[], &apply)?;
        Ok(true)
    }
}
