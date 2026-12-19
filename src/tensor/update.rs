#[cfg(feature = "gpu")]
use super::dense::Tensor;
#[cfg(feature = "gpu")]
use super::error::TensorResult;
#[cfg(feature = "gpu")]
use super::kernel::{buffer, dense};
#[cfg(feature = "gpu")]
use crate::kernels::{AdamScalars, SgdScalars};

/// One Adam or AdamW step for [`Tensor::adam_update_`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamUpdate {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    /// Decay the weight directly instead of adding an L2 term to the gradient.
    pub decoupled: bool,
    /// One-based step count, for bias correction.
    pub step: i32,
}

/// One SGD step for [`Tensor::sgd_update_`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgdUpdate {
    pub lr: f64,
    pub momentum: f64,
    pub nesterov: bool,
    pub weight_decay: f64,
    /// The momentum buffer is empty and takes the gradient as its first value.
    pub first: bool,
}

#[cfg(feature = "gpu")]
impl Tensor {
    /// True when [`adam_update_`](Tensor::adam_update_) and
    /// [`sgd_update_`](Tensor::sgd_update_) can run on this tensor: dense device storage.
    pub fn updates_in_place(&self) -> bool {
        match buffer(self) {
            Ok(buf) => {
                self.is_contiguous() && self.layout.offset() == 0 && self.numel() == buf.len()
            }
            Err(_) => false,
        }
    }

    /// Update this tensor in place from `grad` and the `f32` moments `m` and `v`, which
    /// are updated too. Every storage is shared with its clones and views.
    pub fn adam_update_(
        &self,
        grad: &Tensor,
        m: &Tensor,
        v: &Tensor,
        update: &AdamUpdate,
    ) -> TensorResult<()> {
        let (grad, m, v) = (dense(grad)?, dense(m)?, dense(v)?);
        let c = update;
        let (keep, l2) = if c.decoupled {
            (1.0 - c.lr * c.weight_decay, 0.0)
        } else {
            (1.0, c.weight_decay)
        };
        let scalars = AdamScalars {
            lr: c.lr as f32,
            beta1: c.beta1 as f32,
            beta2: c.beta2 as f32,
            eps: c.eps as f32,
            l2: l2 as f32,
            keep: keep as f32,
            bias1: (1.0 - c.beta1.powi(c.step)) as f32,
            bias2: (1.0 - c.beta2.powi(c.step)) as f32,
        };
        let weight = buffer(self)?;
        weight
            .gpu()
            .adam_update_dev(weight, buffer(&grad)?, buffer(&m)?, buffer(&v)?, scalars)?;
        Ok(())
    }

    /// Update this tensor in place from `grad` and the `f32` momentum buffer `buf`, which
    /// is updated too.
    pub fn sgd_update_(&self, grad: &Tensor, buf: &Tensor, update: &SgdUpdate) -> TensorResult<()> {
        let (grad, buf) = (dense(grad)?, dense(buf)?);
        let scalars = SgdScalars {
            lr: update.lr as f32,
            momentum: update.momentum as f32,
            l2: update.weight_decay as f32,
            nesterov: update.nesterov,
            first: update.first,
        };
        let weight = buffer(self)?;
        weight
            .gpu()
            .sgd_update_dev(weight, buffer(&grad)?, buffer(&buf)?, scalars)?;
        Ok(())
    }
}

#[cfg(not(feature = "gpu"))]
use super::dense::Tensor;
#[cfg(not(feature = "gpu"))]
use super::error::{TensorError, TensorResult};

#[cfg(not(feature = "gpu"))]
impl Tensor {
    /// True when in-place updates can run on this tensor; never without the `gpu` feature.
    pub fn updates_in_place(&self) -> bool {
        false
    }

    /// Needs the `gpu` feature.
    pub fn adam_update_(
        &self,
        _grad: &Tensor,
        _m: &Tensor,
        _v: &Tensor,
        _update: &AdamUpdate,
    ) -> TensorResult<()> {
        Err(TensorError::NotDeviceResident)
    }

    /// Needs the `gpu` feature.
    pub fn sgd_update_(
        &self,
        _grad: &Tensor,
        _buf: &Tensor,
        _update: &SgdUpdate,
    ) -> TensorResult<()> {
        Err(TensorError::NotDeviceResident)
    }
}
