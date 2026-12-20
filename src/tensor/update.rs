#[cfg(feature = "gpu")]
use super::dense::Tensor;
#[cfg(feature = "gpu")]
use super::error::TensorResult;
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense};
#[cfg(feature = "gpu")]
use crate::kernels::{AdamScalars, AdamSlot, SgdScalars, adam_slots};
#[cfg(feature = "gpu")]
use crate::trace::forbid;

/// Hyperparameters of one Adam or AdamW step for [`adam_update_many`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamUpdate {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    /// Decay the weight directly instead of adding an L2 term to the gradient.
    pub decoupled: bool,
}

/// A parameter with its gradient and `f32` moments, and its one-based step count for bias
/// correction. With a `master` copy in `f32` the update reads and writes that and the
/// weight takes its rounded value.
#[derive(Debug, Clone, Copy)]
pub struct AdamTensors<'a> {
    pub weight: &'a Tensor,
    pub grad: &'a Tensor,
    pub m: &'a Tensor,
    pub v: &'a Tensor,
    pub master: Option<&'a Tensor>,
    pub step: i32,
    /// A one-element `f32` count of the steps among `step` that a device `skip` flag
    /// turned into no-ops; bias correction then uses `step` minus it, on the device.
    pub skipped: Option<&'a Tensor>,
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
    /// True when [`adam_update_many`] and [`sgd_update_`](Tensor::sgd_update_) can run on this tensor: dense device storage.
    pub fn updates_in_place(&self) -> bool {
        match buffer(self) {
            Ok(buf) => {
                self.is_contiguous() && self.layout.offset() == 0 && self.numel() == buf.len()
            }
            Err(_) => false,
        }
    }

    /// Update this tensor in place from `grad` and the `f32` momentum buffer `buf`, which
    /// is updated too.
    pub fn sgd_update_(&self, grad: &Tensor, buf: &Tensor, update: &SgdUpdate) -> TensorResult<()> {
        forbid("sgd_update_")?;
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

/// Update every `items` weight in place, sharing launches between tensors with equal
/// dtypes, master copies and step counts. Moments are updated too; storage is shared with
/// clones and views. A device `skip` tensor of one `f32` makes the kernels leave everything
/// untouched when it is not zero, without the host reading it.
#[cfg(feature = "gpu")]
pub fn adam_update_many(
    items: &[AdamTensors<'_>],
    update: &AdamUpdate,
    skip: Option<&Tensor>,
) -> TensorResult<()> {
    forbid("adam_update_many")?;
    let mut dense_parts = Vec::with_capacity(items.len());
    for item in items {
        let master = item.master.map(dense).transpose()?;
        dense_parts.push((dense(item.grad)?, dense(item.m)?, dense(item.v)?, master));
    }
    let skip = skip.map(dense).transpose()?;
    let mut done = vec![false; items.len()];
    for first in 0..items.len() {
        if done[first] {
            continue;
        }
        let key = |i: usize| {
            (
                items[i].weight.dtype(),
                dense_parts[i].0.dtype(),
                dense_parts[i].3.is_some(),
                items[i].step,
            )
        };
        let same_count = |i: usize| match (items[i].skipped, items[first].skipped) {
            (None, None) => true,
            (Some(a), Some(b)) => a.shares_storage(b),
            _ => false,
        };
        let group: Vec<usize> = (first..items.len())
            .filter(|&i| !done[i] && key(i) == key(first) && same_count(i))
            .collect();
        let (keep, l2) = if update.decoupled {
            (1.0 - update.lr * update.weight_decay, 0.0)
        } else {
            (1.0, update.weight_decay)
        };
        let step = items[first].step;
        let scalars = AdamScalars {
            lr: update.lr as f32,
            beta1: update.beta1 as f32,
            beta2: update.beta2 as f32,
            eps: update.eps as f32,
            l2: l2 as f32,
            keep: keep as f32,
            bias1: (1.0 - update.beta1.powi(step)) as f32,
            bias2: (1.0 - update.beta2.powi(step)) as f32,
            step: step as f32,
            ln_beta1: update.beta1.ln() as f32,
            ln_beta2: update.beta2.ln() as f32,
        };
        let counted = items[first].skipped.map(dense).transpose()?;
        let width = adam_slots(
            dense_parts[first].3.is_some(),
            skip.is_some(),
            counted.is_some(),
        );
        for chunk in group.chunks(width) {
            let mut slots = Vec::with_capacity(chunk.len());
            for &i in chunk {
                let (grad, m, v, master) = &dense_parts[i];
                slots.push(AdamSlot {
                    master: master.as_ref().map(buffer).transpose()?,
                    weight: buffer(items[i].weight)?,
                    grad: buffer(grad)?,
                    m: buffer(m)?,
                    v: buffer(v)?,
                });
            }
            let flag = skip.as_ref().map(buffer).transpose()?;
            let count = counted.as_ref().map(buffer).transpose()?;
            slots[0]
                .weight
                .gpu()
                .adam_group_dev(&slots, scalars, flag, count)?;
        }
        for &i in &group {
            done[i] = true;
        }
    }
    Ok(())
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
    pub fn sgd_update_(
        &self,
        _grad: &Tensor,
        _buf: &Tensor,
        _update: &SgdUpdate,
    ) -> TensorResult<()> {
        Err(TensorError::NotDeviceResident)
    }
}

/// Needs the `gpu` feature.
#[cfg(not(feature = "gpu"))]
pub fn adam_update_many(
    _items: &[AdamTensors<'_>],
    _update: &AdamUpdate,
    _skip: Option<&Tensor>,
) -> TensorResult<()> {
    Err(TensorError::NotDeviceResident)
}
