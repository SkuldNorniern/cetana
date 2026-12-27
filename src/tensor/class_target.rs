use std::iter::once;

use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
use crate::device::Device;
use crate::trace::{Op, pair, record_many};

impl Tensor {
    /// `(local, owned)` for the shard of `rows` classes starting at class `start`: each of
    /// these `I32` ids minus `start` (0 when outside the shard) and an `F32` tensor of 1 where
    /// the id lies in the shard, 0 elsewhere. Not recorded for tracing.
    pub(crate) fn shard_ids(&self, start: usize, rows: usize) -> TensorResult<(Tensor, Tensor)> {
        let op = "shard_ids";
        if self.dtype() != DType::I32 {
            return Err(TensorError::IndexDType {
                op,
                dtype: self.dtype(),
            });
        }
        let invalid = |_| TensorError::Numina(NuminaError::InvalidOperand { op });
        let (start, rows) = (
            i32::try_from(start).map_err(invalid)?,
            i32::try_from(rows).map_err(invalid)?,
        );
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let ids = dense(self)?;
            let ib = buffer(&ids)?;
            let (local, owned) = ib.gpu().shard_ids_dev(ib, start as usize, rows as usize)?;
            return Ok((wrap(local, self.dims())?, wrap(owned, self.dims())?));
        }
        let (mut local, mut owned) = (Vec::new(), Vec::new());
        for id in self.to_vec::<i32>()? {
            let rel = id.wrapping_sub(start);
            let inside = (0..rows).contains(&rel);
            local.push(if inside { rel } else { 0 });
            owned.push(if inside { 1.0f32 } else { 0.0 });
        }
        let cpu = Device::cpu();
        Ok((
            Tensor::from_vec(local, self.dims(), &cpu)?,
            Tensor::from_vec(owned, self.dims(), &cpu)?,
        ))
    }

    /// `(ids, weights)` for a loss over `classes` of these `I32` targets: an `ignore`d
    /// target reads class 0 with weight zero, the others carry their entry of `weight`
    /// (an `F32` tensor of `[classes]`) or 1.
    ///
    /// A target outside the classes is an error on the host. A device cannot be asked
    /// without waiting for its queue, so there the target gets a NaN weight.
    pub(crate) fn target_weights(
        &self,
        classes: usize,
        ignore: Option<i32>,
        weight: Option<&Tensor>,
    ) -> TensorResult<(Tensor, Tensor)> {
        let inputs: Vec<&Tensor> = once(self).chain(weight).collect();
        let outs = record_many(
            || Op::TargetWeights {
                classes,
                ignore,
                weighted: weight.is_some(),
            },
            &inputs,
            || {
                let (a, b) = self.target_weights_run(classes, ignore, weight)?;
                Ok(vec![a, b])
            },
        )?;
        pair(outs)
    }

    fn target_weights_run(
        &self,
        classes: usize,
        ignore: Option<i32>,
        weight: Option<&Tensor>,
    ) -> TensorResult<(Tensor, Tensor)> {
        let op = "target_weights";
        let invalid = || TensorError::Numina(NuminaError::InvalidOperand { op });
        if self.dtype() != DType::I32 {
            return Err(TensorError::IndexDType {
                op,
                dtype: self.dtype(),
            });
        }
        if let Some(weight) = weight {
            self.same_device(weight)?;
            if weight.dims() != [classes] || weight.dtype() != DType::F32 {
                return Err(invalid());
            }
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let (targets, filler) = (dense(self)?, weight.cloned());
            let filler = match filler {
                Some(weight) => dense(&weight)?,
                None => Tensor::zeros(&[1], DType::F32, &self.device())?,
            };
            let tb = buffer(&targets)?;
            let (ids, weights) = tb.gpu().target_weights_dev(
                tb,
                buffer(&filler)?,
                classes,
                ignore,
                weight.is_some(),
            )?;
            return Ok((wrap(ids, self.dims())?, wrap(weights, self.dims())?));
        }
        let table = match weight {
            Some(weight) => Some(weight.to_vec::<f32>()?),
            None => None,
        };
        let mut ids = Vec::with_capacity(self.numel());
        let mut weights = Vec::with_capacity(self.numel());
        for (at, id) in self.to_vec::<i32>()?.into_iter().enumerate() {
            if Some(id) == ignore {
                ids.push(0);
                weights.push(0.0f32);
                continue;
            }
            let class = usize::try_from(id)
                .ok()
                .filter(|&c| c < classes)
                .ok_or_else(|| {
                    let mut index = vec![0; self.rank()];
                    let mut rest = at;
                    for d in (0..self.rank()).rev() {
                        index[d] = rest % self.dims()[d].max(1);
                        rest /= self.dims()[d].max(1);
                    }
                    NuminaError::IndexOutOfRange {
                        index,
                        shape: self.dims().to_vec(),
                    }
                })?;
            ids.push(id);
            weights.push(table.as_ref().map_or(1.0, |t| t[class]));
        }
        let cpu = Device::cpu();
        Ok((
            Tensor::from_vec(ids, self.dims(), &cpu)?,
            Tensor::from_vec(weights, self.dims(), &cpu)?,
        ))
    }
}
