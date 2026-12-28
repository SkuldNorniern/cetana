use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
use crate::trace::{Op, pair, record_many};

fn invalid() -> TensorError {
    TensorError::Numina(NuminaError::InvalidOperand { op: "short_conv" })
}

impl Tensor {
    /// One step of a depthwise causal convolution of `self`, `[batch, time, channels]`, by
    /// `weight`, `[channels, width]`, continuing from `ring`, `[batch, width - 1,
    /// channels]`, the inputs before `self`. A set element of `reset`, `Bool [batch,
    /// time]`, starts a new document at that position: the taps reaching back past it
    /// read zero, here and in later steps. Gives the output and the ring for the next
    /// step, both in the dtype of `self`. Traces record it as one node, differentiated
    /// through its composite form.
    pub fn short_conv(
        &self,
        weight: &Tensor,
        ring: &Tensor,
        reset: &Tensor,
    ) -> TensorResult<(Tensor, Tensor)> {
        let outs = record_many(
            || Op::ShortConv,
            &[self, weight, ring, reset],
            || self.short_conv_run(weight, ring, reset),
        )?;
        pair(outs)
    }

    fn short_conv_run(
        &self,
        weight: &Tensor,
        ring: &Tensor,
        reset: &Tensor,
    ) -> TensorResult<Vec<Tensor>> {
        let [batch, time, channels, width] = short_conv_dims(self, weight, ring, reset)?;
        #[cfg(not(feature = "gpu"))]
        let _ = (batch, time, channels, width);
        #[cfg(feature = "gpu")]
        if self.on_gpu() && self.dtype() != DType::F64 {
            let (x, w, r, m) = (dense(self)?, dense(weight)?, dense(ring)?, dense(reset)?);
            let xb = buffer(&x)?;
            let (y, next) = xb.gpu().short_conv_dev(
                [xb, buffer(&w)?, buffer(&r)?, buffer(&m)?],
                [batch, time, channels, width],
            )?;
            return Ok(vec![
                wrap(y, self.dims())?,
                wrap(next, &[batch, width - 1, channels])?,
            ]);
        }
        short_conv_composed(&[self.clone(), weight.clone(), ring.clone(), reset.clone()])
    }
}

fn short_conv_dims(
    x: &Tensor,
    weight: &Tensor,
    ring: &Tensor,
    reset: &Tensor,
) -> TensorResult<[usize; 4]> {
    let &[batch, time, channels] = x.dims() else {
        return Err(invalid());
    };
    let &[wc, width] = weight.dims() else {
        return Err(invalid());
    };
    if wc != channels
        || width == 0
        || ring.dims() != [batch, width - 1, channels]
        || reset.dims() != [batch, time]
        || reset.dtype() != DType::Bool
    {
        return Err(invalid());
    }
    for t in [weight, ring, reset] {
        x.same_device(t)?;
    }
    x.same_dtype("short_conv", weight)?;
    x.same_dtype("short_conv", ring)?;
    Ok([batch, time, channels, width])
}

/// [`Tensor::short_conv`] over its inputs `[x, weight, ring, reset]` as differentiable
/// primitives, summed in `f32` (`f64` for `f64` inputs).
pub(crate) fn short_conv_composed(ins: &[Tensor]) -> TensorResult<Vec<Tensor>> {
    let [x, weight, ring, reset] = ins else {
        return Err(invalid());
    };
    let [batch, time, channels, width] = short_conv_dims(x, weight, ring, reset)?;
    let device = x.device();
    let compute = if x.dtype() == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let held = width - 1;
    let all = Tensor::cat(&[ring.to_dtype(compute)?, x.to_dtype(compute)?], 1)?;
    let one = Tensor::full(&[1], 1.0, DType::F32, &device)?;
    let zero = Tensor::full(&[1], 0.0, DType::F32, &device)?;
    let starts = reset.select(&one, &zero)?;
    let lead = Tensor::zeros(&[batch, held], DType::F32, &device)?;
    let doc = Tensor::cat(&[lead, starts], 1)?.cumsum(1)?;
    let keep = |from: usize, len: usize, at: &Tensor| -> TensorResult<Tensor> {
        let same = doc.narrow(from, len, 1)?.eq(at)?;
        let on = Tensor::full(&[1], 1.0, compute, &device)?;
        let off = Tensor::full(&[1], 0.0, compute, &device)?;
        same.select(&on, &off)?.unsqueeze(2)
    };
    let here = doc.narrow(held, time, 1)?;
    let w = weight.to_dtype(compute)?;
    let mut y = Tensor::zeros(&[batch, time, channels], compute, &device)?;
    for j in 0..width {
        let tap = w.narrow(j, 1, 1)?.reshape(&[1, 1, channels])?;
        let term = all.narrow(j, time, 1)?.mul(&keep(j, time, &here)?)?;
        y = y.add(&term.mul(&tap)?)?;
    }
    let last = doc.narrow(time + held - 1, 1, 1)?;
    let next = all.narrow(time, held, 1)?.mul(&keep(time, held, &last)?)?;
    Ok(vec![y.to_dtype(x.dtype())?, next.to_dtype(x.dtype())?])
}
