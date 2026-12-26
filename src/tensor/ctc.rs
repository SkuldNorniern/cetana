use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::TensorResult;
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
use crate::device::Device;
#[cfg(feature = "gpu")]
use crate::kernels::CtcShape;

/// Targets `[n, slots]` and the two length vectors `[n]`, all `I32`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CtcItems<'a> {
    pub targets: &'a Tensor,
    pub input_lengths: &'a Tensor,
    pub target_lengths: &'a Tensor,
}

fn log_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    if hi == f64::NEG_INFINITY {
        hi
    } else {
        hi + (lo - hi).exp().ln_1p()
    }
}

struct Host {
    x: Vec<f64>,
    targets: Vec<i32>,
    input_lengths: Vec<i32>,
    target_lengths: Vec<i32>,
    frames: usize,
    batch: usize,
    classes: usize,
    slots: usize,
    blank: usize,
}

impl Host {
    fn read(x: &Tensor, items: &CtcItems<'_>, blank: usize) -> TensorResult<Host> {
        let &[frames, batch, classes] = x.dims() else {
            return Err(NuminaError::InvalidOperand { op: "ctc_loss" }.into());
        };
        Ok(Host {
            x: x.to_dtype(DType::F64)?.to_vec::<f64>()?,
            targets: items.targets.to_vec::<i32>()?,
            input_lengths: items.input_lengths.to_vec::<i32>()?,
            target_lengths: items.target_lengths.to_vec::<i32>()?,
            frames,
            batch,
            classes,
            slots: items.targets.numel() / batch.max(1),
            blank,
        })
    }

    /// Frames and state labels of item `n`, or `None` when it is out of bounds.
    fn item(&self, n: usize) -> Option<(usize, Vec<usize>)> {
        let frames = usize::try_from(self.input_lengths[n]).ok()?;
        let len = usize::try_from(self.target_lengths[n]).ok()?;
        if frames == 0 || frames > self.frames || len > self.slots {
            return None;
        }
        let mut labels = vec![self.blank];
        for &id in &self.targets[n * self.slots..][..len] {
            let id = usize::try_from(id).ok()?;
            if id >= self.classes || id == self.blank {
                return None;
            }
            labels.extend([id, self.blank]);
        }
        Some((frames, labels))
    }

    fn at(&self, t: usize, n: usize, class: usize) -> f64 {
        self.x[(t * self.batch + n) * self.classes + class]
    }
}

impl Tensor {
    /// Per-item CTC loss `[n]` of these log-probabilities `[frames, n, classes]` in their
    /// dtype, and the forward lattice the gradient reads. The host computes in `f64`, a
    /// device in `f32`. Not recorded for tracing.
    pub(crate) fn ctc_forward(
        &self,
        items: CtcItems<'_>,
        blank: usize,
    ) -> TensorResult<(Tensor, Tensor)> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let shape = ctc_shape(self, &items, blank)?;
            let (x, targets) = (dense(self)?, dense(items.targets)?);
            let (ilen, tlen) = (dense(items.input_lengths)?, dense(items.target_lengths)?);
            let xb = buffer(&x)?;
            let (loss, alpha) = xb.gpu().ctc_forward_dev(
                xb,
                [buffer(&targets)?, buffer(&ilen)?, buffer(&tlen)?],
                &shape,
            )?;
            let loss = wrap(loss, &[shape.batch])?.to_dtype(self.dtype())?;
            let alpha = wrap(alpha, &[shape.batch, shape.frames, shape.width()])?;
            return Ok((loss, alpha));
        }
        let host = Host::read(self, &items, blank)?;
        let width = 2 * host.slots + 1;
        let mut alpha = vec![f64::NEG_INFINITY; host.batch * host.frames * width];
        let mut loss = vec![f64::NAN; host.batch];
        for (n, out) in loss.iter_mut().enumerate() {
            let Some((frames, labels)) = host.item(n) else {
                continue;
            };
            let states = labels.len();
            let rows = &mut alpha[n * host.frames * width..][..host.frames * width];
            for t in 0..frames {
                for s in 0..states {
                    let mut acc = if s < 2 { 0.0 } else { f64::NEG_INFINITY };
                    if t > 0 {
                        let prev = (t - 1) * width;
                        acc = rows[prev + s];
                        if s >= 1 {
                            acc = log_add(acc, rows[prev + s - 1]);
                        }
                        if s >= 2 && s % 2 == 1 && labels[s - 2] != labels[s] {
                            acc = log_add(acc, rows[prev + s - 2]);
                        }
                    }
                    rows[t * width + s] = acc + host.at(t, n, labels[s]);
                }
            }
            let last = &rows[(frames - 1) * width..][..states];
            let tail = last[states.saturating_sub(2)..]
                .iter()
                .fold(f64::NEG_INFINITY, |acc, &v| log_add(acc, v));
            *out = -tail;
        }
        let cpu = Device::cpu();
        let loss = Tensor::from_vec(loss, &[host.batch], &cpu)?.to_dtype(self.dtype())?;
        let alpha = Tensor::from_vec(alpha, &[host.batch, host.frames, width], &cpu)?;
        Ok((loss, alpha))
    }

    /// Gradient of [`ctc_forward`](Tensor::ctc_forward) with respect to these
    /// log-probabilities, from its lattice and the gradient `g` of each item's loss.
    pub(crate) fn ctc_backward(
        &self,
        items: CtcItems<'_>,
        blank: usize,
        alpha: &Tensor,
        g: &Tensor,
    ) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let shape = ctc_shape(self, &items, blank)?;
            let (x, targets) = (dense(self)?, dense(items.targets)?);
            let (ilen, tlen) = (dense(items.input_lengths)?, dense(items.target_lengths)?);
            let (alpha, g) = (dense(alpha)?, dense(&g.to_dtype(DType::F32)?)?);
            let xb = buffer(&x)?;
            let out = xb.gpu().ctc_backward_dev(
                xb,
                [buffer(&targets)?, buffer(&ilen)?, buffer(&tlen)?],
                [buffer(&alpha)?, buffer(&g)?],
                &shape,
            )?;
            return wrap(out, self.dims())?.to_dtype(self.dtype());
        }
        let host = Host::read(self, &items, blank)?;
        let width = 2 * host.slots + 1;
        let alpha = alpha.to_vec::<f64>()?;
        let g = g.to_dtype(DType::F64)?.to_vec::<f64>()?;
        let mut out = vec![0.0f64; host.x.len()];
        for n in 0..host.batch {
            let Some((frames, labels)) = host.item(n) else {
                out[n * host.classes..][..host.classes].fill(f64::NAN);
                continue;
            };
            if g[n] == 0.0 {
                continue;
            }
            let states = labels.len();
            let rows = &alpha[n * host.frames * width..][..host.frames * width];
            let ll = rows[(frames - 1) * width..][states.saturating_sub(2)..states]
                .iter()
                .fold(f64::NEG_INFINITY, |acc, &v| log_add(acc, v));
            let mut beta = vec![f64::NEG_INFINITY; states];
            for t in (0..frames).rev() {
                let mut row = vec![f64::NEG_INFINITY; states];
                for s in 0..states {
                    row[s] = if t + 1 == frames {
                        if s + 2 >= states {
                            0.0
                        } else {
                            f64::NEG_INFINITY
                        }
                    } else {
                        let step = |to: usize| beta[to] + host.at(t + 1, n, labels[to]);
                        let mut acc = step(s);
                        if s + 1 < states {
                            acc = log_add(acc, step(s + 1));
                        }
                        if s % 2 == 1 && s + 2 < states && labels[s + 2] != labels[s] {
                            acc = log_add(acc, step(s + 2));
                        }
                        acc
                    };
                }
                for s in 0..states {
                    let at = (t * host.batch + n) * host.classes + labels[s];
                    out[at] -= g[n] * (rows[t * width + s] + row[s] - ll).exp();
                }
                beta = row;
            }
        }
        Tensor::from_vec(out, self.dims(), &Device::cpu())?.to_dtype(self.dtype())
    }
}

#[cfg(feature = "gpu")]
fn ctc_shape(x: &Tensor, items: &CtcItems<'_>, blank: usize) -> TensorResult<CtcShape> {
    x.same_device(items.targets)?;
    x.same_device(items.input_lengths)?;
    x.same_device(items.target_lengths)?;
    let &[frames, batch, classes] = x.dims() else {
        return Err(NuminaError::InvalidOperand { op: "ctc_loss" }.into());
    };
    Ok(CtcShape {
        frames,
        batch,
        classes,
        slots: items.targets.numel() / batch.max(1),
        blank,
    })
}
