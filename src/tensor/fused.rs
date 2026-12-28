use std::sync::Arc;

use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
use crate::device::Device;
#[cfg(feature = "gpu")]
use crate::kernels::{NormVector, Span, scale_slots};
#[cfg(feature = "gpu")]
use crate::trace::recording;
use crate::trace::{Epilogue, Fused, Op, forbid_read, pair, record, record_many, triple};

/// `(rows, n)` of a tensor viewed as rows over its last axis.
fn rows_of(op: &'static str, t: &Tensor) -> TensorResult<(usize, usize)> {
    let n = *t
        .dims()
        .last()
        .ok_or(TensorError::Numina(NuminaError::InvalidOperand { op }))?;
    Ok((t.numel().checked_div(n).unwrap_or(0), n))
}

fn expect_features(op: &'static str, t: &Tensor, n: usize) -> TensorResult<()> {
    if t.dims() == [n] {
        Ok(())
    } else {
        Err(TensorError::Numina(NuminaError::InvalidOperand { op }))
    }
}

/// A `[n]` scale or shift as it lies in its buffer, copied first only when it runs backwards.
#[cfg(feature = "gpu")]
fn norm_vector(t: &Tensor) -> TensorResult<Tensor> {
    match t.layout.strides() {
        [s] if *s >= 0 => Ok(t.clone()),
        _ => dense(t),
    }
}

#[cfg(feature = "gpu")]
fn vector_of(t: &Tensor) -> TensorResult<NormVector<'_>> {
    let stride = t.layout.strides().first().copied().unwrap_or(1);
    Ok(NormVector {
        buf: buffer(t)?,
        offset: t.layout.offset(),
        stride: usize::try_from(stride).unwrap_or(1),
    })
}

/// `tensors` with every one that is not contiguous copied, so each is a run of its buffer.
#[cfg(feature = "gpu")]
fn contiguous_all(tensors: &[Tensor]) -> TensorResult<Vec<Tensor>> {
    tensors
        .iter()
        .map(|t| match t.is_contiguous() {
            true => Ok(t.clone()),
            false => dense(t),
        })
        .collect()
}

#[cfg(feature = "gpu")]
fn span(t: &Tensor) -> TensorResult<Span<'_>> {
    Ok(Span {
        buf: buffer(t)?,
        at: t.layout.offset(),
        len: t.numel(),
    })
}

/// Sum of squares of every element of `tensors`, computed in `f64` from `f32` partial sums
/// on a device.
pub fn sum_of_squares(tensors: &[Tensor]) -> TensorResult<f64> {
    for t in tensors {
        forbid_read("sum_of_squares", t)?;
    }
    #[cfg(feature = "gpu")]
    if let Some(first) = tensors.first().filter(|t| t.on_gpu()) {
        let same = tensors
            .iter()
            .all(|t| t.on_gpu() && t.same_device(first).is_ok());
        if same {
            let flat = contiguous_all(tensors)?;
            let spans: Vec<Span<'_>> = flat.iter().map(span).collect::<TensorResult<_>>()?;
            let total = buffer(&flat[0])?.gpu().sum_squares_many_dev(&spans)?;
            return Ok(f64::from(wrap(total, &[1])?.item::<f32>()?));
        }
    }
    let mut total = 0.0f64;
    for t in tensors {
        let g = t.to_dtype(DType::F32)?;
        let axes: Vec<usize> = (0..g.rank()).collect();
        total += f64::from(g.mul(&g)?.sum(&axes, false)?.item::<f32>()?);
    }
    Ok(total)
}

/// Sum of squares of every element of `tensors` as a one-element `f32` tensor on their
/// device, with no host read.
pub(crate) fn sum_of_squares_tensor(tensors: &[Tensor]) -> TensorResult<Tensor> {
    #[cfg(feature = "gpu")]
    if let Some(first) = tensors.first().filter(|t| t.on_gpu()) {
        let same = tensors
            .iter()
            .all(|t| t.on_gpu() && t.same_device(first).is_ok());
        if same && !recording() {
            for t in tensors {
                forbid_read("sum_of_squares", t)?;
            }
            let flat = contiguous_all(tensors)?;
            let spans: Vec<Span<'_>> = flat.iter().map(span).collect::<TensorResult<_>>()?;
            let total = buffer(&flat[0])?.gpu().sum_squares_many_dev(&spans)?;
            return wrap(total, &[1]);
        }
    }
    let total = sum_of_squares(tensors)?;
    let device = tensors.first().map_or_else(Device::cpu, Tensor::device);
    Tensor::from_slice(&[total as f32], &[1], &device)
}

/// The norm `sqrt(sumsq)` and the factor `min(1, max_norm / (norm + eps))` as one-element
/// `f32` tensors on the device of `sumsq`. A norm that is not finite gives factor 1.
pub(crate) fn clip_factor(
    sumsq: &Tensor,
    max_norm: f64,
    eps: f64,
) -> TensorResult<(Tensor, Tensor)> {
    #[cfg(feature = "gpu")]
    if sumsq.on_gpu() && !recording() {
        let (norm, scale) =
            buffer(sumsq)?
                .gpu()
                .clip_scale_dev(buffer(sumsq)?, max_norm as f32, eps as f32)?;
        return Ok((wrap(norm, &[1])?, wrap(scale, &[1])?));
    }
    let norm = f64::from(sumsq.item::<f32>()?).sqrt() as f32;
    let ratio = (max_norm / (f64::from(norm) + eps)) as f32;
    let scale = if norm.is_finite() && ratio < 1.0 {
        ratio
    } else {
        1.0
    };
    let device = sumsq.device();
    Ok((
        Tensor::from_slice(&[norm], &[1], &device)?,
        Tensor::from_slice(&[scale], &[1], &device)?,
    ))
}

/// Each of `tensors` times the one-element `f32` tensor `scale` on the same device, as new
/// tensors. On a device the factor is read by the kernel and never copied to the host.
pub(crate) fn scale_many_by(tensors: &[Tensor], scale: &Tensor) -> TensorResult<Vec<Tensor>> {
    #[cfg(feature = "gpu")]
    if !recording()
        && scale.on_gpu()
        && let Some(first) = tensors.first().filter(|t| t.on_gpu())
    {
        let same = tensors
            .iter()
            .all(|t| t.on_gpu() && t.same_device(first).is_ok());
        if same {
            return scale_many_by_device(tensors, scale);
        }
    }
    tensors
        .iter()
        .map(|t| t.mul(&scale.to_dtype(t.dtype())?))
        .collect()
}

#[cfg(feature = "gpu")]
fn scale_many_by_device(tensors: &[Tensor], scale: &Tensor) -> TensorResult<Vec<Tensor>> {
    let scale_dense = dense(scale)?;
    let factor = buffer(&scale_dense)?;
    let dense = contiguous_all(tensors)?;
    let mut out: Vec<Option<Tensor>> = vec![None; tensors.len()];
    for dtype in [DType::F32, DType::BF16] {
        let at: Vec<usize> = (0..dense.len())
            .filter(|&i| dense[i].dtype() == dtype)
            .collect();
        let spans: Vec<Span<'_>> = at
            .iter()
            .map(|&i| span(&dense[i]))
            .collect::<TensorResult<_>>()?;
        let slots = scale_slots(&spans);
        for (chunk, buffers) in at.chunks(slots).zip(spans.chunks(slots)) {
            let scaled = buffers[0].buf.gpu().scale_group_by_dev(buffers, factor)?;
            for (&i, buf) in chunk.iter().zip(scaled) {
                out[i] = Some(wrap(buf, tensors[i].dims())?);
            }
        }
    }
    out.into_iter()
        .zip(tensors)
        .map(|(done, t)| match done {
            Some(done) => Ok(done),
            None => t.mul(&scale.to_dtype(t.dtype())?),
        })
        .collect()
}

/// Each of `tensors` times `scale`, as new tensors. On a device the launches are shared
/// between tensors of one dtype.
pub fn scale_many(tensors: &[Tensor], scale: f64) -> TensorResult<Vec<Tensor>> {
    #[cfg(feature = "gpu")]
    if !recording()
        && let Some(first) = tensors.first().filter(|t| t.on_gpu())
    {
        let same = tensors
            .iter()
            .all(|t| t.on_gpu() && t.same_device(first).is_ok());
        if same {
            return scale_many_on_device(tensors, scale);
        }
    }
    tensors.iter().map(|t| t.mul_scalar(scale)).collect()
}

#[cfg(feature = "gpu")]
fn scale_many_on_device(tensors: &[Tensor], scale: f64) -> TensorResult<Vec<Tensor>> {
    let dense = contiguous_all(tensors)?;
    let mut out: Vec<Option<Tensor>> = vec![None; tensors.len()];
    for dtype in [DType::F32, DType::BF16] {
        let at: Vec<usize> = (0..dense.len())
            .filter(|&i| dense[i].dtype() == dtype)
            .collect();
        let spans: Vec<Span<'_>> = at
            .iter()
            .map(|&i| span(&dense[i]))
            .collect::<TensorResult<_>>()?;
        let slots = scale_slots(&spans);
        for (chunk, buffers) in at.chunks(slots).zip(spans.chunks(slots)) {
            let gpu = buffers[0].buf.gpu();
            let scaled = gpu.scale_group_dev(buffers, scale as f32)?;
            for (&i, buf) in chunk.iter().zip(scaled) {
                out[i] = Some(wrap(buf, tensors[i].dims())?);
            }
        }
    }
    out.into_iter()
        .zip(tensors)
        .map(|(done, t)| match done {
            Some(done) => Ok(done),
            None => t.mul_scalar(scale),
        })
        .collect()
}

fn reciprocal(t: &Tensor) -> TensorResult<Tensor> {
    Tensor::ones(&[1], t.dtype(), &t.device())?.div(t)
}

impl Tensor {
    /// Run a fused elementwise kernel over `inputs`, which broadcast to its shape, giving
    /// one tensor per result. On the host or without a device kernel the steps run as
    /// separate operations.
    pub(crate) fn fused(kernel: &Arc<Fused>, inputs: &[&Tensor]) -> TensorResult<Vec<Tensor>> {
        record_many(
            || Op::Fused(Arc::clone(kernel)),
            inputs,
            || {
                #[cfg(feature = "gpu")]
                if inputs.first().is_some_and(|t| t.on_gpu()) {
                    return super::gpu::fused(kernel, inputs);
                }
                kernel.evaluate(inputs)
            },
        )
    }

    /// The product of the first two `inputs`, plus the third as a bias when `bias`, with
    /// `epilogue` applied, its second operand last. On the host or without a device kernel
    /// the epilogue runs as separate operations.
    pub(crate) fn matmul_epilogue(
        inputs: &[&Tensor],
        bias: bool,
        epilogue: Epilogue,
    ) -> TensorResult<Vec<Tensor>> {
        record_many(
            || Op::MatmulEpilogue { bias, epilogue },
            inputs,
            || {
                let wanted = 2 + usize::from(bias) + usize::from(epilogue.operand());
                let (&[a, b, ..], true) = (inputs, inputs.len() == wanted) else {
                    return Err(TensorError::Numina(NuminaError::InvalidOperand {
                        op: "matmul epilogue",
                    }));
                };
                let bias = if bias { Some(inputs[2]) } else { None };
                let x = if epilogue.operand() {
                    inputs.last().copied()
                } else {
                    None
                };
                #[cfg(feature = "gpu")]
                if a.on_gpu() {
                    return super::gpu::matmul_epilogue(a, b, bias, epilogue, x);
                }
                let y = match bias {
                    Some(bias) => a.matmul_bias(b, bias)?,
                    None => a.matmul(b)?,
                };
                epilogue.evaluate(y, x)
            },
        )
    }

    /// Layer norm over the last axis, scaled by `gamma` and shifted by `beta`, with the
    /// mean and reciprocal standard deviation of each row in `f32` for the backward pass
    /// (`f64` for `f64` input).
    pub(crate) fn layer_norm(
        &self,
        gamma: &Tensor,
        beta: &Tensor,
        eps: f64,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let outs = record_many(
            || Op::LayerNorm { eps },
            &[self, gamma, beta],
            || {
                let (a, b, c) = self.layer_norm_run(gamma, beta, eps)?;
                Ok(vec![a, b, c])
            },
        )?;
        triple(outs)
    }

    /// Root-mean-square norm over the last axis scaled by `gamma`, with the statistics
    /// and the product in `f32` and one rounding to the dtype of `self`. Traces record it
    /// as one node, differentiated through its composite form.
    pub fn rms_norm(&self, gamma: &Tensor, eps: f64) -> TensorResult<Tensor> {
        record(
            || Op::RmsNorm { eps },
            &[self, gamma],
            || self.rms_norm_run(gamma, eps),
        )
    }

    fn rms_norm_run(&self, gamma: &Tensor, eps: f64) -> TensorResult<Tensor> {
        let (rows, n) = rows_of("rms_norm", self)?;
        #[cfg(not(feature = "gpu"))]
        let _ = rows;
        expect_features("rms_norm", gamma, n)?;
        self.same_device(gamma)?;
        self.same_dtype("rms_norm", gamma)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() && self.dtype() != DType::F64 {
            let (x, gamma) = (dense(self)?, norm_vector(gamma)?);
            let xb = buffer(&x)?;
            let y = xb
                .gpu()
                .rms_norm_dev(xb, vector_of(&gamma)?, rows, n, eps as f32)?;
            return wrap(y, self.dims());
        }
        let compute = if self.dtype() == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        let x = self.to_dtype(compute)?;
        let last = self.dims().len() - 1;
        let scale = x.mul(&x)?.mean(&[last], true)?.add_scalar(eps)?.rsqrt()?;
        let y = x.mul(&scale)?.mul(&gamma.to_dtype(compute)?)?;
        y.to_dtype(self.dtype())
    }

    /// Rotary embedding of `self`, `[batch, time, heads, dim]`, by `cos` and `sin`,
    /// `[batch, time, dim]`: the first and second halves of each head turn as the real
    /// and imaginary parts of `dim / 2` complex numbers. Traces record it as one node,
    /// differentiated through its composite form.
    pub fn rope(&self, cos: &Tensor, sin: &Tensor) -> TensorResult<Tensor> {
        record(|| Op::Rope, &[self, cos, sin], || self.rope_run(cos, sin))
    }

    fn rope_run(&self, cos: &Tensor, sin: &Tensor) -> TensorResult<Tensor> {
        let invalid = || TensorError::Numina(NuminaError::InvalidOperand { op: "rope" });
        let &[b, t, heads, dim] = self.dims() else {
            return Err(invalid());
        };
        if cos.dims() != [b, t, dim] || sin.dims() != [b, t, dim] || dim % 2 != 0 {
            return Err(invalid());
        }
        self.same_device(cos)?;
        self.same_device(sin)?;
        self.same_dtype("rope", cos)?;
        self.same_dtype("rope", sin)?;
        #[cfg(not(feature = "gpu"))]
        let _ = heads;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let (x, cos, sin) = (dense(self)?, dense(cos)?, dense(sin)?);
            let (xb, cb, sb) = (buffer(&x)?, buffer(&cos)?, buffer(&sin)?);
            let y = xb.gpu().rope_dev(xb, cb, sb, heads, dim)?;
            return wrap(y, self.dims());
        }
        let half = dim / 2;
        let (lo, hi) = (self.narrow(0, half, 3)?, self.narrow(half, half, 3)?);
        let turned = Tensor::cat(&[hi.neg()?, lo], 3)?;
        let (cos, sin) = (cos.unsqueeze(2)?, sin.unsqueeze(2)?);
        self.mul(&cos)?.add(&turned.mul(&sin)?)
    }

    fn layer_norm_run(
        &self,
        gamma: &Tensor,
        beta: &Tensor,
        eps: f64,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let (rows, n) = rows_of("layer_norm", self)?;
        expect_features("layer_norm", gamma, n)?;
        expect_features("layer_norm", beta, n)?;
        self.same_device(gamma)?;
        self.same_device(beta)?;
        self.same_dtype("layer_norm", gamma)?;
        self.same_dtype("layer_norm", beta)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() && self.dtype() != DType::F64 {
            let x = dense(self)?;
            let (gamma, beta) = (norm_vector(gamma)?, norm_vector(beta)?);
            let (gb, bb) = (vector_of(&gamma)?, vector_of(&beta)?);
            let xb = buffer(&x)?;
            let (y, mean, rstd) = xb.gpu().layer_norm_dev(xb, gb, bb, rows, n, eps as f32)?;
            return Ok((
                wrap(y, self.dims())?,
                wrap(mean, &[rows])?,
                wrap(rstd, &[rows])?,
            ));
        }
        let last = [self.rank() - 1];
        let centered = self.sub(&self.mean(&last, true)?)?;
        let variance = centered.mul(&centered)?.mean(&last, true)?;
        let rstd = reciprocal(&variance.add_scalar(eps)?.sqrt()?)?;
        let y = centered.mul(&rstd)?.mul(gamma)?.add(beta)?;
        let mean = self.mean(&last, false)?.reshape(&[rows])?;
        let stats = if self.dtype() == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        Ok((
            y,
            mean.to_dtype(stats)?,
            rstd.reshape(&[rows])?.to_dtype(stats)?,
        ))
    }

    /// Gradients of [`layer_norm`](Tensor::layer_norm) with respect to its input, scale
    /// and shift, given the output gradient `dy` and the saved `mean` and `rstd`.
    pub(crate) fn layer_norm_backward(
        &self,
        dy: &Tensor,
        gamma: &Tensor,
        mean: &Tensor,
        rstd: &Tensor,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let outs = record_many(
            || Op::LayerNormBackward,
            &[self, dy, gamma, mean, rstd],
            || {
                let (a, b, c) = self.layer_norm_backward_run(dy, gamma, mean, rstd)?;
                Ok(vec![a, b, c])
            },
        )?;
        triple(outs)
    }

    fn layer_norm_backward_run(
        &self,
        dy: &Tensor,
        gamma: &Tensor,
        mean: &Tensor,
        rstd: &Tensor,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let (rows, n) = rows_of("layer_norm_backward", self)?;
        expect_features("layer_norm_backward", gamma, n)?;
        if dy.dims() != self.dims() || mean.dims() != [rows] || rstd.dims() != [rows] {
            return Err(TensorError::Numina(NuminaError::InvalidOperand {
                op: "layer_norm_backward",
            }));
        }
        self.same_device(dy)?;
        self.same_device(gamma)?;
        self.same_device(mean)?;
        self.same_device(rstd)?;
        self.same_dtype("layer_norm_backward", dy)?;
        self.same_dtype("layer_norm_backward", gamma)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() && self.dtype() != DType::F64 {
            let (x, dy, gamma) = (dense(self)?, dense(dy)?, norm_vector(gamma)?);
            let (mean, rstd) = (dense(mean)?, dense(rstd)?);
            let (xb, db) = (buffer(&x)?, buffer(&dy)?);
            let (dx, dg, dbeta) = xb.gpu().layer_norm_backward_dev(
                db,
                xb,
                vector_of(&gamma)?,
                buffer(&mean)?,
                buffer(&rstd)?,
                [rows, n],
            )?;
            return Ok((wrap(dx, self.dims())?, wrap(dg, &[n])?, wrap(dbeta, &[n])?));
        }
        let dtype = self.dtype();
        let (x, dy) = (self.reshape(&[rows, n])?, dy.reshape(&[rows, n])?);
        let mean = mean.to_dtype(dtype)?.reshape(&[rows, 1])?;
        let rstd = rstd.to_dtype(dtype)?.reshape(&[rows, 1])?;
        let xhat = x.sub(&mean)?.mul(&rstd)?;
        let scaled = dy.mul(gamma)?;
        let m1 = scaled.mean(&[1], true)?;
        let m2 = scaled.mul(&xhat)?.mean(&[1], true)?;
        let dx = rstd.mul(&scaled.sub(&m1)?.sub(&xhat.mul(&m2)?)?)?;
        let dgamma = dy.mul(&xhat)?.sum(&[0], false)?;
        let dbeta = dy.sum(&[0], false)?;
        Ok((dx.reshape(self.dims())?, dgamma, dbeta))
    }
}

const GELU_SCALE: f64 = 0.797_884_560_802_865_4;
const GELU_CUBIC: f64 = 0.044_715;

fn gelu_slope(x: &Tensor) -> TensorResult<Tensor> {
    let x2 = x.mul(x)?;
    let inner = x
        .add(&x2.mul(x)?.mul_scalar(GELU_CUBIC)?)?
        .mul_scalar(GELU_SCALE)?;
    let t = inner.tanh()?;
    let left = t.add_scalar(1.0)?.mul_scalar(0.5)?;
    let sech2 = t.mul(&t)?.neg()?.add_scalar(1.0)?;
    let poly = x2
        .mul_scalar(3.0 * GELU_CUBIC)?
        .add_scalar(1.0)?
        .mul_scalar(GELU_SCALE)?;
    let right = x.mul(&sech2)?.mul(&poly)?.mul_scalar(0.5)?;
    left.add(&right)
}

impl Tensor {
    /// Gradient of [`gelu`](Tensor::gelu) at `self`, given the output gradient `dy`.
    pub(crate) fn gelu_backward(&self, dy: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::GeluBackward,
            &[self, dy],
            || self.gelu_backward_run(dy),
        )
    }

    fn gelu_backward_run(&self, dy: &Tensor) -> TensorResult<Tensor> {
        self.same_device(dy)?;
        self.same_dtype("gelu_backward", dy)?;
        if dy.dims() != self.dims() {
            return Err(TensorError::Numina(NuminaError::InvalidOperand {
                op: "gelu_backward",
            }));
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() && self.dtype() != DType::F64 {
            let (x, dy) = (dense(self)?, dense(dy)?);
            let xb = buffer(&x)?;
            let out = xb.gpu().gelu_backward_dev(xb, buffer(&dy)?)?;
            return wrap(out, self.dims());
        }
        dy.mul(&gelu_slope(self)?)
    }

    /// Gradient of [`softmax`](Tensor::softmax), or of [`log_softmax`](Tensor::log_softmax)
    /// when `log`, along `axis`, with `self` the forward output and `dy` its gradient.
    pub(crate) fn softmax_backward(
        &self,
        dy: &Tensor,
        axis: usize,
        log: bool,
    ) -> TensorResult<Tensor> {
        record(
            || Op::SoftmaxBackward { axis, log },
            &[self, dy],
            || self.softmax_backward_run(dy, axis, log),
        )
    }

    fn softmax_backward_run(&self, dy: &Tensor, axis: usize, log: bool) -> TensorResult<Tensor> {
        self.same_device(dy)?;
        self.same_dtype("softmax_backward", dy)?;
        if dy.dims() != self.dims() || axis >= self.rank() {
            return Err(TensorError::Numina(NuminaError::InvalidOperand {
                op: "softmax_backward",
            }));
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() && self.dtype() != DType::F64 && axis + 1 == self.rank() {
            let (rows, n) = rows_of("softmax_backward", self)?;
            let (y, dy) = (dense(self)?, dense(dy)?);
            let yb = buffer(&y)?;
            let out = yb
                .gpu()
                .softmax_backward_dev(yb, buffer(&dy)?, rows, n, log)?;
            return wrap(out, self.dims());
        }
        if log {
            let total = dy.sum(&[axis], true)?;
            dy.sub(&self.exp()?.mul(&total)?)
        } else {
            let dot = dy.mul(self)?.sum(&[axis], true)?;
            self.mul(&dy.sub(&dot)?)
        }
    }

    /// Negative log-likelihood of integer `targets` under the softmax of each row of this
    /// `[rows, classes]` tensor, plus each row's log-sum-exp in `f32` for the backward pass.
    pub(crate) fn cross_entropy_rows(&self, targets: &Tensor) -> TensorResult<(Tensor, Tensor)> {
        let outs = record_many(
            || Op::CrossEntropyRows,
            &[self, targets],
            || {
                let (a, b) = self.cross_entropy_rows_run(targets)?;
                Ok(vec![a, b])
            },
        )?;
        pair(outs)
    }

    fn cross_entropy_rows_run(&self, targets: &Tensor) -> TensorResult<(Tensor, Tensor)> {
        let op = "cross_entropy";
        let invalid = || TensorError::Numina(NuminaError::InvalidOperand { op });
        let &[rows, _] = self.dims() else {
            return Err(invalid());
        };
        if targets.dims() != [rows] {
            return Err(invalid());
        }
        self.same_device(targets)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let (x, targets) = (dense(self)?, dense(targets)?);
            let xb = buffer(&x)?;
            let (loss, lse) =
                xb.gpu()
                    .cross_entropy_dev(xb, buffer(&targets)?, rows, self.dims()[1])?;
            return Ok((wrap(loss, &[rows])?, wrap(lse, &[rows])?));
        }
        let log_probs = self.log_softmax(1)?;
        let picked = log_probs.gather(&targets.reshape(&[rows, 1])?, 1)?;
        let lse = self.sub(&log_probs)?.narrow(0, 1, 1)?.reshape(&[rows])?;
        Ok((picked.neg()?.reshape(&[rows])?, lse.to_dtype(DType::F32)?))
    }

    /// Gradient of [`cross_entropy_rows`](Tensor::cross_entropy_rows) with respect to the
    /// logits `self`, given the gradient `g` of each row's loss and the saved `lse`.
    pub(crate) fn cross_entropy_backward(
        &self,
        targets: &Tensor,
        lse: &Tensor,
        g: &Tensor,
    ) -> TensorResult<Tensor> {
        record(
            || Op::CrossEntropyBackward,
            &[self, targets, lse, g],
            || self.cross_entropy_backward_run(targets, lse, g),
        )
    }

    fn cross_entropy_backward_run(
        &self,
        targets: &Tensor,
        lse: &Tensor,
        g: &Tensor,
    ) -> TensorResult<Tensor> {
        let op = "cross_entropy_backward";
        let invalid = || TensorError::Numina(NuminaError::InvalidOperand { op });
        let &[rows, classes] = self.dims() else {
            return Err(invalid());
        };
        if targets.dims() != [rows] || lse.dims() != [rows] || g.dims() != [rows] {
            return Err(invalid());
        }
        self.same_device(targets)?;
        self.same_device(lse)?;
        self.same_device(g)?;
        self.same_dtype(op, g)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let (x, targets) = (dense(self)?, dense(targets)?);
            let (lse, g) = (dense(lse)?, dense(g)?);
            let xb = buffer(&x)?;
            let out = xb.gpu().cross_entropy_backward_dev(
                xb,
                buffer(&targets)?,
                buffer(&lse)?,
                buffer(&g)?,
                classes,
            )?;
            return wrap(out, self.dims());
        }
        let probs = self
            .sub(&lse.to_dtype(self.dtype())?.reshape(&[rows, 1])?)?
            .exp()?;
        let hits = Tensor::ones(&[rows, 1], self.dtype(), &self.device())?.scatter_add(
            &targets.reshape(&[rows, 1])?,
            &[rows, classes],
            1,
        )?;
        probs.sub(&hits)?.mul(&g.reshape(&[rows, 1])?)
    }
}

#[cfg(test)]
#[cfg(feature = "gpu")]
mod tests {
    use super::*;
    use crate::device::Device;

    pub(super) fn gpu() -> Option<Device> {
        Device::default_gpu().ok()
    }

    pub(super) fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    pub(super) fn pair(
        values: &[f32],
        dims: &[usize],
        dtype: DType,
        gpu: &Device,
    ) -> (Tensor, Tensor) {
        let cpu = Tensor::from_slice(values, dims, &Device::cpu())
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let dev = cpu.to(gpu).unwrap();
        (cpu, dev)
    }

    pub(super) fn close(got: &Tensor, want: &Tensor, tol: f32) {
        assert_eq!(got.dims(), want.dims());
        let g = got.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let w = want.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        for (i, (a, b)) in g.iter().zip(&w).enumerate() {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "element {i}: gpu {a} cpu {b}"
            );
        }
    }

    #[test]
    fn layer_norm_matches_cpu_reference() {
        let Some(dev) = gpu() else { return };
        for (dtype, tol) in [(DType::F32, 1e-4), (DType::BF16, 5e-2)] {
            for dims in [[3usize, 5, 40], [2, 3, 300], [8, 130, 384], [1, 1, 1]] {
                let n = dims[2];
                let total: usize = dims.iter().product();
                let (cx, gx) = pair(&data(total, 1), &dims, dtype, &dev);
                let (cp, gp) = pair(&data(3 * n, 2), &[n, 3], dtype, &dev);
                let col = |t: &Tensor, i: usize| t.narrow(i, 1, 1).unwrap().squeeze(1).unwrap();
                let (cg, gg) = (col(&cp, 1), col(&gp, 1));
                let (cb, gb) = (col(&cp, 2), col(&gp, 2));
                let (cd, gd) = pair(&data(total, 4), &dims, dtype, &dev);
                let (cy, cm, cr) = cx.layer_norm(&cg, &cb, 1e-5).unwrap();
                let (gy, gm, gr) = gx.layer_norm(&gg, &gb, 1e-5).unwrap();
                close(&gy, &cy, tol);
                close(&gm, &cm, tol);
                close(&gr, &cr, tol);
                let want = cx.layer_norm_backward(&cd, &cg, &cm, &cr).unwrap();
                let got = gx.layer_norm_backward(&gd, &gg, &gm, &gr).unwrap();
                close(&got.0, &want.0, tol);
                close(&got.1, &want.1, tol * 4.0);
                close(&got.2, &want.2, tol * 4.0);
            }
        }
    }

    #[test]
    fn backward_kernels_match_cpu_reference() {
        let Some(dev) = gpu() else { return };
        for (dtype, tol) in [(DType::F32, 1e-4), (DType::BF16, 5e-2)] {
            for (rows, n) in [(7usize, 5usize), (4, 300), (1, 1)] {
                let total = rows * n;
                let (cx, gx) = pair(&data(total, 11), &[rows, n], dtype, &dev);
                let (cd, gd) = pair(&data(total, 12), &[rows, n], dtype, &dev);
                close(
                    &gx.gelu_backward(&gd).unwrap(),
                    &cx.gelu_backward(&cd).unwrap(),
                    tol,
                );
                for log in [false, true] {
                    let (cy, gy) = if log {
                        (cx.log_softmax(1).unwrap(), gx.log_softmax(1).unwrap())
                    } else {
                        (cx.softmax(1).unwrap(), gx.softmax(1).unwrap())
                    };
                    close(
                        &gy.softmax_backward(&gd, 1, log).unwrap(),
                        &cy.softmax_backward(&cd, 1, log).unwrap(),
                        tol,
                    );
                }
                let ids: Vec<i32> = (0..rows).map(|r| ((r * 7 + 3) % n) as i32).collect();
                let cpu = Device::cpu();
                let ct = Tensor::from_slice(&ids, &[rows], &cpu).unwrap();
                let gt = ct.to(&dev).unwrap();
                let (cl, clse) = cx.cross_entropy_rows(&ct).unwrap();
                let (gl, glse) = gx.cross_entropy_rows(&gt).unwrap();
                close(&gl, &cl, tol);
                close(&glse, &clse, tol);
                let (cg, gg) = pair(&data(rows, 13), &[rows], dtype, &dev);
                close(
                    &gx.cross_entropy_backward(&gt, &glse, &gg).unwrap(),
                    &cx.cross_entropy_backward(&ct, &clse, &cg).unwrap(),
                    tol,
                );
            }
        }
        let (_, gx) = pair(&data(6, 14), &[2, 3], DType::F32, &dev);
        let bad = Tensor::from_slice(&[1i32, 9], &[2], &dev).unwrap();
        let (loss, _) = gx.cross_entropy_rows(&bad).unwrap();
        assert!(loss.to_vec::<f32>().unwrap()[1].is_nan());
    }

    #[test]
    fn sum_of_squares_matches_cpu() {
        let Some(dev) = gpu() else { return };
        for dtype in [DType::F32, DType::BF16] {
            let sizes: Vec<usize> = [1usize, 37, 4096, 70_000, 0, 5, 300, 9]
                .into_iter()
                .cycle()
                .take(40)
                .collect();
            let mut cpu = Vec::new();
            let mut on_gpu = Vec::new();
            for (i, &n) in sizes.iter().enumerate() {
                let (c, g) = pair(&data(n, 20 + i as u64), &[n], dtype, &dev);
                cpu.push(c);
                on_gpu.push(g);
            }
            let want = sum_of_squares(&cpu).unwrap();
            let got = sum_of_squares(&on_gpu).unwrap();
            assert!(
                (got - want).abs() <= 1e-3 * want,
                "{dtype:?}: {got} vs {want}"
            );
        }
        assert_eq!(sum_of_squares(&[]).unwrap(), 0.0);
    }

    #[test]
    fn scale_many_matches_cpu() {
        let Some(dev) = gpu() else { return };
        let sizes: Vec<usize> = [1usize, 37, 4096, 0, 300]
            .into_iter()
            .cycle()
            .take(23)
            .collect();
        let (mut cpu, mut on_gpu) = (Vec::new(), Vec::new());
        for (i, &n) in sizes.iter().enumerate() {
            let dtype = if i % 3 == 0 { DType::BF16 } else { DType::F32 };
            let (c, g) = pair(&data(n, 40 + i as u64), &[n], dtype, &dev);
            cpu.push(c);
            on_gpu.push(g);
        }
        let want = scale_many(&cpu, 0.37).unwrap();
        let got = scale_many(&on_gpu, 0.37).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.dtype(), w.dtype());
            close(g, w, 1e-2);
        }
    }
}
