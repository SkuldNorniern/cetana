//! Losses as plain functions of tensors, differentiable under
//! [`value_and_grad`](crate::trace::value_and_grad).

use std::f64::consts::TAU;

mod ctc;

use numina::DType;

use super::error::{NnError, NnResult};
use super::parametrize::stop_gradient;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::trace::{TraceError, recording, remat};

pub use super::moe::{load_balancing, router_z};
pub use ctc::{CtcConfig, ctc};

/// How per-element losses combine into the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reduction {
    /// Average of every element, as a rank-0 value.
    Mean,
    /// Sum of every element, as a rank-0 value.
    Sum,
    /// Sum of every element divided by the size of the first dimension, as a rank-0 value.
    BatchMean,
    /// One loss per element.
    Elementwise,
}

impl Reduction {
    fn apply(self, losses: Tensor) -> NnResult<Tensor> {
        match self {
            Reduction::Mean => Ok(losses.mean_all()?),
            Reduction::Sum => Ok(losses.sum_all()?),
            Reduction::BatchMean => {
                let batch = losses.dims().first().copied().unwrap_or(1);
                Ok(losses.sum_all()?.div_scalar(batch as f64)?)
            }
            Reduction::Elementwise => Ok(losses),
        }
    }
}

/// Binary cross entropy of probabilities `p` against targets `t` in `[0, 1]`, with each
/// log clamped at `-100` as `ln(0)` would otherwise give infinities.
pub fn bce(p: &Tensor, t: &Tensor, reduction: Reduction) -> NnResult<Tensor> {
    let log_p = p.log()?.maximum_scalar(-100.0)?;
    let log_q = p.neg()?.add_scalar(1.0)?.log()?.maximum_scalar(-100.0)?;
    let inverse = t.neg()?.add_scalar(1.0)?;
    let losses = t.mul(&log_p)?.add(&inverse.mul(&log_q)?)?.neg()?;
    reduction.apply(losses)
}

/// Binary cross entropy of `sigmoid(x)` against `t`, computed as
/// `max(x, 0) - x t + ln(1 + e^-|x|)` so large logits stay finite.
pub fn bce_with_logits(x: &Tensor, t: &Tensor, reduction: Reduction) -> NnResult<Tensor> {
    let softplus = x.abs()?.neg()?.exp()?.add_scalar(1.0)?.log()?;
    let losses = x.relu()?.sub(&x.mul(t)?)?.add(&softplus)?;
    reduction.apply(losses)
}

/// Settings of [`nll`] and [`cross_entropy`].
#[derive(Debug, Clone)]
pub struct NllConfig {
    /// How the per-target losses combine; `Mean` divides by the summed weights of the
    /// targets that are not ignored.
    pub reduction: Reduction,
    /// Target value that contributes neither loss nor gradient, and is not counted in
    /// the mean. It may lie outside the classes.
    pub ignore_index: Option<i32>,
    /// Rescaling weight of each class, a float tensor of `[classes]` on the device of the
    /// inputs.
    pub weight: Option<Tensor>,
    /// Share `epsilon` in `[0, 1]` of each target's weight spread evenly over the
    /// classes; class weights scale both parts and ignored targets contribute neither.
    pub label_smoothing: f64,
}

impl Default for NllConfig {
    fn default() -> Self {
        NllConfig {
            reduction: Reduction::Mean,
            ignore_index: None,
            weight: None,
            label_smoothing: 0.0,
        }
    }
}

impl NllConfig {
    fn smoothing(&self) -> NnResult<Option<f64>> {
        let epsilon = self.label_smoothing;
        if !(0.0..=1.0).contains(&epsilon) {
            return Err(NnError::InvalidLabelSmoothing { epsilon });
        }
        Ok((epsilon > 0.0).then_some(epsilon))
    }
}

/// Per-target `(safe targets, weights)` for a loss over `classes`: ignored targets read
/// class 0 with weight zero and the others carry their class weight.
///
/// A target outside the classes is an error on the host. Device tensors cannot be
/// checked without waiting for the queue, so there such a target gets a NaN weight and
/// turns the loss and its gradient into NaN; [`check_targets`] reads them back to
/// report the position instead.
fn target_weights(
    targets: &Tensor,
    classes: usize,
    config: &NllConfig,
) -> NnResult<(Tensor, Tensor)> {
    if matches!(targets.device(), Device::Cpu) && !recording() {
        check_targets(targets, classes, config.ignore_index)?;
    }
    let weight = match &config.weight {
        Some(weight) if weight.dims() != [classes] || !weight.is_float() => {
            return Err(NnError::InvalidInput {
                module: "class weight",
                dims: weight.dims().to_vec(),
            });
        }
        Some(weight) => Some(weight.to_dtype(DType::F32)?),
        None => None,
    };
    Ok(targets.target_weights(classes, config.ignore_index, weight.as_ref())?)
}

/// Error for the first target outside `0..classes` that is not `ignore_index`, reading
/// device targets back to the host. Call it outside the training step.
pub fn check_targets(targets: &Tensor, classes: usize, ignore_index: Option<i32>) -> NnResult<()> {
    let values = targets.to_vec::<i32>()?;
    for (at, &id) in values.iter().enumerate() {
        let valid = usize::try_from(id).is_ok_and(|id| id < classes);
        if !valid && Some(id) != ignore_index {
            return Err(NnError::TargetOutOfRange {
                at,
                target: id,
                classes,
            });
        }
    }
    Ok(())
}

fn weighted(rows: Tensor, weights: Tensor, reduction: Reduction) -> NnResult<Tensor> {
    let losses = rows.mul(&weights.to_dtype(rows.dtype())?)?;
    match reduction {
        Reduction::Mean => {
            let axes: Vec<usize> = (0..weights.rank()).collect();
            let total = weights.sum(&axes, false)?.to_dtype(rows.dtype())?;
            Ok(losses.sum_all()?.div(&total)?)
        }
        other => other.apply(losses),
    }
}

/// Negative log-likelihood of integer `targets`, shaped `[n, ..]`, under `log_probs`,
/// shaped `[n, classes, ..]`. Targets are `I32` on the device of `log_probs`; a target
/// outside the classes is an error on the host and a NaN loss on a device.
pub fn nll(log_probs: &Tensor, targets: &Tensor, config: &NllConfig) -> NnResult<Tensor> {
    if let Some(epsilon) = config.smoothing()? {
        return smoothed(log_probs, targets, config, epsilon, targets.dims());
    }
    let classes = log_probs.dims().get(1).copied().unwrap_or(1);
    let (safe, weights) = target_weights(targets, classes, config)?;
    let index = safe.unsqueeze(1)?;
    let picked = log_probs.gather(1, &index)?.squeeze(1)?;
    weighted(picked.neg()?, weights, config.reduction)
}

/// [`nll`] under the softmax of `logits` over its last axis, computed in one pass over
/// each row.
pub fn cross_entropy(logits: &Tensor, targets: &Tensor, config: &NllConfig) -> NnResult<Tensor> {
    let epsilon = config.smoothing()?;
    let dims = logits.dims();
    let classes = dims.last().copied().unwrap_or(1);
    let rows = targets.numel();
    let flat_targets = targets.reshape(&[rows])?;
    let flat = logits.reshape(&[rows, classes])?;
    if let Some(epsilon) = epsilon {
        let log_probs = flat.log_softmax(1)?;
        return smoothed(&log_probs, &flat_targets, config, epsilon, targets.dims());
    }
    let plain = config.ignore_index.is_none() && config.weight.is_none();
    let (safe, weights) = if plain {
        if matches!(targets.device(), Device::Cpu) && !recording() {
            check_targets(targets, classes, None)?;
        }
        (flat_targets, None)
    } else {
        let (safe, weights) = target_weights(&flat_targets, classes, config)?;
        (safe, Some(weights.reshape(targets.dims())?))
    };
    let (per_row, _) = flat.cross_entropy_rows(&safe)?;
    let per_target = per_row.reshape(targets.dims())?;
    match weights {
        Some(weights) => weighted(per_target, weights, config.reduction),
        None => config.reduction.apply(per_target),
    }
}

/// Mean cross entropy of the logits `x @ weight^T` against `targets`, with `x` shaped
/// `[.., features]`, `weight` `[classes, features]` and one target per row of `x`, taken
/// `chunk` rows at a time. Each chunk's logits are computed, widened to `f32` from a half
/// type, and under a
/// gradient computed again during the backward pass instead of kept, so at most `chunk` rows
/// of logits exist at once. The mean is the sum of per-chunk sums divided by the row count,
/// which adds in a different order from [`cross_entropy`] over the full logits.
pub fn linear_cross_entropy(
    x: &Tensor,
    weight: &Tensor,
    targets: &Tensor,
    chunk: usize,
) -> NnResult<Tensor> {
    let features = x.dims().last().copied().unwrap_or(1);
    let rows = targets.numel();
    if rows == 0 {
        return Ok(Tensor::zeros(&[], DType::F32, &x.device())?);
    }
    let x = x.reshape(&[rows, features])?;
    let targets = targets.reshape(&[rows])?;
    let chunk = chunk.clamp(1, rows);
    let piece = remat(|v: &[Tensor]| -> NnResult<Vec<Tensor>> {
        let logits = v[0].matmul(&v[1].transpose(0, 1)?)?;
        let logits = match logits.dtype() {
            DType::BF16 | DType::F16 => logits.to_dtype(DType::F32)?,
            _ => logits,
        };
        let (per_row, _) = logits.cross_entropy_rows(&v[2])?;
        Ok(vec![per_row.sum_all()?])
    });
    let mut total: Option<Tensor> = None;
    for start in (0..rows).step_by(chunk) {
        let len = chunk.min(rows - start);
        let args = [
            x.narrow(0, start, len)?,
            weight.clone(),
            targets.narrow(0, start, len)?,
        ];
        let part = piece(&args)?.into_iter().next().ok_or(TraceError::Arity {
            expected: 1,
            got: 0,
        })?;
        total = Some(match total {
            Some(sum) => sum.add(&part)?,
            None => part,
        });
    }
    let total = total.ok_or(TraceError::Arity {
        expected: 1,
        got: 0,
    })?;
    Ok(total.div_scalar(rows as f64)?)
}

/// Label-smoothed [`nll`] of `log_probs`, shaped `[n, classes, ..]`, with the per-target
/// losses shaped `dims` before the reduction. `Mean` divides by the summed weights of the
/// targets that are kept.
fn smoothed(
    log_probs: &Tensor,
    targets: &Tensor,
    config: &NllConfig,
    epsilon: f64,
    dims: &[usize],
) -> NnResult<Tensor> {
    let classes = log_probs.dims().get(1).copied().unwrap_or(1);
    let (safe, weights) = target_weights(targets, classes, config)?;
    let kept = NllConfig {
        weight: None,
        ..config.clone()
    };
    let (_, mask) = target_weights(targets, classes, &kept)?;
    let dtype = log_probs.dtype();
    let picked = log_probs
        .gather(1, &safe.unsqueeze(1)?)?
        .squeeze(1)?
        .neg()?;
    let spread = match &config.weight {
        Some(weight) => {
            let mut shape = vec![1; log_probs.dims().len()];
            shape[1] = classes;
            log_probs.mul(&weight.to_dtype(dtype)?.reshape(&shape)?)?
        }
        None => log_probs.clone(),
    }
    .sum(&[1], false)?
    .neg()?;
    let weights = weights.to_dtype(dtype)?;
    let mask = mask.to_dtype(dtype)?;
    let losses = picked
        .mul(&weights)?
        .mul_scalar(1.0 - epsilon)?
        .add(&spread.mul(&mask)?.mul_scalar(epsilon / classes as f64)?)?
        .reshape(dims)?;
    match config.reduction {
        Reduction::Mean => Ok(losses.sum_all()?.div(&weights.sum_all()?)?),
        other => other.apply(losses),
    }
}

/// Focal loss of logits `x` against targets `t` in `[0, 1]`: [`bce_with_logits`] scaled by
/// `(1 - p_t)^gamma`, where `p_t = p t + (1 - p)(1 - t)` and `p = sigmoid(x)`, and by
/// `alpha t + (1 - alpha)(1 - t)` when `alpha` is given. `gamma` must not be negative; below
/// one the gradient diverges where `p_t` rounds to one.
pub fn binary_focal_with_logits(
    x: &Tensor,
    t: &Tensor,
    alpha: Option<f64>,
    gamma: f64,
    reduction: Reduction,
) -> NnResult<Tensor> {
    if gamma.is_nan() || gamma < 0.0 {
        return Err(NnError::InvalidConfig {
            module: "binary_focal",
            field: "gamma",
        });
    }
    let mut losses = bce_with_logits(x, t, Reduction::Elementwise)?;
    if gamma != 0.0 {
        let p = x.sigmoid()?;
        let miss = p.add(t)?.sub(&p.mul(t)?.mul_scalar(2.0)?)?;
        losses = losses.mul(&miss.pow_scalar(gamma)?)?;
    }
    if let Some(alpha) = alpha {
        let weight = t.mul_scalar(2.0 * alpha - 1.0)?.add_scalar(1.0 - alpha)?;
        losses = losses.mul(&weight)?;
    }
    reduction.apply(losses)
}

/// `||a - b + 1e-6||_p` over the last axis.
fn distance(a: &Tensor, b: &Tensor, p: f64) -> NnResult<Tensor> {
    let last = a.rank().saturating_sub(1);
    Ok(a.sub(b)?.add_scalar(1e-6)?.norm(p, &[last], false)?)
}

/// `max(d(anchor, positive) - d(anchor, negative) + margin, 0)` with `d` the `p`-norm of
/// the difference over the last axis.
pub fn triplet_margin(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    margin: f64,
    p: f64,
    reduction: Reduction,
) -> NnResult<Tensor> {
    let near = distance(anchor, positive, p)?;
    let far = distance(anchor, negative, p)?;
    reduction.apply(near.sub(&far)?.add_scalar(margin)?.relu()?)
}

/// `max(0, -y (x1 - x2) + margin)` for `y` of `1` to rank `x1` higher, `-1` for `x2`.
pub fn margin_ranking(
    x1: &Tensor,
    x2: &Tensor,
    y: &Tensor,
    margin: f64,
    reduction: Reduction,
) -> NnResult<Tensor> {
    let losses = y.mul(&x2.sub(x1)?)?.add_scalar(margin)?.relu()?;
    reduction.apply(losses)
}

fn equals(y: &Tensor, value: f64) -> NnResult<Tensor> {
    Ok(y.eq(&Tensor::full(&[1], value, y.dtype(), &y.device())?)?)
}

/// Over rows of `x1` and `x2`, shaped `[n, dim]`: `1 - cos` where `y` is `1`,
/// `max(0, cos - margin)` where `y` is `-1` and zero elsewhere.
pub fn cosine_embedding(
    x1: &Tensor,
    x2: &Tensor,
    y: &Tensor,
    margin: f64,
    reduction: Reduction,
) -> NnResult<Tensor> {
    let last = x1.rank().saturating_sub(1);
    let square = |a: &Tensor, b: &Tensor| a.mul(b)?.sum(&[last], false);
    let scale = square(x1, x1)?
        .add_scalar(1e-12)?
        .mul(&square(x2, x2)?.add_scalar(1e-12)?)?
        .sqrt()?;
    let cos = square(x1, x2)?.div(&scale)?;
    let zero = Tensor::zeros(cos.dims(), cos.dtype(), &cos.device())?;
    let same = equals(y, 1.0)?.select(&cos.neg()?.add_scalar(1.0)?, &zero)?;
    let other = equals(y, -1.0)?.select(&cos.add_scalar(-margin)?.relu()?, &zero)?;
    reduction.apply(same.add(&other)?)
}

/// `x` where `y` is `1` and `max(0, margin - x)` elsewhere, for distances `x`.
pub fn hinge_embedding(
    x: &Tensor,
    y: &Tensor,
    margin: f64,
    reduction: Reduction,
) -> NnResult<Tensor> {
    let apart = x.neg()?.add_scalar(margin)?.relu()?;
    reduction.apply(equals(y, 1.0)?.select(x, &apart)?)
}

/// Negative log-likelihood of `target` under normals of mean `input` and variance `var`,
/// shaped like `input`; `full` keeps the constant `ln(2 pi) / 2`. The variance is floored
/// at `eps` with the gradient passing through the floor.
pub fn gaussian_nll(
    input: &Tensor,
    target: &Tensor,
    var: &Tensor,
    full: bool,
    eps: f64,
    reduction: Reduction,
) -> NnResult<Tensor> {
    let lift = stop_gradient(&var.maximum_scalar(eps)?.sub(var)?)?;
    let var = var.add(&lift)?;
    let diff = input.sub(target)?;
    let mut losses = var
        .log()?
        .add(&diff.mul(&diff)?.div(&var)?)?
        .mul_scalar(0.5)?;
    if full {
        losses = losses.add_scalar(0.5 * TAU.ln())?;
    }
    reduction.apply(losses)
}

/// Negative log-likelihood of counts `target` under Poisson rates `exp(input)` when
/// `log_input`, else `input` with `eps` inside the log. `full` adds Stirling's
/// approximation of `ln(target!)` where `target > 1`.
pub fn poisson_nll(
    input: &Tensor,
    target: &Tensor,
    log_input: bool,
    full: bool,
    eps: f64,
    reduction: Reduction,
) -> NnResult<Tensor> {
    let mut losses = if log_input {
        input.exp()?.sub(&target.mul(input)?)?
    } else {
        input.sub(&target.mul(&input.add_scalar(eps)?.log()?)?)?
    };
    if full {
        let one = Tensor::full(&[1], 1.0, target.dtype(), &target.device())?;
        let large = target.gt(&one)?;
        let t = large.select(target, &one)?;
        let stirling = t
            .mul(&t.log()?)?
            .sub(&t)?
            .add(&t.mul_scalar(TAU)?.log()?.mul_scalar(0.5)?)?;
        let zero = Tensor::zeros(target.dims(), target.dtype(), &target.device())?;
        losses = losses.add(&large.select(&stirling, &zero)?)?;
    }
    reduction.apply(losses)
}

/// [`bce_with_logits`] of `x` against `t`, both `[n, classes]`, times the per-class
/// `weight` when given, averaged over the classes: one loss per row before the reduction.
pub fn multilabel_soft_margin(
    x: &Tensor,
    t: &Tensor,
    weight: Option<&Tensor>,
    reduction: Reduction,
) -> NnResult<Tensor> {
    let mut losses = bce_with_logits(x, t, Reduction::Elementwise)?;
    if let Some(weight) = weight {
        losses = losses.mul(weight)?;
    }
    let last = losses.rank().saturating_sub(1);
    reduction.apply(losses.mean(&[last], false)?)
}

/// Absolute differences.
pub fn l1(prediction: &Tensor, target: &Tensor, reduction: Reduction) -> NnResult<Tensor> {
    reduction.apply(prediction.sub(target)?.abs()?)
}

/// Squared difference over `2 * beta` below `beta` and `|d| - beta / 2` above, which is
/// [`l1`] at `beta == 0`.
pub fn smooth_l1(
    prediction: &Tensor,
    target: &Tensor,
    beta: f64,
    reduction: Reduction,
) -> NnResult<Tensor> {
    if beta.is_nan() || beta < 0.0 {
        return Err(NnError::InvalidBeta { beta });
    }
    if beta == 0.0 {
        return l1(prediction, target, reduction);
    }
    let diff = prediction.sub(target)?;
    let abs = diff.abs()?;
    let limit = Tensor::full(&[1], beta, abs.dtype(), &abs.device())?;
    let small = abs.lt(&limit)?;
    let quadratic = diff.mul(&diff)?.mul_scalar(0.5 / beta)?;
    let linear = abs.sub_scalar(0.5 * beta)?;
    reduction.apply(small.select(&quadratic, &linear)?)
}

/// Squared differences.
pub fn mse(prediction: &Tensor, target: &Tensor, reduction: Reduction) -> NnResult<Tensor> {
    let diff = prediction.sub(target)?;
    reduction.apply(diff.mul(&diff)?)
}

/// Half the squared difference below `delta` and `delta * (|d| - delta / 2)` above:
/// [`smooth_l1`] with `beta = delta`, scaled by `delta`.
pub fn huber(
    prediction: &Tensor,
    target: &Tensor,
    delta: f64,
    reduction: Reduction,
) -> NnResult<Tensor> {
    if delta.is_nan() || delta <= 0.0 {
        return Err(NnError::InvalidBeta { beta: delta });
    }
    let losses = smooth_l1(prediction, target, delta, Reduction::Elementwise)?.mul_scalar(delta)?;
    reduction.apply(losses)
}

/// Kullback-Leibler divergence `t (ln t - x)` of log-probabilities `x` from probabilities
/// `t`, or from log-probabilities when `log_target`; a zero target contributes zero. For
/// the mean over the batch use [`Reduction::BatchMean`].
pub fn kl_div(
    log_input: &Tensor,
    target: &Tensor,
    log_target: bool,
    reduction: Reduction,
) -> NnResult<Tensor> {
    let losses = if log_target {
        target.exp()?.mul(&target.sub(log_input)?)?
    } else {
        let (dtype, device) = (target.dtype(), target.device());
        let zero = Tensor::full(&[1], 0.0, dtype, &device)?;
        let positive = target.gt(&zero)?;
        let one = Tensor::full(&[1], 1.0, dtype, &device)?;
        let safe = positive.select(target, &one)?;
        let pointwise = target.mul(&safe.log()?.sub(log_input)?)?;
        let zeros = Tensor::zeros(target.dims(), dtype, &device)?;
        positive.select(&pointwise, &zeros)?
    };
    reduction.apply(losses)
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::nn::check::{Input, Op, check_device, check_numeric, grads, input, tensor};

    const REDUCTIONS: [Reduction; 3] = [Reduction::Mean, Reduction::Sum, Reduction::Elementwise];

    fn by(reduction: Reduction) -> NllConfig {
        NllConfig {
            reduction,
            ..NllConfig::default()
        }
    }

    fn classes(device: &Device) -> Tensor {
        Tensor::from_slice(&[2i32, 0, 1, 1, 2, 0], &[2, 3], device).unwrap()
    }

    #[test]
    fn losses_match_finite_differences() {
        let cpu = Device::cpu();
        let (p, t) = (input(&[3, 4], 150, 0.1, 0.9), input(&[3, 4], 151, 0.0, 1.0));
        let (x, y) = (
            input(&[3, 4], 152, -3.0, 3.0),
            input(&[3, 4], 153, 0.0, 1.0),
        );
        let (a, b) = (
            input(&[3, 4], 154, -2.0, 2.0),
            input(&[3, 4], 155, -2.0, 2.0),
        );
        let lp = input(&[2, 3, 3], 156, -3.0, -0.1);
        let targets = classes(&cpu);
        for r in REDUCTIONS {
            check_numeric(&|v| bce(&v[0], &v[1], r), &[p.clone(), t.clone()], 1e-6);
            check_numeric(
                &|v| bce_with_logits(&v[0], &v[1], r),
                &[x.clone(), y.clone()],
                1e-6,
            );
            check_numeric(&|v| nll(&v[0], &targets, &by(r)), from_ref(&lp), 1e-6);
            check_numeric(&|v| l1(&v[0], &v[1], r), &[a.clone(), b.clone()], 1e-6);
            check_numeric(
                &|v| smooth_l1(&v[0], &v[1], 0.7, r),
                &[a.clone(), b.clone()],
                1e-6,
            );
        }
        let zero = |v: &[Tensor]| smooth_l1(&v[0], &v[1], 0.0, Reduction::Sum);
        check_numeric(&zero, &[a.clone(), b.clone()], 1e-6);
        assert!(matches!(
            smooth_l1(
                &Tensor::ones(&[1], DType::F32, &cpu).unwrap(),
                &Tensor::ones(&[1], DType::F32, &cpu).unwrap(),
                -1.0,
                Reduction::Mean
            ),
            Err(NnError::InvalidBeta { .. })
        ));
    }

    #[test]
    fn logits_form_equals_sigmoid_form_and_clamps_zero() {
        let cpu = Device::cpu();
        let x = Tensor::from_vec(vec![-2.0f32, 0.5, 3.0], &[3], &cpu).unwrap();
        let t = Tensor::from_vec(vec![0.0f32, 1.0, 1.0], &[3], &cpu).unwrap();
        let (x, t) = (x, t);
        let a = bce_with_logits(&x, &t, Reduction::Elementwise).unwrap();
        let b = bce(&x.sigmoid().unwrap(), &t, Reduction::Elementwise).unwrap();
        for (u, v) in a
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(b.to_vec::<f32>().unwrap())
        {
            assert!((u - v).abs() < 1e-5);
        }
        let hard = Tensor::from_vec(vec![0.0f32, 1.0], &[2], &cpu).unwrap();
        let loss = bce(&hard, &hard, Reduction::Sum).unwrap();
        assert_eq!(loss.item::<f32>().unwrap(), 0.0);
    }

    #[test]
    fn losses_agree_on_device() {
        let (p, t) = (input(&[4, 5], 160, 0.1, 0.9), input(&[4, 5], 161, 0.0, 1.0));
        let (a, b) = (
            input(&[4, 5], 162, -2.0, 2.0),
            input(&[4, 5], 163, -2.0, 2.0),
        );
        let lp = input(&[2, 3, 4], 164, -3.0, -0.1);
        for dtype in [DType::F32, DType::BF16] {
            let tol = if dtype == DType::F32 { 1e-3 } else { 1e-1 };
            for r in REDUCTIONS {
                let pt = [p.clone(), t.clone()];
                check_device(&|v| bce(&v[0], &v[1], r), &pt, dtype, tol);
                check_device(&|v| bce_with_logits(&v[0], &v[1], r), &pt, dtype, tol);
                let ab = [a.clone(), b.clone()];
                check_device(&|v| l1(&v[0], &v[1], r), &ab, dtype, tol);
                check_device(&|v| smooth_l1(&v[0], &v[1], 0.7, r), &ab, dtype, tol);
                let pick = |v: &[Tensor]| {
                    let ids =
                        Tensor::from_vec(vec![2i32, 0, 1, 1, 2, 0, 0, 1], &[2, 4], &Device::cpu())
                            .unwrap()
                            .to(&v[0].device())
                            .unwrap();
                    nll(&v[0], &ids, &by(r))
                };
                check_device(&pick, from_ref(&lp), dtype, tol);
            }
        }
    }

    fn scalar(v: &Tensor) -> f32 {
        v.item::<f32>().unwrap()
    }

    #[test]
    fn nll_ignores_targets_and_weights_classes() {
        let cpu = Device::cpu();
        let lp = Tensor::from_slice(
            &[-0.5f32, -1.0, -2.0, -1.5, -0.25, -3.0, -0.1, -0.2, -0.3],
            &[3, 3],
            &cpu,
        )
        .unwrap();
        let targets = Tensor::from_slice(&[2i32, 1, 0], &[3], &cpu).unwrap();
        let weight = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3], &cpu).unwrap();
        let run = |reduction, ignore_index, weight: Option<&Tensor>| {
            let options = NllConfig {
                reduction,
                ignore_index,
                weight: weight.cloned(),
                ..NllConfig::default()
            };
            nll(&lp, &targets, &options).unwrap()
        };
        assert!((scalar(&run(Reduction::Mean, None, None)) - 2.35 / 3.0).abs() < 1e-6);
        assert!((scalar(&run(Reduction::Mean, Some(1), None)) - 1.05).abs() < 1e-6);
        assert!((scalar(&run(Reduction::Mean, None, Some(&weight))) - 1.1).abs() < 1e-6);
        assert!((scalar(&run(Reduction::Mean, Some(1), Some(&weight))) - 1.525).abs() < 1e-6);
        assert!((scalar(&run(Reduction::Sum, None, Some(&weight))) - 6.6).abs() < 1e-5);
        let rows = run(Reduction::Elementwise, Some(1), Some(&weight));
        let rows = rows.to_vec::<f32>().unwrap();
        assert!((rows[0] - 6.0).abs() < 1e-6 && rows[1] == 0.0 && (rows[2] - 0.1).abs() < 1e-6);
        let none_left = Tensor::from_slice(&[7i32, 7, 7], &[3], &cpu).unwrap();
        let options = NllConfig {
            ignore_index: Some(7),
            ..NllConfig::default()
        };
        assert!(scalar(&nll(&lp, &none_left, &options).unwrap()).is_nan());
        let logits = Tensor::from_slice(&[1.0f32, 2.0, 0.5, 0.0, 1.0, 3.0], &[2, 3], &cpu).unwrap();
        let ids = Tensor::from_slice(&[2i32, -100], &[2], &cpu).unwrap();
        let options = NllConfig {
            ignore_index: Some(-100),
            weight: Some(weight.clone()),
            ..NllConfig::default()
        };
        let one = cross_entropy(&logits, &ids, &options).unwrap();
        let log_sum = (1.0f32.exp() + 2.0f32.exp() + 0.5f32.exp()).ln();
        assert!((scalar(&one) - (log_sum - 0.5)).abs() < 1e-5);
    }

    #[test]
    fn targets_outside_classes_are_reported() {
        let cpu = Device::cpu();
        let lp = tensor(&input(&[2, 3], 170, -3.0, -0.1), DType::F32, &cpu);
        for id in [3i32, -1] {
            let bad = Tensor::from_slice(&[0i32, id], &[2], &cpu).unwrap();
            assert!(matches!(
                nll(&lp, &bad, &NllConfig::default()),
                Err(NnError::TargetOutOfRange { at: 1, .. })
            ));
            assert!(matches!(
                cross_entropy(&lp, &bad, &NllConfig::default()),
                Err(NnError::TargetOutOfRange { at: 1, .. })
            ));
        }
        let skipped = Tensor::from_slice(&[0i32, -1], &[2], &cpu).unwrap();
        let options = NllConfig {
            ignore_index: Some(-1),
            ..NllConfig::default()
        };
        assert!(nll(&lp, &skipped, &options).is_ok());
        let weight = Tensor::from_slice(&[1.0f32, 2.0], &[2], &cpu).unwrap();
        let options = NllConfig {
            weight: Some(weight),
            ..NllConfig::default()
        };
        assert!(nll(&lp, &skipped, &options).is_err());
        #[cfg(feature = "gpu")]
        if let Ok(gpu) = Device::default_gpu() {
            let bad = Tensor::from_slice(&[0i32, 5], &[2], &cpu).unwrap();
            let lp = lp.to(&gpu).unwrap();
            let bad = bad.to(&gpu).unwrap();
            assert!(check_targets(&bad, 3, None).is_err());
            let rows = nll(&lp, &bad, &by(Reduction::Elementwise)).unwrap();
            assert!(rows.to(&cpu).unwrap().to_vec::<f32>().unwrap()[1].is_nan());
            let skipped = Tensor::from_slice(&[0i32, -100], &[2], &cpu)
                .unwrap()
                .to(&gpu)
                .unwrap();
            let options = NllConfig {
                ignore_index: Some(-100),
                ..NllConfig::default()
            };
            let kept = nll(&lp, &skipped, &options).unwrap();
            assert!(scalar(&kept).is_finite());
            let rows = cross_entropy(&lp, &bad, &NllConfig::default()).unwrap();
            assert!(scalar(&rows).is_nan());
        }
    }

    #[test]
    fn nll_options_match_finite_differences_and_device() {
        let cpu = Device::cpu();
        let lp = input(&[2, 4, 4], 171, -3.0, -0.1);
        let logits = input(&[6, 4], 172, -2.0, 2.0);
        let targets = Tensor::from_slice(&[2i32, 0, 1, 3, 1, 2, 3, 0], &[2, 4], &cpu).unwrap();
        let rows = Tensor::from_slice(&[3i32, 0, 1, 3, 2, 3], &[6], &cpu).unwrap();
        let weight = Tensor::from_slice(&[0.5f32, 2.0, 1.0, 1.5], &[4], &cpu).unwrap();
        for r in REDUCTIONS {
            let options = |weight: &Tensor| NllConfig {
                reduction: r,
                ignore_index: Some(1),
                weight: Some(weight.clone()),
                ..NllConfig::default()
            };
            let (o3, o4) = (options(&weight), options(&weight));
            check_numeric(&|v| nll(&v[0], &targets, &o3), from_ref(&lp), 1e-6);
            check_numeric(
                &|v| cross_entropy(&v[0], &rows, &o4),
                from_ref(&logits),
                1e-6,
            );
            for dtype in [DType::F32, DType::BF16] {
                let tol = if dtype == DType::F32 { 1e-3 } else { 1e-1 };
                let pick = |v: &[Tensor]| {
                    let dev = v[0].device();
                    let o = NllConfig {
                        weight: Some(weight.to(&dev).unwrap()),
                        ..o3.clone()
                    };
                    nll(&v[0], &targets.to(&dev).unwrap(), &o)
                };
                check_device(&pick, from_ref(&lp), dtype, tol);
                let entropy = |v: &[Tensor]| {
                    let dev = v[0].device();
                    let o = NllConfig {
                        weight: Some(weight.to(&dev).unwrap()),
                        ..o4.clone()
                    };
                    cross_entropy(&v[0], &rows.to(&dev).unwrap(), &o)
                };
                check_device(&entropy, from_ref(&logits), dtype, tol);
            }
        }
    }

    #[test]
    fn new_losses_match_finite_differences_and_hand_values() {
        let cpu = Device::cpu();
        let (a, b) = (
            input(&[3, 4], 160, -2.0, 2.0),
            input(&[3, 4], 161, -2.0, 2.0),
        );
        let (lp, probs) = (
            input(&[3, 4], 162, -3.0, -0.1),
            input(&[3, 4], 163, 0.05, 1.0),
        );
        let logits = input(&[5, 4], 164, -2.0, 2.0);
        let targets = Tensor::from_slice(&[0i32, 3, 1, -1, 2], &[5], &cpu).unwrap();
        let weight = Tensor::from_slice(&[1.0f32, 2.0, 0.5, 1.5], &[4], &cpu).unwrap();
        for r in REDUCTIONS {
            check_numeric(&|v| mse(&v[0], &v[1], r), &[a.clone(), b.clone()], 1e-6);
            check_numeric(
                &|v| huber(&v[0], &v[1], 0.8, r),
                &[a.clone(), b.clone()],
                1e-6,
            );
            for log_target in [false, true] {
                let t = if log_target {
                    lp.clone()
                } else {
                    probs.clone()
                };
                check_numeric(
                    &|v| kl_div(&v[0], &v[1], log_target, r),
                    &[lp.clone(), t],
                    1e-6,
                );
            }
            let options = NllConfig {
                reduction: r,
                ignore_index: Some(-1),
                weight: Some(weight.clone()),
                label_smoothing: 0.1,
            };
            let on = |dev: &Device| NllConfig {
                weight: options.weight.as_ref().map(|w| w.to(dev).unwrap()),
                ..options.clone()
            };
            let op = |v: &[Tensor]| {
                let dev = v[0].device();
                cross_entropy(&v[0], &targets.to(&dev).unwrap(), &on(&dev))
            };
            check_numeric(&op, from_ref(&logits), 1e-6);
            check_device(&op, from_ref(&logits), DType::F32, 2e-3);
            let lse_first = |v: &[Tensor]| {
                let dev = v[0].device();
                nll(&v[0].log_softmax(1)?, &targets.to(&dev).unwrap(), &on(&dev))
            };
            let x = [tensor(&logits, DType::F32, &cpu)];
            let a = op(&x).unwrap().to_vec::<f32>().unwrap();
            let b = lse_first(&x).unwrap().to_vec::<f32>().unwrap();
            assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-5));
        }
        let x = Tensor::from_slice(&[1.0f32, 2.0, 0.5], &[1, 3], &cpu).unwrap();
        let target = Tensor::from_slice(&[1i32], &[1], &cpu).unwrap();
        let smoothing = |label_smoothing| NllConfig {
            label_smoothing,
            ..NllConfig::default()
        };
        let smooth = cross_entropy(&x, &target, &smoothing(0.3)).unwrap();
        let lse = (1.0f64.exp() + 2.0f64.exp() + 0.5f64.exp()).ln();
        let uniform = lse - (1.0 + 2.0 + 0.5) / 3.0;
        let want = 0.7 * (lse - 2.0) + 0.3 * uniform;
        assert!((scalar(&smooth) as f64 - want).abs() < 1e-5);
        assert!(matches!(
            cross_entropy(&x, &target, &smoothing(1.5)),
            Err(NnError::InvalidLabelSmoothing { .. })
        ));
        let zero = Tensor::from_slice(&[0.0f32, 1.0], &[2], &cpu).unwrap();
        let half = Tensor::from_slice(&[-1.0f32, -0.5], &[2], &cpu).unwrap();
        let kl = kl_div(&half, &zero, false, Reduction::Sum).unwrap();
        assert!((scalar(&kl) - 0.5).abs() < 1e-6);
        let batch = kl_div(&half, &zero, false, Reduction::BatchMean).unwrap();
        assert!((scalar(&batch) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn chunked_linear_cross_entropy_matches_full_logits() {
        let cpu = Device::cpu();
        let x = input(&[2, 4, 3], 31, -1.0, 1.0);
        let w = input(&[5, 3], 32, -1.0, 1.0);
        let targets = Tensor::from_slice(&[4i32, 0, 1, 3, 2, 2, 0, 1], &[2, 4], &cpu).unwrap();
        let full = |v: &[Tensor]| {
            let logits = v[0].matmul(&v[1].transpose(0, 1)?)?;
            cross_entropy(&logits, &targets, &NllConfig::default())
        };
        for chunk in [1, 3, 8, 50] {
            let chunked = |v: &[Tensor]| linear_cross_entropy(&v[0], &v[1], &targets, chunk);
            let inputs = [x.clone(), w.clone()];
            check_numeric(&chunked, &inputs, 1e-6);
            let want = grads(&full, &inputs, DType::F64, &cpu);
            let got = grads(&chunked, &inputs, DType::F64, &cpu);
            for (a, b) in want.iter().flatten().zip(got.iter().flatten()) {
                assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
            }
            let on_gpu = |v: &[Tensor]| {
                let t = targets.to(&v[0].device())?;
                linear_cross_entropy(&v[0], &v[1], &t, chunk)
            };
            check_device(&on_gpu, &inputs, DType::BF16, 3e-2);
        }
    }

    fn hand(data: &[f64], dims: &[usize]) -> Tensor {
        Tensor::from_slice(data, dims, &Device::cpu()).unwrap()
    }

    fn near(got: &Tensor, want: &[f64]) {
        let got = got.to_vec::<f64>().unwrap();
        assert!(
            got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5),
            "{got:?} vs {want:?}"
        );
    }

    #[test]
    fn metric_losses_match_hand_values() {
        let elementwise = Reduction::Elementwise;
        let a = hand(&[0.0, 0.0, 1.0, 0.0], &[2, 2]);
        let p = hand(&[3.0, 4.0, 1.0, 0.0], &[2, 2]);
        let n = hand(&[0.0, 1.0, -1.0, 0.0], &[2, 2]);
        let got = triplet_margin(&a, &p, &n, 1.0, 2.0, elementwise).unwrap();
        near(&got, &[4.999999, 0.0]);
        let y = hand(&[1.0, -1.0], &[2]);
        let (x1, x2) = (hand(&[2.0, 2.0], &[2]), hand(&[1.0, 1.0], &[2]));
        near(
            &margin_ranking(&x1, &x2, &y, 0.5, elementwise).unwrap(),
            &[0.0, 1.5],
        );
        let rows = hand(&[1.0, 0.0, 1.0, 0.0], &[2, 2]);
        let others = hand(&[0.0, 2.0, 3.0, 0.0], &[2, 2]);
        near(
            &cosine_embedding(&rows, &others, &y, 0.25, elementwise).unwrap(),
            &[1.0, 0.75],
        );
        let x = hand(&[0.3, 0.3], &[2]);
        near(
            &hinge_embedding(&x, &y, 1.0, elementwise).unwrap(),
            &[0.3, 0.7],
        );
        let zero = hand(&[0.0], &[1]);
        let one = hand(&[1.0], &[1]);
        let got = binary_focal_with_logits(&zero, &one, Some(0.25), 2.0, elementwise).unwrap();
        near(&got, &[0.25 * 0.25 * 2f64.ln()]);
        let counts = hand(&[3.0], &[1]);
        let got = poisson_nll(&zero, &counts, true, true, 1e-8, elementwise).unwrap();
        near(
            &got,
            &[1.0 + 3.0 * 3f64.ln() - 3.0 + 0.5 * (TAU * 3.0).ln()],
        );
        let got = gaussian_nll(&one, &zero, &zero, false, 0.5, elementwise).unwrap();
        near(&got, &[0.5 * (0.5f64.ln() + 2.0)]);
        let logits = hand(&[0.0, 0.0], &[1, 2]);
        let labels = hand(&[1.0, 0.0], &[1, 2]);
        let got = multilabel_soft_margin(&logits, &labels, None, elementwise).unwrap();
        near(&got, &[2f64.ln()]);
    }

    #[test]
    fn metric_losses_match_finite_differences_and_device() {
        let a = input(&[4, 3], 180, -1.0, 1.0);
        let b = input(&[4, 3], 181, -1.0, 1.0);
        let c = input(&[4, 3], 182, -1.0, 1.0);
        let positive = input(&[4, 3], 183, 0.3, 4.0);
        let unit = input(&[4, 3], 184, 0.05, 0.95);
        let signs = |dims: &[usize], device: &Device, dtype: DType| {
            let n = dims.iter().product::<usize>();
            let data: Vec<f32> = (0..n).map(|i| [1.0, -1.0][i % 2]).collect();
            let t = Tensor::from_vec(data, dims, &Device::cpu()).unwrap();
            t.to_dtype(dtype).unwrap().to(device).unwrap()
        };
        let constant = |i: &Input, like: &Tensor| tensor(i, like.dtype(), &like.device());
        let both = |op: Op<'_>, inputs: &[Input]| {
            check_numeric(op, inputs, 1e-5);
            check_device(op, inputs, DType::F32, 2e-3);
        };
        both(
            &|v| {
                let t = constant(&unit, &v[0]);
                binary_focal_with_logits(&v[0], &t, Some(0.3), 2.0, Reduction::Mean)
            },
            from_ref(&a),
        );
        both(
            &|v| triplet_margin(&v[0], &v[1], &v[2], 1.0, 2.0, Reduction::Mean),
            &[a.clone(), b.clone(), c.clone()],
        );
        both(
            &|v| {
                let y = signs(&[4, 3], &v[0].device(), v[0].dtype());
                margin_ranking(&v[0], &v[1], &y, 0.2, Reduction::Sum)
            },
            &[a.clone(), b.clone()],
        );
        both(
            &|v| {
                let y = signs(&[4], &v[0].device(), v[0].dtype());
                cosine_embedding(&v[0], &v[1], &y, 0.1, Reduction::Mean)
            },
            &[a.clone(), b.clone()],
        );
        both(
            &|v| {
                let y = signs(&[4, 3], &v[0].device(), v[0].dtype());
                hinge_embedding(&v[0], &y, 0.4, Reduction::Mean)
            },
            from_ref(&a),
        );
        both(
            &|v| gaussian_nll(&v[0], &v[1], &v[2], true, 1e-6, Reduction::Mean),
            &[a.clone(), b.clone(), positive.clone()],
        );
        both(
            &|v| {
                let t = constant(&positive, &v[0]);
                poisson_nll(&v[0], &t, true, true, 1e-8, Reduction::Mean)
            },
            from_ref(&a),
        );
        both(
            &|v| {
                let t = constant(&positive, &v[0]);
                poisson_nll(&v[0], &t, false, false, 1e-8, Reduction::Mean)
            },
            from_ref(&positive),
        );
        both(
            &|v| {
                let t = constant(&unit, &v[0]);
                let w = constant(&positive, &v[0]);
                multilabel_soft_margin(&v[0], &t, Some(&w), Reduction::Mean)
            },
            from_ref(&a),
        );
    }
}
