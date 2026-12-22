use numina::DType;

use super::error::{AutodiffError, AutodiffResult};
use super::var::Var;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::trace::{Op, recording};

/// How per-element losses combine into the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// Average of every element, as a rank-0 value.
    Mean,
    /// Sum of every element, as a rank-0 value.
    Sum,
    /// Sum of every element divided by the size of the first dimension, as a rank-0 value.
    BatchMean,
    /// One loss per element.
    None,
}

impl Reduction {
    pub(super) fn apply(self, losses: Var) -> AutodiffResult<Var> {
        match self {
            Reduction::Mean => losses.mean_all(),
            Reduction::Sum => losses.sum_all(),
            Reduction::BatchMean => {
                let batch = losses.dims().first().copied().unwrap_or(1);
                losses.sum_all()?.div_scalar(batch as f64)
            }
            Reduction::None => Ok(losses),
        }
    }
}

/// Binary cross entropy of probabilities `p` against targets `t` in `[0, 1]`, with each
/// log clamped at `-100` as `ln(0)` would otherwise give infinities.
pub fn bce(p: &Var, t: &Var, reduction: Reduction) -> AutodiffResult<Var> {
    let log_p = p.log()?.maximum_scalar(-100.0)?;
    let log_q = p.neg()?.add_scalar(1.0)?.log()?.maximum_scalar(-100.0)?;
    let inverse = t.neg()?.add_scalar(1.0)?;
    let losses = t.mul(&log_p)?.add(&inverse.mul(&log_q)?)?.neg()?;
    reduction.apply(losses)
}

/// Binary cross entropy of `sigmoid(x)` against `t`, computed as
/// `max(x, 0) - x t + ln(1 + e^-|x|)` so large logits stay finite.
pub fn bce_with_logits(x: &Var, t: &Var, reduction: Reduction) -> AutodiffResult<Var> {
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
    fn smoothing(&self) -> AutodiffResult<Option<f64>> {
        let epsilon = self.label_smoothing;
        if !(0.0..=1.0).contains(&epsilon) {
            return Err(AutodiffError::InvalidLabelSmoothing { epsilon });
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
) -> AutodiffResult<(Tensor, Tensor)> {
    if matches!(targets.device(), Device::Cpu) && !recording() {
        check_targets(targets, classes, config.ignore_index)?;
    }
    let weight = match &config.weight {
        Some(weight) if weight.dims() != [classes] || !weight.is_float() => {
            return Err(AutodiffError::ShapeMismatch {
                expected: vec![classes],
                got: weight.dims().to_vec(),
            });
        }
        Some(weight) => Some(weight.to_dtype(DType::F32)?),
        None => None,
    };
    Ok(targets.target_weights(classes, config.ignore_index, weight.as_ref())?)
}

/// Error for the first target outside `0..classes` that is not `ignore_index`, reading
/// device targets back to the host. Call it outside the training step.
pub fn check_targets(
    targets: &Tensor,
    classes: usize,
    ignore_index: Option<i32>,
) -> AutodiffResult<()> {
    let values = targets.to_vec::<i32>()?;
    for (at, &id) in values.iter().enumerate() {
        let valid = usize::try_from(id).is_ok_and(|id| id < classes);
        if !valid && Some(id) != ignore_index {
            return Err(AutodiffError::TargetOutOfRange {
                at,
                target: id,
                classes,
            });
        }
    }
    Ok(())
}

fn weighted(rows: Var, weights: Tensor, reduction: Reduction) -> AutodiffResult<Var> {
    let losses = rows.mul(&Var::new(weights.to_dtype(rows.value().dtype())?))?;
    match reduction {
        Reduction::Mean => {
            let axes: Vec<usize> = (0..weights.rank()).collect();
            let total = weights.sum(&axes, false)?.to_dtype(rows.value().dtype())?;
            losses.sum_all()?.div(&Var::new(total))
        }
        other => other.apply(losses),
    }
}

/// Negative log-likelihood of integer `targets`, shaped `[n, ..]`, under `log_probs`,
/// shaped `[n, classes, ..]`. Targets are `I32` on the device of `log_probs`; a target
/// outside the classes is an error on the host and a NaN loss on a device.
pub fn nll(log_probs: &Var, targets: &Tensor, config: &NllConfig) -> AutodiffResult<Var> {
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
pub fn cross_entropy(logits: &Var, targets: &Tensor, config: &NllConfig) -> AutodiffResult<Var> {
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
    let input = flat.value();
    let (loss, lse) = input.cross_entropy_rows(&safe)?;
    let targets_var = Var::new(safe.clone());
    let per_row = Var::recorded(
        Op::CrossEntropyRows,
        &[&flat, &targets_var],
        vec![input, safe],
        vec![loss, lse],
        None,
    )?;
    let per_target = per_row.reshape(targets.dims())?;
    match weights {
        Some(weights) => weighted(per_target, weights, config.reduction),
        None => config.reduction.apply(per_target),
    }
}

/// Label-smoothed [`nll`] of `log_probs`, shaped `[n, classes, ..]`, with the per-target
/// losses shaped `dims` before the reduction. `Mean` divides by the summed weights of the
/// targets that are kept.
fn smoothed(
    log_probs: &Var,
    targets: &Tensor,
    config: &NllConfig,
    epsilon: f64,
    dims: &[usize],
) -> AutodiffResult<Var> {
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
            log_probs.mul(&Var::new(weight.to_dtype(dtype)?.reshape(&shape)?))?
        }
        None => log_probs.clone(),
    }
    .sum(&[1], false)?
    .neg()?;
    let weights = Var::new(weights.to_dtype(dtype)?);
    let mask = Var::new(mask.to_dtype(dtype)?);
    let losses = picked
        .mul(&weights)?
        .mul_scalar(1.0 - epsilon)?
        .add(&spread.mul(&mask)?.mul_scalar(epsilon / classes as f64)?)?
        .reshape(dims)?;
    match config.reduction {
        Reduction::Mean => losses.sum_all()?.div(&weights.sum_all()?),
        other => other.apply(losses),
    }
}

/// Absolute differences.
pub fn l1(prediction: &Var, target: &Var, reduction: Reduction) -> AutodiffResult<Var> {
    reduction.apply(prediction.sub(target)?.abs()?)
}

/// Squared difference over `2 * beta` below `beta` and `|d| - beta / 2` above, which is
/// [`l1`] at `beta == 0`.
pub fn smooth_l1(
    prediction: &Var,
    target: &Var,
    beta: f64,
    reduction: Reduction,
) -> AutodiffResult<Var> {
    if beta.is_nan() || beta < 0.0 {
        return Err(AutodiffError::InvalidBeta { beta });
    }
    if beta == 0.0 {
        return l1(prediction, target, reduction);
    }
    let diff = prediction.sub(target)?;
    let abs = diff.abs()?;
    let value = abs.value();
    let limit = Tensor::full(&[1], beta, value.dtype(), &value.device())?;
    let small = value.lt(&limit)?;
    let quadratic = diff.mul(&diff)?.mul_scalar(0.5 / beta)?;
    let linear = abs.sub_scalar(0.5 * beta)?;
    reduction.apply(Var::where_(&small, &quadratic, &linear)?)
}

/// Squared differences.
pub fn mse(prediction: &Var, target: &Var, reduction: Reduction) -> AutodiffResult<Var> {
    let diff = prediction.sub(target)?;
    reduction.apply(diff.mul(&diff)?)
}

/// Half the squared difference below `delta` and `delta * (|d| - delta / 2)` above:
/// [`smooth_l1`] with `beta = delta`, scaled by `delta`.
pub fn huber(
    prediction: &Var,
    target: &Var,
    delta: f64,
    reduction: Reduction,
) -> AutodiffResult<Var> {
    if delta.is_nan() || delta <= 0.0 {
        return Err(AutodiffError::InvalidBeta { beta: delta });
    }
    smooth_l1(prediction, target, delta, Reduction::None)?
        .mul_scalar(delta)
        .and_then(|losses| reduction.apply(losses))
}

/// Kullback-Leibler divergence `t (ln t - x)` of log-probabilities `x` from probabilities
/// `t`, or from log-probabilities when `log_target`; a zero target contributes zero. For
/// the mean over the batch use [`Reduction::BatchMean`].
pub fn kl_div(
    log_input: &Var,
    target: &Var,
    log_target: bool,
    reduction: Reduction,
) -> AutodiffResult<Var> {
    let losses = if log_target {
        target.exp()?.mul(&target.sub(log_input)?)?
    } else {
        let value = target.value();
        let zero = Tensor::full(&[1], 0.0, value.dtype(), &value.device())?;
        let positive = value.gt(&zero)?;
        let one = Var::new(Tensor::full(&[1], 1.0, value.dtype(), &value.device())?);
        let safe = Var::where_(&positive, target, &one)?;
        let pointwise = target.mul(&safe.log()?.sub(log_input)?)?;
        let zeros = Var::new(Tensor::zeros(value.dims(), value.dtype(), &value.device())?);
        Var::where_(&positive, &pointwise, &zeros)?
    };
    reduction.apply(losses)
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use numina::DType;

    use super::*;
    use crate::autodiff::check::{check_device, check_numeric, input, tensor};
    use crate::device::Device;

    const REDUCTIONS: [Reduction; 3] = [Reduction::Mean, Reduction::Sum, Reduction::None];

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
        let zero = |v: &[Var]| smooth_l1(&v[0], &v[1], 0.0, Reduction::Sum);
        check_numeric(&zero, &[a.clone(), b.clone()], 1e-6);
        assert!(matches!(
            smooth_l1(
                &Var::new(Tensor::ones(&[1], DType::F32, &cpu).unwrap()),
                &Var::new(Tensor::ones(&[1], DType::F32, &cpu).unwrap()),
                -1.0,
                Reduction::Mean
            ),
            Err(AutodiffError::InvalidBeta { .. })
        ));
    }

    #[test]
    fn logits_form_equals_sigmoid_form_and_clamps_zero() {
        let cpu = Device::cpu();
        let x = Tensor::from_vec(vec![-2.0f32, 0.5, 3.0], &[3], &cpu).unwrap();
        let t = Tensor::from_vec(vec![0.0f32, 1.0, 1.0], &[3], &cpu).unwrap();
        let (x, t) = (Var::new(x), Var::new(t));
        let a = bce_with_logits(&x, &t, Reduction::None).unwrap().value();
        let b = bce(&x.sigmoid().unwrap(), &t, Reduction::None)
            .unwrap()
            .value();
        for (u, v) in a
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(b.to_vec::<f32>().unwrap())
        {
            assert!((u - v).abs() < 1e-5);
        }
        let hard = Var::new(Tensor::from_vec(vec![0.0f32, 1.0], &[2], &cpu).unwrap());
        let loss = bce(&hard, &hard, Reduction::Sum).unwrap().value();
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
                let pick = |v: &[Var]| {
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

    fn scalar(v: &Var) -> f32 {
        v.value().item::<f32>().unwrap()
    }

    #[test]
    fn nll_ignores_targets_and_weights_classes() {
        let cpu = Device::cpu();
        let lp = Var::new(
            Tensor::from_slice(
                &[-0.5f32, -1.0, -2.0, -1.5, -0.25, -3.0, -0.1, -0.2, -0.3],
                &[3, 3],
                &cpu,
            )
            .unwrap(),
        );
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
        let rows = run(Reduction::None, Some(1), Some(&weight));
        let rows = rows.value().to_vec::<f32>().unwrap();
        assert!((rows[0] - 6.0).abs() < 1e-6 && rows[1] == 0.0 && (rows[2] - 0.1).abs() < 1e-6);
        let none_left = Tensor::from_slice(&[7i32, 7, 7], &[3], &cpu).unwrap();
        let options = NllConfig {
            ignore_index: Some(7),
            ..NllConfig::default()
        };
        assert!(scalar(&nll(&lp, &none_left, &options).unwrap()).is_nan());
        let logits = Var::new(
            Tensor::from_slice(&[1.0f32, 2.0, 0.5, 0.0, 1.0, 3.0], &[2, 3], &cpu).unwrap(),
        );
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
        let lp = Var::new(tensor(&input(&[2, 3], 170, -3.0, -0.1), DType::F32, &cpu));
        for id in [3i32, -1] {
            let bad = Tensor::from_slice(&[0i32, id], &[2], &cpu).unwrap();
            assert!(matches!(
                nll(&lp, &bad, &NllConfig::default()),
                Err(AutodiffError::TargetOutOfRange { at: 1, .. })
            ));
            assert!(matches!(
                cross_entropy(&lp, &bad, &NllConfig::default()),
                Err(AutodiffError::TargetOutOfRange { at: 1, .. })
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
            let lp = Var::new(lp.value().to(&gpu).unwrap());
            let bad = bad.to(&gpu).unwrap();
            assert!(check_targets(&bad, 3, None).is_err());
            let rows = nll(&lp, &bad, &by(Reduction::None)).unwrap();
            assert!(rows.value().to(&cpu).unwrap().to_vec::<f32>().unwrap()[1].is_nan());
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
                let pick = |v: &[Var]| {
                    let dev = v[0].device();
                    let o = NllConfig {
                        weight: Some(weight.to(&dev).unwrap()),
                        ..o3.clone()
                    };
                    nll(&v[0], &targets.to(&dev).unwrap(), &o)
                };
                check_device(&pick, from_ref(&lp), dtype, tol);
                let entropy = |v: &[Var]| {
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
            let op = |v: &[Var]| {
                let dev = v[0].device();
                cross_entropy(&v[0], &targets.to(&dev).unwrap(), &on(&dev))
            };
            check_numeric(&op, from_ref(&logits), 1e-6);
            check_device(&op, from_ref(&logits), DType::F32, 2e-3);
            let lse_first = |v: &[Var]| {
                let dev = v[0].device();
                nll(&v[0].log_softmax(1)?, &targets.to(&dev).unwrap(), &on(&dev))
            };
            let x = [Var::new(tensor(&logits, DType::F32, &cpu))];
            let a = op(&x).unwrap().value().to_vec::<f32>().unwrap();
            let b = lse_first(&x).unwrap().value().to_vec::<f32>().unwrap();
            assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-5));
        }
        let x = Var::new(Tensor::from_slice(&[1.0f32, 2.0, 0.5], &[1, 3], &cpu).unwrap());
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
            Err(AutodiffError::InvalidLabelSmoothing { .. })
        ));
        let zero = Var::new(Tensor::from_slice(&[0.0f32, 1.0], &[2], &cpu).unwrap());
        let half = Var::new(Tensor::from_slice(&[-1.0f32, -0.5], &[2], &cpu).unwrap());
        let kl = kl_div(&half, &zero, false, Reduction::Sum).unwrap();
        assert!((scalar(&kl) - 0.5).abs() < 1e-6);
        let batch = kl_div(&half, &zero, false, Reduction::BatchMean).unwrap();
        assert!((scalar(&batch) - 0.25).abs() < 1e-6);
    }
}
