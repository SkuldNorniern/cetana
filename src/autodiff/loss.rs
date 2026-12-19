use super::error::{AutodiffError, AutodiffResult};
use super::var::Var;
use crate::tensor::Tensor;

/// How per-element losses combine into the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// Average of every element, as a rank-0 value.
    Mean,
    /// Sum of every element, as a rank-0 value.
    Sum,
    /// One loss per element.
    None,
}

impl Reduction {
    fn apply(self, losses: Var) -> AutodiffResult<Var> {
        match self {
            Reduction::Mean => losses.mean_all(),
            Reduction::Sum => losses.sum_all(),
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

/// Negative log-likelihood of integer `targets`, shaped `[n, ..]`, under `log_probs`,
/// shaped `[n, classes, ..]`. Targets are `I32` on the device of `log_probs`; a target
/// outside the classes reads zero on a device and is an error on the host.
pub fn nll(log_probs: &Var, targets: &Tensor, reduction: Reduction) -> AutodiffResult<Var> {
    let index = targets.unsqueeze(1)?;
    let picked = log_probs.gather(1, &index)?.squeeze(1)?;
    reduction.apply(picked.neg()?)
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

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use numina::DType;

    use super::*;
    use crate::autodiff::check::{check_device, check_numeric, input};
    use crate::device::Device;

    const REDUCTIONS: [Reduction; 3] = [Reduction::Mean, Reduction::Sum, Reduction::None];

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
            check_numeric(&|v| nll(&v[0], &targets, r), from_ref(&lp), 1e-6);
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
                    nll(&v[0], &ids, r)
                };
                check_device(&pick, from_ref(&lp), dtype, tol);
            }
        }
    }
}
