//! Connectionist temporal classification.

use numina::DType;

use super::error::{NnError, NnResult};
use super::loss::Reduction;
use crate::tensor::{CtcItems, Tensor, TensorError};
use crate::trace::{TraceResult, host_op};

/// Settings of [`ctc_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CtcConfig {
    /// Class of the blank.
    pub blank: usize,
    /// `Mean` averages each item's loss over its target length before averaging the
    /// batch, a length of zero counting as one; the others combine the plain losses.
    pub reduction: Reduction,
    /// Replace the infinite loss of a target too long for its input, and its gradient,
    /// with zero.
    pub zero_infinity: bool,
}

impl Default for CtcConfig {
    fn default() -> Self {
        CtcConfig {
            blank: 0,
            reduction: Reduction::Mean,
            zero_infinity: false,
        }
    }
}

/// Negative log-likelihood of each target over every alignment of it to its input.
///
/// `log_probs` is `[frames, batch, classes]`, `targets` `[batch, slots]` padded to the
/// longest one, and `input_lengths` and `target_lengths` `[batch]`; the three are `I32` on
/// the device of `log_probs`. The gradient is with respect to `log_probs` as given: minus
/// the probability of each class at each frame, which composed with
/// [`log_softmax`](Tensor::log_softmax) gives the usual gradient of the logits. It cannot be
/// differentiated twice. A device computes in `f32`; a length or label out of bounds is an
/// error on the host and a NaN loss on a device. A device takes at most 1023 target slots.
pub fn ctc_loss(
    log_probs: &Tensor,
    targets: &Tensor,
    input_lengths: &Tensor,
    target_lengths: &Tensor,
    config: &CtcConfig,
) -> NnResult<Tensor> {
    let invalid = |t: &Tensor| NnError::InvalidInput {
        module: "ctc_loss",
        dims: t.dims().to_vec(),
    };
    let &[_, batch, classes] = log_probs.dims() else {
        return Err(invalid(log_probs));
    };
    if config.blank >= classes || !log_probs.is_float() {
        return Err(NnError::InvalidConfig {
            module: "ctc_loss",
            field: "blank",
        });
    }
    if targets.rank() != 2 || targets.dims()[0] != batch || targets.dtype() != DType::I32 {
        return Err(invalid(targets));
    }
    for lengths in [input_lengths, target_lengths] {
        if lengths.dims() != [batch] || lengths.dtype() != DType::I32 {
            return Err(invalid(lengths));
        }
    }
    if log_probs.device().is_cpu() {
        check(log_probs, targets, input_lengths, target_lengths, config)?;
    }
    let inputs = [
        log_probs.clone(),
        targets.clone(),
        input_lengths.clone(),
        target_lengths.clone(),
    ];
    let mut losses = rows(&inputs, config.blank)?;
    if config.zero_infinity {
        let (dtype, device) = (losses.dtype(), losses.device());
        let infinite = losses.eq(&Tensor::full(&[1], f64::INFINITY, dtype, &device)?)?;
        let zeros = Tensor::zeros(losses.dims(), dtype, &device)?;
        losses = infinite.select(&zeros, &losses)?;
    }
    match config.reduction {
        Reduction::Mean => {
            let lengths = target_lengths
                .to_dtype(losses.dtype())?
                .maximum_scalar(1.0)?;
            Ok(losses.div(&lengths)?.mean_all()?)
        }
        Reduction::Sum => Ok(losses.sum_all()?),
        Reduction::BatchMean => Ok(losses.sum_all()?.div_scalar(batch as f64)?),
        Reduction::None => Ok(losses),
    }
}

fn check(
    log_probs: &Tensor,
    targets: &Tensor,
    input_lengths: &Tensor,
    target_lengths: &Tensor,
    config: &CtcConfig,
) -> NnResult<()> {
    let (frames, classes) = (log_probs.dims()[0], log_probs.dims()[2]);
    let slots = targets.dims()[1];
    let ids = targets.detached().to_vec::<i32>()?;
    let ins = input_lengths.detached().to_vec::<i32>()?;
    let lens = target_lengths.detached().to_vec::<i32>()?;
    for (item, (&t, &len)) in ins.iter().zip(&lens).enumerate() {
        let bad = |field, value| NnError::CtcTarget { item, field, value };
        if !usize::try_from(t).is_ok_and(|t| t >= 1 && t <= frames) {
            return Err(bad("input length", t));
        }
        let Some(used) = usize::try_from(len).ok().filter(|&l| l <= slots) else {
            return Err(bad("target length", len));
        };
        for &id in &ids[item * slots..][..used] {
            let known = usize::try_from(id).is_ok_and(|c| c < classes && c != config.blank);
            if !known {
                return Err(bad("label", id));
            }
        }
    }
    Ok(())
}

fn missing() -> TensorError {
    TensorError::NotDifferentiable { op: "ctc_loss" }
}

fn items(v: &[Tensor]) -> CtcItems<'_> {
    CtcItems {
        targets: &v[1],
        input_lengths: &v[2],
        target_lengths: &v[3],
    }
}

/// Per-item losses of `[log_probs, targets, input_lengths, target_lengths]`.
fn rows(inputs: &[Tensor; 4], blank: usize) -> TraceResult<Tensor> {
    let outs = host_op(
        "ctc_loss",
        inputs,
        move |v| {
            let (loss, alpha) = v[0].ctc_forward(items(v), blank)?;
            Ok(vec![loss, alpha])
        },
        move |ins, outs, gs| {
            let mut grads = vec![None; ins.len()];
            if let Some(g) = &gs[0] {
                grads[0] = Some(gradient(ins, &outs[1], g, blank)?);
            }
            Ok(grads)
        },
    )?;
    Ok(outs.into_iter().next().ok_or_else(missing)?)
}

fn gradient(ins: &[Tensor], alpha: &Tensor, g: &Tensor, blank: usize) -> TraceResult<Tensor> {
    let mut inputs = ins.to_vec();
    inputs.extend([alpha.clone(), g.clone()]);
    let outs = host_op(
        "ctc_loss_backward",
        &inputs,
        move |v| Ok(vec![v[0].ctc_backward(items(v), blank, &v[4], &v[5])?]),
        |_, _, _| Err(missing().into()),
    )?;
    Ok(outs.into_iter().next().ok_or_else(missing)?)
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::*;
    use crate::device::Device;
    use crate::nn::check::{check_device, check_numeric, input, tensor};
    use crate::nn::gpu_device;
    use crate::trace::{grad, jit};

    fn ids(data: &[i32], dims: &[usize], device: &Device) -> Tensor {
        Tensor::from_slice(data, dims, &Device::cpu())
            .unwrap()
            .to(device)
            .unwrap()
    }

    fn items(device: &Device) -> [Tensor; 3] {
        [
            ids(&[1, 2, 0, 3, 3, 1, 0, 0, 0], &[3, 3], device),
            ids(&[6, 5, 4], &[3], device),
            ids(&[2, 3, 0], &[3], device),
        ]
    }

    fn collapses_to(path: &[usize], target: &[usize]) -> bool {
        let mut out = Vec::new();
        for (i, &c) in path.iter().enumerate() {
            if c != 0 && (i == 0 || path[i - 1] != c) {
                out.push(c);
            }
        }
        out == target
    }

    #[test]
    fn loss_matches_the_sum_over_alignments() {
        let cpu = Device::cpu();
        let lp = Tensor::from_slice(
            &(0..12)
                .map(|i| (i as f64 * 0.7).sin() - 1.0)
                .collect::<Vec<_>>(),
            &[4, 1, 3],
            &cpu,
        )
        .unwrap();
        let p = lp.to_vec::<f64>().unwrap();
        for target in [&[1usize, 1][..], &[2, 1], &[]] {
            let mut total = 0.0;
            for code in 0..81usize {
                let path: Vec<usize> = (0..4).map(|t| code / 3usize.pow(t) % 3).collect();
                if collapses_to(&path, target) {
                    total += path
                        .iter()
                        .enumerate()
                        .map(|(t, &c)| p[t * 3 + c])
                        .sum::<f64>()
                        .exp();
                }
            }
            let mut padded = [0i32; 2];
            for (slot, &c) in padded.iter_mut().zip(target) {
                *slot = c as i32;
            }
            let got = ctc_loss(
                &lp,
                &ids(&padded, &[1, 2], &cpu),
                &ids(&[4], &[1], &cpu),
                &ids(&[target.len() as i32], &[1], &cpu),
                &CtcConfig {
                    reduction: Reduction::Sum,
                    ..CtcConfig::default()
                },
            )
            .unwrap();
            assert!((got.item::<f64>().unwrap() + total.ln()).abs() < 1e-12);
        }
    }

    #[test]
    fn gradient_matches_finite_differences_and_device() {
        let lp = input(&[6, 3, 4], 200, -3.0, -0.1);
        for reduction in [Reduction::Mean, Reduction::None] {
            let config = CtcConfig {
                reduction,
                ..CtcConfig::default()
            };
            let op = |v: &[Tensor]| {
                let [t, i, l] = items(&v[0].device());
                ctc_loss(&v[0], &t, &i, &l, &config)
            };
            check_numeric(&op, from_ref(&lp), 1e-6);
            check_device(&op, from_ref(&lp), DType::F32, 1e-4);
            check_device(&op, from_ref(&lp), DType::BF16, 3e-2);
        }
    }

    #[test]
    fn long_targets_span_several_lanes_on_device() {
        let Some(gpu) = gpu_device() else { return };
        let (frames, classes, slots) = (400, 7, 160);
        let data: Vec<f32> = (0..frames * 2 * classes)
            .map(|i| (i as f32 * 0.37).sin() * 2.0)
            .collect();
        let target: Vec<i32> = (0..2 * slots).map(|i| 1 + (i * 5 / 3 % 6) as i32).collect();
        let run = |device: &Device| {
            let lp = Tensor::from_slice(&data, &[frames, 2, classes], &Device::cpu())
                .unwrap()
                .to(device)
                .unwrap()
                .log_softmax(2)
                .unwrap();
            let items = (
                ids(&target, &[2, slots], device),
                ids(&[400, 390], &[2], device),
                ids(&[160, 150], &[2], device),
            );
            let loss = |lp: &Tensor, v: &(Tensor, Tensor, Tensor)| {
                ctc_loss(lp, &v.0, &v.1, &v.2, &CtcConfig::default())
            };
            let value = loss(&lp, &items).unwrap();
            let found = grad(loss)(&lp, &items).unwrap();
            let host = |t: &Tensor| t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap();
            (host(&value.reshape(&[1]).unwrap())[0], host(&found))
        };
        let (want, got) = (run(&Device::cpu()), run(&gpu));
        assert!((want.0 - got.0).abs() < 1e-4 * want.0.abs());
        for (w, g) in want.1.iter().zip(&got.1) {
            assert!((w - g).abs() < 2e-3, "{w} vs {g}");
        }
    }

    #[test]
    fn bad_items_and_impossible_targets_are_reported() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        for device in devices {
            let lp = Tensor::full(&[2, 2, 3], -1.0, DType::F32, &device).unwrap();
            let targets = ids(&[1, 1, 1, 2], &[2, 2], &device);
            let lengths = ids(&[2, 2], &[2], &device);
            let run = |zero_infinity, targets: &Tensor| {
                let config = CtcConfig {
                    reduction: Reduction::None,
                    zero_infinity,
                    ..CtcConfig::default()
                };
                let loss = |lp: &Tensor, t: &Tensor| ctc_loss(lp, t, &lengths, &lengths, &config);
                let value = loss(&lp, targets)?;
                let total = |lp: &Tensor, t: &Tensor| Ok::<_, NnError>(loss(lp, t)?.sum_all()?);
                let found = grad(total)(&lp, targets)?;
                let host = |t: &Tensor| t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap();
                Ok::<_, NnError>((host(&value), host(&found)))
            };
            let (loss, _) = run(false, &targets).unwrap();
            assert!(loss[0] == f32::INFINITY && loss[1].is_finite());
            let (loss, found) = run(true, &targets).unwrap();
            assert!(loss[0] == 0.0 && found.iter().all(|g| g.is_finite()));
            let blank = ids(&[1, 2, 0, 2], &[2, 2], &device);
            match run(false, &blank) {
                Err(NnError::CtcTarget { item: 1, .. }) => assert!(device.is_cpu()),
                Ok((loss, found)) => assert!(loss[1].is_nan() && found[3].is_nan()),
                Err(error) => panic!("{error}"),
            }
        }
    }

    #[test]
    fn traced_loss_follows_new_inputs() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        for device in devices {
            let step = |lp: &Tensor, v: &(Tensor, Tensor, Tensor)| {
                ctc_loss(lp, &v.0, &v.1, &v.2, &CtcConfig::default())
            };
            let compiled =
                jit(move |(lp, v): &(Tensor, (Tensor, Tensor, Tensor))| grad(step)(lp, v));
            let [t, i, l] = items(&device);
            let v = (t, i, l);
            for seed in [201, 202] {
                let lp = tensor(&input(&[6, 3, 4], seed, -3.0, -0.1), DType::F32, &device);
                let got = compiled.call(&(lp.clone(), v.clone())).unwrap();
                let want = grad(step)(&lp, &v).unwrap();
                let host = |t: &Tensor| t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap();
                assert_eq!(host(&got), host(&want));
            }
            assert_eq!(compiled.compiles(), 1);
        }
    }
}
