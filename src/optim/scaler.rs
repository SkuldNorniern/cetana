use numina::DType;

use super::clip::{joint_sum_of_squares, scale_all};
use super::error::{OptimResult, require};
use crate::autodiff::RowGrad;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{self, Tree, TreeError, join};

/// Hyperparameters of a [`GradScaler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalerConfig {
    pub init_scale: f64,
    /// Multiplies the scale after `growth_interval` steps in a row without overflow.
    pub growth_factor: f64,
    /// Multiplies the scale after a step whose gradients overflowed.
    pub backoff_factor: f64,
    pub growth_interval: u32,
}

impl Default for ScalerConfig {
    fn default() -> Self {
        ScalerConfig {
            init_scale: 65536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
        }
    }
}

/// Dynamic loss scaling for reduced-precision training.
///
/// A step is [`scale`](GradScaler::scale) on the loss, the gradient,
/// [`unscale`](GradScaler::unscale) on the gradient tree, an optimizer's
/// [`update_unless_inf`](super::Optimizer::update_unless_inf) with the returned flag and
/// [`update`](GradScaler::update). The scale and the growth counter are one-element `f32`
/// tensors in [`ScalerState`] on the device of the gradients, and nothing is read back.
///
/// The overflow check is one sum of squares over every unscaled gradient, so it also flags
/// gradients whose squared norm overflows `f32`. Use powers of two for the growth and
/// backoff factors: the scale is rounded to the loss dtype when it multiplies the loss and
/// to the gradient dtype when it divides the gradients. Device storage has no f16, so use
/// bf16 or f32 parameters on a device.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradScaler {
    config: ScalerConfig,
}

/// The state of a [`GradScaler`], a tree of `scale` and `growth_tracker`, the count of
/// clean steps since the scale last changed.
#[derive(Debug, Clone)]
pub struct ScalerState {
    pub scale: Tensor,
    pub growth_tracker: Tensor,
}

impl Tree for ScalerState {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.scale.clone());
        out.push(self.growth_tracker.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> Result<ScalerState, TreeError> {
        Ok(ScalerState {
            scale: leaves.next().ok_or(TreeError::TooFewLeaves)?,
            growth_tracker: leaves.next().ok_or(TreeError::TooFewLeaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "scale"));
        out.push(join(prefix, "growth_tracker"));
    }
}

impl GradScaler {
    /// Validates the configuration.
    pub fn new(config: ScalerConfig) -> OptimResult<GradScaler> {
        require(
            config.init_scale > 0.0 && config.init_scale.is_finite(),
            "init_scale",
            config.init_scale,
        )?;
        require(
            config.growth_factor > 1.0 && config.growth_factor.is_finite(),
            "growth_factor",
            config.growth_factor,
        )?;
        require(
            config.backoff_factor > 0.0 && config.backoff_factor < 1.0,
            "backoff_factor",
            config.backoff_factor,
        )?;
        require(
            config.growth_interval > 0,
            "growth_interval",
            f64::from(config.growth_interval),
        )?;
        Ok(GradScaler { config })
    }

    pub fn config(&self) -> &ScalerConfig {
        &self.config
    }

    /// The initial scale and a zero tracker on `device`, the device of the losses and
    /// gradients.
    pub fn init(&self, device: &Device) -> OptimResult<ScalerState> {
        Ok(ScalerState {
            scale: Tensor::full(&[1], self.config.init_scale, DType::F32, device)?,
            growth_tracker: Tensor::zeros(&[1], DType::F32, device)?,
        })
    }

    /// `loss` times the current scale.
    pub fn scale(&self, state: &ScalerState, loss: &Tensor) -> OptimResult<Tensor> {
        let factor = state.scale.reshape(&[])?.to_dtype(loss.dtype())?;
        Ok(loss.mul(&factor)?)
    }

    /// `grads` divided by the scale, and a one-element `f32` flag on the scale's device
    /// that is 1 when any of them is not finite.
    pub fn unscale<P: Tree>(&self, state: &ScalerState, grads: &P) -> OptimResult<(P, Tensor)> {
        let (unscaled, found_inf) = self.unscale_all(state, tree::leaves(grads))?;
        Ok((tree::from_leaves(grads, unscaled)?, found_inf))
    }

    /// Like [`unscale`](Self::unscale) for row-list gradients, in place, with their own flag.
    pub fn unscale_rows(&self, state: &ScalerState, rows: &mut [RowGrad]) -> OptimResult<Tensor> {
        let values = rows.iter().map(|row| row.values().clone()).collect();
        let (unscaled, found_inf) = self.unscale_all(state, values)?;
        for (row, values) in rows.iter_mut().zip(unscaled) {
            *row = row.with_values(values)?;
        }
        Ok(found_inf)
    }

    fn unscale_all(
        &self,
        state: &ScalerState,
        tensors: Vec<Tensor>,
    ) -> OptimResult<(Vec<Tensor>, Tensor)> {
        let device = state.scale.device();
        let zero = Tensor::zeros(&[1], DType::F32, &device)?;
        if tensors.is_empty() {
            return Ok((tensors, zero));
        }
        let one = Tensor::ones(&[1], DType::F32, &device)?;
        let inverse = one.div(&state.scale)?;
        let unscaled = scale_all(&tensors, &inverse)?;
        let total = joint_sum_of_squares(&unscaled, &device)?;
        let finite = total.sub(&total)?.eq(&zero)?;
        Ok((unscaled, finite.where_(&zero, &one)?))
    }

    /// Back the scale off after an overflow, or grow it after `growth_interval` clean
    /// steps.
    pub fn update(&self, state: &mut ScalerState, found_inf: &Tensor) -> OptimResult<()> {
        let device = state.scale.device();
        let zero = Tensor::zeros(&[1], DType::F32, &device)?;
        let interval = Tensor::full(
            &[1],
            f64::from(self.config.growth_interval),
            DType::F32,
            &device,
        )?;
        let overflow = found_inf.to(&device)?.reshape(&[1])?.ne(&zero)?;
        let next = state.growth_tracker.add_scalar(1.0)?;
        let grow = next.ge(&interval)?;
        let grown = state.scale.mul_scalar(self.config.growth_factor)?;
        let backed = state.scale.mul_scalar(self.config.backoff_factor)?;
        let scale = overflow.where_(&backed, &grow.where_(&grown, &state.scale)?)?;
        let tracker = overflow.where_(&zero, &grow.where_(&zero, &next)?)?;
        state.scale = scale;
        state.growth_tracker = tracker;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::gpu_device;
    use crate::optim::{Adam, AdamConfig, Optimizer, clip_grad_norm, lr_tensor};
    #[cfg(feature = "gpu")]
    use crate::profiler::downloads;
    use crate::trace::value_and_grad;

    fn host(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu())
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    }

    #[test]
    fn scale_follows_overflows_and_overflowing_steps_change_nothing() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        let config = ScalerConfig {
            init_scale: 8.0,
            growth_interval: 3,
            ..ScalerConfig::default()
        };
        let overflow = [
            false, false, false, true, false, false, false, false, true, true,
        ];
        let scaler = GradScaler::new(config).unwrap();
        let adam = Adam::new(AdamConfig::default()).unwrap();
        let lr = lr_tensor(0.1).unwrap();
        for device in &devices {
            for dtype in [DType::F32, DType::BF16] {
                let make = |values: &[f32]| {
                    let t = Tensor::from_slice(values, &[2], &Device::cpu()).unwrap();
                    t.to_dtype(dtype).unwrap().to(device).unwrap()
                };
                let (mut w, mut plain) = (make(&[1.0, 2.0]), make(&[1.0, 2.0]));
                let mut state = adam.init(&w).unwrap();
                let mut reference = adam.init(&plain).unwrap();
                let mut scaler_state = scaler.init(device).unwrap();
                let (mut scale, mut clean) = (8.0f32, 0);
                for (k, &bad) in overflow.iter().enumerate() {
                    let g = [0.5 + k as f32 * 0.125, -1.0];
                    let mut scaled = [g[0] * scale, g[1] * scale];
                    if bad {
                        scaled[0] = f32::INFINITY;
                    }
                    let before = host(&w);
                    #[cfg(feature = "gpu")]
                    let reads = downloads();
                    let (grads, found_inf) = scaler.unscale(&scaler_state, &make(&scaled)).unwrap();
                    adam.update_unless_inf(&mut state, &mut w, &grads, &lr, &found_inf)
                        .unwrap();
                    scaler.update(&mut scaler_state, &found_inf).unwrap();
                    #[cfg(feature = "gpu")]
                    if !device.is_cpu() {
                        assert_eq!(downloads(), reads, "{device:?} {dtype:?} step {k}");
                    }
                    if bad {
                        assert_eq!(host(&w), before);
                        scale *= 0.5;
                        clean = 0;
                    } else {
                        adam.update(&mut reference, &mut plain, &make(&g), &lr)
                            .unwrap();
                        clean += 1;
                        if clean == 3 {
                            scale *= 2.0;
                            clean = 0;
                        }
                    }
                    assert_eq!(host(&scaler_state.scale), [scale], "{device:?} step {k}");
                    let (got, want) = (host(&w), host(&plain));
                    let tol = if dtype == DType::F32 { 1e-5 } else { 1e-2 };
                    assert!(
                        got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= tol),
                        "{device:?} {dtype:?} step {k}: {got:?} vs {want:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn loss_is_scaled_and_clipping_sees_true_gradients() {
        let cpu = Device::cpu();
        let scaler = GradScaler::new(ScalerConfig::default()).unwrap();
        let state = scaler.init(&cpu).unwrap();
        let x = Tensor::from_slice(&[3.0f32, 4.0], &[2], &cpu).unwrap();
        let loss = |x: &Tensor, _: &()| -> OptimResult<Tensor> {
            let loss = x.mul(x)?.sum(&[0], false)?;
            scaler.scale(&state, &loss)
        };
        let (scaled, grads) = value_and_grad(loss)(&x, &()).unwrap();
        assert_eq!(scaled.item::<f32>().unwrap(), 25.0 * 65536.0);
        let (grads, found_inf) = scaler.unscale(&state, &grads).unwrap();
        let (g, norm) = clip_grad_norm(&grads, 1.0).unwrap();
        let want = (36.0f32 + 64.0).sqrt();
        assert!((norm.item::<f32>().unwrap() - want).abs() < 1e-4);
        let g = host(&g);
        assert!((g[0] - 0.6).abs() < 1e-5 && (g[1] - 0.8).abs() < 1e-5);
        assert_eq!(host(&found_inf), vec![0.0]);
        let bad = ScalerConfig {
            backoff_factor: 1.5,
            ..ScalerConfig::default()
        };
        assert!(GradScaler::new(bad).is_err());
    }

    #[test]
    fn row_grads_are_unscaled_and_checked() {
        let cpu = Device::cpu();
        let mut devices = vec![cpu.clone()];
        devices.extend(gpu_device());
        for device in devices {
            for bad in [false, true] {
                let config = ScalerConfig {
                    init_scale: 4.0,
                    ..ScalerConfig::default()
                };
                let scaler = GradScaler::new(config).unwrap();
                let state = scaler.init(&device).unwrap();
                let a = Tensor::from_slice(&[4.0f32, 8.0], &[2], &cpu)
                    .unwrap()
                    .to(&device)
                    .unwrap();
                let last = if bad { f32::INFINITY } else { 12.0 };
                let mut rows = [RowGrad::new(
                    Tensor::from_slice(&[1i32, 1], &[2], &cpu).unwrap(),
                    Tensor::from_slice(&[4.0f32, 2.0, -8.0, last], &[2, 2], &cpu).unwrap(),
                )
                .unwrap()];
                let (a, dense_inf) = scaler.unscale(&state, &a).unwrap();
                let rows_inf = scaler.unscale_rows(&state, &mut rows).unwrap();
                assert_eq!(host(&a), [1.0, 2.0]);
                assert_eq!(host(&dense_inf), [0.0]);
                let values = host(rows[0].values());
                assert_eq!(values[..3], [1.0, 0.5, -2.0]);
                assert_eq!(host(&rows_inf), [if bad { 1.0 } else { 0.0 }]);
            }
        }
    }

    #[test]
    fn state_is_a_named_tree() {
        let cpu = Device::cpu();
        let scaler = GradScaler::new(ScalerConfig {
            init_scale: 8.0,
            growth_interval: 3,
            ..ScalerConfig::default()
        })
        .unwrap();
        let mut state = scaler.init(&cpu).unwrap();
        let one = Tensor::ones(&[1], DType::F32, &cpu).unwrap();
        scaler.update(&mut state, &one).unwrap();
        let saved = tree::named_leaves(&state);
        assert_eq!(
            saved.keys().collect::<Vec<_>>(),
            ["growth_tracker", "scale"]
        );
        assert_eq!(host(&saved["scale"]), [4.0]);
    }
}
