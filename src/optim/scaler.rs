use std::collections::BTreeMap;

use numina::DType;

use super::Optimizer;
use super::clip::{Grads, clip_grad_norm, joint_sum_of_squares, scale_all};
use super::error::{OptimError, OptimResult, require};
use crate::autodiff::Var;
use crate::device::Device;
use crate::tensor::Tensor;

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
/// A step is `scale(loss)`, backward, [`unscale_`](GradScaler::unscale_) (or
/// [`clip_grad_norm`](GradScaler::clip_grad_norm)), [`step`](GradScaler::step) and
/// [`update`](GradScaler::update). The scale, the overflow flag and the growth counter live
/// in `f32` tensors on the device, and unscaling, the finite check, skipping the update and
/// adjusting the scale all run there with no host read; only
/// [`scale_value`](GradScaler::scale_value) reads back.
///
/// The overflow check is one sum of squares over every unscaled gradient, so it also flags
/// gradients whose squared norm overflows `f32`. Use powers of two for the growth and
/// backoff factors: the scale is rounded to the loss dtype when it multiplies the loss and
/// to the gradient dtype when it divides the gradients. Device storage has no f16, so use
/// bf16 or f32 parameters on a device.
#[derive(Debug)]
pub struct GradScaler {
    config: ScalerConfig,
    scale: Tensor,
    tracker: Tensor,
    found_inf: Tensor,
    zero: Tensor,
    one: Tensor,
    interval: Tensor,
    unscaled: bool,
}

impl GradScaler {
    /// Validates the configuration; the state lives on `device`, which must be the device
    /// of the losses and gradients.
    pub fn new(config: ScalerConfig, device: &Device) -> OptimResult<GradScaler> {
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
        let full = |value: f64| Tensor::full(&[1], value, DType::F32, device);
        Ok(GradScaler {
            config,
            scale: full(config.init_scale)?,
            tracker: full(0.0)?,
            found_inf: full(0.0)?,
            zero: full(0.0)?,
            one: full(1.0)?,
            interval: full(f64::from(config.growth_interval))?,
            unscaled: false,
        })
    }

    /// `loss` times the current scale.
    pub fn scale(&self, loss: &Var) -> OptimResult<Var> {
        let factor = self.scale.reshape(&[])?.to_dtype(loss.dtype())?;
        Ok(loss.mul(&Var::new(factor))?)
    }

    /// Divide every gradient of `params`, row-list gradients included, by the scale and set
    /// the overflow flag if any of them is not finite. Does nothing when already called since the last
    /// [`update`](GradScaler::update).
    pub fn unscale_(&mut self, params: &[Var]) -> OptimResult<()> {
        if self.unscaled {
            return Ok(());
        }
        self.unscaled = true;
        let grads = Grads::of(params, false)?;
        if grads.tensors.is_empty() {
            self.found_inf = self.zero.clone();
            return Ok(());
        }
        let inverse = self.one.div(&self.scale)?;
        let unscaled = scale_all(&grads.tensors, &inverse)?;
        let total = joint_sum_of_squares(&unscaled, &self.scale.device())?;
        let finite = total.sub(&total)?.eq(&self.zero)?;
        self.found_inf = finite.where_(&self.zero, &self.one)?;
        grads.store(params, unscaled)
    }

    /// [`unscale_`](GradScaler::unscale_) and then [`clip_grad_norm`]. The norm is
    /// that of the true gradients, and is not finite on an overflowing step.
    pub fn clip_grad_norm(&mut self, params: &[Var], max_norm: f64) -> OptimResult<Tensor> {
        self.unscale_(params)?;
        clip_grad_norm(params, max_norm)
    }

    /// Unscale if that has not happened yet, then run `optimizer` unless a gradient
    /// overflowed. See [`Optimizer::step_unless_inf`].
    pub fn step(&mut self, optimizer: &mut dyn Optimizer, params: &[Var]) -> OptimResult<()> {
        self.unscale_(params)?;
        optimizer.step_unless_inf(&self.found_inf)
    }

    /// Back the scale off after an overflow, or grow it after `growth_interval` clean
    /// steps, and start the next step.
    pub fn update(&mut self) -> OptimResult<()> {
        let overflow = self.found_inf.ne(&self.zero)?;
        let next = self.tracker.add_scalar(1.0)?;
        let grow = next.ge(&self.interval)?;
        let grown = self.scale.mul_scalar(self.config.growth_factor)?;
        let backed = self.scale.mul_scalar(self.config.backoff_factor)?;
        let scale = overflow.where_(&backed, &grow.where_(&grown, &self.scale)?)?;
        let tracker = overflow.where_(&self.zero, &grow.where_(&self.zero, &next)?)?;
        self.scale = scale;
        self.tracker = tracker;
        self.unscaled = false;
        Ok(())
    }

    /// The scale and the count of clean steps since it last changed, as one-element `f32`
    /// tensors named `scale` and `growth_tracker`.
    pub fn state_dict(&self) -> OptimResult<BTreeMap<String, Tensor>> {
        Ok(BTreeMap::from([
            ("scale".to_owned(), self.scale.copy()?),
            ("growth_tracker".to_owned(), self.tracker.copy()?),
        ]))
    }

    /// Replace the scale and tracker from a [`state_dict`](GradScaler::state_dict), moving
    /// them to the scaler's device. The scale must be positive and finite and the tracker
    /// below the growth interval; the scaler is untouched on error.
    pub fn load_state_dict(&mut self, state: &BTreeMap<String, Tensor>) -> OptimResult<()> {
        let take = |key: &str| -> OptimResult<(Tensor, f32)> {
            let tensor = state.get(key).ok_or_else(|| OptimError::StateMissing {
                key: key.to_owned(),
            })?;
            if tensor.dims() != [1] {
                return Err(OptimError::StateShape {
                    key: key.to_owned(),
                    expected: vec![1],
                    got: tensor.dims().to_vec(),
                });
            }
            if tensor.dtype() != DType::F32 {
                return Err(OptimError::StateDType {
                    key: key.to_owned(),
                    expected: DType::F32,
                    got: tensor.dtype(),
                });
            }
            let value = tensor.to(&Device::cpu())?.item::<f32>()?;
            Ok((tensor.to(&self.scale.device())?.copy()?, value))
        };
        let (scale, scale_value) = take("scale")?;
        let (tracker, tracker_value) = take("growth_tracker")?;
        if let Some(key) = state
            .keys()
            .find(|key| !["scale", "growth_tracker"].contains(&key.as_str()))
        {
            return Err(OptimError::StateUnexpected { key: key.clone() });
        }
        require(
            scale_value > 0.0 && scale_value.is_finite(),
            "scale",
            f64::from(scale_value),
        )?;
        require(
            tracker_value >= 0.0
                && f64::from(tracker_value) < f64::from(self.config.growth_interval),
            "growth_tracker",
            f64::from(tracker_value),
        )?;
        self.scale = scale;
        self.tracker = tracker;
        self.unscaled = false;
        Ok(())
    }

    /// The overflow flag of the last unscale as a one-element `f32` tensor, zero when
    /// every gradient was finite.
    pub fn found_inf(&self) -> &Tensor {
        &self.found_inf
    }

    /// The current scale. Reads from the device, so call it for logging only.
    pub fn scale_value(&self) -> OptimResult<f32> {
        Ok(self.scale.item::<f32>()?)
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::*;
    use crate::autodiff::RowGrad;
    use crate::nn::gpu_device;
    use crate::optim::{Adam, AdamConfig};
    #[cfg(feature = "gpu")]
    use crate::profiler::downloads;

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
        for device in &devices {
            for dtype in [DType::F32, DType::BF16] {
                let make = |values: &[f32]| {
                    let t = Tensor::from_slice(values, &[2], &Device::cpu()).unwrap();
                    Var::parameter(t.to_dtype(dtype).unwrap().to(device).unwrap())
                };
                let (w, plain) = (make(&[1.0, 2.0]), make(&[1.0, 2.0]));
                let adam_config = AdamConfig {
                    lr: 0.1,
                    ..AdamConfig::default()
                };
                let mut adam = Adam::new(vec![w.clone()], adam_config).unwrap();
                let mut reference = Adam::new(vec![plain.clone()], adam_config).unwrap();
                let mut scaler = GradScaler::new(config, device).unwrap();
                let (mut scale, mut clean) = (8.0f32, 0);
                let mut exact = true;
                for (k, &bad) in overflow.iter().enumerate() {
                    let g = [0.5 + k as f32 * 0.125, -1.0];
                    let mut scaled = [g[0] * scale, g[1] * scale];
                    if bad {
                        scaled[0] = f32::INFINITY;
                    }
                    let grad = |values: &[f32]| {
                        let t = Tensor::from_slice(values, &[2], &Device::cpu()).unwrap();
                        Some(t.to_dtype(dtype).unwrap().to(device).unwrap())
                    };
                    w.set_grad(grad(&scaled));
                    let before = host(&w.value());
                    #[cfg(feature = "gpu")]
                    let reads = downloads();
                    scaler.unscale_(from_ref(&w)).unwrap();
                    scaler.step(&mut adam, from_ref(&w)).unwrap();
                    scaler.update().unwrap();
                    #[cfg(feature = "gpu")]
                    assert_eq!(downloads(), reads, "{device:?} {dtype:?} step {k}");
                    if bad {
                        assert_eq!(host(&w.value()), before);
                        scale *= 0.5;
                        clean = 0;
                        exact &= device.is_cpu();
                    } else {
                        plain.set_grad(grad(&g));
                        reference.step().unwrap();
                        clean += 1;
                        if clean == 3 {
                            scale *= 2.0;
                            clean = 0;
                        }
                    }
                    assert_eq!(scaler.scale_value().unwrap(), scale, "{device:?} step {k}");
                    if exact {
                        let (got, want) = (host(&w.value()), host(&plain.value()));
                        let tol = if dtype == DType::F32 { 1e-5 } else { 1e-2 };
                        assert!(
                            got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= tol),
                            "{device:?} {dtype:?} step {k}: {got:?} vs {want:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn loss_is_scaled_and_clipping_sees_true_gradients() {
        let cpu = Device::cpu();
        let mut scaler = GradScaler::new(ScalerConfig::default(), &cpu).unwrap();
        let x = Var::parameter(Tensor::from_slice(&[3.0f32, 4.0], &[2], &cpu).unwrap());
        let loss = x.mul(&x).unwrap().sum(&[0], false).unwrap();
        let scaled = scaler.scale(&loss).unwrap();
        assert_eq!(scaled.value().item::<f32>().unwrap(), 25.0 * 65536.0);
        scaled.backward().unwrap();
        let norm = scaler.clip_grad_norm(from_ref(&x), 1.0).unwrap();
        let want = (36.0f32 + 64.0).sqrt();
        assert!((norm.item::<f32>().unwrap() - want).abs() < 1e-4);
        let g = host(&x.grad().unwrap());
        assert!((g[0] - 0.6).abs() < 1e-5 && (g[1] - 0.8).abs() < 1e-5);
        assert_eq!(host(scaler.found_inf()), vec![0.0]);
        let bad = ScalerConfig {
            backoff_factor: 1.5,
            ..ScalerConfig::default()
        };
        assert!(GradScaler::new(bad, &cpu).is_err());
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
                let mut scaler = GradScaler::new(config, &device).unwrap();
                let a = Var::parameter(Tensor::zeros(&[2], DType::F32, &device).unwrap());
                let g = Tensor::from_slice(&[4.0f32, 8.0], &[2], &cpu).unwrap();
                a.set_grad(Some(g.to(&device).unwrap()));
                let table = Var::parameter(Tensor::zeros(&[3, 2], DType::F32, &cpu).unwrap());
                let last = if bad { f32::INFINITY } else { 12.0 };
                let grad = RowGrad::new(
                    Tensor::from_slice(&[1i32, 1], &[2], &cpu).unwrap(),
                    Tensor::from_slice(&[4.0f32, 2.0, -8.0, last], &[2, 2], &cpu).unwrap(),
                )
                .unwrap();
                table.set_row_grad(Some(grad));
                scaler.unscale_(&[a.clone(), table.clone()]).unwrap();
                assert_eq!(host(&a.grad().unwrap()), [1.0, 2.0]);
                let values = host(table.row_grad().unwrap().values());
                assert_eq!(values[..3], [1.0, 0.5, -2.0]);
                let flag = scaler.found_inf().to(&cpu).unwrap().item::<f32>().unwrap();
                assert_eq!(flag, if bad { 1.0 } else { 0.0 });
            }
        }
    }

    #[test]
    fn state_round_trips_and_bad_state_changes_nothing() {
        let cpu = Device::cpu();
        let config = ScalerConfig {
            init_scale: 8.0,
            growth_interval: 3,
            ..ScalerConfig::default()
        };
        let mut a = GradScaler::new(config, &cpu).unwrap();
        a.found_inf = Tensor::full(&[1], 1.0, DType::F32, &cpu).unwrap();
        a.update().unwrap();
        let state = a.state_dict().unwrap();
        let mut b = GradScaler::new(config, &cpu).unwrap();
        b.load_state_dict(&state).unwrap();
        assert_eq!(b.scale_value().unwrap(), a.scale_value().unwrap());
        let mut bad = state.clone();
        bad.insert(
            "scale".to_owned(),
            Tensor::full(&[1], f64::NAN, DType::F32, &cpu).unwrap(),
        );
        assert!(b.load_state_dict(&bad).is_err());
        let mut stray = state.clone();
        stray.insert("x".to_owned(), state["scale"].clone());
        assert!(b.load_state_dict(&stray).is_err());
        let mut long = state;
        long.insert(
            "growth_tracker".to_owned(),
            Tensor::full(&[1], 3.0, DType::F32, &cpu).unwrap(),
        );
        assert!(b.load_state_dict(&long).is_err());
        assert_eq!(b.scale_value().unwrap(), a.scale_value().unwrap());
    }
}
