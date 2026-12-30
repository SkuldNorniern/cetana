use numina::DType;

use super::Optimizer;
use super::error::{OptimError, OptimResult, require};
use super::hyper::Hyper;
use super::state::{
    Params, check_scalar, eager, fusable, guard, host_skip, leaves_of, next_step, read,
    report_shared, scalar_on, sharer, zero_step,
};
use crate::tensor::{SgdUpdate, Tensor};
use crate::tree::{Tree, from_leaves};

mod state;

pub use state::SgdState;

/// Hyperparameters for [`Sgd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgdConfig {
    pub momentum: f64,
    pub nesterov: bool,
    /// L2 penalty added to the gradient.
    pub weight_decay: f64,
    /// Fail with [`OptimError::SharedStorage`] instead of stepping a parameter through
    /// fresh copies when a live clone of it or of its momentum is all that keeps it from
    /// updating in place. Off, such a step logs one warning per state.
    pub require_in_place: bool,
}

impl Default for SgdConfig {
    fn default() -> Self {
        SgdConfig {
            momentum: 0.0,
            nesterov: false,
            weight_decay: 0.0,
            require_in_place: false,
        }
    }
}

/// Stochastic gradient descent with optional momentum, Nesterov and L2 decay. With
/// momentum, device parameters step with one fused kernel each.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sgd {
    config: SgdConfig,
}

impl Sgd {
    /// Validates the configuration.
    pub fn new(config: SgdConfig) -> OptimResult<Sgd> {
        require(config.momentum >= 0.0, "momentum", config.momentum)?;
        require(
            !config.nesterov || config.momentum > 0.0,
            "momentum (nesterov needs it positive)",
            config.momentum,
        )?;
        require(
            config.weight_decay >= 0.0,
            "weight_decay",
            config.weight_decay,
        )?;
        Ok(Sgd { config })
    }

    pub fn config(&self) -> &SgdConfig {
        &self.config
    }

    fn run<P: Tree>(
        &self,
        state: &mut SgdState,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        flag: Option<&Tensor>,
    ) -> OptimResult<()> {
        check_scalar("lr", lr)?;
        let (ws, gs) = leaves_of(params, grads, state.hyper.len())?;
        let eager = eager(lr, &state.step);
        let mut flag = flag;
        if let Some(found) = flag {
            check_scalar("found_inf", found)?;
            if eager {
                if host_skip(Some(found))? {
                    return Ok(());
                }
                flag = None;
            }
        }
        let c = self.config;
        let mut owned = Vec::with_capacity(ws.len());
        let mut blocked = Vec::new();
        for i in 0..ws.len() {
            let shared = sharer(&ws, i, state.momentum_buffer[i].iter());
            let able = eager
                && !state.hyper[i].frozen
                && state.momentum_buffer[i]
                    .as_ref()
                    .is_some_and(|buf| fusable(&ws[i], &gs[i], [buf]));
            if let Some(shared) = shared.filter(|_| able) {
                blocked.push((i, shared));
            }
            owned.push(able && shared.is_none());
        }
        report_shared(
            "sgd",
            &blocked,
            c.require_in_place,
            &mut state.warned_shared,
        )?;
        let mut next_ws = ws.clone();
        let mut buffers = state.momentum_buffer.clone();
        let mut in_place = Vec::new();
        for i in 0..ws.len() {
            let hyper = state.hyper[i];
            if hyper.frozen {
                continue;
            }
            let (w, grad) = (&ws[i], &gs[i]);
            if let Some(buf) = &buffers[i]
                && eager
                && owned[i]
                && fusable(w, grad, [buf])
            {
                in_place.push(i);
                continue;
            }
            let device = w.device();
            let lr = scalar_on(lr, &device)?.mul_scalar(hyper.lr_scale)?;
            let w32 = w.to_dtype(DType::F32)?;
            let mut g = grad.to_dtype(DType::F32)?;
            if hyper.weight_decay != 0.0 {
                g = g.add(&w32.mul_scalar(hyper.weight_decay)?)?;
            }
            if c.momentum != 0.0 {
                let previous = buffers[i].as_ref().ok_or(OptimError::SlotMissing {
                    slot: "momentum_buffer",
                })?;
                let buf = previous.mul_scalar(c.momentum)?.add(&g)?;
                g = if c.nesterov {
                    g.add(&buf.mul_scalar(c.momentum)?)?
                } else {
                    buf.clone()
                };
                buffers[i] = Some(guard(flag, previous, buf)?);
            }
            let next = guard(flag, &w32, w32.sub(&g.mul(&lr)?)?)?;
            next_ws[i] = next.to_dtype(w.dtype())?;
        }
        if !in_place.is_empty() {
            let lr = read(lr)?;
            for i in in_place {
                if let Some(buf) = &buffers[i] {
                    let update = SgdUpdate {
                        lr: lr * state.hyper[i].lr_scale,
                        momentum: c.momentum,
                        nesterov: c.nesterov,
                        weight_decay: state.hyper[i].weight_decay,
                        first: false,
                    };
                    ws[i].sgd_update_(&gs[i], buf, &update)?;
                }
            }
        }
        *params = from_leaves(params, next_ws)?;
        state.momentum_buffer = buffers;
        state.step = next_step(&state.step, flag)?;
        Ok(())
    }
}

impl Optimizer for Sgd {
    type State = SgdState;

    fn init<P: Tree>(&self, params: &P) -> OptimResult<SgdState> {
        let decay = self.config.weight_decay;
        self.init_with(params, |_, _| Hyper::decay(decay))
    }

    fn init_with<P: Tree>(
        &self,
        params: &P,
        hyper: impl Fn(&str, &Tensor) -> Hyper,
    ) -> OptimResult<SgdState> {
        let Params {
            names,
            leaves,
            hyper,
        } = Params::of(params, hyper)?;
        let momentum_buffer = leaves
            .iter()
            .zip(&hyper)
            .map(|(w, h)| {
                if h.frozen || self.config.momentum == 0.0 {
                    return Ok(None);
                }
                Ok(Some(Tensor::zeros(w.dims(), DType::F32, &w.device())?))
            })
            .collect::<OptimResult<Vec<_>>>()?;
        Ok(SgdState {
            momentum_buffer,
            step: zero_step()?,
            names: names.into(),
            hyper: hyper.into(),
            warned_shared: false,
        })
    }

    fn update<P: Tree>(
        &self,
        state: &mut SgdState,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        found_inf: Option<&Tensor>,
    ) -> OptimResult<()> {
        self.run(state, params, grads, lr, found_inf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::nn::gpu_device;
    use crate::optim::lr_tensor;
    use crate::tree::{self, named_leaves};

    fn vector(values: &[f32], dtype: DType, device: &Device) -> Tensor {
        Tensor::from_slice(values, &[values.len()], &Device::cpu())
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
            .to(device)
            .unwrap()
    }

    fn read(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu())
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    }

    fn close(got: &[f32], want: &[f32], tol: f32) {
        assert!(
            got.iter().zip(want).all(|(a, b)| (a - b).abs() <= tol),
            "{got:?} vs {want:?}"
        );
    }

    fn step_once(sgd: &Sgd, state: &mut SgdState, w: &mut Tensor, lr: f64) {
        let g = vector(&[0.5, -1.0], w.dtype(), &w.device());
        sgd.update(state, w, &g, &lr_tensor(lr).unwrap(), None)
            .unwrap();
    }

    #[test]
    fn momentum_with_weight_decay_follows_hand_formula() {
        let cpu = Device::cpu();
        let sgd = Sgd::new(SgdConfig {
            momentum: 0.9,
            weight_decay: 0.1,
            ..SgdConfig::default()
        })
        .unwrap();
        let mut w = vector(&[1.0, 2.0], DType::F32, &cpu);
        let mut state = sgd.init(&w).unwrap();
        step_once(&sgd, &mut state, &mut w, 0.1);
        close(&read(&w), &[0.94, 2.08], 1e-6);
        step_once(&sgd, &mut state, &mut w, 0.1);
        close(&read(&w), &[0.8266, 2.2312], 1e-5);
    }

    #[test]
    fn hyper_decays_separately_and_state_is_named() {
        let cpu = Device::cpu();
        let sgd = Sgd::new(SgdConfig {
            momentum: 0.9,
            ..SgdConfig::default()
        })
        .unwrap();
        let mut params: Vec<Tensor> = (0..4)
            .map(|_| vector(&[1.0, 2.0], DType::F32, &cpu))
            .collect();
        let mut state = sgd
            .init_with(&params, |name, _| match name {
                "0" => Hyper::decay(0.1),
                "1" => Hyper::default(),
                "2" => Hyper {
                    lr_scale: 0.5,
                    ..Hyper::default()
                },
                _ => Hyper::frozen(),
            })
            .unwrap();
        let grads: Vec<Tensor> = (0..4)
            .map(|_| vector(&[0.5, -1.0], DType::F32, &cpu))
            .collect();
        sgd.update(
            &mut state,
            &mut params,
            &grads,
            &lr_tensor(0.1).unwrap(),
            None,
        )
        .unwrap();
        close(&read(&params[0]), &[0.94, 2.08], 1e-6);
        close(&read(&params[1]), &[0.95, 2.1], 1e-6);
        close(&read(&params[2]), &[0.975, 2.05], 1e-6);
        close(&read(&params[3]), &[1.0, 2.0], 0.0);
        let names: Vec<String> = named_leaves(&state).into_keys().collect();
        assert_eq!(
            names,
            [
                "momentum_buffer.0",
                "momentum_buffer.1",
                "momentum_buffer.2",
                "step"
            ]
        );
    }

    #[test]
    fn nesterov_and_bf16_keep_dtype() {
        let cpu = Device::cpu();
        let sgd = Sgd::new(SgdConfig {
            momentum: 0.9,
            nesterov: true,
            ..SgdConfig::default()
        })
        .unwrap();
        let mut w = vector(&[1.0, 2.0], DType::F32, &cpu);
        let mut state = sgd.init(&w).unwrap();
        step_once(&sgd, &mut state, &mut w, 0.1);
        close(&read(&w), &[0.905, 2.19], 1e-6);

        let plain = Sgd::new(SgdConfig::default()).unwrap();
        let mut half = vector(&[1.0, 2.0], DType::BF16, &cpu);
        let mut state = plain.init(&half).unwrap();
        assert_eq!(tree::leaf_count(&state), 1);
        step_once(&plain, &mut state, &mut half, 1e-2);
        assert_eq!(half.dtype(), DType::BF16);
        close(&read(&half), &[0.995, 2.01], 1e-2);
    }

    #[test]
    fn rejects_bad_hyperparameters() {
        let bad = SgdConfig {
            nesterov: true,
            ..SgdConfig::default()
        };
        assert!(Sgd::new(bad).is_err());
        let bad = SgdConfig {
            momentum: f64::NAN,
            ..SgdConfig::default()
        };
        assert!(Sgd::new(bad).is_err());
    }

    #[test]
    fn overflow_flag_skips_the_step() {
        let cpu = Device::cpu();
        let sgd = Sgd::new(SgdConfig {
            momentum: 0.9,
            ..SgdConfig::default()
        })
        .unwrap();
        let mut devices = vec![(cpu.clone(), false)];
        devices.push((cpu.clone(), true));
        for (device, composed) in devices {
            let mut w = vector(&[1.0, 2.0], DType::F32, &device);
            let mut state = sgd.init(&w).unwrap();
            let mut lr = lr_tensor(0.1).unwrap();
            if composed {
                state.step = state.step.to(&device).unwrap();
                lr = lr.to(&device).unwrap();
            }
            let g = vector(&[0.5, -1.0], DType::F32, &device);
            for flag in [1.0f32, 0.0, 1.0] {
                let flag = vector(&[flag], DType::F32, &device);
                sgd.update(&mut state, &mut w, &g, &lr, Some(&flag))
                    .unwrap();
            }
            close(&read(&w), &[0.95, 2.1], 1e-6);
            assert_eq!(read(&state.step), [1.0]);
        }
    }

    #[test]
    fn shared_momentum_fails_only_when_in_place_is_required() {
        let Some(gpu) = gpu_device() else { return };
        let lr = lr_tensor(0.05).unwrap();
        let run = |require_in_place: bool, hold: bool| {
            let sgd = Sgd::new(SgdConfig {
                momentum: 0.9,
                require_in_place,
                ..SgdConfig::default()
            })
            .unwrap();
            let mut w = vector(&[0.5, -1.0, 2.0], DType::F32, &gpu);
            let g = vector(&[0.1, 0.2, -0.3], DType::F32, &gpu);
            let mut state = sgd.init(&w).unwrap();
            let held = hold.then(|| state.clone());
            let stepped = sgd.update(&mut state, &mut w, &g, &lr, None);
            drop(held);
            stepped.map(|()| read(&w))
        };
        assert!(matches!(
            run(true, true),
            Err(OptimError::SharedStorage {
                param: 0,
                state: true
            })
        ));
        let want = run(true, false).unwrap();
        close(&run(false, true).unwrap(), &want, 1e-6);
    }

    /// The fused kernel, the composed update on the device and on the host agree.
    #[test]
    fn fused_composed_and_host_updates_agree() {
        let Some(gpu) = gpu_device() else { return };
        let values: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        for dtype in [DType::F32, DType::BF16] {
            for nesterov in [false, true] {
                let sgd = Sgd::new(SgdConfig {
                    momentum: 0.9,
                    nesterov,
                    weight_decay: 0.1,
                    ..SgdConfig::default()
                })
                .unwrap();
                let mut runs = Vec::new();
                for (device, on_device) in [
                    (gpu.clone(), false),
                    (gpu.clone(), true),
                    (Device::cpu(), false),
                ] {
                    let mut w = vector(&values, dtype, &device);
                    let mut state = sgd.init(&w).unwrap();
                    let mut lr = lr_tensor(0.05).unwrap();
                    if on_device {
                        lr = lr.to(&device).unwrap();
                        state.step = state.step.to(&device).unwrap();
                    }
                    let mut kept = Vec::new();
                    for step in 0..6 {
                        let g: Vec<f32> = (0..37)
                            .map(|i| ((i + step) as f32 * 0.91).cos() * 0.5)
                            .collect();
                        let g = vector(&g, dtype, &device);
                        let before = w.storage_key();
                        sgd.update(&mut state, &mut w, &g, &lr, None).unwrap();
                        kept.push(w.storage_key() == before);
                    }
                    let fused = !on_device && !device.is_cpu();
                    assert!(kept.iter().all(|&same| same == fused));
                    runs.push(read(&w));
                }
                let tol = if dtype == DType::F32 { 1e-5 } else { 2e-2 };
                close(&runs[1], &runs[0], tol);
                close(&runs[2], &runs[0], tol);
            }
        }
    }
}
