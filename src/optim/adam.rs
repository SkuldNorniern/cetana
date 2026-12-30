use numina::DType;

use super::Optimizer;
use super::clip::{CLIP_EPS, clip_scale, joint_sum_of_squares, scale_all};
use super::error::{OptimError, OptimResult, require};
use super::hyper::Hyper;
use super::state::{
    Params, Sharer, check_scalar, eager, fusable, guard, hit, leaves_of, on_host, read,
    report_shared, scalar_on, sharer, zero_step,
};
use crate::device::Device;
use crate::tensor::{
    AdamTensors, AdamUpdate, Tensor, UpdateClock, adam_update_many, clip_factor,
    sum_of_squares_tensor,
};
use crate::trace::{TraceResult, host_op, recording};
use crate::tree::{Tree, TreeError, from_leaves};
use host::{Decay, HostLeaf, HostStep, host_float, step_leaves};

mod host;
mod state;

pub use state::AdamState;

/// Hyperparameters for [`Adam`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamConfig {
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    /// L2 penalty added to the gradient, or with `decoupled_weight_decay` a decay of the
    /// weight itself (AdamW).
    pub weight_decay: f64,
    pub decoupled_weight_decay: bool,
    /// Keep an `f32` master copy of every bf16 and f16 parameter, taken at `init`: the
    /// update accumulates in it and the parameter takes its rounded value, so small steps
    /// are not lost to rounding. Costs 4 bytes per element of those parameters.
    pub master_weights: bool,
    /// Clip the joint gradient norm to this value inside the update, like
    /// [`clip_grad_norm`](super::clip_grad_norm) before the step, without writing scaled
    /// gradient copies. The norm covers the gradients of this step only, so leave it `None`
    /// under `DataParallel`, which clips itself.
    pub max_grad_norm: Option<f64>,
    /// Fail with [`OptimError::SharedStorage`] instead of stepping a parameter through
    /// fresh copies when a live clone of it or of its state is all that keeps it from
    /// updating in place. Off, such a step logs one warning per state.
    pub require_in_place: bool,
}

impl Default for AdamConfig {
    fn default() -> Self {
        AdamConfig {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            decoupled_weight_decay: false,
            master_weights: false,
            max_grad_norm: None,
            require_in_place: false,
        }
    }
}

/// Adam, or AdamW with [`AdamConfig::decoupled_weight_decay`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Adam {
    config: AdamConfig,
}

/// The rate, the step count after this update and the skipped count including it, and the
/// device overflow flag of one update.
struct Clock<'a> {
    lr: &'a Tensor,
    step: &'a Tensor,
    skipped: &'a Tensor,
    flag: Option<&'a Tensor>,
    /// The clipping factor of the gradients, one `f32`.
    grad_scale: Option<&'a Tensor>,
}

/// True when the host step can update `w` in place from `grad` and the `f32` `slots`
/// once nothing else holds their storage: dense host tensors of matching shape.
fn host_fusable<'a>(
    w: &Tensor,
    grad: &Tensor,
    slots: impl IntoIterator<Item = &'a Tensor>,
) -> bool {
    w.host_in_place()
        && host_float(w.dtype())
        && host_float(grad.dtype())
        && on_host(grad)
        && grad.is_contiguous()
        && grad.dims() == w.dims()
        && slots
            .into_iter()
            .all(|t| t.host_in_place() && t.dtype() == DType::F32 && t.dims() == w.dims())
}

fn is_half(dtype: DType) -> bool {
    matches!(dtype, DType::BF16 | DType::F16)
}

impl Adam {
    /// Validates the configuration.
    pub fn new(config: AdamConfig) -> OptimResult<Adam> {
        require((0.0..1.0).contains(&config.beta1), "beta1", config.beta1)?;
        require((0.0..1.0).contains(&config.beta2), "beta2", config.beta2)?;
        require(config.eps > 0.0, "eps", config.eps)?;
        require(
            config.weight_decay >= 0.0,
            "weight_decay",
            config.weight_decay,
        )?;
        if let Some(max) = config.max_grad_norm {
            require(max > 0.0, "max_grad_norm", max)?;
        }
        Ok(Adam { config })
    }

    pub fn config(&self) -> &AdamConfig {
        &self.config
    }

    fn run<P: Tree>(
        &self,
        state: &mut AdamState,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        flag: Option<&Tensor>,
    ) -> OptimResult<()> {
        check_scalar("lr", lr)?;
        let (ws, gs) = leaves_of(params, grads, state.hyper.len())?;
        if let Some(device) = self.traced_device(state, &ws, &gs) {
            return self.traced(state, params, &ws, &gs, lr, flag, &device);
        }
        let eager = eager(lr, &state.step);
        let mut flag = flag;
        if let Some(found) = flag {
            check_scalar("found_inf", found)?;
            if eager && on_host(found) {
                if read(found)? != 0.0 {
                    state.step = state.step.add_scalar(1.0)?;
                    state.skipped = state.skipped.add_scalar(1.0)?;
                    return Ok(());
                }
                flag = None;
            }
        }
        let step = state.step.add_scalar(1.0)?;
        let skipped = match flag {
            Some(found) => state.skipped.to(&found.device())?.add(&hit(found)?)?,
            None => state.skipped.clone(),
        };
        let grad_scale = match (self.config.max_grad_norm, gs.first()) {
            (Some(max), Some(first)) => {
                let total = joint_sum_of_squares(&gs, &first.device())?;
                Some(clip_scale(&total, max, CLIP_EPS)?.1)
            }
            _ => None,
        };
        let clock = Clock {
            lr,
            step: &step,
            skipped: &skipped,
            flag,
            grad_scale: grad_scale.as_ref(),
        };
        let n = ws.len();
        let slots = |i: usize| {
            [&state.exp_avg[i], &state.exp_avg_sq[i], &state.master[i]]
                .into_iter()
                .flatten()
        };
        let shared: Vec<Option<Sharer>> = (0..n).map(|i| sharer(&ws, i, slots(i))).collect();
        let device_ok = |i: usize| {
            eager
                && grad_scale
                    .as_ref()
                    .is_none_or(|s| s.device() == ws[i].device())
                && fusable(&ws[i], &gs[i], slots(i))
        };
        let host_clock =
            eager && flag.is_none() && on_host(&skipped) && grad_scale.as_ref().is_none_or(on_host);
        let host_ok =
            |i: usize| host_clock && ws[i].numel() > 0 && host_fusable(&ws[i], &gs[i], slots(i));
        let live = |i: usize| !state.hyper[i].frozen;
        let blocked: Vec<(usize, Sharer)> = (0..n)
            .filter(|&i| live(i) && ws[i].numel() > 0 && (device_ok(i) || host_ok(i)))
            .filter_map(|i| shared[i].map(|s| (i, s)))
            .collect();
        report_shared(
            "adam",
            &blocked,
            self.config.require_in_place,
            &mut state.warned_shared,
        )?;
        let fused: Vec<bool> = (0..n)
            .map(|i| live(i) && shared[i].is_none() && device_ok(i))
            .collect();
        let host: Vec<bool> = (0..n)
            .map(|i| {
                live(i)
                    && !fused[i]
                    && shared[i].is_none()
                    && ws[i].storage_holders() == 2
                    && host_ok(i)
            })
            .collect();
        let mut next_ws = ws.clone();
        let (mut next_m, mut next_v, mut next_master) = (
            state.exp_avg.clone(),
            state.exp_avg_sq.clone(),
            state.master.clone(),
        );
        let composed: Vec<usize> = (0..n)
            .filter(|&i| !fused[i] && !host[i] && !state.hyper[i].frozen && ws[i].numel() > 0)
            .collect();
        let mut grads: Vec<Tensor> = composed.iter().map(|&i| gs[i].clone()).collect();
        if let Some(scale) = &grad_scale {
            grads = scale_all(&grads, scale)?;
        }
        for (i, grad) in composed.into_iter().zip(grads) {
            let (w, m, v, master) = self.composed(state, i, &ws[i], &grad, &clock)?;
            next_ws[i] = w;
            next_m[i] = Some(m);
            next_v[i] = Some(v);
            if next_master[i].is_some() {
                next_master[i] = Some(master);
            }
        }
        if fused.iter().any(|&f| f) {
            self.fused(state, &ws, &gs, &fused, &clock)?;
        }
        drop(ws);
        state.exp_avg = next_m;
        state.exp_avg_sq = next_v;
        state.master = next_master;
        if host.iter().any(|&h| h) {
            let steps = self.host_steps(state, &clock)?;
            let held: Vec<Tensor> = (0..n)
                .map(|i| if host[i] { &gs[i] } else { &next_ws[i] }.clone())
                .collect();
            *params = from_leaves(params, held)?;
            let stepped = self.host(state, &mut next_ws, &gs, &host, &steps);
            *params = from_leaves(params, next_ws)?;
            stepped?;
        } else {
            *params = from_leaves(params, next_ws)?;
        }
        state.step = step;
        state.skipped = skipped;
        Ok(())
    }

    /// The constants of each leaf's host step, rounded to `f32` as the composed ops round
    /// them.
    fn host_steps(&self, state: &AdamState, clock: &Clock<'_>) -> OptimResult<Vec<HostStep>> {
        let c = self.config;
        let lr = read(clock.lr)? as f32;
        let t = read(clock.step)? as f32 - read(clock.skipped)? as f32;
        let bias = |beta: f64| -(f64::from(t * beta.ln() as f32).exp_m1() as f32);
        let scale = match clock.grad_scale {
            Some(s) => Some(read(s)? as f32),
            None => None,
        };
        Ok(state
            .hyper
            .iter()
            .map(|hyper| {
                let lr = lr * hyper.lr_scale as f32;
                let wd = hyper.weight_decay;
                let decay = if wd == 0.0 {
                    Decay::None
                } else if c.decoupled_weight_decay {
                    Decay::Keep(lr * -wd as f32 + 1.0)
                } else {
                    Decay::L2(wd as f32)
                };
                HostStep {
                    lr,
                    beta1: c.beta1 as f32,
                    rest1: (1.0 - c.beta1) as f32,
                    beta2: c.beta2 as f32,
                    rest2: (1.0 - c.beta2) as f32,
                    eps: c.eps as f32,
                    bias1: bias(c.beta1),
                    bias2: bias(c.beta2),
                    decay,
                    scale,
                }
            })
            .collect())
    }

    /// Update the `host` leaves of `ws` and their state in place on the host.
    fn host(
        &self,
        state: &mut AdamState,
        ws: &mut [Tensor],
        gs: &[Tensor],
        host: &[bool],
        steps: &[HostStep],
    ) -> OptimResult<()> {
        let mut leaves = Vec::new();
        let slots = state
            .exp_avg
            .iter_mut()
            .zip(state.exp_avg_sq.iter_mut())
            .zip(state.master.iter_mut());
        for (i, (w, ((m, v), master))) in ws.iter_mut().zip(slots).enumerate() {
            if !host[i] {
                continue;
            }
            let (Some(m), Some(v)) = (m.as_mut(), v.as_mut()) else {
                return Err(OptimError::SlotMissing { slot: "exp_avg" });
            };
            leaves.push(HostLeaf {
                weight: w,
                grad: &gs[i],
                m,
                v,
                master: master.as_mut(),
                step: steps[i],
            });
        }
        Ok(step_leaves(leaves)?)
    }

    /// The device every trained leaf lives on when a trace is recording and all of them
    /// can take the fused kernels.
    fn traced_device(&self, state: &AdamState, ws: &[Tensor], gs: &[Tensor]) -> Option<Device> {
        if !recording() {
            return None;
        }
        let mut device = None;
        for i in (0..ws.len()).filter(|&i| !state.hyper[i].frozen && ws[i].numel() > 0) {
            let slots = [&state.exp_avg[i], &state.exp_avg_sq[i], &state.master[i]];
            if !fusable(&ws[i], &gs[i], slots.into_iter().flatten()) {
                return None;
            }
            let here = ws[i].device();
            if here.is_cpu() || device.as_ref().is_some_and(|d| *d != here) {
                return None;
            }
            device = Some(here);
        }
        if self.config.max_grad_norm.is_some() && !gs.iter().all(|g| Some(g.device()) == device) {
            return None;
        }
        device
    }

    /// The step as one node of the trace that runs the fused kernels, reading the rate and
    /// step count on the device, and updates the weights and state in place.
    #[allow(clippy::too_many_arguments)]
    fn traced<P: Tree>(
        &self,
        state: &mut AdamState,
        params: &mut P,
        ws: &[Tensor],
        gs: &[Tensor],
        lr: &Tensor,
        flag: Option<&Tensor>,
        device: &Device,
    ) -> OptimResult<()> {
        let on = |t: &Tensor| -> OptimResult<Tensor> {
            Ok(t.reshape(&[1])?.to_dtype(DType::F32)?.to(device)?)
        };
        let mut inputs = vec![on(lr)?, on(&state.step)?, on(&state.skipped)?];
        if let Some(flag) = flag {
            inputs.push(on(flag)?);
        }
        let trained: Vec<usize> = (0..ws.len())
            .filter(|&i| !state.hyper[i].frozen && ws[i].numel() > 0)
            .collect();
        let mut hypers: Vec<Hyper> = Vec::new();
        for &i in &trained {
            if !hypers.contains(&state.hyper[i]) {
                hypers.push(state.hyper[i]);
            }
        }
        let c = self.config;
        let updates: Vec<AdamUpdate> = hypers
            .iter()
            .map(|hyper| AdamUpdate {
                lr: 0.0,
                beta1: c.beta1,
                beta2: c.beta2,
                eps: c.eps,
                weight_decay: hyper.weight_decay,
                decoupled: c.decoupled_weight_decay,
            })
            .collect();
        for (update, hyper) in updates.iter().zip(&hypers) {
            inputs.push(update.constants(hyper.lr_scale, device)?);
        }
        let head = inputs.len();
        let mut layout = Vec::with_capacity(trained.len());
        let mut grad_at = vec![None; gs.len()];
        for &i in &trained {
            grad_at[i] = Some(inputs.len() + 1);
            let (Some(m), Some(v)) = (&state.exp_avg[i], &state.exp_avg_sq[i]) else {
                return Err(OptimError::SlotMissing { slot: "exp_avg" });
            };
            inputs.extend([ws[i].clone(), gs[i].clone(), m.clone(), v.clone()]);
            inputs.extend(state.master[i].clone());
            let group = hypers
                .iter()
                .position(|h| *h == state.hyper[i])
                .unwrap_or(0);
            layout.push((group, state.master[i].is_some()));
        }
        let mut norm_order = Vec::new();
        if self.config.max_grad_norm.is_some() {
            for (g, at) in gs.iter().zip(grad_at) {
                match at {
                    Some(at) => norm_order.push(at),
                    None => {
                        norm_order.push(inputs.len());
                        inputs.push(g.clone());
                    }
                }
            }
        }
        let clip = self.config.max_grad_norm;
        let has_flag = flag.is_some();
        let constants = 3 + usize::from(has_flag);
        let forward = move |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let (lr, step, skipped) = (&v[0], &v[1], &v[2]);
            let flag = has_flag.then(|| &v[3]);
            let step = step.add_scalar(1.0)?;
            let skipped = match flag {
                Some(flag) => {
                    let device = flag.device();
                    let zero = Tensor::zeros(&[1], DType::F32, &device)?;
                    let one = Tensor::ones(&[1], DType::F32, &device)?;
                    skipped.add(&flag.ne(&zero)?.select(&one, &zero)?)?
                }
                None => skipped.clone(),
            };
            let grad_scale = match clip {
                Some(max) => {
                    let grads: Vec<Tensor> = norm_order.iter().map(|&k| v[k].clone()).collect();
                    Some(clip_factor(&sum_of_squares_tensor(&grads)?, max, CLIP_EPS)?.1)
                }
                None => None,
            };
            let mut at = head;
            let mut leaves = Vec::with_capacity(layout.len());
            for &(group, master) in &layout {
                let width = if master { 5 } else { 4 };
                leaves.push((group, &v[at..at + width]));
                at += width;
            }
            for (group, update) in updates.iter().enumerate() {
                let items: Vec<AdamTensors<'_>> = leaves
                    .iter()
                    .filter(|(g, _)| *g == group)
                    .map(|(_, t)| AdamTensors {
                        weight: &t[0],
                        grad: &t[1],
                        m: &t[2],
                        v: &t[3],
                        master: t.get(4),
                        step: 0,
                        skipped: Some(&skipped),
                    })
                    .collect();
                let clock = UpdateClock {
                    lr,
                    step: &step,
                    constants: &v[constants + group],
                };
                adam_update_many(&items, update, flag, grad_scale.as_ref(), Some(&clock))?;
            }
            let mut outs = vec![step, skipped];
            for (_, t) in &leaves {
                outs.push(t[0].clone());
                outs.extend(t[2..].iter().cloned());
            }
            Ok(outs)
        };
        let count = inputs.len();
        let outs = host_op("adam", &inputs, forward, move |_, _, _| {
            Ok(vec![None; count])
        })?;
        let mut outs = outs.into_iter();
        let mut next = || outs.next().ok_or(TreeError::TooFewLeaves);
        state.step = next()?;
        state.skipped = next()?;
        let mut next_ws = ws.to_vec();
        for &i in &trained {
            next_ws[i] = next()?;
            state.exp_avg[i] = Some(next()?);
            state.exp_avg_sq[i] = Some(next()?);
            if state.master[i].is_some() {
                state.master[i] = Some(next()?);
            }
        }
        *params = from_leaves(params, next_ws)?;
        Ok(())
    }

    /// New weight, moments and `f32` weight of leaf `i` from tensor ops.
    fn composed(
        &self,
        state: &AdamState,
        i: usize,
        w: &Tensor,
        grad: &Tensor,
        clock: &Clock<'_>,
    ) -> OptimResult<(Tensor, Tensor, Tensor, Tensor)> {
        let flag = clock.flag;
        let c = self.config;
        let hyper = state.hyper[i];
        let device = w.device();
        let missing = |slot| OptimError::SlotMissing { slot };
        let m_prev = state.exp_avg[i].as_ref().ok_or(missing("exp_avg"))?;
        let v_prev = state.exp_avg_sq[i].as_ref().ok_or(missing("exp_avg_sq"))?;
        let lr = scalar_on(clock.lr, &device)?.mul_scalar(hyper.lr_scale)?;
        let t = scalar_on(clock.step, &device)?.sub(&scalar_on(clock.skipped, &device)?)?;
        let start = match &state.master[i] {
            Some(master) => master.clone(),
            None => w.to_dtype(DType::F32)?,
        };
        let mut g = grad.to_dtype(DType::F32)?;
        let mut x = start.clone();
        if hyper.weight_decay != 0.0 {
            if c.decoupled_weight_decay {
                let keep = lr.mul_scalar(-hyper.weight_decay)?.add_scalar(1.0)?;
                x = x.mul(&keep)?;
            } else {
                g = g.add(&x.mul_scalar(hyper.weight_decay)?)?;
            }
        }
        let m = m_prev
            .mul_scalar(c.beta1)?
            .add(&g.mul_scalar(1.0 - c.beta1)?)?;
        let v = v_prev
            .mul_scalar(c.beta2)?
            .add(&g.mul(&g)?.mul_scalar(1.0 - c.beta2)?)?;
        let bias = |beta: f64| -> OptimResult<Tensor> {
            Ok(t.mul_scalar(beta.ln())?.expm1()?.mul_scalar(-1.0)?)
        };
        let denom = v.div(&bias(c.beta2)?)?.sqrt()?.add_scalar(c.eps)?;
        let delta = m.div(&bias(c.beta1)?)?.div(&denom)?.mul(&lr)?;
        let next = guard(flag, &start, x.sub(&delta)?)?;
        let m = guard(flag, m_prev, m)?;
        let v = guard(flag, v_prev, v)?;
        Ok((next.to_dtype(w.dtype())?, m, v, next))
    }

    /// Update the `fused` leaves in place, one launch group per distinct [`Hyper`].
    fn fused(
        &self,
        state: &AdamState,
        ws: &[Tensor],
        gs: &[Tensor],
        fused: &[bool],
        clock: &Clock<'_>,
    ) -> OptimResult<()> {
        let c = self.config;
        let lr = read(clock.lr)?;
        let mut count = read(clock.step)?;
        let counted = if on_host(clock.skipped) {
            count -= read(clock.skipped)?;
            None
        } else {
            Some(clock.skipped)
        };
        let count = count as i32;
        let mut launches: Vec<Hyper> = Vec::new();
        for (i, _) in fused.iter().enumerate().filter(|(_, f)| **f) {
            if !launches.contains(&state.hyper[i]) {
                launches.push(state.hyper[i]);
            }
        }
        for hyper in launches {
            let update = AdamUpdate {
                lr: lr * hyper.lr_scale,
                beta1: c.beta1,
                beta2: c.beta2,
                eps: c.eps,
                weight_decay: hyper.weight_decay,
                decoupled: c.decoupled_weight_decay,
            };
            let mut items = Vec::new();
            for i in (0..ws.len()).filter(|&i| fused[i] && state.hyper[i] == hyper) {
                let (Some(m), Some(v)) = (&state.exp_avg[i], &state.exp_avg_sq[i]) else {
                    continue;
                };
                items.push(AdamTensors {
                    weight: &ws[i],
                    grad: &gs[i],
                    m,
                    v,
                    master: state.master[i].as_ref(),
                    step: count,
                    skipped: counted,
                });
            }
            adam_update_many(&items, &update, clock.flag, clock.grad_scale, None)?;
        }
        Ok(())
    }
}

impl Optimizer for Adam {
    type State = AdamState;

    fn init<P: Tree>(&self, params: &P) -> OptimResult<AdamState> {
        let decay = self.config.weight_decay;
        self.init_with(params, |_, _| Hyper::decay(decay))
    }

    fn init_with<P: Tree>(
        &self,
        params: &P,
        hyper: impl Fn(&str, &Tensor) -> Hyper,
    ) -> OptimResult<AdamState> {
        let Params {
            names,
            leaves,
            hyper,
        } = Params::of(params, hyper)?;
        let n = leaves.len();
        let (mut exp_avg, mut exp_avg_sq, mut master) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for (w, h) in leaves.iter().zip(&hyper) {
            if h.frozen {
                exp_avg.push(None);
                exp_avg_sq.push(None);
                master.push(None);
                continue;
            }
            let zeros = || Tensor::zeros(w.dims(), DType::F32, &w.device());
            exp_avg.push(Some(zeros()?));
            exp_avg_sq.push(Some(zeros()?));
            master.push(if self.config.master_weights && is_half(w.dtype()) {
                Some(w.to_dtype(DType::F32)?.copy()?)
            } else {
                None
            });
        }
        Ok(AdamState {
            exp_avg,
            exp_avg_sq,
            master,
            step: zero_step()?,
            skipped: zero_step()?,
            names: names.into(),
            hyper: hyper.into(),
            warned_shared: false,
        })
    }

    fn update<P: Tree>(
        &self,
        state: &mut AdamState,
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
    use crate::optim::{clip_grad_norm, lr_tensor};
    use crate::trace::jit;
    use crate::tree::{self, named_leaves};

    fn adamw(config: AdamConfig) -> AdamConfig {
        AdamConfig {
            decoupled_weight_decay: true,
            ..config
        }
    }

    fn vector(values: &[f32], device: &Device) -> Tensor {
        Tensor::from_slice(values, &[values.len()], &Device::cpu())
            .unwrap()
            .to(device)
            .unwrap()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu())
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    }

    fn reference(w0: f64, grads: &[f64], c: AdamConfig, lr: f64, decoupled: bool) -> f64 {
        let (mut w, mut m, mut v) = (w0, 0.0, 0.0);
        for (i, &raw) in grads.iter().enumerate() {
            let t = (i + 1) as i32;
            let mut g = raw;
            if decoupled {
                w *= 1.0 - lr * c.weight_decay;
            } else {
                g += c.weight_decay * w;
            }
            m = c.beta1 * m + (1.0 - c.beta1) * g;
            v = c.beta2 * v + (1.0 - c.beta2) * g * g;
            let mhat = m / (1.0 - c.beta1.powi(t));
            let vhat = v / (1.0 - c.beta2.powi(t));
            w -= lr * mhat / (vhat.sqrt() + c.eps);
        }
        w
    }

    #[test]
    fn adam_and_adamw_match_hand_formulas_over_steps() {
        let config = AdamConfig {
            weight_decay: 0.1,
            ..AdamConfig::default()
        };
        let lr = lr_tensor(0.05).unwrap();
        let grads = [[0.5f32, -1.0], [0.2, 0.3], [-0.4, 2.0]];
        let cpu = Device::cpu();
        for decoupled in [false, true] {
            let config = AdamConfig {
                decoupled_weight_decay: decoupled,
                ..config
            };
            let adam = Adam::new(config).unwrap();
            let mut w = vector(&[1.0, 2.0], &cpu);
            let mut state = adam.init(&w).unwrap();
            for g in &grads {
                adam.update(&mut state, &mut w, &vector(g, &cpu), &lr, None)
                    .unwrap();
            }
            let got = host(&w);
            for (lane, start) in [1.0, 2.0].into_iter().enumerate() {
                let history: Vec<f64> = grads.iter().map(|g| f64::from(g[lane])).collect();
                let want = reference(start, &history, config, 0.05, decoupled);
                assert!(
                    (f64::from(got[lane]) - want).abs() < 1e-5,
                    "{decoupled} {got:?} {want}"
                );
            }
            assert_eq!(host(state.step()), [3.0]);
        }
    }

    #[test]
    fn first_step_is_signed_lr_and_decay_differs() {
        let config = AdamConfig {
            weight_decay: 0.1,
            ..AdamConfig::default()
        };
        let cpu = Device::cpu();
        let lr = lr_tensor(0.01).unwrap();
        for (config, want) in [(adamw(config), [0.989, 2.008]), (config, [0.99, 2.01])] {
            let adam = Adam::new(config).unwrap();
            let mut w = vector(&[1.0, 2.0], &cpu);
            let mut state = adam.init(&w).unwrap();
            adam.update(&mut state, &mut w, &vector(&[0.5, -1.0], &cpu), &lr, None)
                .unwrap();
            let got = host(&w);
            assert!((f64::from(got[0]) - want[0]).abs() < 1e-6);
            assert!((f64::from(got[1]) - want[1]).abs() < 1e-6);
        }
    }

    #[test]
    fn skipped_device_steps_leave_bias_correction_alone() {
        let Some(gpu) = gpu_device() else { return };
        let starts = [[1.0f32, -2.0, 0.5], [0.25, 3.0, -1.5]];
        let grads = [[0.5f32, -1.0, 2.0], [-0.3, 0.8, 0.1]];
        let flags = [0.0f32, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let config = AdamConfig {
            weight_decay: 0.01,
            ..AdamConfig::default()
        };
        let lr = lr_tensor(0.05).unwrap();
        let run = |device: &Device, master: bool| {
            let dtype = if master { DType::BF16 } else { DType::F32 };
            let mut params: Vec<Tensor> = starts
                .iter()
                .map(|v| vector(v, device).to_dtype(dtype).unwrap())
                .collect();
            let adam = Adam::new(AdamConfig {
                master_weights: master,
                ..adamw(config)
            })
            .unwrap();
            let mut state = adam.init(&params).unwrap();
            for (step, flag) in flags.iter().enumerate() {
                let grads: Vec<Tensor> = grads
                    .iter()
                    .map(|g| {
                        let g: Vec<f32> = g.iter().map(|x| x * (step as f32 + 1.0)).collect();
                        vector(&g, device).to_dtype(dtype).unwrap()
                    })
                    .collect();
                let flag = vector(&[*flag], device);
                adam.update(&mut state, &mut params, &grads, &lr, Some(&flag))
                    .unwrap();
            }
            let counts = (host(state.step())[0], host(state.skipped())[0]);
            (params.iter().map(host).collect::<Vec<_>>(), counts)
        };
        for master in [false, true] {
            let (want, want_counts) = run(&Device::cpu(), master);
            let (got, got_counts) = run(&gpu, master);
            assert_eq!(want_counts, (7.0, 3.0));
            assert_eq!(got_counts, want_counts);
            let tol = if master { 1e-2 } else { 1e-5 };
            for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
                assert!((g - w).abs() < tol, "{master} {got:?} {want:?}");
            }
        }
    }

    #[test]
    fn failed_step_keeps_state() {
        let cpu = Device::cpu();
        let adam = Adam::new(AdamConfig::default()).unwrap();
        let lr = lr_tensor(1e-3).unwrap();
        let mut w = vector(&[1.0, 2.0], &cpu);
        let mut state = adam.init(&w).unwrap();
        adam.update(&mut state, &mut w, &vector(&[0.5, -0.5], &cpu), &lr, None)
            .unwrap();
        let bad = vector(&[1.0, 2.0, 3.0], &cpu);
        assert!(adam.update(&mut state, &mut w, &bad, &lr, None).is_err());
        assert_eq!(host(state.step()), [1.0]);
        let wide = Tensor::zeros(&[2], DType::F32, &cpu).unwrap();
        assert!(matches!(
            adam.update(&mut state, &mut w, &bad, &wide, None),
            Err(OptimError::NotScalar { .. })
        ));
    }

    #[test]
    fn hyper_decays_and_steps_each_leaf_at_its_own_rate() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        let starts = [[1.0f32, 2.0], [-1.0, 0.5], [3.0, -2.0], [7.0, 8.0]];
        let decays = [0.1, 0.0, 0.1];
        let scales = [1.0, 0.5, 2.0];
        let grads = [[0.5f32, -1.0], [0.2, 0.3], [-0.4, 2.0]];
        let lr = lr_tensor(0.05).unwrap();
        for device in &devices {
            for decoupled in [false, true] {
                let config = AdamConfig {
                    decoupled_weight_decay: decoupled,
                    ..AdamConfig::default()
                };
                let adam = Adam::new(config).unwrap();
                let mut params: Vec<Tensor> = starts.iter().map(|v| vector(v, device)).collect();
                let mut state = adam
                    .init_with(&params, |name, _| match name {
                        "3" => Hyper::frozen(),
                        _ => {
                            let i: usize = name.parse().unwrap();
                            Hyper {
                                lr_scale: scales[i],
                                ..Hyper::decay(decays[i])
                            }
                        }
                    })
                    .unwrap();
                assert!(!named_leaves(&state).contains_key("exp_avg.3"));
                for g in &grads {
                    let grads: Vec<Tensor> = params.iter().map(|_| vector(g, device)).collect();
                    adam.update(&mut state, &mut params, &grads, &lr, None)
                        .unwrap();
                }
                assert_eq!(host(&params[3]), starts[3]);
                for index in 0..3 {
                    let got = host(&params[index]);
                    let own = AdamConfig {
                        weight_decay: decays[index],
                        ..config
                    };
                    for lane in 0..2 {
                        let history: Vec<f64> = grads.iter().map(|g| f64::from(g[lane])).collect();
                        let want = reference(
                            f64::from(starts[index][lane]),
                            &history,
                            own,
                            0.05 * scales[index],
                            decoupled,
                        );
                        assert!(
                            (f64::from(got[lane]) - want).abs() < 1e-4,
                            "{device:?} {decoupled} {index} {got:?} {want}"
                        );
                    }
                }
            }
        }
        let adam = Adam::new(AdamConfig::default()).unwrap();
        let w = vector(&[1.0], &Device::cpu());
        assert!(adam.init_with(&w, |_, _| Hyper::decay(-1.0)).is_err());
        let nan = Hyper {
            lr_scale: f64::NAN,
            ..Hyper::default()
        };
        assert!(adam.init_with(&w, |_, _| nan).is_err());
    }

    #[test]
    fn rejects_bad_betas() {
        let config = AdamConfig {
            beta2: 1.0,
            ..AdamConfig::default()
        };
        assert!(Adam::new(config).is_err());
    }

    /// Fused kernels on the device, the composed update on the device (rate and step moved
    /// there) and the composed update on the host take the same trajectory.
    #[test]
    fn fused_composed_and_host_updates_agree() {
        let Some(gpu) = gpu_device() else { return };
        let sizes = [37usize, 1, 300, 5, 4096, 12, 77, 3, 260, 9, 40, 2];
        let cases = [
            (DType::F32, false, 1e-5),
            (DType::BF16, false, 2e-2),
            (DType::BF16, true, 2e-2),
        ];
        for (dtype, master, tol) in cases {
            for decoupled in [false, true] {
                let config = AdamConfig {
                    weight_decay: 0.1,
                    decoupled_weight_decay: decoupled,
                    master_weights: master,
                    ..AdamConfig::default()
                };
                let adam = Adam::new(config).unwrap();
                let make = |device: &Device| -> Vec<Tensor> {
                    sizes
                        .iter()
                        .map(|&n| {
                            let values: Vec<f32> =
                                (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
                            vector(&values, device).to_dtype(dtype).unwrap()
                        })
                        .collect()
                };
                let mut runs = Vec::new();
                for (device, on_device) in [
                    (gpu.clone(), false),
                    (gpu.clone(), true),
                    (Device::cpu(), false),
                ] {
                    let mut params = make(&device);
                    let mut state = adam.init(&params).unwrap();
                    let mut lr = lr_tensor(0.05).unwrap();
                    if on_device {
                        lr = lr.to(&device).unwrap();
                        state.step = state.step.to(&device).unwrap();
                    }
                    let mut stored = Vec::new();
                    for step in 0..6 {
                        let grads: Vec<Tensor> = sizes
                            .iter()
                            .map(|&n| {
                                let g: Vec<f32> = (0..n)
                                    .map(|i| ((i + step) as f32 * 0.91).cos() * 0.5)
                                    .collect();
                                vector(&g, &device).to_dtype(dtype).unwrap()
                            })
                            .collect();
                        let before = params[0].storage_key();
                        adam.update(&mut state, &mut params, &grads, &lr, None)
                            .unwrap();
                        stored.push(params[0].storage_key() == before);
                    }
                    let fused = !on_device;
                    assert!(stored.iter().all(|&same| same == fused));
                    runs.push(params.iter().map(host).collect::<Vec<_>>());
                }
                for run in &runs[1..] {
                    for (got, want) in run.iter().flatten().zip(runs[0].iter().flatten()) {
                        assert!(
                            (got - want).abs() <= tol,
                            "{dtype:?} master={master} decoupled={decoupled}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn host_in_place_step_matches_composed_ops_bit_for_bit() {
        let cpu = Device::cpu();
        let sizes = [70_000usize, 1, 300, 4096];
        let lr = lr_tensor(0.05).unwrap();
        for (dtype, master) in [(DType::F32, false), (DType::BF16, true)] {
            for decoupled in [false, true] {
                for max_grad_norm in [None, Some(1.0)] {
                    let adam = Adam::new(AdamConfig {
                        weight_decay: 0.1,
                        decoupled_weight_decay: decoupled,
                        master_weights: master,
                        max_grad_norm,
                        ..AdamConfig::default()
                    })
                    .unwrap();
                    let run = |composed: bool| {
                        let mut params: Vec<Tensor> = sizes
                            .iter()
                            .map(|&n| {
                                let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
                                vector(&w, &cpu).to_dtype(dtype).unwrap()
                            })
                            .collect();
                        let mut state = adam.init(&params).unwrap();
                        for step in 0..4 {
                            let grads: Vec<Tensor> = sizes
                                .iter()
                                .map(|&n| {
                                    let g: Vec<f32> = (0..n)
                                        .map(|i| ((i + step) as f32 * 0.91).cos() * 0.5)
                                        .collect();
                                    vector(&g, &cpu).to_dtype(dtype).unwrap()
                                })
                                .collect();
                            let found = vector(&[f32::from(step == 1)], &cpu);
                            let held = composed.then(|| params.clone());
                            let before = params[0].storage_key();
                            adam.update(&mut state, &mut params, &grads, &lr, Some(&found))
                                .unwrap();
                            let kept = !composed || step == 1;
                            assert_eq!(params[0].storage_key() == before, kept);
                            drop(held);
                        }
                        let mut out: Vec<Vec<f32>> = params.iter().map(host).collect();
                        out.extend(named_leaves(&state).values().map(host));
                        out.into_iter()
                            .flatten()
                            .map(f32::to_bits)
                            .collect::<Vec<u32>>()
                    };
                    assert!(
                        run(false) == run(true),
                        "{dtype:?} decoupled={decoupled} clip={max_grad_norm:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn shared_storage_fails_only_when_in_place_is_required() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        let lr = lr_tensor(0.05).unwrap();
        for device in &devices {
            let run = |require_in_place: bool, hold: bool| {
                let adam = Adam::new(AdamConfig {
                    require_in_place,
                    ..AdamConfig::default()
                })
                .unwrap();
                let mut params = vec![vector(&[0.5, -1.0, 2.0], device)];
                let grads = vec![vector(&[0.1, 0.2, -0.3], device)];
                let mut state = adam.init(&params).unwrap();
                let held = hold.then(|| params.clone());
                let stepped = adam.update(&mut state, &mut params, &grads, &lr, None);
                drop(held);
                stepped.map(|()| host(&params[0]))
            };
            assert!(matches!(
                run(true, true),
                Err(OptimError::SharedStorage {
                    param: 0,
                    state: false
                })
            ));
            let want = run(true, false).unwrap();
            let got = run(false, true).unwrap();
            assert!(
                got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-5),
                "{device:?}: {got:?} vs {want:?}"
            );
        }
    }

    #[test]
    fn clipping_inside_the_update_matches_clipping_before_it() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        let sizes = [37usize, 1, 300, 5, 4096, 12, 77, 3, 260, 9, 40, 2];
        let cases = [
            (DType::F32, false, 1e-5),
            (DType::BF16, false, 2e-2),
            (DType::BF16, true, 2e-2),
        ];
        let lr = lr_tensor(0.05).unwrap();
        for device in &devices {
            for (dtype, master, tol) in cases {
                // The norm of these gradients is about 24: the first limit clips, the other not.
                for max in [1.0, 1e3] {
                    for flagged in [false, true] {
                        let config = AdamConfig {
                            weight_decay: 0.1,
                            master_weights: master,
                            ..AdamConfig::default()
                        };
                        let run = |inside: bool| {
                            let adam = Adam::new(AdamConfig {
                                max_grad_norm: inside.then_some(max),
                                ..config
                            })
                            .unwrap();
                            let mut params: Vec<Tensor> = sizes
                                .iter()
                                .map(|&n| {
                                    let w: Vec<f32> =
                                        (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
                                    vector(&w, device).to_dtype(dtype).unwrap()
                                })
                                .collect();
                            let mut state = adam.init(&params).unwrap();
                            for step in 0..4 {
                                let mut grads: Vec<Tensor> = sizes
                                    .iter()
                                    .map(|&n| {
                                        let g: Vec<f32> = (0..n)
                                            .map(|i| ((i + step) as f32 * 0.91).cos() * 0.5)
                                            .collect();
                                        vector(&g, device).to_dtype(dtype).unwrap()
                                    })
                                    .collect();
                                if !inside {
                                    grads = clip_grad_norm(&grads, max).unwrap().0;
                                }
                                let before = params[0].storage_key();
                                if flagged {
                                    let found = vector(&[f32::from(step == 1)], device);
                                    adam.update(&mut state, &mut params, &grads, &lr, Some(&found))
                                        .unwrap();
                                } else {
                                    adam.update(&mut state, &mut params, &grads, &lr, None)
                                        .unwrap();
                                }
                                assert_eq!(params[0].storage_key(), before);
                            }
                            let mut out: Vec<Vec<f32>> = params.iter().map(host).collect();
                            out.extend(named_leaves(&state).values().map(host));
                            out
                        };
                        let (got, want) = (run(true), run(false));
                        assert_eq!(got.len(), want.len());
                        for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
                            assert!(
                                (g - w).abs() <= tol,
                                "{device:?} {dtype:?} master={master} max={max} flagged={flagged}: {g} vs {w}"
                            );
                        }
                    }
                }
            }
        }
        let zero = AdamConfig {
            max_grad_norm: Some(0.0),
            ..AdamConfig::default()
        };
        assert!(Adam::new(zero).is_err());
    }

    #[test]
    fn traced_clipping_matches_eager() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        let sizes = [300usize, 7, 1025];
        for device in &devices {
            let adam = Adam::new(AdamConfig {
                weight_decay: 0.1,
                master_weights: true,
                max_grad_norm: Some(1.0),
                ..AdamConfig::default()
            })
            .unwrap();
            type Args = (Vec<Tensor>, AdamState, Vec<Tensor>, Tensor);
            let compiled = jit(move |(params, state, grads, lr): &Args| {
                let (mut params, mut state) = (params.clone(), state.clone());
                adam.update(&mut state, &mut params, grads, lr, None)?;
                OptimResult::Ok((params, state))
            });
            let make = |shift: f32| -> Vec<Tensor> {
                sizes
                    .iter()
                    .map(|&n| {
                        let x: Vec<f32> = (0..n)
                            .map(|i| ((i as f32 + shift) * 0.91).cos() * 0.7)
                            .collect();
                        vector(&x, device).to_dtype(DType::BF16).unwrap()
                    })
                    .collect()
            };
            let mut eager = make(0.5);
            let mut eager_state = adam.init(&eager).unwrap();
            let mut traced = make(0.5);
            let to_device = |t: &Tensor| -> OptimResult<Tensor> { Ok(t.to(device)?) };
            let mut traced_state = tree::map(&adam.init(&traced).unwrap(), to_device).unwrap();
            for step in 0..4 {
                let grads = make(step as f32);
                let rate = 0.01 * (step + 1) as f64;
                adam.update(
                    &mut eager_state,
                    &mut eager,
                    &grads,
                    &lr_tensor(rate).unwrap(),
                    None,
                )
                .unwrap();
                let lr = lr_tensor(rate).unwrap().to(device).unwrap();
                (traced, traced_state) = compiled.call(&(traced, traced_state, grads, lr)).unwrap();
            }
            assert_eq!(compiled.compiles(), 1);
            let mut got: Vec<Vec<f32>> = traced.iter().map(host).collect();
            got.extend(named_leaves(&traced_state).values().map(host));
            let mut want: Vec<Vec<f32>> = eager.iter().map(host).collect();
            want.extend(named_leaves(&eager_state).values().map(host));
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
                assert!(
                    (g - w).abs() <= 1e-6 * w.abs().max(1.0),
                    "{device:?}: {g} vs {w}"
                );
            }
        }
    }

    #[test]
    fn master_weights_track_the_f32_trajectory() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        let config = AdamConfig {
            weight_decay: 0.01,
            ..adamw(AdamConfig::default())
        };
        let lr = lr_tensor(1e-4).unwrap();
        let n = 40;
        let start: Vec<f32> = (0..n)
            .map(|i| 1.0 + (i as f32 * 0.37).sin() * 0.25)
            .collect();
        let grads: Vec<f32> = (0..n).map(|i| (i as f32 * 0.91).cos() + 0.1).collect();
        for device in &devices {
            let bf16 = |values: &[f32]| vector(values, device).to_dtype(DType::BF16).unwrap();
            let rounded = host(&bf16(&start));
            let run = |master: bool| {
                let adam = Adam::new(AdamConfig {
                    master_weights: master,
                    ..config
                })
                .unwrap();
                let mut w = bf16(&start);
                let mut state = adam.init(&w).unwrap();
                for _ in 0..100 {
                    adam.update(&mut state, &mut w, &bf16(&grads), &lr, None)
                        .unwrap();
                }
                (w, named_leaves(&state))
            };
            let (with, state) = run(true);
            let (without, plain) = run(false);
            assert!(!plain.contains_key("master"));
            let master = host(&state["master"]);
            let (mut worst_with, mut worst_without) = (0.0f64, 0.0f64);
            let (with, without) = (host(&with), host(&without));
            let g = host(&bf16(&grads));
            for lane in 0..n {
                let history = vec![f64::from(g[lane]); 100];
                let want = reference(f64::from(rounded[lane]), &history, config, 1e-4, true);
                assert!(
                    (f64::from(master[lane]) - want).abs() < 1e-5,
                    "{device:?} {lane}"
                );
                worst_with = worst_with.max((f64::from(with[lane]) - want).abs());
                worst_without = worst_without.max((f64::from(without[lane]) - want).abs());
            }
            assert!(
                worst_with <= 0.004 && worst_without > 0.005,
                "{device:?} {worst_with} {worst_without}"
            );
        }
    }

    #[test]
    fn restored_state_continues_identically() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        let lr = lr_tensor(0.05).unwrap();
        for device in &devices {
            let config = AdamConfig {
                weight_decay: 0.1,
                ..AdamConfig::default()
            };
            let adam = Adam::new(config).unwrap();
            let params = |values: &[f32]| -> (Tensor, Vec<Tensor>) {
                (vector(values, device), vec![vector(&values[..2], device)])
            };
            let feed = |round: usize| {
                let g: Vec<f32> = (0..3).map(|k| ((k + round) as f32 * 0.37).sin()).collect();
                params(&g)
            };
            let mut a = params(&[1.0, -2.0, 0.5]);
            let mut a_state = adam.init(&a).unwrap();
            for round in 0..3 {
                adam.update(&mut a_state, &mut a, &feed(round), &lr, None)
                    .unwrap();
            }
            let saved = named_leaves(&a_state);
            assert_eq!(
                saved.keys().collect::<Vec<_>>(),
                [
                    "exp_avg.0",
                    "exp_avg.1.0",
                    "exp_avg_sq.0",
                    "exp_avg_sq.1.0",
                    "skipped",
                    "step"
                ]
            );
            let mut b = tree::map(&a, |t| -> OptimResult<Tensor> { Ok(t.copy()?) }).unwrap();
            let fresh = adam.init(&b).unwrap();
            let copies = tree::names(&fresh)
                .iter()
                .map(|name| Ok(saved[name].copy()?))
                .collect::<OptimResult<Vec<_>>>()
                .unwrap();
            let mut b_state = from_leaves(&fresh, copies).unwrap();
            drop(saved);
            for round in 3..6 {
                adam.update(&mut a_state, &mut a, &feed(round), &lr, None)
                    .unwrap();
                adam.update(&mut b_state, &mut b, &feed(round), &lr, None)
                    .unwrap();
                assert_eq!(host(&a.0), host(&b.0));
            }
            let mut c = tree::map(&a, |t| -> OptimResult<Tensor> { Ok(t.copy()?) }).unwrap();
            let mut c_state = adam.init(&c).unwrap();
            adam.update(&mut a_state, &mut a, &feed(6), &lr, None)
                .unwrap();
            adam.update(&mut c_state, &mut c, &feed(6), &lr, None)
                .unwrap();
            assert_ne!(host(&a.0), host(&c.0));
            assert!(from_leaves(&fresh, Vec::new()).is_err());
        }
    }
}
