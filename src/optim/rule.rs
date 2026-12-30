use std::hash::{Hash, Hasher};
use std::sync::Arc;

use numina::DType;

use super::Optimizer;
use super::error::{OptimError, OptimResult};
use super::host::{HostLeaf, host_fusable, step_leaves};
use super::hyper::{Hyper, feed_hyper};
use super::row_grad::RowGrad;
use super::state::{
    Params, Sharer, check_scalar, eager, fusable, guard, host_skip, leaves_of, map_slot, next_step,
    read, report_shared, scalar_on, sharer, zero_step,
};
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Mapper, Tree, TreeError, TreeResult, from_leaves};

mod host;

pub(crate) use host::ElementRule;
pub use host::HostRule;

/// What one step does to one parameter: a per-parameter update in `f32` over tensors of the
/// parameter's device, with state slots the optimizer creates at `init` and keeps in its
/// state tree.
pub trait UpdateRule {
    /// Reject hyperparameters out of range.
    fn validate(&self) -> OptimResult<()>;

    /// Names of the state slots, as in the state's leaf names (`<slot>.<parameter>`).
    fn slots(&self) -> &'static [&'static str];

    /// Shape of `slot` for a parameter of shape `param`, or `None` when this parameter
    /// keeps no such slot.
    fn slot_dims(&self, slot: usize, param: &[usize]) -> Option<Vec<usize>>;

    /// Value of `slot` before the first step, of shape `dims` on `device`: zeros unless the
    /// rule says otherwise.
    fn slot_init(&self, slot: usize, dims: &[usize], device: &Device) -> OptimResult<Tensor> {
        let _ = slot;
        Ok(Tensor::zeros(dims, DType::F32, device)?)
    }

    /// New `f32` weights from `w` and `grad` with tensor ops only, so a trace can record
    /// them. `state[slot]` is `Some` for every slot the parameter keeps and is replaced by
    /// its new value.
    fn update(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<Tensor>;

    /// Weights of `dtype` from the `f32` result of [`update`](Self::update), rounded to
    /// nearest unless the rule rounds otherwise.
    fn store(&self, next: &Tensor, dtype: DType, _hyper: &StepHyper) -> OptimResult<Tensor> {
        Ok(next.to_dtype(dtype)?)
    }

    /// Like [`update`](Self::update) but writes the new weights into `w`, which holds
    /// device storage in its own dtype, and the `state` tensors in place with one fused
    /// kernel. Returns `false` when the rule has no such kernel.
    fn update_in_place(
        &self,
        _w: &Tensor,
        _grad: &Tensor,
        _state: &[Option<Tensor>],
        _hyper: &HostStep,
    ) -> OptimResult<bool> {
        Ok(false)
    }

    /// This rule's step as element-wise arithmetic that runs in place on host memory, or
    /// `None` when it is not element-wise. `hyper.lr` holds the `f32` rate of the composed
    /// update exactly, so the host step can round like it.
    fn host_rule(&self, _hyper: &HostStep) -> Option<HostRule> {
        None
    }

    /// Step only the rows a row-list `grad` names, writing `w` and `state` in place; `w`
    /// may be swapped for an owned copy when its storage is shared. Returns `false` when
    /// the rule has no such step.
    fn update_rows(
        &self,
        _w: &mut Tensor,
        _grad: &RowGrad,
        _state: &mut [Option<Tensor>],
        _hyper: &HostStep,
    ) -> OptimResult<bool> {
        Ok(false)
    }
}

/// Learning rate, weight decay and step of one parameter's composed update.
#[derive(Debug, Clone)]
pub struct StepHyper {
    /// Rank-0 `f32` on the parameter's device, the group's `lr_scale` applied.
    pub lr: Tensor,
    /// Rank-0 `f32` on the parameter's device, counting from one.
    pub step: Tensor,
    pub weight_decay: f64,
    /// Position of the parameter among the leaves of its tree.
    pub param: usize,
    /// [`step`](Self::step) when it can be read for free: outside a trace with the count
    /// in host memory.
    pub host_step: Option<i32>,
}

/// Learning rate, weight decay and step of one parameter's fused or row update, as host
/// numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HostStep {
    pub lr: f64,
    pub weight_decay: f64,
    /// Counting from one.
    pub step: i32,
    /// Position of the parameter among the leaves of its tree.
    pub param: usize,
}

/// [`RuleOptimizer`] state for one parameter tree, a tree whose leaves are named
/// `<slot>.<param>` for every slot a trained parameter keeps, then `step`.
#[derive(Debug, Clone)]
pub struct RuleState {
    slots: Vec<Vec<Option<Tensor>>>,
    kinds: &'static [&'static str],
    step: Tensor,
    names: Arc<[String]>,
    hyper: Arc<[Hyper]>,
    warned_shared: bool,
}

impl RuleState {
    /// Updates applied so far as one `f32`.
    pub fn step(&self) -> &Tensor {
        &self.step
    }

    /// How each parameter trains.
    pub fn hyper(&self) -> &[Hyper] {
        &self.hyper
    }
}

impl Tree for RuleState {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<RuleState> {
        let slots = self
            .names
            .iter()
            .zip(&self.slots)
            .map(|(name, slots)| {
                self.kinds
                    .iter()
                    .zip(slots)
                    .map(|(kind, slot)| map_slot(m, kind, name, slot))
                    .collect::<TreeResult<Vec<_>>>()
            })
            .collect::<TreeResult<Vec<_>>>()?;
        Ok(RuleState {
            slots,
            kinds: self.kinds,
            step: m.field("step", &self.step)?,
            names: self.names.clone(),
            hyper: self.hyper.clone(),
            warned_shared: self.warned_shared,
        })
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.kinds.hash(&mut state);
        feed_hyper(&self.names, &self.hyper, state);
        self.slots.statics(state);
    }
}

/// An optimizer defined by an [`UpdateRule`]: [`RmsProp`](super::RmsProp),
/// [`Adagrad`](super::Adagrad), [`RowAdagrad`](super::RowAdagrad), [`Lion`](super::Lion),
/// [`Muon`](super::Muon) and [`Adafactor`](super::Adafactor). Weight decay comes from
/// [`Hyper`] and is zero for [`init`](Optimizer::init).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuleOptimizer<R> {
    rule: R,
}

impl<R: UpdateRule> RuleOptimizer<R> {
    /// Validates the rule.
    pub fn new(rule: R) -> OptimResult<RuleOptimizer<R>> {
        rule.validate()?;
        Ok(RuleOptimizer { rule })
    }

    pub fn rule(&self) -> &R {
        &self.rule
    }

    /// Step the rows of `table` that the row-list `grad` names, in place and eagerly, with
    /// `state` from `init(&table)`. `lr` and the step count are read on the host.
    pub fn update_rows(
        &self,
        state: &mut RuleState,
        table: &mut Tensor,
        grad: &RowGrad,
        lr: &Tensor,
    ) -> OptimResult<()> {
        check_scalar("lr", lr)?;
        if state.hyper.len() != 1 {
            return Err(TreeError::LeafCount {
                expected: 1,
                got: state.hyper.len(),
            }
            .into());
        }
        let hyper = state.hyper[0];
        if hyper.frozen {
            return Ok(());
        }
        let step = HostStep {
            lr: read(lr)? * hyper.lr_scale,
            weight_decay: hyper.weight_decay,
            step: read(&state.step)? as i32 + 1,
            param: 0,
        };
        if !self
            .rule
            .update_rows(table, grad, &mut state.slots[0], &step)?
        {
            return Err(OptimError::RowGradUnsupported { param: 0 });
        }
        state.step = state.step.add_scalar(1.0)?;
        Ok(())
    }

    fn run<P: Tree>(
        &self,
        state: &mut RuleState,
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
        let (host_lr, host_step) = if eager {
            (read(lr)?, Some(read(&state.step)? as i32 + 1))
        } else {
            (0.0, None)
        };
        let step = state.step.add_scalar(1.0)?;
        let n = ws.len();
        let live = |i: usize| eager && !state.hyper[i].frozen;
        let rules: Vec<Option<HostRule>> = (0..n)
            .map(|i| {
                let h = state.hyper[i];
                let count = host_step.filter(|_| live(i))?;
                self.rule.host_rule(&HostStep {
                    lr: f64::from(host_lr as f32 * h.lr_scale as f32),
                    weight_decay: h.weight_decay,
                    step: count,
                    param: i,
                })
            })
            .collect();
        let slots_of = |i: usize| state.slots[i].iter().flatten();
        let shared: Vec<Option<Sharer>> = (0..n)
            .map(|i| live(i).then(|| sharer(&ws, i, slots_of(i))).flatten())
            .collect();
        let device_ok = |i: usize| fusable(&ws[i], &gs[i], slots_of(i));
        let host_ok = |i: usize| {
            rules[i].is_some_and(|r| r.slots() == slots_of(i).count())
                && ws[i].numel() > 0
                && host_fusable(&ws[i], &gs[i], slots_of(i))
        };
        let blocked: Vec<(usize, Sharer)> = (0..n)
            .filter(|&i| rules[i].is_some() && (device_ok(i) || host_ok(i)))
            .filter_map(|i| shared[i].map(|s| (i, s)))
            .collect();
        if let Some(rule) = blocked.first().and_then(|&(i, _)| rules[i]) {
            report_shared(rule.name(), &blocked, false, &mut state.warned_shared)?;
        }
        let owned = |i: usize| live(i) && shared[i].is_none();
        let host: Vec<bool> = (0..n)
            .map(|i| owned(i) && ws[i].storage_holders() == 2 && host_ok(i))
            .collect();
        let mut next_ws = ws.clone();
        let mut next_slots = state.slots.clone();
        for i in 0..n {
            let h = state.hyper[i];
            if h.frozen || host[i] {
                continue;
            }
            let (w, grad, slots) = (&ws[i], &gs[i], &state.slots[i]);
            if let Some(count) = host_step
                && owned(i)
                && device_ok(i)
            {
                let host = HostStep {
                    lr: host_lr * h.lr_scale,
                    weight_decay: h.weight_decay,
                    step: count,
                    param: i,
                };
                if self.rule.update_in_place(w, grad, slots, &host)? {
                    continue;
                }
            }
            let device = w.device();
            let hyper = StepHyper {
                lr: scalar_on(lr, &device)?.mul_scalar(h.lr_scale)?,
                step: scalar_on(&step, &device)?,
                weight_decay: h.weight_decay,
                param: i,
                host_step,
            };
            let w32 = w.to_dtype(DType::F32)?;
            let mut fresh = slots.clone();
            let next = self
                .rule
                .update(&w32, &grad.to_dtype(DType::F32)?, &mut fresh, &hyper)?;
            for (slot, (old, new)) in slots.iter().zip(fresh).enumerate() {
                next_slots[i][slot] = match (old, new) {
                    (Some(old), Some(new)) => Some(guard(flag, old, new)?),
                    (_, new) => new,
                };
            }
            let next = guard(flag, &w32, next)?;
            next_ws[i] = self.rule.store(&next, w.dtype(), &hyper)?;
        }
        drop(ws);
        state.slots = next_slots;
        if host.iter().any(|&h| h) {
            let held: Vec<Tensor> = (0..n)
                .map(|i| if host[i] { &gs[i] } else { &next_ws[i] }.clone())
                .collect();
            *params = from_leaves(params, held)?;
            let mut leaves = Vec::new();
            let slots = next_ws.iter_mut().zip(state.slots.iter_mut());
            for (i, (w, slots)) in slots.enumerate().filter(|(i, _)| host[*i]) {
                if let Some(kernel) = rules[i] {
                    leaves.push(HostLeaf {
                        weight: w,
                        grad: &gs[i],
                        slots: slots.iter_mut().flatten().collect(),
                        kernel,
                    });
                }
            }
            let stepped = step_leaves(leaves);
            *params = from_leaves(params, next_ws)?;
            stepped?;
        } else {
            *params = from_leaves(params, next_ws)?;
        }
        state.step = next_step(&state.step, flag)?;
        Ok(())
    }
}

impl<R: UpdateRule> Optimizer for RuleOptimizer<R> {
    type State = RuleState;

    fn init<P: Tree>(&self, params: &P) -> OptimResult<RuleState> {
        self.init_with(params, |_, _| Hyper::default())
    }

    fn init_with<P: Tree>(
        &self,
        params: &P,
        hyper: impl Fn(&str, &Tensor) -> Hyper,
    ) -> OptimResult<RuleState> {
        let Params {
            names,
            leaves,
            hyper,
        } = Params::of(params, hyper)?;
        let kinds = self.rule.slots();
        let mut slots = Vec::with_capacity(leaves.len());
        for (w, h) in leaves.iter().zip(&hyper) {
            let mut own = Vec::with_capacity(kinds.len());
            for slot in 0..kinds.len() {
                own.push(match self.rule.slot_dims(slot, w.dims()) {
                    Some(dims) if !h.frozen => {
                        Some(self.rule.slot_init(slot, &dims, &w.device())?)
                    }
                    _ => None,
                });
            }
            slots.push(own);
        }
        Ok(RuleState {
            slots,
            kinds,
            step: zero_step()?,
            names: names.into(),
            hyper: hyper.into(),
            warned_shared: false,
        })
    }

    fn update<P: Tree>(
        &self,
        state: &mut RuleState,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        found_inf: Option<&Tensor>,
    ) -> OptimResult<()> {
        self.run(state, params, grads, lr, found_inf)
    }
}

/// `state[slot]`, which the rule's `slot_dims` promised.
pub(super) fn slot(
    state: &[Option<Tensor>],
    index: usize,
    name: &'static str,
) -> OptimResult<Tensor> {
    state[index]
        .clone()
        .ok_or(OptimError::SlotMissing { slot: name })
}

/// `1 - lr * weight_decay` as a rank-0 tensor.
pub(super) fn decay_keep(hyper: &StepHyper) -> OptimResult<Tensor> {
    Ok(hyper.lr.mul_scalar(-hyper.weight_decay)?.add_scalar(1.0)?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::nn::gpu_device;
    use crate::optim::{
        Adafactor, AdafactorConfig, Adagrad, AdagradConfig, LionConfig, Muon, MuonConfig, MuonLr,
        NorMuon, NorMuonConfig, RmsProp, RmsPropConfig, RowAdagrad, RowAdagradConfig, lr_tensor,
    };
    use crate::trace::jit;
    use crate::tree::{self, named_leaves};

    fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                out[i * n + j] = (0..k).map(|l| a[i * k + l] * b[l * n + j]).sum();
            }
        }
        out
    }

    fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
        (0..m * n).map(|k| a[(k % m) * n + k / m]).collect()
    }

    fn grad_at(step: usize, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i + 3 * step) as f32 * 0.77).sin() * 0.6 + 0.1)
            .collect()
    }

    fn make(values: &[f32], dims: &[usize], device: &Device) -> Tensor {
        Tensor::from_slice(values, dims, &Device::cpu())
            .unwrap()
            .to(device)
            .unwrap()
    }

    fn grad_like(w: &Tensor, step: usize) -> Tensor {
        make(&grad_at(step, w.numel()), w.dims(), &w.device())
    }

    fn read(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu())
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec()
            .unwrap()
    }

    fn close(got: &[f32], want: &[f64], tol: f64) {
        for (a, b) in got.iter().zip(want) {
            assert!((f64::from(*a) - b).abs() <= tol, "{got:?} vs {want:?}");
        }
    }

    fn run<R: UpdateRule>(
        rule: R,
        lr: f64,
        values: &[f32],
        dims: &[usize],
        steps: usize,
    ) -> Vec<f32> {
        let optimizer = RuleOptimizer::new(rule).unwrap();
        let mut w = make(values, dims, &Device::cpu());
        let mut state = optimizer.init(&w).unwrap();
        let lr = lr_tensor(lr).unwrap();
        for step in 0..steps {
            let g = grad_like(&w, step);
            optimizer.update(&mut state, &mut w, &g, &lr, None).unwrap();
        }
        read(&w)
    }

    #[test]
    fn rules_follow_their_scalar_recurrences() {
        let w0 = [0.5f32, -0.3, 1.2];
        let n = w0.len();
        let g = |t: usize| -> Vec<f64> { grad_at(t, n).into_iter().map(f64::from).collect() };

        let rms = RmsPropConfig {
            alpha: 0.9,
            eps: 1e-8,
            momentum: 0.5,
            centered: true,
        };
        let got = run(rms, 0.05, &w0, &[n], 4);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let (mut sq, mut avg, mut buf) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for t in 0..4 {
            for i in 0..n {
                let gi = g(t)[i];
                sq[i] = 0.9 * sq[i] + 0.1 * gi * gi;
                avg[i] = 0.9 * avg[i] + 0.1 * gi;
                let d = (sq[i] - avg[i] * avg[i]).sqrt() + 1e-8;
                buf[i] = 0.5 * buf[i] + gi / d;
                w[i] -= 0.05 * buf[i];
            }
        }
        close(&got, &w, 1e-4);

        let ada = AdagradConfig {
            lr_decay: 0.2,
            eps: 1e-10,
            initial_accumulator: 0.3,
        };
        let got = run(ada, 0.1, &w0, &[n], 4);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let mut sum = vec![0.3; n];
        for t in 0..4 {
            let rate = 0.1 / (1.0 + t as f64 * 0.2);
            for i in 0..n {
                let gi = g(t)[i];
                sum[i] += gi * gi;
                w[i] -= rate * gi / (sum[i].sqrt() + 1e-10);
            }
        }
        close(&got, &w, 1e-5);

        let lion = LionConfig {
            beta1: 0.9,
            beta2: 0.99,
        };
        let got = run(lion, 0.01, &w0, &[n], 4);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let mut m = vec![0.0; n];
        for t in 0..4 {
            for i in 0..n {
                let gi = g(t)[i];
                let c: f64 = 0.9 * m[i] + 0.1 * gi;
                w[i] -= 0.01 * c.signum();
                m[i] = 0.99 * m[i] + 0.01 * gi;
            }
        }
        close(&got, &w, 1e-6);

        let w0 = [0.5f32, -0.3, 1.2, 0.1, 0.9, -0.7];
        let got = run(AdafactorConfig::default(), 0.02, &w0, &[2, 3], 3);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let (mut row, mut col) = (vec![0.0; 2], vec![0.0; 3]);
        for t in 0..3 {
            let g: Vec<f64> = grad_at(t, 6).into_iter().map(f64::from).collect();
            let beta = 1.0 - ((t + 1) as f64).powf(-0.8);
            let sq: Vec<f64> = g.iter().map(|x| x * x + 1e-30).collect();
            for r in 0..2 {
                let mean = (0..3).map(|c| sq[r * 3 + c]).sum::<f64>() / 3.0;
                row[r] = beta * row[r] + (1.0 - beta) * mean;
            }
            for c in 0..3 {
                let mean = (0..2).map(|r| sq[r * 3 + c]).sum::<f64>() / 2.0;
                col[c] = beta * col[c] + (1.0 - beta) * mean;
            }
            let row_mean = (row[0] + row[1]) / 2.0;
            let u: Vec<f64> = (0..6)
                .map(|k| g[k] / (row[k / 3] / row_mean).sqrt() / col[k % 3].sqrt())
                .collect();
            let rms = (u.iter().map(|x| x * x).sum::<f64>() / 6.0).sqrt();
            let divisor = rms.max(1.0);
            for k in 0..6 {
                w[k] -= 0.02 * u[k] / divisor;
            }
        }
        close(&got, &w, 1e-5);

        let row = RowAdagradConfig {
            initial_accumulator: 0.3,
            ..RowAdagradConfig::default()
        };
        let got = run(row, 0.1, &w0, &[2, 3], 4);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let mut sum = [0.3; 2];
        for t in 0..4 {
            let g: Vec<f64> = grad_at(t, 6).into_iter().map(f64::from).collect();
            for r in 0..2 {
                sum[r] += (0..3).map(|c| g[r * 3 + c].powi(2)).sum::<f64>() / 3.0;
                for c in 0..3 {
                    w[r * 3 + c] -= 0.1 * g[r * 3 + c] / (sum[r].sqrt() + 1e-10);
                }
            }
        }
        close(&got, &w, 1e-5);

        let muon = MuonConfig {
            adjust_lr: MuonLr::MatchRmsAdamW,
            ..MuonConfig::default()
        };
        let w0: Vec<f32> = (0..12).map(|i| (i as f32 * 0.9).cos()).collect();
        let got = run(muon, 0.02, &w0, &[4, 3], 3);
        let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
        let mut buf = [0.0; 12];
        let (a, b, c) = muon.ns_coefficients;
        for t in 0..3 {
            let g: Vec<f64> = grad_at(t, 12).into_iter().map(f64::from).collect();
            for k in 0..12 {
                buf[k] = 0.95 * buf[k] + 0.05 * g[k];
            }
            let u: Vec<f64> = (0..12).map(|k| 0.05 * g[k] + 0.95 * buf[k]).collect();
            let mut x = transpose(&u, 4, 3);
            let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-7);
            x.iter_mut().for_each(|v| *v /= norm);
            for _ in 0..5 {
                let gram = matmul(&x, &transpose(&x, 3, 4), 3, 4, 3);
                let sq = matmul(&gram, &gram, 3, 3, 3);
                let poly: Vec<f64> = (0..9).map(|k| b * gram[k] + c * sq[k]).collect();
                let px = matmul(&poly, &x, 3, 3, 4);
                x = (0..12).map(|k| a * x[k] + px[k]).collect();
            }
            let o = transpose(&x, 3, 4);
            let rate = 0.02 * 0.2 * 4f64.sqrt();
            for k in 0..12 {
                w[k] -= rate * o[k];
            }
        }
        close(&got, &w, 1e-4);
    }

    fn host_orthogonalize(u: &[f64], m: usize, n: usize, (a, b, c): (f64, f64, f64)) -> Vec<f64> {
        let tall = m > n;
        let (r, k) = if tall { (n, m) } else { (m, n) };
        let mut x = if tall { transpose(u, m, n) } else { u.to_vec() };
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-7);
        x.iter_mut().for_each(|v| *v /= norm);
        for _ in 0..5 {
            let gram = matmul(&x, &transpose(&x, r, k), r, k, r);
            let sq = matmul(&gram, &gram, r, r, r);
            let poly: Vec<f64> = (0..r * r).map(|i| b * gram[i] + c * sq[i]).collect();
            let px = matmul(&poly, &x, r, r, k);
            x = (0..r * k).map(|i| a * x[i] + px[i]).collect();
        }
        if tall { transpose(&x, n, m) } else { x }
    }

    #[test]
    fn normuon_matches_host_oracle_on_tall_and_wide_matrices() {
        let config = NorMuonConfig::default();
        for (m, n) in [(4, 3), (2, 5)] {
            let len = m * n;
            let w0: Vec<f32> = (0..len).map(|i| (i as f32 * 0.9).cos()).collect();
            let optimizer = NorMuon::new(config).unwrap();
            let mut got = make(&w0, &[m, n], &Device::cpu());
            let mut state = optimizer.init_with(&got, |_, _| Hyper::decay(0.1)).unwrap();
            let lr = lr_tensor(0.02).unwrap();
            let mut w: Vec<f64> = w0.iter().map(|&v| f64::from(v)).collect();
            let (mut buf, mut v) = (vec![0.0; len], vec![0.0; m]);
            for t in 0..3 {
                let g = grad_like(&got, t);
                optimizer
                    .update(&mut state, &mut got, &g, &lr, None)
                    .unwrap();
                let g: Vec<f64> = grad_at(t, len).into_iter().map(f64::from).collect();
                for k in 0..len {
                    buf[k] = 0.95 * buf[k] + 0.05 * g[k];
                }
                let d: Vec<f64> = (0..len).map(|k| 0.05 * g[k] + 0.95 * buf[k]).collect();
                let o = host_orthogonalize(&d, m, n, config.muon.ns_coefficients);
                for r in 0..m {
                    let mean = (0..n).map(|c| o[r * n + c].powi(2)).sum::<f64>() / n as f64;
                    v[r] = 0.95 * v[r] + 0.05 * mean;
                }
                let u: Vec<f64> = (0..len).map(|k| o[k] / (v[k / n].sqrt() + 1e-8)).collect();
                let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                let rate = 0.02 * 0.2 * (len as f64).sqrt() / norm;
                for k in 0..len {
                    w[k] = w[k] * (1.0 - 0.02 * 0.1) - rate * u[k];
                }
            }
            close(&read(&got), &w, 1e-4);
            assert_eq!(named_leaves(&state)["exp_avg_sq_row"].dims(), [m]);
        }
    }

    #[test]
    fn muon_rejects_vectors_and_row_adagrad_rounds_bf16_stochastically() {
        let cpu = Device::cpu();
        let lr = lr_tensor(1e-3).unwrap();
        let muon = Muon::new(MuonConfig::default()).unwrap();
        let mut w = make(&[1.0, 2.0], &[2], &cpu);
        let mut state = muon.init(&w).unwrap();
        let g = grad_like(&w, 0);
        assert!(matches!(
            muon.update(&mut state, &mut w, &g, &lr, None),
            Err(OptimError::ParamRank { .. })
        ));

        let n = 4096;
        let drift = |stochastic_rounding: bool| {
            let rule = RowAdagradConfig {
                stochastic_rounding,
                seed: 9,
                ..RowAdagradConfig::default()
            };
            let optimizer = RowAdagrad::new(rule).unwrap();
            let mut w = Tensor::ones(&[n, 1], DType::BF16, &cpu).unwrap();
            let mut state = optimizer.init(&w).unwrap();
            let g = Tensor::ones(&[n, 1], DType::BF16, &cpu).unwrap();
            optimizer.update(&mut state, &mut w, &g, &lr, None).unwrap();
            let after = read(&w);
            1.0 - after.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64
        };
        assert_eq!(drift(false), 0.0);
        assert!((drift(true) - 1e-3).abs() < 2e-4, "{}", drift(true));
    }

    #[test]
    fn state_is_named_and_resumes_identically() {
        let cpu = Device::cpu();
        let lr = lr_tensor(0.02).unwrap();
        let w0 = [0.5f32, -0.3, 1.2, 0.1, 0.9, -0.7];
        let factor = Adafactor::new(AdafactorConfig::default()).unwrap();
        let mut a = BTreeMap::from([("w".to_string(), make(&w0, &[2, 3], &cpu))]);
        let mut a_state = factor.init(&a).unwrap();
        for step in 0..2 {
            let g = tree::map(&a, |w| -> OptimResult<Tensor> { Ok(grad_like(w, step)) }).unwrap();
            factor.update(&mut a_state, &mut a, &g, &lr, None).unwrap();
        }
        let state = named_leaves(&a_state);
        assert_eq!(
            state.keys().collect::<Vec<_>>(),
            ["exp_avg_sq_col.w", "exp_avg_sq_row.w", "step"]
        );
        assert_eq!(state["exp_avg_sq_row.w"].dims(), [2]);
        assert_eq!(state["exp_avg_sq_col.w"].dims(), [3]);

        let mut b = tree::map(&a, |w| -> OptimResult<Tensor> { Ok(w.copy()?) }).unwrap();
        let fresh = factor.init(&b).unwrap();
        let leaves = tree::names(&fresh)
            .iter()
            .map(|name| state[name].copy().unwrap())
            .collect();
        let mut b_state = tree::from_leaves(&fresh, leaves).unwrap();
        let g = tree::map(&a, |w| -> OptimResult<Tensor> { Ok(grad_like(w, 2)) }).unwrap();
        factor.update(&mut a_state, &mut a, &g, &lr, None).unwrap();
        factor.update(&mut b_state, &mut b, &g, &lr, None).unwrap();
        assert_eq!(read(&a["w"]), read(&b["w"]));
        assert!(
            RmsProp::new(RmsPropConfig {
                alpha: 1.0,
                ..RmsPropConfig::default()
            })
            .is_err()
        );
    }

    /// Each rule's fused kernel (where it has one), its composed update on the device with
    /// rate and step moved there, and its composed update on the host agree.
    #[test]
    fn fused_composed_and_host_updates_agree() {
        let Some(gpu) = gpu_device() else { return };
        let values: Vec<f32> = (0..24).map(|i| (i as f32 * 0.37).sin()).collect();
        fn check<R: UpdateRule>(rule: R, decay: f64, gpu: &Device, values: &[f32], dims: &[usize]) {
            let optimizer = RuleOptimizer::new(rule).unwrap();
            let mut results = Vec::new();
            for (device, on_device) in [
                (gpu.clone(), false),
                (gpu.clone(), true),
                (Device::cpu(), false),
            ] {
                let mut w = make(values, dims, &device);
                let mut state = optimizer.init_with(&w, |_, _| Hyper::decay(decay)).unwrap();
                let mut lr = lr_tensor(1e-2).unwrap();
                if on_device {
                    lr = lr.to(&device).unwrap();
                    state.step = state.step.to(&device).unwrap();
                }
                for step in 0..5 {
                    let g = grad_like(&w, step);
                    optimizer.update(&mut state, &mut w, &g, &lr, None).unwrap();
                }
                results.push(read(&w));
            }
            for other in &results[1..] {
                for (a, b) in other.iter().zip(&results[0]) {
                    assert!((a - b).abs() < 1e-4, "{a} vs {b}");
                }
            }
        }
        for decay in [0.0, 0.05] {
            let rms = RmsPropConfig {
                momentum: 0.5,
                centered: true,
                ..RmsPropConfig::default()
            };
            check(rms, decay, &gpu, &values, &[4, 6]);
            check(RmsPropConfig::default(), decay, &gpu, &values, &[4, 6]);
            let ada = AdagradConfig {
                lr_decay: 0.1,
                initial_accumulator: 0.2,
                ..AdagradConfig::default()
            };
            check(ada, decay, &gpu, &values, &[4, 6]);
            check(LionConfig::default(), decay, &gpu, &values, &[4, 6]);
            check(AdafactorConfig::default(), decay, &gpu, &values, &[4, 6]);
            check(AdafactorConfig::default(), decay, &gpu, &values, &[24]);
            let plain = MuonConfig {
                nesterov: false,
                ..MuonConfig::default()
            };
            check(plain, decay, &gpu, &values, &[4, 6]);
            check(RowAdagradConfig::default(), decay, &gpu, &values, &[4, 6]);
            check(MuonConfig::default(), decay, &gpu, &values, &[4, 6]);
            check(NorMuonConfig::default(), decay, &gpu, &values, &[4, 6]);
        }
    }

    #[test]
    fn host_in_place_step_matches_composed_ops_bit_for_bit() {
        fn check<R: UpdateRule>(rule: R, dtype: DType) {
            let optimizer = RuleOptimizer::new(rule).unwrap();
            let cpu = Device::cpu();
            let sizes = [70_000usize, 1, 300];
            let lr = lr_tensor(1e-2).unwrap();
            let hyper = |name: &str, _: &Tensor| Hyper {
                lr_scale: if name == "1" { 0.7 } else { 1.0 },
                ..Hyper::decay(0.1)
            };
            let run = |composed: bool| {
                let mut params: Vec<Tensor> = sizes
                    .iter()
                    .map(|&n| {
                        let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
                        make(&w, &[n], &cpu).to_dtype(dtype).unwrap()
                    })
                    .collect();
                let mut state = optimizer.init_with(&params, hyper).unwrap();
                for step in 0..4 {
                    let grads: Vec<Tensor> = params
                        .iter()
                        .map(|w| grad_like(w, step).to_dtype(dtype).unwrap())
                        .collect();
                    let held = composed.then(|| params.clone());
                    let before = params[0].storage_key();
                    optimizer
                        .update(&mut state, &mut params, &grads, &lr, None)
                        .unwrap();
                    assert_eq!(params[0].storage_key() == before, !composed);
                    drop(held);
                }
                let mut out: Vec<Vec<f32>> = params.iter().map(read).collect();
                out.extend(named_leaves(&state).values().map(read));
                out.into_iter()
                    .flatten()
                    .map(f32::to_bits)
                    .collect::<Vec<u32>>()
            };
            assert!(run(false) == run(true), "{dtype:?}");
        }
        for dtype in [DType::F32, DType::BF16] {
            check(RmsPropConfig::default(), dtype);
            let rms = RmsPropConfig {
                momentum: 0.5,
                centered: true,
                ..RmsPropConfig::default()
            };
            check(rms, dtype);
            let ada = AdagradConfig {
                lr_decay: 0.1,
                initial_accumulator: 0.2,
                ..AdagradConfig::default()
            };
            check(ada, dtype);
            check(LionConfig::default(), dtype);
        }
    }

    #[test]
    fn traced_flag_skips_the_step() {
        let cpu = Device::cpu();
        let optimizer = Adagrad::new(AdagradConfig::default()).unwrap();
        let w = make(&[1.0, 2.0], &[2], &cpu);
        let state = optimizer.init(&w).unwrap();
        type Args = ((Tensor, RuleState), (Tensor, Tensor, Tensor));
        let step = move |((w, state), (g, lr, flag)): &Args| -> OptimResult<(Tensor, RuleState)> {
            let (mut w, mut state) = (w.clone(), state.clone());
            optimizer.update(&mut state, &mut w, g, lr, Some(flag))?;
            Ok((w, state))
        };
        let compiled = jit(step);
        let g = make(&[0.5, -1.0], &[2], &cpu);
        let lr = lr_tensor(0.1).unwrap();
        let mut current = (w, state);
        for (flag, want) in [(1.0f32, [1.0, 2.0]), (0.0, [0.9, 2.1]), (1.0, [0.9, 2.1])] {
            let args = (current, (g.clone(), lr.clone(), make(&[flag], &[1], &cpu)));
            current = compiled.call(&args).unwrap();
            close(&read(&current.0), &want, 1e-6);
        }
        assert_eq!(read(current.1.step()), [1.0]);
    }
}
