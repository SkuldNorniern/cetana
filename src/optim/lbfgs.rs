use std::hash::Hasher;

use numina::DType;

use super::Optimizer;
use super::error::{OptimError, OptimResult, require};
use super::hyper::{Hyper, feed_hyper};
use super::state::{
    Params, check_scalar, guard, key, leaves_of, next_leaf, next_step, scalar_on, zero_step,
};
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeError, from_leaves};

/// Smallest `y . s` of a gradient change and step that enters the history.
const CURVATURE: f64 = 1e-10;

/// Hyperparameters for [`Lbfgs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbfgsConfig {
    /// Pairs of steps and gradient changes kept, each two `f32` copies of the parameters.
    pub history: usize,
    /// Updates one [`Lbfgs::step`] makes.
    pub max_iter: usize,
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        LbfgsConfig {
            history: 10,
            max_iter: 20,
        }
    }
}

/// Limited-memory BFGS over all trained parameters as one `f32` vector, stepping by the
/// given rate along the two-loop direction without a line search. As in PyTorch, the first
/// step is shortened to `min(1, 1 / |g|_1)` of the rate and a pair without positive
/// curvature is left out. Weight decay from [`Hyper`] is added to the gradient. The whole
/// update is tensor ops with no read-back, so there are no tolerance stops.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lbfgs {
    config: LbfgsConfig,
}

/// [`Lbfgs`] state, leaves named `s.<i>`, `y.<i>` and `rho.<i>` from the newest pair,
/// then `gamma`, `prev_grad`, `prev_step` and `step`.
#[derive(Debug, Clone)]
pub struct LbfgsState {
    s: Vec<Tensor>,
    y: Vec<Tensor>,
    rho: Vec<Tensor>,
    gamma: Tensor,
    prev_grad: Tensor,
    prev_step: Tensor,
    step: Tensor,
    hyper: Vec<Hyper>,
}

impl LbfgsState {
    /// Updates applied so far as one `f32`.
    pub fn step(&self) -> &Tensor {
        &self.step
    }

    /// How each parameter trains.
    pub fn hyper(&self) -> &[Hyper] {
        &self.hyper
    }
}

impl Tree for LbfgsState {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        for slots in [&self.s, &self.y, &self.rho] {
            out.extend_from_slice(slots);
        }
        out.extend(
            [&self.gamma, &self.prev_grad, &self.prev_step, &self.step]
                .into_iter()
                .cloned(),
        );
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> Result<LbfgsState, TreeError> {
        let mut many = |n: usize| {
            (0..n)
                .map(|_| next_leaf(leaves))
                .collect::<Result<Vec<_>, _>>()
        };
        let n = self.s.len();
        Ok(LbfgsState {
            s: many(n)?,
            y: many(n)?,
            rho: many(n)?,
            gamma: next_leaf(leaves)?,
            prev_grad: next_leaf(leaves)?,
            prev_step: next_leaf(leaves)?,
            step: next_leaf(leaves)?,
            hyper: self.hyper.clone(),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for kind in ["s", "y", "rho"] {
            out.extend((0..self.s.len()).map(|i| key(prefix, kind, &i.to_string())));
        }
        for name in ["gamma", "prev_grad", "prev_step", "step"] {
            out.push(key(prefix, name, ""));
        }
    }

    fn statics(&self, state: &mut dyn Hasher) {
        feed_hyper(&[], &self.hyper, state);
    }
}

fn dot(a: &Tensor, b: &Tensor) -> OptimResult<Tensor> {
    Ok(a.mul(b)?.sum_all()?)
}

fn flat(parts: &[Tensor], device: &Device) -> OptimResult<Tensor> {
    if parts.is_empty() {
        return Ok(Tensor::zeros(&[0], DType::F32, device)?);
    }
    Ok(Tensor::cat(parts, 0)?)
}

impl Lbfgs {
    /// Validates the configuration.
    pub fn new(config: LbfgsConfig) -> OptimResult<Lbfgs> {
        require(config.history > 0, "history", config.history as f64)?;
        require(config.max_iter > 0, "max_iter", config.max_iter as f64)?;
        Ok(Lbfgs { config })
    }

    pub fn config(&self) -> &LbfgsConfig {
        &self.config
    }

    /// [`LbfgsConfig::max_iter`] updates at the rate `lr`, each from the loss and gradients
    /// `evaluate` gives at the current parameters. Returns the loss before the first.
    pub fn step<P: Tree, E: From<OptimError>>(
        &self,
        state: &mut LbfgsState,
        params: &mut P,
        lr: &Tensor,
        mut evaluate: impl FnMut(&P) -> Result<(Tensor, P), E>,
    ) -> Result<Tensor, E> {
        let (first, grads) = evaluate(params)?;
        self.update(state, params, &grads, lr)?;
        for _ in 1..self.config.max_iter {
            let (_, grads) = evaluate(params)?;
            self.update(state, params, &grads, lr)?;
        }
        Ok(first)
    }

    fn run<P: Tree>(
        &self,
        state: &mut LbfgsState,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        flag: Option<&Tensor>,
    ) -> OptimResult<()> {
        check_scalar("lr", lr)?;
        if let Some(found) = flag {
            check_scalar("found_inf", found)?;
        }
        let (ws, gs) = leaves_of(params, grads, state.hyper.len())?;
        let device = state.prev_grad.device();
        let trained: Vec<usize> = (0..ws.len()).filter(|&i| !state.hyper[i].frozen).collect();
        let mut parts = Vec::with_capacity(trained.len());
        for &i in &trained {
            let mut g = gs[i].to_dtype(DType::F32)?;
            let decay = state.hyper[i].weight_decay;
            if decay != 0.0 {
                g = g.add(&ws[i].to_dtype(DType::F32)?.mul_scalar(decay)?)?;
            }
            parts.push(g.reshape(&[g.numel()])?);
        }
        let g = flat(&parts, &device)?;

        let y = g.sub(&state.prev_grad)?;
        let s = state.prev_step.clone();
        let ys = dot(&y, &s)?;
        let limit = Tensor::full(&[], CURVATURE, DType::F32, &device)?;
        let keep = ys.gt(&limit)?;
        let push = |old: &[Tensor], new: Tensor| -> OptimResult<Vec<Tensor>> {
            let mut newer = new;
            old.iter()
                .map(|slot| {
                    let next = keep.select(&newer, slot)?;
                    newer = slot.clone();
                    Ok(next)
                })
                .collect()
        };
        let one = Tensor::full(&[], 1.0, DType::F32, &device)?;
        let new_rho = one.div(&ys)?;
        let new_s = push(&state.s, s)?;
        let new_rho = push(&state.rho, new_rho)?;
        let gamma = keep.select(&ys.div(&dot(&y, &y)?)?, &state.gamma)?;
        let new_y = push(&state.y, y)?;

        let mut q = g.neg()?;
        let mut alphas = Vec::with_capacity(new_s.len());
        for ((s, y), rho) in new_s.iter().zip(&new_y).zip(&new_rho) {
            let alpha = rho.mul(&dot(s, &q)?)?;
            q = q.sub(&y.mul(&alpha)?)?;
            alphas.push(alpha);
        }
        q = q.mul(&gamma)?;
        for (((s, y), rho), alpha) in new_s.iter().zip(&new_y).zip(&new_rho).zip(&alphas).rev() {
            let beta = rho.mul(&dot(y, &q)?)?;
            q = q.add(&s.mul(&alpha.sub(&beta)?)?)?;
        }

        let lr = scalar_on(lr, &device)?;
        let zero = Tensor::zeros(&[], DType::F32, &device)?;
        let started = scalar_on(&state.step, &device)?.gt(&zero)?;
        let shortened = one.div(&g.abs()?.sum_all()?)?.minimum(&one)?;
        let rate = started.select(&one, &shortened)?.mul(&lr)?;

        let mut next_ws = ws.clone();
        let mut deltas = Vec::with_capacity(trained.len());
        let mut at = 0;
        for &i in &trained {
            let (w, n) = (&ws[i], ws[i].numel());
            let scale = state.hyper[i].lr_scale;
            let delta = q.narrow(0, at, n)?.mul(&rate.mul_scalar(scale)?)?;
            at += n;
            let w32 = w.to_dtype(DType::F32)?;
            let next = guard(flag, &w32, w32.add(&delta.reshape(w.dims())?)?)?;
            next_ws[i] = next.to_dtype(w.dtype())?;
            deltas.push(delta);
        }
        let prev_step = flat(&deltas, &device)?;
        let hold = |old: &[Tensor], new: Vec<Tensor>| -> OptimResult<Vec<Tensor>> {
            old.iter()
                .zip(new)
                .map(|(old, new)| guard(flag, old, new))
                .collect()
        };
        *params = from_leaves(params, next_ws)?;
        state.s = hold(&state.s, new_s)?;
        state.y = hold(&state.y, new_y)?;
        state.rho = hold(&state.rho, new_rho)?;
        state.gamma = guard(flag, &state.gamma, gamma)?;
        state.prev_grad = guard(flag, &state.prev_grad, g)?;
        state.prev_step = guard(flag, &state.prev_step, prev_step)?;
        state.step = next_step(&state.step, flag)?;
        Ok(())
    }
}

impl Optimizer for Lbfgs {
    type State = LbfgsState;

    fn init<P: Tree>(&self, params: &P) -> OptimResult<LbfgsState> {
        self.init_with(params, |_, _| Hyper::default())
    }

    fn init_with<P: Tree>(
        &self,
        params: &P,
        hyper: impl Fn(&str, &Tensor) -> Hyper,
    ) -> OptimResult<LbfgsState> {
        let Params { leaves, hyper, .. } = Params::of(params, hyper)?;
        let trained = || leaves.iter().zip(&hyper).filter(|(_, h)| !h.frozen);
        let n = trained().map(|(w, _)| w.numel()).sum();
        let device = trained()
            .next()
            .map_or_else(Device::cpu, |(w, _)| w.device());
        let vector = || Tensor::zeros(&[n], DType::F32, &device);
        let scalar = |value| Tensor::full(&[], value, DType::F32, &device);
        let history = 0..self.config.history;
        Ok(LbfgsState {
            s: history
                .clone()
                .map(|_| vector())
                .collect::<Result<_, _>>()?,
            y: history
                .clone()
                .map(|_| vector())
                .collect::<Result<_, _>>()?,
            rho: history.map(|_| scalar(0.0)).collect::<Result<_, _>>()?,
            gamma: scalar(1.0)?,
            prev_grad: vector()?,
            prev_step: vector()?,
            step: zero_step()?,
            hyper,
        })
    }

    fn update<P: Tree>(
        &self,
        state: &mut LbfgsState,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
    ) -> OptimResult<()> {
        self.run(state, params, grads, lr, None)
    }

    fn update_unless_inf<P: Tree>(
        &self,
        state: &mut LbfgsState,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        found_inf: &Tensor,
    ) -> OptimResult<()> {
        self.run(state, params, grads, lr, Some(found_inf))
    }
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;

    use super::*;
    use crate::nn::gpu_device;
    use crate::optim::lr_tensor;
    use crate::trace::jit;
    use crate::tree::{self, names};

    const A: [[f64; 3]; 3] = [[3.0, 0.5, 0.0], [0.5, 2.0, 0.3], [0.0, 0.3, 1.0]];
    const B: [f64; 3] = [1.0, -2.0, 0.5];

    fn gradient(x: &[f64; 3]) -> [f64; 3] {
        from_fn(|i| (0..3).map(|j| A[i][j] * x[j]).sum::<f64>() - B[i])
    }

    fn inner(a: &[f64; 3], b: &[f64; 3]) -> f64 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    /// Dense inverse-Hessian BFGS rebuilt from the last `history` pairs at every step.
    fn reference(history: usize, steps: usize, lr: f64) -> Vec<[f64; 3]> {
        let mut x = [0.0; 3];
        let mut pairs: Vec<([f64; 3], [f64; 3])> = Vec::new();
        let mut last: Option<([f64; 3], [f64; 3])> = None;
        let mut path = Vec::new();
        for k in 0..steps {
            let g = gradient(&x);
            if let Some((px, pg)) = last {
                let s = from_fn(|i| x[i] - px[i]);
                let y = from_fn(|i| g[i] - pg[i]);
                if inner(&y, &s) > CURVATURE {
                    pairs.push((s, y));
                }
            }
            let gamma = pairs.last().map_or(1.0, |(s, y)| inner(y, s) / inner(y, y));
            let mut h: [[f64; 3]; 3] =
                from_fn(|i| from_fn(|j| f64::from(u8::from(i == j)) * gamma));
            for (s, y) in &pairs[pairs.len().saturating_sub(history)..] {
                let rho = 1.0 / inner(y, s);
                let v: [[f64; 3]; 3] =
                    from_fn(|i| from_fn(|j| f64::from(u8::from(i == j)) - rho * y[i] * s[j]));
                let hv: [[f64; 3]; 3] =
                    from_fn(|i| from_fn(|j| (0..3).map(|k| h[i][k] * v[k][j]).sum()));
                h = from_fn(|i| {
                    from_fn(|j| (0..3).map(|k| v[k][i] * hv[k][j]).sum::<f64>() + rho * s[i] * s[j])
                });
            }
            let t = if k == 0 {
                lr * (1.0 / g.iter().map(|v| v.abs()).sum::<f64>()).min(1.0)
            } else {
                lr
            };
            last = Some((x, g));
            x = from_fn(|i| x[i] - t * inner(&h[i], &g));
            path.push(x);
        }
        path
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap()
    }

    type Split = (Tensor, Tensor);

    fn split_gradient(p: &Split) -> Split {
        let (a, b) = (host(&p.0), host(&p.1));
        let g = gradient(&[f64::from(a[0]), f64::from(a[1]), f64::from(b[0])]);
        let on = |v: &[f64]| {
            let v: Vec<f32> = v.iter().map(|&v| v as f32).collect();
            Tensor::from_slice(&v, &[v.len()], &Device::cpu())
                .unwrap()
                .to(&p.0.device())
                .unwrap()
        };
        (on(&g[..2]), on(&g[2..]))
    }

    fn zeros(device: &Device) -> Split {
        let make = |n| Tensor::zeros(&[n], DType::F32, device).unwrap();
        (make(2), make(1))
    }

    #[test]
    fn steps_follow_dense_bfgs_on_quadratic() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        for device in devices {
            for history in [2, 8] {
                let lbfgs = Lbfgs::new(LbfgsConfig {
                    history,
                    max_iter: 1,
                })
                .unwrap();
                let mut params = zeros(&device);
                let mut state = lbfgs.init(&params).unwrap();
                let lr = lr_tensor(0.5).unwrap();
                for want in reference(history, 7, 0.5) {
                    let grads = split_gradient(&params);
                    lbfgs.update(&mut state, &mut params, &grads, &lr).unwrap();
                    let got = [host(&params.0), host(&params.1)].concat();
                    for (g, w) in got.iter().zip(want) {
                        assert!(
                            (f64::from(*g) - w).abs() < 2e-4,
                            "{device:?} {history}: {got:?} {want:?}"
                        );
                    }
                }
                assert_eq!(host(state.step()), [7.0]);
            }
        }
    }

    #[test]
    fn closure_step_converges_skips_overflow_and_freezes() {
        let lbfgs = Lbfgs::new(LbfgsConfig::default()).unwrap();
        let cpu = Device::cpu();
        let mut params = zeros(&cpu);
        let mut state = lbfgs.init(&params).unwrap();
        let lr = lr_tensor(1.0).unwrap();
        let first = lbfgs
            .step(&mut state, &mut params, &lr, |p| {
                let loss = Tensor::full(&[1], f64::from(host(&p.0)[0]), DType::F32, &cpu)?;
                OptimResult::Ok((loss, split_gradient(p)))
            })
            .unwrap();
        assert_eq!(host(&first), [0.0]);
        let left = split_gradient(&params);
        assert!(
            host(&left.0)
                .iter()
                .chain(&host(&left.1))
                .all(|g| g.abs() < 1e-4)
        );
        assert_eq!(names(&state).len(), tree::leaf_count(&state));

        let before = host(&params.0);
        let found = Tensor::ones(&[1], DType::F32, &cpu).unwrap();
        let grads = zeros(&cpu);
        lbfgs
            .update_unless_inf(&mut state, &mut params, &grads, &lr, &found)
            .unwrap();
        assert_eq!(host(&params.0), before);
        assert_eq!(host(state.step()), [20.0]);

        let mut params = zeros(&cpu);
        let mut state = lbfgs
            .init_with(&params, |name, _| match name {
                "1" => Hyper::frozen(),
                _ => Hyper::default(),
            })
            .unwrap();
        let grads = split_gradient(&params);
        lbfgs.update(&mut state, &mut params, &grads, &lr).unwrap();
        assert_eq!(host(&params.1), [0.0]);
        assert_ne!(host(&params.0), [0.0, 0.0]);
    }

    #[test]
    fn jit_replays_the_update() {
        let lbfgs = Lbfgs::new(LbfgsConfig {
            history: 3,
            max_iter: 1,
        })
        .unwrap();
        type Args = (Split, LbfgsState, Split, Tensor);
        let compiled = jit(move |(params, state, grads, lr): &Args| {
            let (mut params, mut state) = (params.clone(), state.clone());
            lbfgs.update(&mut state, &mut params, grads, lr)?;
            OptimResult::Ok((params, state))
        });
        let mut params = zeros(&Device::cpu());
        let mut state = lbfgs.init(&params).unwrap();
        let lr = lr_tensor(0.5).unwrap();
        for want in reference(3, 5, 0.5) {
            let grads = split_gradient(&params);
            (params, state) = compiled.call(&(params, state, grads, lr.clone())).unwrap();
            let got = [host(&params.0), host(&params.1)].concat();
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(g, w)| (f64::from(*g) - w).abs() < 2e-4)
            );
        }
        assert_eq!(compiled.compiles(), 1);
    }
}
