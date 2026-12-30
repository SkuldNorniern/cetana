//! Optimizers as pure updates over trees of tensors.
//!
//! An optimizer is a validated config. [`Optimizer::init`] builds its state for a
//! parameter tree, and [`Optimizer::update`] takes the state, the parameters and a
//! gradient tree of the same shape, such as one from
//! [`value_and_grad`](crate::trace::value_and_grad), with the learning rate as a
//! one-element tensor. The state is itself a [`Tree`] named like a state dict
//! (`exp_avg.<param>`, `step`, ...), so [`named_leaves`](crate::tree::named_leaves) saves
//! it and [`from_leaves`](crate::tree::from_leaves) on a fresh `init` restores it.
//!
//! Outside a trace, with parameters on a device and the learning rate and step count in
//! host memory, an update runs fused kernels that write the parameters and state in
//! place. Host parameters of [`Adam`], [`Sgd`], [`RmsProp`], [`Adagrad`] and [`Lion`]
//! step in place on the host the same way, with the arithmetic of the composed update. A
//! leaf whose storage something else also holds, such as a clone, takes the composed
//! update instead, so the clone keeps its values. Otherwise (inside
//! [`jit`](crate::trace::jit) or a gradient, or a learning rate on a device) it is
//! composed of tensor ops that a trace records, and the changed leaves are replaced in the
//! trees.
//!
//! A table trained from a row-list gradient ([`RowGrad`], built
//! from the gathered rows' gradient) has its own state from `init(&table)` and steps with
//! [`RuleOptimizer::update_rows`], in place and eagerly; only rules with a row step, such
//! as [`RowAdagrad`], accept it.

use numina::DType;

use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::Tree;

mod adafactor;
mod adagrad;
mod adam;
mod clip;
mod ema;
mod error;
mod host;
mod hyper;
mod lbfgs;
mod lion;
mod muon;
mod normuon;
mod rmsprop;
mod row_adagrad;
mod row_grad;
mod rule;
mod scaler;
mod schedule;
mod sgd;
mod state;

pub use adafactor::{Adafactor, AdafactorConfig};
pub use adagrad::{Adagrad, AdagradConfig};
pub use adam::{Adam, AdamConfig, AdamState};
pub(crate) use clip::{CLIP_EPS, clip_scale, joint_sum_of_squares, scale_all};
pub use clip::{clip_grad_norm, clip_grad_norm_with_rows, clip_grad_value, clip_row_grad_value};
pub use ema::{Ema, EmaState, Swa};
pub use error::{OptimError, OptimResult};
pub use hyper::Hyper;
pub use lbfgs::{Lbfgs, LbfgsConfig, LbfgsState};
pub use lion::{Lion, LionConfig};
pub use muon::{Muon, MuonConfig, MuonLr};
pub use normuon::{NorMuon, NorMuonConfig};
pub use rmsprop::{RmsProp, RmsPropConfig};
pub use row_adagrad::{RowAdagrad, RowAdagradConfig};
pub use row_grad::RowGrad;
pub use rule::{HostRule, HostStep, RuleOptimizer, RuleState, StepHyper, UpdateRule};
pub use scaler::{GradScaler, ScalerConfig, ScalerState};
pub use schedule::{
    Constant, Cosine, CosineWarmRestarts, LinearWarmup, LrSchedule, OneCycle, Polynomial, StepDecay,
};
pub use sgd::{Sgd, SgdConfig, SgdState};

/// A learning rate as the one-element `f32` host tensor [`Optimizer::update`] takes.
pub fn lr_tensor(lr: f64) -> OptimResult<Tensor> {
    Ok(Tensor::full(&[1], lr, DType::F32, &Device::cpu())?)
}

/// Updates a parameter tree from a gradient tree of the same shape.
///
/// State is kept in `f32` on each parameter's device and parameters are updated in their
/// own dtype, so bf16 and f16 parameters round after every step unless the optimizer keeps
/// master weights, an `f32` copy to accumulate in.
pub trait Optimizer {
    type State: Tree;

    /// State for `params`, every leaf trained with the config's hyperparameters. The step
    /// count is a one-element `f32` in host memory.
    fn init<P: Tree>(&self, params: &P) -> OptimResult<Self::State>;

    /// Like [`init`](Optimizer::init) with each leaf trained as `hyper(name, leaf)` says,
    /// `name` as from [`names`](crate::tree::names).
    fn init_with<P: Tree>(
        &self,
        params: &P,
        hyper: impl Fn(&str, &Tensor) -> Hyper,
    ) -> OptimResult<Self::State>;

    /// One step of `params` and `state` from `grads` at the one-element `f32` rate `lr`.
    ///
    /// With `found_inf`, a one-element `f32` as from [`GradScaler::unscale`], the step
    /// changes nothing when it is not zero. Adam still counts the step and keeps bias
    /// correction on the applied ones, reading the flag on the device. The others read a
    /// device flag on the host outside a trace, as their fused kernels take no flag;
    /// composed, every optimizer selects on the device.
    fn update<P: Tree>(
        &self,
        state: &mut Self::State,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        found_inf: Option<&Tensor>,
    ) -> OptimResult<()>;
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::nn::gpu_device;
    use crate::optim::RowGrad;
    use crate::tensor::Tensor;
    use crate::trace::check::rand;
    use crate::trace::{jit, value_and_grad};
    use crate::tree;

    type Mlp = (Tensor, Tensor, Tensor, Tensor);

    fn init(device: &Device) -> Mlp {
        let scaled = |dims: &[usize], seed: u64, scale: f64| {
            rand(dims, seed, device).mul_scalar(scale).unwrap()
        };
        (
            scaled(&[2, 16], 3, 0.7),
            scaled(&[16], 4, 0.7),
            scaled(&[16, 1], 5, 0.25),
            scaled(&[1], 6, 0.25),
        )
    }

    fn loss(p: &Mlp, data: &(Tensor, Tensor)) -> OptimResult<Tensor> {
        let (x, y) = data;
        let hidden = x.matmul(&p.0)?.add(&p.1)?.tanh()?;
        let out = hidden.matmul(&p.2)?.add(&p.3)?.sigmoid()?;
        let diff = out.sub(y)?;
        Ok(diff.mul(&diff)?.mean_all()?)
    }

    fn train_xor(device: &Device) -> (f64, f64) {
        let cpu = Device::cpu();
        let x = Tensor::from_vec(
            vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            &[4, 2],
            &cpu,
        )
        .unwrap()
        .to(device)
        .unwrap();
        let y = Tensor::from_vec(vec![0.0f32, 1.0, 1.0, 0.0], &[4, 1], &cpu)
            .unwrap()
            .to(device)
            .unwrap();
        let data = (x, y);
        let mut params = init(device);
        let adam = Adam::new(AdamConfig::default()).unwrap();
        let mut state = adam.init(&params).unwrap();
        let schedule = Cosine {
            base: 0.05,
            min: 0.001,
            warmup_steps: 10,
            total_steps: 300,
        };
        let step = value_and_grad(loss);
        let first = loss(&params, &data).unwrap().item::<f32>().unwrap();
        for k in 0..300 {
            let (_, grads) = step(&params, &data).unwrap();
            let (grads, _) = clip_grad_norm(&grads, 5.0).unwrap();
            let lr = schedule.lr_tensor(k).unwrap();
            adam.update(&mut state, &mut params, &grads, &lr, None)
                .unwrap();
        }
        let last = loss(&params, &data).unwrap().item::<f32>().unwrap();
        println!("xor on {device:?}: loss {first:.4} -> {last:.5}");
        (f64::from(first), f64::from(last))
    }

    #[test]
    fn mlp_learns_xor_on_cpu() {
        let (first, last) = train_xor(&Device::cpu());
        assert!(last < 0.01 && last < first);
    }

    #[test]
    fn mlp_learns_xor_on_gpu() {
        let Some(gpu) = gpu_device() else { return };
        let (first, last) = train_xor(&gpu);
        assert!(last < 0.01 && last < first);
    }

    #[test]
    fn jit_replays_the_composed_update() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        for device in devices {
            let config = AdamConfig {
                weight_decay: 0.1,
                decoupled_weight_decay: true,
                ..AdamConfig::default()
            };
            let adam = Adam::new(config).unwrap();
            type Args = (Mlp, AdamState, Mlp, (Tensor, Tensor));
            let step = move |(params, state, grads, (lr, found)): &Args| {
                let (mut params, mut state) = (params.clone(), state.clone());
                adam.update(&mut state, &mut params, grads, lr, Some(found))?;
                OptimResult::Ok((params, state))
            };
            let compiled = jit(step);
            let mut params = init(&device);
            let on_device = |t: &Tensor| -> OptimResult<Tensor> { Ok(t.to(&device)?) };
            let mut state = tree::map(&adam.init(&params).unwrap(), on_device).unwrap();
            let copy = |t: &Tensor| -> OptimResult<Tensor> { Ok(t.copy()?) };
            let mut eager = (
                tree::map(&params, copy).unwrap(),
                tree::map(&state, copy).unwrap(),
            );
            for k in 0..3 {
                let grads = tree::map(&params, |t| -> OptimResult<Tensor> {
                    Ok(t.mul_scalar(0.5)?.add_scalar(k as f64 * 0.1)?)
                })
                .unwrap();
                let lr = lr_tensor(0.01 * (k + 1) as f64)
                    .unwrap()
                    .to(&device)
                    .unwrap();
                let found = Tensor::full(&[1], f64::from(k == 1), DType::F32, &device).unwrap();
                (params, state) = compiled
                    .call(&(params, state, grads.clone(), (lr.clone(), found.clone())))
                    .unwrap();
                let (mut p, mut s) = eager;
                adam.update(&mut s, &mut p, &grads, &lr, Some(&found))
                    .unwrap();
                eager = (p, s);
            }
            let (got, want) = (tree::leaves(&params), tree::leaves(&eager.0));
            for (g, w) in got.iter().zip(&want) {
                let (g, w) = (host(g), host(w));
                for (a, b) in g.iter().zip(&w) {
                    assert!((a - b).abs() <= 1e-5, "{device:?} {a} vs {b}");
                }
            }
            assert_eq!(host(state.step()), [3.0]);
            assert_eq!(host(state.skipped()), [1.0]);
            assert_eq!(compiled.compiles(), 1);
        }
    }

    fn keeps_clones<O: Optimizer>(optimizer: &O, device: &Device)
    where
        O::State: Clone,
    {
        let mut params = init(device);
        let grads = tree::map(&params, |t| -> OptimResult<Tensor> {
            Ok(t.mul_scalar(0.5)?)
        })
        .unwrap();
        let mut state = optimizer.init(&params).unwrap();
        let lr = lr_tensor(0.1).unwrap();
        optimizer
            .update(&mut state, &mut params, &grads, &lr, None)
            .unwrap();
        let keys: Vec<usize> = tree::leaves(&params)
            .iter()
            .map(|t| t.storage_key())
            .collect();
        optimizer
            .update(&mut state, &mut params, &grads, &lr, None)
            .unwrap();
        let after: Vec<usize> = tree::leaves(&params)
            .iter()
            .map(|t| t.storage_key())
            .collect();
        assert_eq!(keys, after, "unshared parameters update in place");
        let (old, old_state) = (params.clone(), state.clone());
        let before: Vec<Vec<f32>> = tree::leaves(&old).iter().map(host).collect();
        let state_before: Vec<Vec<f32>> = tree::leaves(&old_state).iter().map(host).collect();
        optimizer
            .update(&mut state, &mut params, &grads, &lr, None)
            .unwrap();
        let kept: Vec<Vec<f32>> = tree::leaves(&old).iter().map(host).collect();
        let state_kept: Vec<Vec<f32>> = tree::leaves(&old_state).iter().map(host).collect();
        assert_eq!(before, kept);
        assert_eq!(state_before, state_kept);
        let moved: Vec<Vec<f32>> = tree::leaves(&params).iter().map(host).collect();
        assert_ne!(before, moved);
    }

    #[test]
    fn fused_updates_leave_clones_alone() {
        let Some(device) = gpu_device() else { return };
        keeps_clones(&Adam::new(AdamConfig::default()).unwrap(), &device);
        let sgd = SgdConfig {
            momentum: 0.9,
            ..SgdConfig::default()
        };
        keeps_clones(&Sgd::new(sgd).unwrap(), &device);
        keeps_clones(&Adagrad::new(AdagradConfig::default()).unwrap(), &device);
        keeps_clones(&Lion::new(LionConfig::default()).unwrap(), &device);
        let optimizer = RowAdagrad::new(RowAdagradConfig::default()).unwrap();
        let mut table = rand(&[8, 3], 1, &device);
        let mut state = optimizer.init(&table).unwrap();
        let old = table.clone();
        let before = host(&old);
        let rows = Tensor::from_slice(&[1i32, 5], &[2], &device).unwrap();
        let grad = RowGrad::new(rows, rand(&[2, 3], 2, &device)).unwrap();
        optimizer
            .update_rows(&mut state, &mut table, &grad, &lr_tensor(0.1).unwrap())
            .unwrap();
        assert_eq!(host(&old), before);
        assert_ne!(host(&table), before);
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu())
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    }
}
