use numina::DType;

use super::error::{OptimResult, require};
use super::rule::{RuleOptimizer, StepHyper, UpdateRule};
use crate::autodiff::RowGrad;
use crate::tensor::{RowAdagradStep, Tensor};

/// Hyperparameters for [`RowAdagrad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowAdagradConfig {
    pub lr: f64,
    pub eps: f64,
    pub initial_accumulator: f64,
    /// Round `bf16` weights stochastically instead of to nearest, so updates smaller than half
    /// a `bf16` step still move the weights on average. Off by default; `f32` weights ignore
    /// it.
    pub stochastic_rounding: bool,
    /// Seed of the rounding noise. Each parameter and step draws its own stream.
    pub seed: u64,
}

impl Default for RowAdagradConfig {
    fn default() -> Self {
        RowAdagradConfig {
            lr: 1e-2,
            eps: 1e-10,
            initial_accumulator: 0.0,
            stochastic_rounding: false,
            seed: 0,
        }
    }
}

/// Adagrad keeping one `f32` sum per row (the first axis) instead of one per weight:
/// `sum[r] += mean(g[r]^2)`, then `w[r] -= lr * g[r] / (sqrt(sum[r]) + eps)`. Meant for
/// embedding tables, where per-weight state would double the memory. L2 weight decay comes
/// from the parameter groups.
///
/// A parameter with a row-list gradient, as from
/// [`embedding_sparse`](crate::autodiff::functional::embedding_sparse), steps only the rows
/// it names, in place and on the table's device, host memory included: repeated rows are
/// summed first, so touched rows end as a dense step on the summed gradient would leave
/// them. Rows it does not name stay as they are, weight decay included, where a dense step
/// would still decay them.
pub type RowAdagrad = RuleOptimizer<RowAdagradConfig>;

const SLOTS: [&str; 1] = ["row_sum"];

/// Philox offset of a parameter's rounding noise at a step.
fn noise_offset(hyper: &StepHyper) -> u64 {
    (hyper.param as u64) << 32 | u64::from(hyper.step.unsigned_abs())
}

impl UpdateRule for RowAdagradConfig {
    fn validate(&self) -> OptimResult<()> {
        require(self.lr >= 0.0 && self.lr.is_finite(), "lr", self.lr)?;
        require(self.eps > 0.0, "eps", self.eps)?;
        require(
            self.initial_accumulator >= 0.0,
            "initial_accumulator",
            self.initial_accumulator,
        )
    }

    fn lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn slots(&self) -> &'static [&'static str] {
        &SLOTS
    }

    fn slot_dims(&self, _slot: usize, param: &[usize]) -> Option<Vec<usize>> {
        Some(vec![param.first().copied().unwrap_or(1)])
    }

    fn update(
        &self,
        w: &Tensor,
        grad: &Tensor,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<Tensor> {
        let rows = w.dims().first().copied().unwrap_or(1);
        let w2 = w.reshape(&[rows, w.numel() / rows.max(1)])?;
        let mut g = grad.reshape(w2.dims())?;
        if hyper.weight_decay != 0.0 {
            g = g.add(&w2.mul_scalar(hyper.weight_decay)?)?;
        }
        let sum = match state[0].take() {
            Some(sum) => sum,
            None => Tensor::full(&[rows], self.initial_accumulator, DType::F32, &w.device())?,
        };
        let sum = sum.add(&g.mul(&g)?.mean(&[1], false)?)?;
        let scale = sum.sqrt()?.add_scalar(self.eps)?.reshape(&[rows, 1])?;
        let next = w2.sub(&g.div(&scale)?.mul_scalar(hyper.lr)?)?;
        state[0] = Some(sum);
        Ok(next.reshape(w.dims())?)
    }

    fn store(&self, next: &Tensor, dtype: DType, hyper: &StepHyper) -> OptimResult<Tensor> {
        if self.stochastic_rounding && dtype == DType::BF16 {
            return Ok(next.stochastic_round_bf16(self.seed, noise_offset(hyper))?);
        }
        Ok(next.to_dtype(dtype)?)
    }

    fn update_rows(
        &self,
        w: &mut Tensor,
        grad: &RowGrad,
        state: &mut [Option<Tensor>],
        hyper: &StepHyper,
    ) -> OptimResult<bool> {
        let device = w.device();
        let acc = match &mut state[0] {
            Some(acc) => acc,
            empty => {
                let rows = w.dims().first().copied().unwrap_or(1);
                empty.insert(Tensor::full(
                    &[rows],
                    self.initial_accumulator,
                    DType::F32,
                    &device,
                )?)
            }
        };
        let step = RowAdagradStep {
            lr: hyper.lr,
            eps: self.eps,
            weight_decay: hyper.weight_decay,
            rounding: (self.stochastic_rounding && w.dtype() == DType::BF16)
                .then(|| (self.seed, noise_offset(hyper))),
        };
        let rows = grad.rows().to(&device)?;
        let values = grad.values().to(&device)?;
        w.row_adagrad_(acc, &rows, &values, &step)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::{AutodiffError, Var};
    use crate::device::Device;
    use crate::nn::gpu_device;
    use crate::optim::{
        Adagrad, AdagradConfig, Adam, AdamConfig, AdamW, OptimError, Optimizer, ParamGroup, Sgd,
        SgdConfig,
    };

    const ROWS: usize = 600;
    const DIM: usize = 6;

    fn ids(step: usize) -> Vec<i32> {
        (0..400)
            .map(|i| ((i * 7 + step * 13) % 300) as i32 / if i % 3 == 0 { 2 } else { 1 })
            .collect()
    }

    fn values(step: usize, n: usize) -> Vec<f32> {
        (0..n * DIM)
            .map(|i| ((i + step * 5) as f32 * 0.41).sin() * 0.3)
            .collect()
    }

    fn read(var: &Var) -> Vec<f32> {
        var.value()
            .to_dtype(DType::F32)
            .unwrap()
            .to(&Device::cpu())
            .unwrap()
            .to_vec()
            .unwrap()
    }

    #[test]
    fn sparse_steps_match_dense_steps_on_touched_rows() {
        let cpu = Device::cpu();
        let start: Vec<f32> = (0..ROWS * DIM).map(|i| (i as f32 * 0.23).cos()).collect();
        let mut devices = vec![cpu.clone()];
        devices.extend(gpu_device());
        for device in devices {
            for (dtype, tol) in [(DType::F32, 1e-5), (DType::BF16, 1e-2)] {
                let make = || {
                    let w = Tensor::from_slice(&start, &[ROWS, DIM], &cpu).unwrap();
                    Var::parameter(w.to_dtype(dtype).unwrap().to(&device).unwrap())
                };
                let (dense, sparse) = (make(), make());
                let initial = read(&sparse);
                let rule = RowAdagradConfig {
                    lr: 0.05,
                    initial_accumulator: 0.1,
                    stochastic_rounding: true,
                    seed: 4,
                    ..RowAdagradConfig::default()
                };
                let mut dense_opt = RowAdagrad::new(vec![dense.clone()], rule).unwrap();
                let mut sparse_opt = RowAdagrad::new(vec![sparse.clone()], rule).unwrap();
                let key = sparse.value().storage_key();
                let mut touched = [false; ROWS];
                for step in 0..2 {
                    let rows = ids(step);
                    let vals = values(step, rows.len());
                    let mut summed = vec![0.0f32; ROWS * DIM];
                    for (i, &r) in rows.iter().enumerate() {
                        touched[r as usize] = true;
                        for c in 0..DIM {
                            summed[r as usize * DIM + c] += vals[i * DIM + c];
                        }
                    }
                    let tensor = |v: &[f32], dims: &[usize]| {
                        Tensor::from_slice(v, dims, &cpu)
                            .unwrap()
                            .to(&device)
                            .unwrap()
                    };
                    dense.set_grad(Some(tensor(&summed, &[ROWS, DIM])));
                    let grad = RowGrad::new(
                        Tensor::from_slice(&rows, &[rows.len()], &cpu)
                            .unwrap()
                            .to(&device)
                            .unwrap(),
                        tensor(&vals, &[rows.len(), DIM]),
                    )
                    .unwrap();
                    sparse.set_row_grad(Some(grad));
                    dense_opt.step().unwrap();
                    sparse_opt.step().unwrap();
                    dense_opt.zero_grad();
                    sparse_opt.zero_grad();
                }
                if device == cpu {
                    assert_eq!(sparse.value().storage_key(), key);
                }
                let (want, got) = (read(&dense), read(&sparse));
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert!((a - b).abs() <= tol, "{dtype:?} at {i}: {a} vs {b}");
                    if !touched[i / DIM] {
                        assert_eq!(*a, initial[i]);
                    }
                }
                assert!(touched.iter().filter(|&&t| t).count() > 256 && !touched[550]);
            }
        }
    }

    #[test]
    fn row_grads_need_a_row_rule_and_no_dense_neighbour() {
        let cpu = Device::cpu();
        let w = || Var::parameter(Tensor::ones(&[3, 2], DType::F32, &cpu).unwrap());
        let grad = RowGrad::new(
            Tensor::from_slice(&[1i32, 1], &[2], &cpu).unwrap(),
            Tensor::ones(&[2, 2], DType::F32, &cpu).unwrap(),
        )
        .unwrap();
        let plain = w();
        plain.set_row_grad(Some(grad.clone()));
        let mut adagrad = Adagrad::new(vec![plain], AdagradConfig::default()).unwrap();
        assert!(matches!(
            adagrad.step(),
            Err(OptimError::RowGradUnsupported { param: 0 })
        ));
        let pair = || {
            let held = w();
            held.set_row_grad(Some(grad.clone()));
            vec![w(), held]
        };
        let mut dense: [Box<dyn Optimizer>; 3] = [
            Box::new(Sgd::new(pair(), SgdConfig::default()).unwrap()),
            Box::new(Adam::new(pair(), AdamConfig::default()).unwrap()),
            Box::new(AdamW::new(pair(), AdamConfig::default()).unwrap()),
        ];
        for optimizer in &mut dense {
            assert!(matches!(
                optimizer.step(),
                Err(OptimError::RowGradUnsupported { param: 1 })
            ));
        }
        let both = w();
        both.set_row_grad(Some(grad.clone()));
        both.set_grad(Some(Tensor::ones(&[3, 2], DType::F32, &cpu).unwrap()));
        let mut rows = RowAdagrad::new(vec![both], RowAdagradConfig::default()).unwrap();
        assert!(matches!(
            rows.step(),
            Err(OptimError::Autodiff(AutodiffError::MixedGrad))
        ));
        let decayed = w();
        decayed.set_row_grad(Some(grad));
        let group = ParamGroup::new(vec![decayed.clone()], 0.5);
        let mut rows = RowAdagrad::with_groups(vec![group], RowAdagradConfig::default()).unwrap();
        rows.step().unwrap();
        let after = read(&decayed);
        assert_eq!([after[0], after[1], after[4], after[5]], [1.0; 4]);
        assert!(after[2] < 1.0 && after[3] < 1.0);
    }
}
