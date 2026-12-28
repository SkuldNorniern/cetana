use numina::DType;

use super::error::{OptimError, OptimResult, require};
use super::row_grad::RowGrad;
use super::rule::{HostStep, RuleOptimizer, StepHyper, UpdateRule, slot};
use crate::device::Device;
use crate::tensor::{RowAdagradStep, Tensor};

/// Hyperparameters for [`RowAdagrad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowAdagradConfig {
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
/// from [`Hyper`](super::Hyper).
///
/// [`update_rows`](RuleOptimizer::update_rows) steps only the rows a row-list gradient
/// names, in place and on the table's device, host memory included: repeated rows are
/// summed first, so touched rows end as a dense step on the summed gradient would leave
/// them. Rows it does not name stay as they are, weight decay included, where a dense step
/// would still decay them.
pub type RowAdagrad = RuleOptimizer<RowAdagradConfig>;

const SLOTS: [&str; 1] = ["row_sum"];

/// Philox offset of a parameter's rounding noise at a step.
fn noise_offset(param: usize, step: i32) -> u64 {
    (param as u64) << 32 | u64::from(step.unsigned_abs())
}

impl UpdateRule for RowAdagradConfig {
    fn validate(&self) -> OptimResult<()> {
        require(self.eps > 0.0, "eps", self.eps)?;
        require(
            self.initial_accumulator >= 0.0,
            "initial_accumulator",
            self.initial_accumulator,
        )
    }

    fn slots(&self) -> &'static [&'static str] {
        &SLOTS
    }

    fn slot_dims(&self, _slot: usize, param: &[usize]) -> Option<Vec<usize>> {
        Some(vec![param.first().copied().unwrap_or(1)])
    }

    fn slot_init(&self, _slot: usize, dims: &[usize], device: &Device) -> OptimResult<Tensor> {
        Ok(Tensor::full(
            dims,
            self.initial_accumulator,
            DType::F32,
            device,
        )?)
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
        let sum = slot(state, 0, SLOTS[0])?.add(&g.mul(&g)?.mean(&[1], false)?)?;
        let scale = sum.sqrt()?.add_scalar(self.eps)?.reshape(&[rows, 1])?;
        let next = w2.sub(&g.div(&scale)?.mul(&hyper.lr)?)?;
        state[0] = Some(sum);
        Ok(next.reshape(w.dims())?)
    }

    fn store(&self, next: &Tensor, dtype: DType, hyper: &StepHyper) -> OptimResult<Tensor> {
        if self.stochastic_rounding && dtype == DType::BF16 {
            let step = hyper.host_step.ok_or(OptimError::StepNotOnHost {
                optimizer: "RowAdagrad",
            })?;
            let offset = noise_offset(hyper.param, step);
            return Ok(next.stochastic_round_bf16(self.seed, offset)?);
        }
        Ok(next.to_dtype(dtype)?)
    }

    fn update_rows(
        &self,
        w: &mut Tensor,
        grad: &RowGrad,
        state: &mut [Option<Tensor>],
        hyper: &HostStep,
    ) -> OptimResult<bool> {
        let device = w.device();
        let Some(acc) = &mut state[0] else {
            return Err(OptimError::SlotMissing { slot: SLOTS[0] });
        };
        let step = RowAdagradStep {
            lr: hyper.lr,
            eps: self.eps,
            weight_decay: hyper.weight_decay,
            rounding: (self.stochastic_rounding && w.dtype() == DType::BF16)
                .then(|| (self.seed, noise_offset(hyper.param, hyper.step))),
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
    use crate::nn::gpu_device;
    use crate::optim::{Adagrad, AdagradConfig, Hyper, Optimizer, lr_tensor};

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

    fn read(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .to(&Device::cpu())
            .unwrap()
            .to_vec()
            .unwrap()
    }

    #[test]
    fn row_steps_match_dense_steps_on_touched_rows() {
        let cpu = Device::cpu();
        let start: Vec<f32> = (0..ROWS * DIM).map(|i| (i as f32 * 0.23).cos()).collect();
        let lr = lr_tensor(0.05).unwrap();
        let mut devices = vec![cpu.clone()];
        devices.extend(gpu_device());
        for device in devices {
            for (dtype, tol) in [(DType::F32, 1e-5), (DType::BF16, 1e-2)] {
                let make = || {
                    let w = Tensor::from_slice(&start, &[ROWS, DIM], &cpu).unwrap();
                    w.to_dtype(dtype).unwrap().to(&device).unwrap()
                };
                let (mut dense, mut sparse) = (make(), make());
                let initial = read(&sparse);
                let rule = RowAdagradConfig {
                    initial_accumulator: 0.1,
                    stochastic_rounding: true,
                    seed: 4,
                    ..RowAdagradConfig::default()
                };
                let optimizer = RowAdagrad::new(rule).unwrap();
                let mut dense_state = optimizer.init(&dense).unwrap();
                let mut sparse_state = optimizer.init(&sparse).unwrap();
                let key = sparse.storage_key();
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
                    let grad = RowGrad::new(
                        Tensor::from_slice(&rows, &[rows.len()], &cpu)
                            .unwrap()
                            .to(&device)
                            .unwrap(),
                        tensor(&vals, &[rows.len(), DIM]),
                    )
                    .unwrap();
                    let summed = tensor(&summed, &[ROWS, DIM]);
                    optimizer
                        .update(&mut dense_state, &mut dense, &summed, &lr, None)
                        .unwrap();
                    optimizer
                        .update_rows(&mut sparse_state, &mut sparse, &grad, &lr)
                        .unwrap();
                }
                if device == cpu {
                    assert_eq!(sparse.storage_key(), key);
                }
                let (want, got) = (read(&dense), read(&sparse));
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert!((a - b).abs() <= tol, "{dtype:?} at {i}: {a} vs {b}");
                    if !touched[i / DIM] {
                        assert_eq!(*a, initial[i]);
                    }
                }
                assert!(touched.iter().filter(|&&t| t).count() > 256 && !touched[550]);
                assert_eq!(read(sparse_state.step()), [2.0]);
            }
        }
    }

    #[test]
    fn row_grads_need_a_row_rule() {
        let cpu = Device::cpu();
        let lr = lr_tensor(1e-2).unwrap();
        let table = || Tensor::ones(&[3, 2], DType::F32, &cpu).unwrap();
        let grad = RowGrad::new(
            Tensor::from_slice(&[1i32, 1], &[2], &cpu).unwrap(),
            Tensor::ones(&[2, 2], DType::F32, &cpu).unwrap(),
        )
        .unwrap();
        let adagrad = Adagrad::new(AdagradConfig::default()).unwrap();
        let mut plain = table();
        let mut state = adagrad.init(&plain).unwrap();
        assert!(matches!(
            adagrad.update_rows(&mut state, &mut plain, &grad, &lr),
            Err(OptimError::RowGradUnsupported { param: 0 })
        ));
        let rows = RowAdagrad::new(RowAdagradConfig::default()).unwrap();
        let mut pair = vec![table(), table()];
        let mut state = rows.init(&pair).unwrap();
        assert!(
            rows.update_rows(&mut state, &mut pair[0], &grad, &lr)
                .is_err()
        );
        let mut decayed = table();
        let mut state = rows.init_with(&decayed, |_, _| Hyper::decay(0.5)).unwrap();
        rows.update_rows(&mut state, &mut decayed, &grad, &lr)
            .unwrap();
        let after = read(&decayed);
        assert_eq!([after[0], after[1], after[4], after[5]], [1.0; 4]);
        assert!(after[2] < 1.0 && after[3] < 1.0);
    }
}
