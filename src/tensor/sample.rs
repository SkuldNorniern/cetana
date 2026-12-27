use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
use super::random::RandomKind;
use crate::device::Device;
#[cfg(feature = "gpu")]
use crate::kernels::SampleSettings;
#[cfg(feature = "gpu")]
use crate::trace::forbid;
use crate::trace::{Op, record};

/// How [`Tensor::sample_logits`] draws a token from each row of logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleConfig {
    /// Logits are divided by this before the softmax; zero or less picks the first
    /// largest logit.
    pub temperature: f32,
    /// Keep only this many of the largest logits; zero keeps all.
    pub top_k: usize,
    /// Keep the smallest set of tokens holding this share of the probability; one or
    /// more keeps all.
    pub top_p: f32,
    /// Seed of the uniform draws; row `r` of step `s` draws from a hash of
    /// `(seed, s, r)`, so a run repeats exactly on every device.
    pub seed: u64,
    /// Number of tokens already drawn in this run.
    pub step: u64,
}

impl Default for SampleConfig {
    fn default() -> SampleConfig {
        SampleConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            step: 0,
        }
    }
}

fn uniform(seed: u32, step: u32, row: u32) -> f32 {
    let mut h = seed ^ step.wrapping_mul(2_654_435_769) ^ row.wrapping_mul(2_246_822_519);
    h ^= h >> 16;
    h = h.wrapping_mul(2_146_121_005);
    h ^= h >> 15;
    h = h.wrapping_mul(2_221_713_035);
    h ^= h >> 16;
    (h >> 8) as f32 / 16_777_216.0
}

fn fold(value: u64) -> u32 {
    (value ^ (value >> 32)) as u32
}

fn draw(row: &[f32], config: &SampleConfig, index: u32) -> i32 {
    if config.temperature <= 0.0 {
        let mut best = 0;
        for (j, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = j;
            }
        }
        return best as i32;
    }
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let temp = config.temperature.max(1e-6);
    let weights: Vec<f32> = row.iter().map(|&v| ((v - top) / temp).exp()).collect();
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    let mut keep = vec![true; row.len()];
    let mut limit = row.len();
    if config.top_k > 0 && config.top_k < limit {
        limit = config.top_k;
        let edge = row[order[limit - 1]];
        limit = order.iter().take_while(|&&j| row[j] >= edge).count();
    }
    let kept_mass: f32 = order[..limit].iter().map(|&j| weights[j]).sum();
    if config.top_p < 1.0 {
        let mut mass = 0.0;
        let mut cut = limit;
        for (n, &j) in order[..limit].iter().enumerate() {
            mass += weights[j];
            if mass >= config.top_p * kept_mass {
                cut = n + 1;
                break;
            }
        }
        let edge = row[order[cut - 1]];
        limit = order[..limit]
            .iter()
            .take_while(|&&j| row[j] >= edge)
            .count();
    }
    for &j in &order[limit..] {
        keep[j] = false;
    }
    let total: f32 = (0..row.len())
        .filter(|&j| keep[j])
        .map(|j| weights[j])
        .sum();
    let want = uniform(fold(config.seed), fold(config.step), index) * total;
    let (mut acc, mut last) = (0.0, 0);
    for j in (0..row.len()).filter(|&j| keep[j]) {
        acc += weights[j];
        last = j;
        if acc > want {
            break;
        }
    }
    last as i32
}

impl Tensor {
    /// One `I32` token per row of this `[rows, vocab]` tensor of logits, drawn as
    /// described by `config`, on the device of the logits with no host copy.
    pub fn sample_logits(&self, config: &SampleConfig) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            forbid("sample_logits")?;
        }
        self.sample_run(config, None)
    }

    /// Like [`sample_logits`](Tensor::sample_logits) with the step read on the device
    /// from the single `I32` element of `step` in place of `config.step`. Traces record
    /// it, so a jitted decoding step given its position as `step` draws afresh at every
    /// position with no host copy.
    pub fn sample_logits_at(&self, config: &SampleConfig, step: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::SampleLogits(*config),
            &[self, step],
            || self.sample_run(config, Some(step)),
        )
    }

    fn sample_run(&self, config: &SampleConfig, step: Option<&Tensor>) -> TensorResult<Tensor> {
        let invalid = TensorError::Numina(NuminaError::InvalidOperand {
            op: "sample_logits",
        });
        if let Some(step) = step {
            self.same_device(step)?;
            if step.dtype() != DType::I32 || step.numel() != 1 {
                return Err(invalid);
            }
        }
        let &[rows, vocab] = self.dims() else {
            return Err(invalid);
        };
        if vocab == 0 || !config.top_p.is_finite() || !config.temperature.is_finite() {
            return Err(invalid);
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() && matches!(self.dtype(), DType::F32 | DType::BF16) {
            let logits = dense(self)?;
            let buf = buffer(&logits)?;
            let settings = SampleSettings {
                temperature: config.temperature,
                top_k: u32::try_from(config.top_k).unwrap_or(u32::MAX),
                top_p: config.top_p,
                seed: fold(config.seed),
                step: fold(config.step),
            };
            let step = step.map(Tensor::contiguous).transpose()?;
            let steps = step.as_ref().map(buffer).transpose()?;
            let out = buf
                .gpu()
                .sample_rows_dev(buf, rows, vocab, settings, steps)?;
            return wrap(out, &[rows]);
        }
        let device = self.device();
        let host = self.to_dtype(DType::F32)?.to(&Device::cpu())?;
        let values = host.to_vec::<f32>()?;
        let config = match step {
            Some(step) => SampleConfig {
                step: u64::from(step.to(&Device::cpu())?.to_vec::<i32>()?[0] as u32),
                ..*config
            },
            None => *config,
        };
        let picks: Vec<i32> = values
            .chunks(vocab)
            .enumerate()
            .map(|(r, row)| draw(row, &config, r as u32))
            .collect();
        Tensor::from_vec(picks, &[rows], &Device::cpu())?.to(&device)
    }
}

impl Tensor {
    /// `samples` class indices, `I32`, drawn from each row of the non-negative weights
    /// `self`, `[classes]` or `[rows, classes]`; the weights need not sum to one. Without
    /// `replacement` no class repeats within a row (Gumbel top-k), so `samples` is at most
    /// `classes`. The uniform draws come from the stream of `key`, as in
    /// [`Tensor::random`], so a traced function given the key as an argument draws anew
    /// for each key.
    pub fn multinomial(
        &self,
        samples: usize,
        replacement: bool,
        key: &Tensor,
    ) -> TensorResult<Tensor> {
        let invalid = || TensorError::from(NuminaError::InvalidOperand { op: "multinomial" });
        let (rows, classes) = match *self.dims() {
            [c] => (1, c),
            [r, c] => (r, c),
            _ => return Err(invalid()),
        };
        if classes == 0 || (!replacement && samples > classes) {
            return Err(invalid());
        }
        let p = self.reshape(&[rows, classes])?.to_dtype(DType::F32)?;
        let picked = if replacement {
            let cdf = p.cumsum(1)?;
            let total = cdf.narrow(1, classes - 1, 1)?;
            let u = Tensor::random(RandomKind::Uniform, &[rows, samples], DType::F32, key)?
                .mul(&total)?;
            let below = cdf.unsqueeze(1)?.le(&u.unsqueeze(2)?)?;
            let one = Tensor::full(&[1], 1.0, DType::F32, &p.device())?;
            let zero = Tensor::full(&[1], 0.0, DType::F32, &p.device())?;
            below
                .select(&one, &zero)?
                .sum(&[2], false)?
                .minimum_scalar((classes - 1) as f64)?
                .to_dtype(DType::I32)?
        } else {
            let u = Tensor::random(RandomKind::Uniform, &[rows, classes], DType::F32, key)?
                .maximum_scalar(1e-30)?;
            let gumbel = u.log()?.neg()?.log()?.neg()?;
            p.log()?.add(&gumbel)?.topk(samples, 1, true)?.1
        };
        match self.rank() {
            1 => picked.reshape(&[samples]),
            _ => Ok(picked),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::iter::once;

    use super::*;
    use crate::autodiff::check::values;
    use crate::trace::{TraceError, jit};

    fn logits(rows: usize, vocab: usize, device: &Device) -> Tensor {
        let data: Vec<f32> = values(rows * vocab, 21, -4.0, 4.0)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        Tensor::from_vec(data, &[rows, vocab], device).unwrap()
    }

    fn picks(t: &Tensor, config: &SampleConfig) -> Vec<i32> {
        let out = t.sample_logits(config).unwrap();
        out.to(&Device::cpu()).unwrap().to_vec::<i32>().unwrap()
    }

    fn ranked(row: &[f32]) -> Vec<usize> {
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        order
    }

    #[test]
    fn draws_respect_the_filters_and_repeat_on_every_device() {
        let cpu = Device::cpu();
        let host = logits(4, 300, &cpu);
        let flat = host.to_vec::<f32>().unwrap();
        #[cfg(feature = "gpu")]
        let gpu = Device::default_gpu().ok();
        #[cfg(not(feature = "gpu"))]
        let gpu: Option<Device> = None;
        let devices: Vec<Device> = once(cpu).chain(gpu).collect();
        let greedy = SampleConfig {
            temperature: 0.0,
            ..SampleConfig::default()
        };
        let best: Vec<i32> = flat.chunks(300).map(|r| ranked(r)[0] as i32).collect();
        for device in &devices {
            let t = host.to(device).unwrap();
            assert_eq!(picks(&t, &greedy), best);
            for step in 0..40 {
                let top_k = SampleConfig {
                    top_k: 5,
                    temperature: 2.0,
                    seed: 3,
                    step,
                    ..SampleConfig::default()
                };
                let top_p = SampleConfig {
                    top_p: 0.3,
                    seed: 4,
                    step,
                    ..SampleConfig::default()
                };
                for (r, (&k, &p)) in picks(&t, &top_k).iter().zip(&picks(&t, &top_p)).enumerate() {
                    let order = ranked(&flat[r * 300..(r + 1) * 300]);
                    assert!(order[..5].contains(&(k as usize)));
                    let exp: Vec<f32> = order.iter().map(|&j| flat[r * 300 + j].exp()).collect();
                    let total: f32 = exp.iter().sum();
                    let mut mass = 0.0;
                    let nucleus = exp
                        .iter()
                        .take_while(|&&w| {
                            let inside = mass < 0.3 * total;
                            mass += w;
                            inside
                        })
                        .count();
                    assert!(order[..nucleus].contains(&(p as usize)));
                }
            }
            let free = SampleConfig {
                seed: 9,
                ..SampleConfig::default()
            };
            assert_eq!(picks(&t, &free), picks(&t, &free));
            let later = SampleConfig { step: 1, ..free };
            let draws: Vec<Vec<i32>> = (0..8)
                .map(|s| picks(&t, &SampleConfig { step: s, ..free }))
                .collect();
            assert!(draws.iter().any(|d| d != &draws[0]));
            assert_eq!(draws[1], picks(&t, &later));
            let step = jit(move |(logits, step): &(Tensor, Tensor)| {
                Ok::<_, TraceError>(logits.sample_logits_at(&free, step)?)
            });
            for s in [3u64, 0, 7, 7, 2] {
                let at = Tensor::from_slice(&[s as i32], &[1], device).unwrap();
                let got = step.call(&(t.clone(), at)).unwrap();
                let got = got.to(&Device::cpu()).unwrap().to_vec::<i32>().unwrap();
                assert_eq!(got, draws[s as usize], "{device:?} step {s}");
            }
        }
        if devices.len() > 1 {
            let free = SampleConfig {
                temperature: 0.7,
                top_k: 40,
                top_p: 0.9,
                seed: 5,
                ..SampleConfig::default()
            };
            let gpu = host.to(&devices[1]).unwrap();
            let same = (0..30)
                .filter(|&s| {
                    let params = SampleConfig { step: s, ..free };
                    picks(&host, &params) == picks(&gpu, &params)
                })
                .count();
            assert!(same >= 28, "{same} of 30 draws agree");
        }
    }
}
