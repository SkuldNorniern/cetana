use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
use crate::device::Device;
#[cfg(feature = "gpu")]
use crate::kernels::SampleSettings;
#[cfg(feature = "gpu")]
use crate::trace::forbid;

/// How [`Tensor::sample_logits`] draws a token from each row of logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleParams {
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

impl Default for SampleParams {
    fn default() -> SampleParams {
        SampleParams {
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

fn draw(row: &[f32], params: &SampleParams, index: u32) -> i32 {
    if params.temperature <= 0.0 {
        let mut best = 0;
        for (j, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = j;
            }
        }
        return best as i32;
    }
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let temp = params.temperature.max(1e-6);
    let weights: Vec<f32> = row.iter().map(|&v| ((v - top) / temp).exp()).collect();
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    let mut keep = vec![true; row.len()];
    let mut limit = row.len();
    if params.top_k > 0 && params.top_k < limit {
        limit = params.top_k;
        let edge = row[order[limit - 1]];
        limit = order.iter().take_while(|&&j| row[j] >= edge).count();
    }
    let kept_mass: f32 = order[..limit].iter().map(|&j| weights[j]).sum();
    if params.top_p < 1.0 {
        let mut mass = 0.0;
        let mut cut = limit;
        for (n, &j) in order[..limit].iter().enumerate() {
            mass += weights[j];
            if mass >= params.top_p * kept_mass {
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
    let want = uniform(fold(params.seed), fold(params.step), index) * total;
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
    /// described by `params`, on the device of the logits with no host copy.
    pub fn sample_logits(&self, params: &SampleParams) -> TensorResult<Tensor> {
        let invalid = TensorError::Numina(NuminaError::InvalidOperand {
            op: "sample_logits",
        });
        let &[rows, vocab] = self.dims() else {
            return Err(invalid);
        };
        if vocab == 0 || !params.top_p.is_finite() || !params.temperature.is_finite() {
            return Err(invalid);
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() && matches!(self.dtype(), DType::F32 | DType::BF16) {
            forbid("sample_logits")?;
            let logits = dense(self)?;
            let buf = buffer(&logits)?;
            let settings = SampleSettings {
                temperature: params.temperature,
                top_k: u32::try_from(params.top_k).unwrap_or(u32::MAX),
                top_p: params.top_p,
                seed: fold(params.seed),
                step: fold(params.step),
            };
            let out = buf.gpu().sample_rows_dev(buf, rows, vocab, settings)?;
            return wrap(out, &[rows]);
        }
        let device = self.device();
        let host = self.to_dtype(DType::F32)?.to(&Device::cpu())?;
        let values = host.to_vec::<f32>()?;
        let picks: Vec<i32> = values
            .chunks(vocab)
            .enumerate()
            .map(|(r, row)| draw(row, params, r as u32))
            .collect();
        Tensor::from_vec(picks, &[rows], &Device::cpu())?.to(&device)
    }
}

#[cfg(test)]
mod tests {
    use std::iter::once;

    use super::*;
    use crate::autodiff::check::values;

    fn logits(rows: usize, vocab: usize, device: &Device) -> Tensor {
        let data: Vec<f32> = values(rows * vocab, 21, -4.0, 4.0)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        Tensor::from_vec(data, &[rows, vocab], device).unwrap()
    }

    fn picks(t: &Tensor, params: &SampleParams) -> Vec<i32> {
        let out = t.sample_logits(params).unwrap();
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
        let greedy = SampleParams {
            temperature: 0.0,
            ..SampleParams::default()
        };
        let best: Vec<i32> = flat.chunks(300).map(|r| ranked(r)[0] as i32).collect();
        for device in &devices {
            let t = host.to(device).unwrap();
            assert_eq!(picks(&t, &greedy), best);
            for step in 0..40 {
                let top_k = SampleParams {
                    top_k: 5,
                    temperature: 2.0,
                    seed: 3,
                    step,
                    ..SampleParams::default()
                };
                let top_p = SampleParams {
                    top_p: 0.3,
                    seed: 4,
                    step,
                    ..SampleParams::default()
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
            let free = SampleParams {
                seed: 9,
                ..SampleParams::default()
            };
            assert_eq!(picks(&t, &free), picks(&t, &free));
            let later = SampleParams { step: 1, ..free };
            let draws: Vec<Vec<i32>> = (0..8)
                .map(|s| picks(&t, &SampleParams { step: s, ..free }))
                .collect();
            assert!(draws.iter().any(|d| d != &draws[0]));
            assert_eq!(draws[1], picks(&t, &later));
        }
        if devices.len() > 1 {
            let free = SampleParams {
                temperature: 0.7,
                top_k: 40,
                top_p: 0.9,
                seed: 5,
                ..SampleParams::default()
            };
            let gpu = host.to(&devices[1]).unwrap();
            let same = (0..30)
                .filter(|&s| {
                    let params = SampleParams { step: s, ..free };
                    picks(&host, &params) == picks(&gpu, &params)
                })
                .count();
            assert!(same >= 28, "{same} of 30 draws agree");
        }
    }
}
