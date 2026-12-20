use std::time::{Duration, Instant};

use super::cache::KvCache;
use super::error::{NnError, NnResult};
use crate::autodiff::{Var, no_grad};
use crate::device::Device;
use crate::tensor::{SampleParams, Tensor};

/// A decoder that predicts the next token of every position and keeps the keys and values
/// of the positions it has seen in a [`KvCache`].
pub trait CausalLm {
    /// An empty cache for `batch` sequences, sized for this model.
    fn new_cache(&self, batch: usize) -> NnResult<KvCache>;

    /// Logits `[batch, time, vocab]` for the `I32` token ids `[batch, time]` that follow the
    /// positions `cache` holds, or only those of the last position, `[batch, 1, vocab]`,
    /// when `last_only`. Advances the cache past the ids.
    fn forward_cached(&self, ids: &Tensor, cache: &mut KvCache, last_only: bool) -> NnResult<Var>;

    /// Device the model runs on.
    fn device(&self) -> Device;
}

/// Tokens drawn by [`generate`] and how long the two phases took.
#[derive(Debug, Clone)]
pub struct Generated {
    pub tokens: Vec<i32>,
    /// Time to run the prompt through the model and draw the first token.
    pub prefill: Duration,
    /// Time to draw the remaining tokens, one forward pass each.
    pub decode: Duration,
}

/// Continue `prompt` by `new_tokens` tokens, drawn as `params` says; `params.step` is
/// ignored. The prompt runs through the model once; every further token is one pass over
/// a single position. Tokens are drawn on the model's device and one id per token comes
/// back to the host.
pub fn generate(
    model: &dyn CausalLm,
    prompt: &[i32],
    new_tokens: usize,
    params: &SampleParams,
) -> NnResult<Generated> {
    if prompt.is_empty() {
        return Err(NnError::EmptyPrompt);
    }
    let _guard = no_grad();
    let device = model.device();
    let mut cache = model.new_cache(1)?;
    let wanted = prompt.len() + new_tokens;
    if wanted > cache.max_seq() {
        return Err(NnError::SequenceTooLong {
            len: wanted,
            max: cache.max_seq(),
        });
    }
    let mut tokens = Vec::with_capacity(new_tokens);
    if new_tokens == 0 {
        return Ok(Generated {
            tokens,
            prefill: Duration::ZERO,
            decode: Duration::ZERO,
        });
    }
    let started = Instant::now();
    let mut ids = Tensor::from_slice(prompt, &[1, prompt.len()], &device)?;
    let mut prefill = Duration::ZERO;
    for step in 0..new_tokens {
        let logits = model.forward_cached(&ids, &mut cache, true)?.value();
        let vocab = logits.dims()[2];
        let draw = SampleParams {
            step: step as u64,
            ..*params
        };
        let next = logits.reshape(&[1, vocab])?.sample_logits(&draw)?;
        tokens.extend(next.to(&Device::cpu())?.to_vec::<i32>()?);
        if step == 0 {
            prefill = started.elapsed();
        }
        ids = next.reshape(&[1, 1])?;
    }
    Ok(Generated {
        tokens,
        prefill,
        decode: started.elapsed() - prefill,
    })
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::nn::{
        BlockNorm, Embedding, Linear, Module, ModuleList, TransformerBlock, gpu_device,
    };

    struct Tiny {
        tokens: Embedding,
        blocks: ModuleList<TransformerBlock>,
        head: Linear,
        device: Device,
    }

    impl Tiny {
        fn new(device: &Device) -> Tiny {
            let build = |i: u64| {
                TransformerBlock::new(32, 2, 24, BlockNorm::Rms(1e-5), 5 * i, DType::F32, device)
            };
            Tiny {
                tokens: Embedding::new(40, 32, 1, DType::F32, device).unwrap(),
                blocks: (0..2).map(|i| build(i).unwrap()).collect(),
                head: Linear::new(32, 40, false, 3, DType::F32, device).unwrap(),
                device: device.clone(),
            }
        }

        fn next_token(&self, ids: &[i32]) -> i32 {
            let tensor = Tensor::from_slice(ids, &[1, ids.len()], &self.device).unwrap();
            let x = self.tokens.lookup(&tensor).unwrap();
            let logits = self
                .head
                .forward(&self.blocks.forward(&x).unwrap())
                .unwrap();
            let last = logits.value().narrow(1, ids.len() - 1, 1).unwrap();
            let host = last.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap();
            let best = (0..host.len()).max_by(|&a, &b| host[a].total_cmp(&host[b]));
            best.unwrap() as i32
        }
    }

    impl CausalLm for Tiny {
        fn new_cache(&self, batch: usize) -> NnResult<KvCache> {
            KvCache::new(2, batch, 2, 16, 24, DType::F32, &self.device)
        }

        fn forward_cached(
            &self,
            ids: &Tensor,
            cache: &mut KvCache,
            last_only: bool,
        ) -> NnResult<Var> {
            let t = ids.dims()[1];
            let mut x = self.tokens.lookup(ids)?;
            for (layer, block) in self.blocks.iter().enumerate() {
                x = block.forward_cached(&x, cache, layer)?;
            }
            cache.advance(t)?;
            let x = if last_only { x.narrow(1, t - 1, 1)? } else { x };
            self.head.forward(&x)
        }

        fn device(&self) -> Device {
            self.device.clone()
        }
    }

    #[test]
    fn greedy_generation_matches_recomputing_the_whole_sequence() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu_device());
        let prompt = [3, 17, 5, 22];
        let greedy = SampleParams {
            temperature: 0.0,
            ..SampleParams::default()
        };
        for device in &devices {
            let model = Tiny::new(device);
            let got = generate(&model, &prompt, 12, &greedy).unwrap();
            let mut seq = prompt.to_vec();
            for _ in 0..12 {
                seq.push(model.next_token(&seq));
            }
            assert_eq!(got.tokens, seq[prompt.len()..]);
            assert!(matches!(
                generate(&model, &prompt, 30, &greedy),
                Err(NnError::SequenceTooLong { .. })
            ));
            assert!(matches!(
                generate(&model, &[], 1, &greedy),
                Err(NnError::EmptyPrompt)
            ));
        }
    }
}
