use std::iter::repeat_n;
use std::time::{Duration, Instant};

use super::cache::KvCache;
use super::error::{NnError, NnResult};
use crate::autodiff::{Var, no_grad};
use crate::device::Device;
use crate::tensor::{SampleParams, Tensor};
use crate::trace::capture;

/// Fewest positions a replayed decoding step attends over; windows double from here so a
/// step never attends over more than twice the positions it needs.
const MIN_WINDOW: usize = 8;

/// A decoder that predicts the next token of every position and keeps the keys and values
/// of the positions it has seen in a [`KvCache`].
pub trait CausalLm {
    /// An empty cache for `batch` sequences, sized for this model.
    fn new_cache(&self, batch: usize) -> NnResult<KvCache>;

    /// Logits `[batch, time, vocab]` for the `I32` token ids `[batch, time]` that follow the
    /// positions `cache` holds, or only those of the last position, `[batch, 1, vocab]`,
    /// when `last_only`. Advances the cache past the ids.
    fn forward_cached(&self, ids: &Tensor, cache: &mut KvCache, last_only: bool) -> NnResult<Var>;

    /// Logits `[batch, 1, vocab]` for one `I32` token id per sequence, `[batch, 1]`, at the
    /// position held in the `I32` tensor `pos`, from a cache after
    /// [`KvCache::fix_positions`]. Every call has the same shapes, so [`generate`] records
    /// it once and replays it for each token. Does not advance the cache.
    fn forward_at(&self, ids: &Tensor, pos: &Tensor, cache: &KvCache) -> NnResult<Var> {
        let _ = (ids, pos, cache);
        Err(NnError::NoFixedStep)
    }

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
/// back to the host. On a device, a model with a [`CausalLm::forward_at`] step has that
/// step recorded once and replayed for every later token.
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
    let ids = Tensor::from_slice(prompt, &[1, prompt.len()], &device)?;
    let logits = model.forward_cached(&ids, &mut cache, true)?.value();
    let ids = draw(&logits, params, 0, &mut tokens)?;
    let prefill = started.elapsed();
    decode_steps(model, &mut cache, ids, new_tokens, &mut |logits, step| {
        Ok(Some(draw(logits, params, step, &mut tokens)?))
    })?;
    Ok(Generated {
        tokens,
        prefill,
        decode: started.elapsed() - prefill,
    })
}

/// Steps `1..new_tokens` after the prefill that left `ids`, `[rows, 1]`, to feed next.
/// `next` turns each step's last-position logits into the following ids, or `None` to
/// stop. On a device, a model with a [`CausalLm::forward_at`] step has that step recorded
/// once per attention window and replayed.
fn decode_steps(
    model: &dyn CausalLm,
    cache: &mut KvCache,
    mut ids: Tensor,
    new_tokens: usize,
    next: &mut dyn FnMut(&Tensor, usize) -> NnResult<Option<Tensor>>,
) -> NnResult<()> {
    let device = model.device();
    let base = cache.len();
    let mut step = 1;
    if device != Device::cpu() && cache.fix_positions().is_ok() {
        let fixed_cache = &*cache;
        let forward = |inputs: &[Tensor]| -> NnResult<Vec<Tensor>> {
            Ok(vec![
                model
                    .forward_at(&inputs[0], &inputs[1], fixed_cache)?
                    .value(),
            ])
        };
        let mut steps = Vec::new();
        let mut replayed = true;
        while step < new_tokens {
            let at = base + step - 1;
            let window = (at + 1)
                .next_power_of_two()
                .max(MIN_WINDOW)
                .min(fixed_cache.max_seq());
            fixed_cache.set_window(window)?;
            let fixed = match steps.iter().position(|(width, _)| *width == window) {
                Some(found) => &steps[found].1,
                None => {
                    steps.push((window, capture(forward)));
                    &steps[steps.len() - 1].1
                }
            };
            let at = i32::try_from(at).map_err(|_| NnError::SequenceTooLong {
                len: at,
                max: fixed_cache.max_seq(),
            })?;
            let pos = Tensor::from_slice(&[at], &[1], &device)?;
            let logits = match fixed.call(&[ids.clone(), pos]) {
                Ok(mut outputs) => outputs.swap_remove(0),
                Err(NnError::NoFixedStep) if step == 1 => {
                    replayed = false;
                    break;
                }
                Err(error) => return Err(error),
            };
            match next(&logits, step)? {
                Some(following) => ids = following,
                None => return Ok(()),
            }
            step += 1;
        }
        if replayed {
            return Ok(());
        }
    }
    while step < new_tokens {
        let logits = model.forward_cached(&ids, cache, true)?.value();
        match next(&logits, step)? {
            Some(following) => ids = following,
            None => return Ok(()),
        }
        step += 1;
    }
    Ok(())
}

/// Draw the next token from the last-position `logits`, append it to `tokens` and give it as
/// the `[1, 1]` ids of the next step.
fn draw(
    logits: &Tensor,
    params: &SampleParams,
    step: usize,
    tokens: &mut Vec<i32>,
) -> NnResult<Tensor> {
    let vocab = logits.dims()[2];
    let params = SampleParams {
        step: step as u64,
        ..*params
    };
    let next = logits.reshape(&[1, vocab])?.sample_logits(&params)?;
    tokens.extend(next.to(&Device::cpu())?.to_vec::<i32>()?);
    Ok(next.reshape(&[1, 1])?)
}

/// Tokens drawn by [`generate_batch`], one list per prompt, and how long the two phases
/// took.
#[derive(Debug, Clone)]
pub struct BatchGenerated {
    pub tokens: Vec<Vec<i32>>,
    pub prefill: Duration,
    pub decode: Duration,
}

/// Continue every prompt by up to `new_tokens` tokens in one batch. Shorter prompts are
/// padded on the left and the padding recorded in the cache, which the model must honour
/// through [`KvCache::positions`] and [`KvCache::padding_mask`], or in a replayed
/// [`CausalLm::forward_at`] step through [`KvCache::positions_at`] and
/// [`KvCache::bias_at`]. Row `r` draws with
/// `params` as row `r` of [`Tensor::sample_logits`]. A row stops after drawing any token in
/// `stop`, which it keeps; the batch stops when every row has.
pub fn generate_batch(
    model: &dyn CausalLm,
    prompts: &[&[i32]],
    new_tokens: usize,
    params: &SampleParams,
    stop: &[i32],
) -> NnResult<BatchGenerated> {
    if prompts.is_empty() || prompts.iter().any(|p| p.is_empty()) {
        return Err(NnError::EmptyPrompt);
    }
    let _guard = no_grad();
    let device = model.device();
    let rows = prompts.len();
    let longest = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
    let mut cache = model.new_cache(rows)?;
    if longest + new_tokens > cache.max_seq() {
        return Err(NnError::SequenceTooLong {
            len: longest + new_tokens,
            max: cache.max_seq(),
        });
    }
    let pads: Vec<usize> = prompts.iter().map(|p| longest - p.len()).collect();
    cache.set_padding(&pads)?;
    let mut flat = Vec::with_capacity(rows * longest);
    for (prompt, &pad) in prompts.iter().zip(&pads) {
        flat.extend(repeat_n(prompt[0], pad));
        flat.extend_from_slice(prompt);
    }
    let mut tokens = vec![Vec::with_capacity(new_tokens); rows];
    if new_tokens == 0 {
        return Ok(BatchGenerated {
            tokens,
            prefill: Duration::ZERO,
            decode: Duration::ZERO,
        });
    }
    let mut done = vec![false; rows];
    let mut take = |logits: &Tensor, step: usize| -> NnResult<Option<Tensor>> {
        let vocab = logits.dims()[2];
        let draw = SampleParams {
            step: step as u64,
            ..*params
        };
        let next = logits.reshape(&[rows, vocab])?.sample_logits(&draw)?;
        let host = next.to(&Device::cpu())?.to_vec::<i32>()?;
        for (row, &token) in host.iter().enumerate() {
            if !done[row] {
                tokens[row].push(token);
                done[row] = stop.contains(&token);
            }
        }
        if done.iter().all(|&d| d) {
            return Ok(None);
        }
        Ok(Some(next.reshape(&[rows, 1])?))
    };
    let started = Instant::now();
    let ids = Tensor::from_slice(&flat, &[rows, longest], &device)?;
    let logits = model.forward_cached(&ids, &mut cache, true)?.value();
    let first = take(&logits, 0)?;
    let prefill = started.elapsed();
    if let Some(ids) = first {
        decode_steps(model, &mut cache, ids, new_tokens, &mut take)?;
    }
    Ok(BatchGenerated {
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

        fn forward_at(&self, ids: &Tensor, pos: &Tensor, cache: &KvCache) -> NnResult<Var> {
            let bias = cache.bias_at(pos)?;
            let mut x = self.tokens.lookup(ids)?;
            for (layer, block) in self.blocks.iter().enumerate() {
                x = block.forward_at(&x, cache, layer, pos, &bias)?;
            }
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
