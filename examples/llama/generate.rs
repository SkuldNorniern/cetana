use std::iter::repeat_n;
use std::time::{Duration, Instant};

use cetana::autodiff::no_grad;
use cetana::device::Device;
use cetana::nn::{KvCache, NnError, NnResult};
use cetana::tensor::{SampleConfig, Tensor};
use cetana::trace::capture;

use super::error::{LlamaError, LlamaResult};
use super::model::Llama;

/// Fewest positions a replayed decoding step attends over; windows double from here so a
/// step never attends over more than twice the positions it needs.
const MIN_WINDOW: usize = 8;

/// Steps `1..new_tokens` after the prefill that left `ids`, `[rows, 1]`, to feed next.
/// `next` turns each step's last-position logits into the following ids, or `None` to
/// stop. On a device, [`Llama::forward_at`] is recorded once per attention window and
/// replayed.
fn decode_steps(
    model: &Llama,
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
            let logits = fixed.call(&[ids.clone(), pos])?.swap_remove(0);
            match next(&logits, step)? {
                Some(following) => ids = following,
                None => return Ok(()),
            }
            step += 1;
        }
        return Ok(());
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

/// Tokens drawn by [`generate_batch`], one list per prompt, and how long the two phases
/// took.
#[derive(Debug, Clone)]
pub struct BatchGenerated {
    pub tokens: Vec<Vec<i32>>,
    pub prefill: Duration,
    pub decode: Duration,
}

/// Continue every prompt by up to `new_tokens` tokens in one batch. Shorter prompts are
/// padded on the left and the padding recorded in the cache. Row `r` draws with `params`
/// as row `r` of [`Tensor::sample_logits`]. A row stops after drawing any token in
/// `stop`, which it keeps; the batch stops when every row has.
pub fn generate_batch(
    model: &Llama,
    prompts: &[&[i32]],
    new_tokens: usize,
    params: &SampleConfig,
    stop: &[i32],
) -> LlamaResult<BatchGenerated> {
    if prompts.is_empty() || prompts.iter().any(|p| p.is_empty()) {
        return Err(LlamaError::EmptyPrompt);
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
        }
        .into());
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
        let draw = SampleConfig {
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
