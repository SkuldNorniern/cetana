use std::iter::repeat_n;
use std::time::{Duration, Instant};

use cetana::DType;
use cetana::nn::{KvCache, NnError};
use cetana::tensor::{PendingRead, SampleConfig, Tensor};
use cetana::trace::{Jit, jit};

use super::error::{LlamaError, LlamaResult};
use super::model::Llama;

/// The model, the cache, the ids `[rows, 1]` to feed and their cache position.
type StepArgs = (Llama, KvCache, Tensor, Tensor);
/// The drawn ids `[rows, 1]`, the cache holding the fed ones and the next position.
type StepOut = (Tensor, KvCache, Tensor);

/// Draws tokens with one compiled decoding step: feed one id per sequence, store its key
/// and value at a position held on the device, draw the next id on the device. Nothing
/// but the drawn ids comes back to the host, and each step is queued before the ids of
/// the one before are read, so the device never waits for the host.
pub struct Generator {
    params: SampleConfig,
    step: Jit<StepArgs, StepOut, LlamaError>,
}

/// `I32` `pos + 1`, computed on the device of `pos`.
fn next_position(pos: &Tensor) -> LlamaResult<Tensor> {
    Ok(pos
        .to_dtype(DType::F32)?
        .add_scalar(1.0)?
        .to_dtype(DType::I32)?)
}

impl Generator {
    /// Row `r` draws with `params` as row `r` of [`Tensor::sample_logits`], with the step
    /// taken from the position drawn for; `params.step` is not read.
    pub fn new(params: SampleConfig) -> Generator {
        let step = jit(move |(model, cache, ids, pos): &StepArgs| {
            let mut cache = cache.clone();
            let lengths = next_position(pos)?;
            let logits = model.forward_at(ids, &mut cache, pos, &lengths)?;
            let rows = ids.dims()[0];
            let vocab = logits.dims()[2];
            let next = logits
                .reshape(&[rows, vocab])?
                .sample_logits_at(&params, &lengths)?
                .reshape(&[rows, 1])?;
            Ok((next, cache, lengths))
        });
        Generator { params, step }
    }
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
/// padded on the left and the padding recorded in the cache. A row stops after drawing
/// any token in `stop`, which it keeps; the batch stops when every row has.
pub fn generate_batch(
    model: &Llama,
    generator: &Generator,
    prompts: &[&[i32]],
    new_tokens: usize,
    stop: &[i32],
) -> LlamaResult<BatchGenerated> {
    if prompts.is_empty() || prompts.iter().any(|p| p.is_empty()) {
        return Err(LlamaError::EmptyPrompt);
    }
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
    let mut take = |next: PendingRead| -> LlamaResult<bool> {
        let bytes = next.wait()?;
        for (row, chunk) in bytes.chunks_exact(4).enumerate() {
            let token = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !done[row] {
                tokens[row].push(token);
                done[row] = stop.contains(&token);
            }
        }
        Ok(done.iter().all(|&d| d))
    };
    let started = Instant::now();
    let ids = Tensor::from_slice(&flat, &[rows, longest], &device)?;
    let logits = model.forward_cached(&ids, &mut cache, true)?;
    let vocab = logits.dims()[2];
    let first = SampleConfig {
        step: longest as u64,
        ..generator.params
    };
    let mut ids = logits
        .reshape(&[rows, vocab])?
        .sample_logits(&first)?
        .reshape(&[rows, 1])?;
    let mut drawn = Some(ids.begin_read()?);
    let at = i32::try_from(longest).map_err(|_| NnError::SequenceTooLong {
        len: longest,
        max: cache.max_seq(),
    })?;
    let mut pos = Tensor::from_slice(&[at], &[1], &device)?;
    let mut prefill = None;
    let mut step = 1;
    while let Some(pending) = drawn.take() {
        let more = step < new_tokens;
        if more {
            let (next, held, following) = generator.step.call(&(model.clone(), cache, ids, pos))?;
            (ids, cache, pos) = (next, held, following);
        }
        let finished = take(pending)?;
        prefill.get_or_insert_with(|| started.elapsed());
        if more && !finished {
            drawn = Some(ids.begin_read()?);
            step += 1;
        }
    }
    let prefill = prefill.unwrap_or_else(|| started.elapsed());
    Ok(BatchGenerated {
        tokens,
        prefill,
        decode: started.elapsed() - prefill,
    })
}
