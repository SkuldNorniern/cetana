//! Run or fine-tune a Llama-family model (Llama 2/3, Mistral, Qwen 2/2.5/3 dense) from a
//! Hugging Face directory holding `config.json`, `tokenizer.json` and safetensors weights.
//!
//! ```text
//! cargo run --release --features gpu --example llama -- --model DIR --device gpu \
//!     --prompt "The capital of France is" --max-new 32
//! ```
//!
//! Flags: `--device cpu|gpu|gpu:N`, `--dtype f32|bf16` (bf16 by default on a gpu),
//! `--context N` (cache length, default 2048), `--prompt TEXT` (repeat for a batch),
//! `--max-new N`, `--temperature T` (0 is greedy), `--top-p P`, `--top-k K`, `--seed S`;
//! `--warmup` runs the prompts once first so the timings leave out kernel compilation.
//! `--logits FILE` writes the `f32` logits of the first prompt, `[time, vocab]`, and its
//! greedy next tokens. `--profile FILE` writes a Chrome trace of the timed run and prints
//! where its time went.
//!
//! `--finetune FILE` trains LoRA adapters of `--rank` (default 8) on the query and value
//! projections over random `--seq`-token windows (default 128) of the text in FILE for
//! `--steps` steps at `--lr`, then generates from the adapted model.

use std::cmp::Reverse;
use std::env;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::process;
use std::str::FromStr;
use std::time::Instant;

use cetana::DType;
use cetana::device::Device;
use cetana::nn::functional::{NllConfig, cross_entropy};
use cetana::optim::{Adam, AdamConfig, Optimizer, clip_grad_norm, lr_tensor};
use cetana::profiler;
use cetana::tensor::{SampleConfig, Tensor};
use cetana::trace::value_and_grad;
use cetana::tree;

use generate::{Generator, generate_batch};
use model::{Adapters, Llama, LlamaOptions};
use tokenizer::Tokenizer;

mod config;
mod error;
mod generate;
mod model;
mod tokenizer;
mod weights;

struct Failure(String);

impl<E: Error> From<E> for Failure {
    fn from(error: E) -> Self {
        Failure(error.to_string())
    }
}

fn flag(name: &str) -> Option<String> {
    let args: Vec<String> = env::args().collect();
    let at = args.iter().position(|a| a == name)?;
    args.get(at + 1).cloned()
}

fn flags(name: &str) -> Vec<String> {
    let args: Vec<String> = env::args().collect();
    args.windows(2)
        .filter(|w| w[0] == name)
        .map(|w| w[1].clone())
        .collect()
}

fn number<T: FromStr>(name: &str, default: T) -> Result<T, Failure> {
    match flag(name) {
        None => Ok(default),
        Some(text) => text
            .parse()
            .map_err(|_| Failure(format!("bad value for {name}: {text}"))),
    }
}

fn pick_device() -> Result<Device, Failure> {
    let name = flag("--device").unwrap_or_else(|| "cpu".into());
    match name.as_str() {
        "cpu" => Ok(Device::cpu()),
        #[cfg(feature = "gpu")]
        gpu if gpu.starts_with("gpu") => {
            let ordinal = gpu.strip_prefix("gpu:").map_or(Ok(0), str::parse::<usize>);
            let ordinal = ordinal.map_err(|_| Failure(format!("bad device {gpu}")))?;
            Ok(Device::gpu(ordinal)?)
        }
        other => Err(Failure(format!("unknown device {other}"))),
    }
}

fn ids_i32(ids: &[u32]) -> Vec<i32> {
    ids.iter().map(|&id| id as i32).collect()
}

fn write_logits(model: &Llama, prompt: &[i32], path: &str) -> Result<(), Failure> {
    let device = model.device();
    let ids = Tensor::from_slice(prompt, &[1, prompt.len()], &device)?;
    let logits = model.logits(&ids)?.to(&Device::cpu())?;
    let logits = logits.to_dtype(DType::F32)?;
    let vocab = logits.dims()[2];
    let flat = logits.to_vec::<f32>()?;
    let top: Vec<usize> = flat
        .chunks(vocab)
        .map(|row| (0..vocab).fold(0, |b, j| if row[j] > row[b] { j } else { b }))
        .collect();
    println!("greedy next tokens: {top:?}");
    let bytes: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(path, bytes).map_err(|e| Failure(format!("{path}: {e}")))?;
    Ok(())
}

fn finetune(model: &Llama, tokenizer: &Tokenizer, path: &str) -> Result<Llama, Failure> {
    let text = fs::read_to_string(path).map_err(|e| Failure(format!("{path}: {e}")))?;
    let tokens = ids_i32(&tokenizer.encode(&text, false)?);
    let seq: usize = number("--seq", 128)?;
    let steps: usize = number("--steps", 50)?;
    let rank: usize = number("--rank", 8)?;
    if tokens.len() <= seq + 1 {
        return Err(Failure(format!(
            "{path} has {} tokens, fewer than --seq {seq} + 1",
            tokens.len()
        )));
    }
    let mut adapted = model.clone();
    adapted.add_lora(rank, 2.0 * rank as f64, 7)?;
    let mut adapters = adapted.adapters();
    let count: usize = tree::leaves(&adapters).iter().map(Tensor::numel).sum();
    println!("lora rank {rank}: {count} trainable weights");
    let adam = Adam::new(AdamConfig {
        decoupled_weight_decay: true,
        ..AdamConfig::default()
    })?;
    let mut state = adam.init(&adapters)?;
    let lr = lr_tensor(number("--lr", 1e-4)?)?;
    let step_fn = value_and_grad(
        |adapters: &Adapters, (ids, targets): &(Tensor, Tensor)| -> Result<Tensor, Failure> {
            let logits = adapted.with_adapters(adapters)?.logits(ids)?;
            let logits = logits.to_dtype(DType::F32)?;
            Ok(cross_entropy(&logits, targets, &NllConfig::default())?)
        },
    );
    let device = model.device();
    let mut seed: u64 = number("--seed", 0)?;
    let started = Instant::now();
    for step in 0..steps {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let start = (seed >> 33) as usize % (tokens.len() - seq - 1);
        let window = &tokens[start..start + seq + 1];
        let batch = (
            Tensor::from_slice(&window[..seq], &[1, seq], &device)?,
            Tensor::from_slice(&window[1..], &[1, seq], &device)?,
        );
        let (loss, grads) = step_fn(&adapters, &batch)?;
        let (grads, _) = clip_grad_norm(&grads, 1.0)?;
        adam.update(&mut state, &mut adapters, &grads, &lr)?;
        if step % 10 == 0 || step + 1 == steps {
            println!("step {step:4}  loss {:.4}", loss.item::<f32>()?);
        }
    }
    let secs = started.elapsed().as_secs_f64();
    println!(
        "fine-tune: {steps} steps in {secs:.1}s, {:.0} tok/s",
        (steps * seq) as f64 / secs
    );
    Ok(adapted.with_adapters(&adapters)?)
}

fn run() -> Result<(), Failure> {
    let dir = flag("--model").ok_or(Failure("--model DIR is required".into()))?;
    let device = pick_device()?;
    let default_dtype = if device == Device::cpu() {
        "f32"
    } else {
        "bf16"
    };
    let dtype = match flag("--dtype").as_deref().unwrap_or(default_dtype) {
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        other => return Err(Failure(format!("unknown dtype {other}"))),
    };
    let tokenizer = Tokenizer::load(format!("{dir}/tokenizer.json"))?;
    let started = Instant::now();
    let options = LlamaOptions {
        dtype,
        context: number("--context", 2048)?,
    };
    let mut model = Llama::load(&dir, options, &device)?;
    let c = model.config();
    println!(
        "loaded {} layers, {} heads ({} kv) of {}, vocab {} in {:.1}s",
        c.layers,
        c.heads,
        c.kv_heads,
        c.head_dim,
        c.vocab_size,
        started.elapsed().as_secs_f64()
    );
    let mut prompts = flags("--prompt");
    if prompts.is_empty() {
        prompts.push("The capital of France is".into());
    }
    let encoded: Vec<Vec<i32>> = prompts
        .iter()
        .map(|p| Ok(ids_i32(&tokenizer.encode(p, true)?)))
        .collect::<Result<_, Failure>>()?;
    if let Some(path) = flag("--logits") {
        write_logits(&model, &encoded[0], &path)?;
    }
    if let Some(path) = flag("--finetune") {
        model = finetune(&model, &tokenizer, &path)?;
        model.merge_lora()?;
    }
    let params = SampleConfig {
        temperature: number("--temperature", 0.7)?,
        top_p: number("--top-p", 0.9)?,
        top_k: number("--top-k", 0)?,
        seed: number("--seed", 0)?,
        step: 0,
    };
    let generator = Generator::new(params);
    let max_new: usize = number("--max-new", 32)?;
    let stop = model.config().eos_tokens.clone();
    let rows: Vec<&[i32]> = encoded.iter().map(Vec::as_slice).collect();
    if env::args().any(|a| a == "--warmup") {
        generate_batch(&model, &generator, &rows, 4, &[])?;
    }
    let profiling = flag("--profile").is_some();
    if profiling {
        profiler::enable();
    }
    let launched = profiler::launches();
    let downloads = profiler::downloads();
    let allocations = allocation_count(&device);
    let out = generate_batch(&model, &generator, &rows, max_new, &stop)?;
    let launched = profiler::launches() - launched;
    let downloads = profiler::downloads() - downloads;
    let allocations = allocation_count(&device) - allocations;
    for (prompt, tokens) in prompts.iter().zip(&out.tokens) {
        let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        println!("--- {prompt}{}", tokenizer.decode(&ids, true));
    }
    let longest = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    let drawn: usize = out.tokens.iter().map(Vec::len).max().unwrap_or(0);
    let prefill = out.prefill.as_secs_f64();
    let decode = out.decode.as_secs_f64();
    println!(
        "prefill {} x {longest} tokens in {:.1} ms ({:.0} tok/s); decode {} x {} tokens at {:.1} steps/s ({:.0} tok/s)",
        rows.len(),
        prefill * 1e3,
        (rows.len() * longest) as f64 / prefill,
        rows.len(),
        drawn.saturating_sub(1),
        drawn.saturating_sub(1) as f64 / decode,
        (rows.len() * drawn.saturating_sub(1)) as f64 / decode,
    );
    if launched > 0 {
        let per = |n: u64| n as f64 / drawn.max(1) as f64;
        println!(
            "per forward pass: {:.0} kernel launches, {:.1} host reads, {:.1} buffer allocations",
            per(launched),
            per(downloads),
            per(allocations),
        );
    }
    if profiling {
        profiler::disable();
        if let Some(path) = flag("--profile") {
            profiler::write_trace(Path::new(&path))?;
        }
        report_kernels(prefill + decode);
    }
    Ok(())
}

fn allocation_count(device: &Device) -> u64 {
    match device {
        #[cfg(feature = "gpu")]
        Device::Gpu(gpu) => gpu.memory_stats().allocation_count,
        _ => 0,
    }
}

fn report_kernels(wall: f64) {
    let mut stats = profiler::kernel_stats();
    stats.sort_by_key(|stat| Reverse(stat.gpu_ns.max(stat.host_ns)));
    let device: u64 = stats.iter().map(|s| s.gpu_ns).sum();
    let host: u64 = stats.iter().map(|s| s.host_ns).sum();
    println!(
        "wall {:.1} ms, device {:.1} ms, launch host {:.1} ms",
        wall * 1e3,
        device as f64 / 1e6,
        host as f64 / 1e6
    );
    for stat in stats.iter().take(20) {
        println!(
            "{:<36} {:>7} launches {:>9.3} ms host {:>9.3} ms device",
            stat.name,
            stat.launches,
            stat.host_ns as f64 / 1e6,
            stat.gpu_ns as f64 / 1e6
        );
    }
}

fn main() {
    if let Err(Failure(message)) = run() {
        eprintln!("error: {message}");
        process::exit(1);
    }
}
