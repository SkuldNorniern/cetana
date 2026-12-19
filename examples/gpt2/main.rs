//! Train a small GPT-2 on byte-level text.
//!
//! ```text
//! cargo run --release --example gpt2 --features gpu -- --device gpu --dtype bf16
//! ```
//!
//! Flags: `--device cpu|gpu|gpu:N`, `--dtype f32|bf16`, `--data FILE` (default: generated
//! sentences), `--steps`, `--batch`, `--block`, `--layers`, `--heads`, `--embd`, `--lr`,
//! `--log-every`, `--seed`.

mod data;
mod model;

use std::env;
use std::error::Error;
use std::process;
use std::str::FromStr;
use std::time::Instant;

use cetana::DType;
use cetana::autodiff::no_grad;
use cetana::device::Device;
#[cfg(feature = "gpu")]
use cetana::device::prof_report;
use cetana::optim::{AdamConfig, AdamW, Cosine, LrSchedule, Optimizer, clip_grad_norm};

use data::Corpus;
use model::{Config, Gpt};

pub struct Failure(pub String);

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

#[cfg(feature = "gpu")]
fn report_profile(step: usize) {
    let report = prof_report();
    if (1..3).contains(&step) {
        println!("step {} profile: {report}", step + 1);
    }
}

#[cfg(not(feature = "gpu"))]
fn report_profile(_step: usize) {}

fn main() {
    if let Err(Failure(message)) = run() {
        eprintln!("error: {message}");
        process::exit(1);
    }
}

fn run() -> Result<(), Failure> {
    let device = pick_device()?;
    let dtype = match flag("--dtype").as_deref() {
        None | Some("f32") => DType::F32,
        Some("bf16") => DType::BF16,
        Some(other) => return Err(Failure(format!("unknown dtype {other}"))),
    };
    let steps: usize = number("--steps", 300)?;
    let batch: usize = number("--batch", 16)?;
    let log_every: usize = number("--log-every", 20)?;
    let lr: f64 = number("--lr", 3e-3)?;
    let seed: u64 = number("--seed", 1)?;
    let config = Config {
        vocab: 256,
        block: number("--block", 64)?,
        layers: number("--layers", 4)?,
        heads: number("--heads", 4)?,
        embd: number("--embd", 128)?,
    };
    if config.embd % config.heads != 0 {
        return Err(Failure("embd must be divisible by heads".into()));
    }

    let mut corpus = Corpus::load(flag("--data").as_deref(), seed)?;
    let model = Gpt::new(config, dtype, &device)?;
    println!(
        "{} bytes, {} parameters, {dtype:?} on {device:?}",
        corpus.len(),
        model.param_count()
    );

    let params = model.parameters();
    let mut optimizer = AdamW::new(
        params.clone(),
        AdamConfig {
            lr,
            weight_decay: 0.01,
            beta2: 0.99,
            ..AdamConfig::default()
        },
    )?;
    let schedule = Cosine {
        base: lr,
        min: lr / 10.0,
        warmup_steps: steps / 20,
        total_steps: steps,
    };

    let tokens_per_step = batch * config.block;
    let profile = env::var("ZEN_PROF").is_ok();
    let mut window = Instant::now();
    for step in 0..steps {
        schedule.apply(&mut optimizer, step);
        let (ids, targets) = corpus.batch(batch, config.block, false, &device)?;
        optimizer.zero_grad();
        let loss = model.loss(&ids, &targets)?;
        loss.backward()?;
        clip_grad_norm(&params, 1.0)?;
        optimizer.step()?;

        if profile {
            report_profile(step);
        }

        if (step + 1) % log_every == 0 || step == 0 {
            let value = loss.value().item::<f32>()?;
            let done = if step == 0 { 1 } else { log_every };
            let rate = (done * tokens_per_step) as f64 / window.elapsed().as_secs_f64();
            println!(
                "step {:5}  loss {value:.4}  lr {:.2e}  {rate:.0} tokens/s",
                step + 1,
                optimizer.lr()
            );
            window = Instant::now();
        }
    }

    let _guard = no_grad();
    let mut total = 0.0;
    for _ in 0..10 {
        let (ids, targets) = corpus.batch(batch, config.block, true, &device)?;
        total += model.loss(&ids, &targets)?.value().item::<f32>()?;
    }
    println!("validation loss {:.4}", total / 10.0);
    Ok(())
}
