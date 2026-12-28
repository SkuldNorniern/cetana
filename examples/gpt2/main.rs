//! Train a small GPT-2 on byte-level text.
//!
//! ```text
//! cargo run --release --example gpt2 --features gpu -- --device gpu --dtype bf16
//! ```
//!
//! Flags: `--device cpu|gpu|gpu:N`, `--dtype f32|bf16`, `--data FILE` (default: generated
//! sentences), `--save FILE` (checkpoint written after training), `--steps`, `--batch`, `--block`, `--layers`, `--heads`, `--embd`, `--lr`,
//! `--log-every`, `--seed`, `--vocab` (output classes, at least the 256 byte values; larger
//! sizes the embedding and head like a real tokenizer would), `--ce-chunk N` (the loss takes
//! the head and cross entropy `N` rows at a time, so the full logits never exist), `--bucket-mb` (gradient bucket size for `--ddp`), `--prefetch` (blocks `--shard parameters` gathers ahead, default 2).
//!
//! `--profile FILE` records a scoped profile of the run and writes it as a Chrome trace (open in
//! `chrome://tracing` or Perfetto), then prints the kernels that took longest, on the device
//! when it has timestamps and on the host otherwise.
//!
//! `--load FILE` reads a checkpoint before anything else (and skips training unless `--steps`
//! is given). `--generate N` then continues `--prompt TEXT` by N bytes from a key-value cache,
//! drawn with `--temperature` (0 is greedy), `--top-k`, `--top-p` and `--gen-seed`, and reports
//! prefill and decode speed.
//!
//! A training step is one function, `step(params, optimizer state, batch) -> (params,
//! optimizer state, loss)`, run eagerly by default. `--jit` traces the whole step (forward,
//! backward, gradient reduction, clipping and the optimizer update) once into an optimised
//! graph (elementwise chains fused into single kernels on a device); on a device its kernel
//! launches are recorded on the first step and replayed after that. The run ends with the
//! mean kernel launches per step.
//! `--remat` recomputes each transformer block's activations during the backward pass
//! instead of keeping them, eager or with `--jit`.
//!
//! Data-parallel training: `--ddp local:N` runs N ranks as threads of this process, rank `r` on
//! `gpu:r` (or all on cpu), and `--ddp join` joins a group over TCP from `CETANA_MASTER_ADDR`,
//! `CETANA_RANK`, `CETANA_WORLD_SIZE` and `CETANA_JOIN_TOKEN` (64 hex digits), one process per
//! host with one rank on the device given by `--device`, or `--ddp join:N` with N ranks on
//! `gpu:0..N`. `--batch` is per rank; the global batch is `batch * ranks`, so the loss curve
//! matches one rank run with the global batch.
//!
//! `--shard optimizer|parameters` splits memory across the ranks of a `--ddp` group:
//! `optimizer` keeps a slice of the Adam state per rank and reduce-scatters gradients into
//! slices, `parameters` also keeps parameters as slices, gathering each transformer block
//! while it runs and again in the backward pass, which recomputes the block, unless
//! `--keep-gathered` holds the gathered blocks until the backward pass. The loss curve
//! matches plain `--ddp`.
//!
//! `--tp N` splits every layer across N ranks (attention heads, the MLP, the embedding and
//! the output head by vocabulary), `--pp N` splits the blocks into N pipeline stages that
//! train `--microbatches M` microbatches per step under `--schedule 1f1b|gpipe`. They compose
//! with each other and with `--ddp local:D` (`D * N_pp * N_tp` threads, rank `r` on `gpu:r`)
//! or `--ddp join:N` (the world split into replicas of `N_pp * N_tp` ranks). `--batch` is per data-parallel replica. Gradients are not clipped, and
//! these modes do not combine with `--shard`, `--jit`, `--grad-scaler`, `--load`, `--save`,
//! `--generate`, or `--remat` with `--tp`.

mod data;
mod error;
mod model;
mod parallel;

const VALIDATION_BATCHES: usize = 10;

use std::cmp::Reverse;
use std::env;
use std::path::Path;
use std::process;
use std::str::FromStr;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use cetana::DType;
use cetana::checkpoint::{load_tree, save_tree};
use cetana::data::{DataLoader, DistributedSampler, TokenBuffer, TokenDataset, TokenWidth};
use cetana::device::Device;
use cetana::distributed::{
    Config as JoinConfig, DEFAULT_BUCKET_BYTES, DEFAULT_PREFETCH, DataParallel, Group, Mesh,
    ReduceOp, Schedule, Shard,
};
use cetana::nn::KvCache;
use cetana::optim::{
    Adam, AdamConfig, Cosine, GradScaler, Hyper, LrSchedule, Optimizer, ScalerConfig, ScalerState,
};
use cetana::profiler;
use cetana::tensor::{SampleConfig, Tensor};
use cetana::trace::{jit, value_and_grad, value_and_grad_aux};
use cetana::tree::{Tree, from_leaves, leaves, map};

use error::Gpt2Error;
use model::{Config, Gpt, UnitGpt};

fn flag(name: &str) -> Option<String> {
    let args: Vec<String> = env::args().collect();
    let at = args.iter().position(|a| a == name)?;
    args.get(at + 1).cloned()
}

fn number<T: FromStr>(name: &'static str, default: T) -> Result<T, Gpt2Error> {
    match flag(name) {
        None => Ok(default),
        Some(text) => text
            .parse()
            .map_err(|_| Gpt2Error::Flag { name, value: text }),
    }
}

fn pick_device() -> Result<Device, Gpt2Error> {
    let name = flag("--device").unwrap_or_else(|| "cpu".into());
    match name.as_str() {
        "cpu" => Ok(Device::cpu()),
        #[cfg(feature = "gpu")]
        gpu if gpu.starts_with("gpu") => {
            let ordinal = gpu.strip_prefix("gpu:").map_or(Ok(0), str::parse::<usize>);
            let ordinal = ordinal.map_err(|_| Gpt2Error::Flag {
                name: "--device",
                value: gpu.into(),
            })?;
            Ok(Device::gpu(ordinal)?)
        }
        other => Err(Gpt2Error::Flag {
            name: "--device",
            value: other.into(),
        }),
    }
}

struct Options {
    dtype: DType,
    steps: usize,
    batch: usize,
    log_every: usize,
    lr: f64,
    seed: u64,
    config: Config,
    data: Option<String>,
    bucket_bytes: usize,
    jit: bool,
    master_weights: bool,
    shard: Shard,
    prefetch: usize,
    grad_scaler: bool,
    save: Option<String>,
    profile: Option<String>,
    load: Option<String>,
    generate: usize,
    prompt: String,
    sampling: SampleConfig,
    tp: usize,
    pp: usize,
    microbatches: usize,
    schedule: Schedule,
}

impl Options {
    fn from_flags() -> Result<Options, Gpt2Error> {
        let dtype = match flag("--dtype").as_deref() {
            None | Some("f32") => DType::F32,
            Some("bf16") => DType::BF16,
            Some(other) => {
                return Err(Gpt2Error::Flag {
                    name: "--dtype",
                    value: other.into(),
                });
            }
        };
        let config = Config {
            vocab: number("--vocab", 256)?,
            block: number("--block", 64)?,
            layers: number("--layers", 4)?,
            heads: number("--heads", 4)?,
            embd: number("--embd", 128)?,
            remat: env::args().any(|a| a == "--remat"),
            ce_chunk: number("--ce-chunk", 0)?,
        };
        if config.vocab < 256 {
            return Err(Gpt2Error::VocabTooSmall {
                vocab: config.vocab,
            });
        }
        if config.heads == 0 || config.embd % config.heads != 0 {
            return Err(Gpt2Error::HeadsDoNotDivide {
                embd: config.embd,
                heads: config.heads,
            });
        }
        let load = flag("--load");
        Ok(Options {
            dtype,
            steps: number("--steps", if load.is_some() { 0 } else { 300 })?,
            batch: number("--batch", 16)?,
            log_every: number("--log-every", 20)?,
            lr: number("--lr", 3e-3)?,
            seed: number("--seed", 1)?,
            config,
            data: flag("--data"),
            bucket_bytes: number("--bucket-mb", DEFAULT_BUCKET_BYTES >> 20)? << 20,
            jit: env::args().any(|a| a == "--jit"),
            master_weights: env::args().any(|a| a == "--master-weights"),
            shard: match flag("--shard").as_deref() {
                None | Some("none") => Shard::Replicated,
                Some("optimizer") => Shard::Optimizer,
                Some("parameters") => Shard::Parameters {
                    reshard_after_forward: !env::args().any(|a| a == "--keep-gathered"),
                },
                Some(other) => {
                    return Err(Gpt2Error::Flag {
                        name: "--shard",
                        value: other.into(),
                    });
                }
            },
            prefetch: number("--prefetch", DEFAULT_PREFETCH)?,
            grad_scaler: env::args().any(|a| a == "--grad-scaler"),
            save: flag("--save"),
            profile: flag("--profile"),
            load,
            generate: number("--generate", 0)?,
            prompt: flag("--prompt").unwrap_or_else(|| "The ".into()),
            sampling: SampleConfig {
                temperature: number("--temperature", 0.8)?,
                top_k: number("--top-k", 40)?,
                top_p: number("--top-p", 0.95)?,
                seed: number("--gen-seed", 1)?,
                step: 0,
            },
            tp: number("--tp", 1)?,
            pp: number("--pp", 1)?,
            microbatches: number("--microbatches", 4)?,
            schedule: match flag("--schedule").as_deref() {
                None | Some("1f1b") => Schedule::OneFOneB,
                Some("gpipe") => Schedule::GPipe,
                Some(other) => {
                    return Err(Gpt2Error::Flag {
                        name: "--schedule",
                        value: other.into(),
                    });
                }
            },
        })
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        process::exit(1);
    }
}

fn run() -> Result<(), Gpt2Error> {
    let options = Options::from_flags()?;
    if options.tp > 1 || options.pp > 1 {
        return run_parallel(&options);
    }
    match ranks(1)? {
        None => train(&options, None, &pick_device()?),
        Some(groups) => on_ranks(groups, |group| {
            let device = group.device().clone();
            train(&options, Some(group), &device)
        }),
    }
}

/// The ranks `--ddp` asks for, `per` of them for every replica `local:N` names; `None`
/// without `--ddp`.
fn ranks(per: usize) -> Result<Option<Vec<Group>>, Gpt2Error> {
    let Some(mode) = flag("--ddp") else {
        return Ok(None);
    };
    if mode == "join" {
        return Ok(Some(Group::join(
            &JoinConfig::from_env()?,
            &[pick_device()?],
        )?));
    }
    let (join, count) = match (mode.strip_prefix("join:"), mode.strip_prefix("local:")) {
        (Some(count), _) => (true, count),
        (_, Some(count)) => (false, count),
        _ => {
            return Err(Gpt2Error::Flag {
                name: "--ddp",
                value: mode,
            });
        }
    };
    let Some(count) = count.parse::<usize>().ok().filter(|&n| n >= 1) else {
        return Err(Gpt2Error::Flag {
            name: "--ddp",
            value: mode,
        });
    };
    let count = if join { count } else { count * per };
    Ok(Some(local_ranks(count, join)?))
}

/// `count` ranks on `gpu:0..count`, or all on the cpu, in this process or joined with the
/// other processes.
fn local_ranks(count: usize, join: bool) -> Result<Vec<Group>, Gpt2Error> {
    let on_gpu = flag("--device").is_none_or(|name| name != "cpu");
    queued_dispatch(on_gpu, count);
    let devices = (0..count)
        .map(|r| rank_device(on_gpu, r))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(match join {
        true => Group::join(&JoinConfig::from_env()?, &devices)?,
        false => Group::local(&devices)?,
    })
}

/// `body` run on every group, each on a thread of its own.
fn on_ranks(
    groups: Vec<Group>,
    body: impl Fn(Group) -> Result<(), Gpt2Error> + Sync,
) -> Result<(), Gpt2Error> {
    let outcomes: Vec<Result<(), Gpt2Error>> = thread::scope(|scope| {
        let handles: Vec<_> = groups
            .into_iter()
            .map(|group| {
                let body = &body;
                scope.spawn(move || body(group))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or(Err(Gpt2Error::RankPanicked)))
            .collect()
    });
    outcomes.into_iter().collect()
}

#[cfg(feature = "gpu")]
fn first_step_peak(device: &Device) -> u64 {
    match device {
        Device::Gpu(gpu) => {
            let peak = gpu.memory_stats().peak_allocated_bytes;
            gpu.reset_peak_memory_stats();
            peak
        }
        _ => 0,
    }
}

#[cfg(not(feature = "gpu"))]
fn first_step_peak(_device: &Device) -> u64 {
    0
}

#[cfg(feature = "gpu")]
fn report_peak(rank: usize, device: &Device, first: u64) {
    if let Device::Gpu(gpu) = device {
        let stats = gpu.memory_stats();
        println!(
            "rank {rank} peak {} MiB allocated ({} MiB after the first step), {} MiB reserved",
            stats.peak_allocated_bytes.max(first) >> 20,
            stats.peak_allocated_bytes >> 20,
            stats.reserved_bytes >> 20
        );
    }
}

#[cfg(not(feature = "gpu"))]
fn report_peak(_rank: usize, _device: &Device, _first: u64) {}

fn queued_dispatch(on_gpu: bool, world: usize) {
    if on_gpu && world > 1 && env::var_os("AMD_DIRECT_DISPATCH").is_none() {
        // Launches from several threads of one process contend on a lock in direct
        // dispatch and starve all but one thread; queued dispatch avoids it. Set before
        // any thread or device exists.
        // SAFETY: no other thread is running yet and the runtime is not loaded.
        unsafe { env::set_var("AMD_DIRECT_DISPATCH", "0") };
    }
}

fn run_parallel(options: &Options) -> Result<(), Gpt2Error> {
    let (tp, pp) = (options.tp, options.pp);
    let config = options.config;
    if tp == 0 || config.heads % tp != 0 || (4 * config.embd) % tp != 0 || config.vocab % tp != 0 {
        return Err(Gpt2Error::TpDoesNotDivide { tp });
    }
    if pp == 0 || config.layers < pp {
        return Err(Gpt2Error::TooFewLayers {
            layers: config.layers,
            pp,
        });
    }
    if pp > 1 && (options.microbatches == 0 || options.batch % options.microbatches != 0) {
        return Err(Gpt2Error::MicrobatchesDoNotDivide {
            microbatches: options.microbatches,
            batch: options.batch,
        });
    }
    if tp > 1 && config.remat {
        return Err(Gpt2Error::RematWithTp);
    }
    if options.shard != Shard::Replicated
        || options.jit
        || options.grad_scaler
        || options.master_weights
        || options.load.is_some()
        || options.save.is_some()
        || options.generate > 0
    {
        return Err(Gpt2Error::ParallelConflict);
    }
    let parallelism = parallel::Parallelism {
        microbatches: options.microbatches,
        schedule: options.schedule,
    };
    let groups = match ranks(pp * tp)? {
        Some(groups) => groups,
        None => local_ranks(pp * tp, false)?,
    };
    on_ranks(groups, |group| {
        let mesh = Mesh::new(&group, group.size() / (pp * tp), pp, tp)?;
        parallel::train(options, &parallelism, &mesh, group.device())
    })
}

#[cfg(feature = "gpu")]
fn rank_device(on_gpu: bool, rank: usize) -> Result<Device, Gpt2Error> {
    if on_gpu {
        Ok(Device::gpu(rank)?)
    } else {
        Ok(Device::cpu())
    }
}

#[cfg(not(feature = "gpu"))]
fn rank_device(_on_gpu: bool, _rank: usize) -> Result<Device, Gpt2Error> {
    Ok(Device::cpu())
}

fn mean_across_ranks(group: Option<&Group>, value: &Tensor) -> Result<f32, Gpt2Error> {
    match group {
        Some(group) => Ok(group
            .all_reduce(value, ReduceOp::Mean)
            .wait()?
            .item::<f32>()?),
        None => Ok(value.item::<f32>()?),
    }
}

/// A model the training step can run: the full [`Gpt`] or its sharded form.
pub trait Model: Tree + Send + 'static {
    fn loss(&self, ids: &Tensor, targets: &Tensor) -> Result<Tensor, Gpt2Error>;
}

impl Model for Gpt {
    fn loss(&self, ids: &Tensor, targets: &Tensor) -> Result<Tensor, Gpt2Error> {
        Ok(Gpt::loss(self, ids, targets)?)
    }
}

impl Model for UnitGpt {
    fn loss(&self, ids: &Tensor, targets: &Tensor) -> Result<Tensor, Gpt2Error> {
        Ok(UnitGpt::loss(self, ids, targets)?)
    }
}

/// Everything one training step changes.
type Carry<M, S> = (M, S, Option<ScalerState>);
/// One step's data: token ids, targets and the learning rate.
type Batch = (Tensor, Tensor, Tensor);

struct Trainer<O> {
    /// Clips the gradients itself.
    optimizer: O,
    scaler: Option<GradScaler>,
}

impl<O: Optimizer> Trainer<O> {
    /// One training step: forward, backward, gradient sync and clipping, and the update.
    fn step<M: Model>(
        &self,
        (mut model, mut state, scaled): Carry<M, O::State>,
        (ids, targets, lr): &Batch,
    ) -> Result<(Carry<M, O::State>, Tensor), Gpt2Error> {
        let batch = (ids.clone(), targets.clone());
        match (&self.scaler, &scaled) {
            (Some(scaler), Some(scaled)) => {
                let loss = |m: &M,
                            (ids, targets): &(Tensor, Tensor)|
                 -> Result<(Tensor, Tensor), Gpt2Error> {
                    let loss = m.loss(ids, targets)?;
                    Ok((scaler.scale(scaled, &loss)?, loss))
                };
                let ((_, loss), grads) = value_and_grad_aux(loss)(&model, &batch)?;
                let (grads, found_inf) = scaler.unscale(scaled, &grads)?;
                let mut scaled = scaled.clone();
                self.optimizer
                    .update(&mut state, &mut model, &grads, lr, Some(&found_inf))?;
                scaler.update(&mut scaled, &found_inf)?;
                Ok(((model, state, Some(scaled)), loss))
            }
            _ => {
                let loss = |m: &M, (ids, targets): &(Tensor, Tensor)| m.loss(ids, targets);
                let (loss, grads) = value_and_grad(loss)(&model, &batch)?;
                self.optimizer
                    .update(&mut state, &mut model, &grads, lr, None)?;
                Ok(((model, state, None), loss))
            }
        }
    }
}

fn adam(options: &Options, max_grad_norm: Option<f64>) -> Result<Adam, Gpt2Error> {
    Ok(Adam::new(AdamConfig {
        beta2: 0.99,
        decoupled_weight_decay: true,
        master_weights: options.master_weights,
        max_grad_norm,
        ..AdamConfig::default()
    })?)
}

/// Weight decay on matrices only.
fn decay(_name: &str, leaf: &Tensor) -> Hyper {
    match leaf.rank() >= 2 {
        true => Hyper::decay(0.01),
        false => Hyper::default(),
    }
}

fn train(options: &Options, group: Option<Group>, device: &Device) -> Result<(), Gpt2Error> {
    let world = group.as_ref().map_or(1, Group::size);
    if options.shard != Shard::Replicated && world == 1 {
        return Err(Gpt2Error::ShardWithoutRanks);
    }
    let mut model = Gpt::new(options.config, options.dtype, device)?;
    if let Some(path) = &options.load {
        model = load_tree(path, &model, device)?.0;
    }
    let scaler = options
        .grad_scaler
        .then(|| GradScaler::new(ScalerConfig::default()))
        .transpose()?;
    let whole = |m: &Gpt| Ok(from_leaves(m, leaves(m))?);
    let Some(group) = group.filter(|_| world > 1) else {
        let trainer = Trainer {
            optimizer: adam(options, Some(1.0))?,
            scaler,
        };
        return run_steps(options, None, device, trainer, model, whole);
    };
    let dp = DataParallel::new(&group, adam(options, None)?, options.shard)
        .bucket_bytes(options.bucket_bytes)
        .prefetch(options.prefetch)
        .max_grad_norm(1.0);
    let trainer = Trainer {
        optimizer: dp.clone(),
        scaler,
    };
    match options.shard {
        Shard::Parameters { .. } => {
            let model = UnitGpt::new(&dp, model)?;
            let full = |m: &UnitGpt| Ok(m.full()?);
            run_steps(options, Some(group), device, trainer, model, full)
        }
        _ => {
            let model = dp.replicate(&model)?;
            run_steps(options, Some(group), device, trainer, model, whole)
        }
    }
}

fn run_steps<M, O>(
    options: &Options,
    group: Option<Group>,
    device: &Device,
    trainer: Trainer<O>,
    model: M,
    finish: impl Fn(&M) -> Result<Gpt, Gpt2Error>,
) -> Result<(), Gpt2Error>
where
    M: Model,
    O: Optimizer + Send + Sync + 'static,
    O::State: Send + 'static,
{
    let Options {
        steps,
        batch,
        log_every,
        lr,
        seed,
        config,
        dtype,
        ..
    } = *options;
    let (rank, world) = group.as_ref().map_or((0, 1), |g| (g.rank(), g.size()));
    let lead = rank == 0;

    let tokens = match options.data.as_deref() {
        Some(path) => TokenBuffer::from_file(path, TokenWidth::U8)?,
        None => TokenBuffer::from_bytes(data::generated(200_000, seed).as_bytes(), TokenWidth::U8)?,
    };
    let (train, validation) = tokens.split(tokens.len() / 10 * 9)?;
    let loader =
        |tokens: TokenBuffer, windows: usize, seed: u64| -> Result<DataLoader, Gpt2Error> {
            let dataset = TokenDataset::random(tokens, config.block, windows, seed)?;
            Ok(DataLoader::new(dataset, batch, device)?
                .sampler(DistributedSampler::new(rank, world)?)
                .drop_last(true)
                .workers(1))
        };
    let train = loader(train, steps * batch * world, seed)?;
    let validation = loader(validation, VALIDATION_BATCHES * batch * world, seed + 1)?;
    let mut batches = train.iter(0);
    if lead {
        println!(
            "{} bytes, {} parameters, {dtype:?} on {device:?}, {world} rank(s), global batch {}",
            tokens.len(),
            leaves(&model).iter().map(Tensor::numel).sum::<usize>()
                * if matches!(options.shard, Shard::Parameters { .. }) {
                    world
                } else {
                    1
                },
            batch * world
        );
    }

    let scaled = trainer.scaler.map(|s| s.init(device)).transpose()?;
    let schedule = Cosine {
        base: lr,
        min: lr / 10.0,
        warmup_steps: steps / 20,
        total_steps: steps,
    };
    let jitted = options.jit;
    // A jitted step replays recorded device launches, so its scalars live on the device too.
    let on_step_device = |t: &Tensor| -> Result<Tensor, Gpt2Error> {
        Ok(match jitted {
            true => t.to(device)?,
            false => t.clone(),
        })
    };
    let state = map(&trainer.optimizer.init_with(&model, decay)?, on_step_device)?;
    let mut carry: Carry<M, O::State> = (model, state, scaled);
    let trainer = Arc::new(trainer);
    let compiled = jitted.then(|| {
        let trainer = Arc::clone(&trainer);
        jit(
            move |((model, state, scaled), batch): &(Carry<M, O::State>, Batch)| {
                let model = from_leaves(model, leaves(model))?;
                let state = from_leaves(state, leaves(state))?;
                trainer.step((model, state, scaled.clone()), batch)
            },
        )
    });

    let tokens_per_step = batch * world * config.block;
    let warm = (steps / 4).min(10);
    let mut window = Instant::now();
    let mut timed = Instant::now();
    let mut launched = profiler::launches();
    let mut first_peak = 0;
    let tracing = lead && options.profile.is_some();
    if tracing {
        profiler::enable();
    }
    for step in 0..steps {
        let _step = profiler::range("step");
        let rate = schedule.lr(step);
        let [ids, targets] = batches.next().ok_or(Gpt2Error::DataRanOut)??.into_array()?;
        let lr_now = on_step_device(&Tensor::full(&[1], rate, DType::F32, &Device::cpu())?)?;
        let (next, loss) = match &compiled {
            Some(compiled) => compiled.call(&(carry, (ids, targets, lr_now)))?,
            None => trainer.step(carry, &(ids, targets, lr_now))?,
        };
        carry = next;
        if step == 0 {
            first_peak = first_step_peak(device);
        }

        let logging = (step + 1) % log_every == 0 || step == 0;
        if logging || step + 1 == warm || step + 1 == steps {
            let value = mean_across_ranks(group.as_ref(), &loss)?;
            if step + 1 == warm {
                timed = Instant::now();
                launched = profiler::launches();
            }
            if logging && lead {
                let done = if step == 0 { 1 } else { log_every };
                let speed = (done * tokens_per_step) as f64 / window.elapsed().as_secs_f64();
                println!(
                    "step {:5}  loss {value:.4}  lr {rate:.2e}  {speed:.0} tokens/s",
                    step + 1
                );
            }
            if logging {
                window = Instant::now();
            }
        }
    }
    if lead && steps > warm {
        let rate = ((steps - warm) * tokens_per_step) as f64 / timed.elapsed().as_secs_f64();
        println!(
            "mean {rate:.0} tokens/s over the last {} steps",
            steps - warm
        );
        let launches = (profiler::launches() - launched) as f64 / (steps - warm) as f64;
        println!("{launches:.0} kernel launches per step");
    }

    if tracing {
        profiler::disable();
        if let Some(path) = &options.profile {
            profiler::write_trace(Path::new(path))?;
            println!("wrote trace {path}");
        }
        let mut stats = profiler::kernel_stats();
        stats.sort_by_key(|stat| Reverse(stat.gpu_ns.max(stat.host_ns)));
        for stat in stats.iter().take(24) {
            println!(
                "{:<32} {:>8} launches {:>10.3} ms host {:>10.3} ms device",
                stat.name,
                stat.launches,
                stat.host_ns as f64 / 1e6,
                stat.gpu_ns as f64 / 1e6
            );
        }
    }

    report_peak(rank, device, first_peak);
    let model = carry.0;
    let mut total = 0.0;
    for held_out in validation.iter(0) {
        let [ids, targets] = held_out?.into_array()?;
        let loss = model.loss(&ids, &targets)?;
        total += mean_across_ranks(group.as_ref(), &loss)?;
    }
    let full = finish(&model)?;
    if lead {
        println!("validation loss {:.4}", total / VALIDATION_BATCHES as f32);
        if let Some(path) = &options.save {
            save_tree(path, &full, None)?;
            println!("saved {path}");
        }
        if options.generate > 0 {
            sample_text(&full, options)?;
        }
    }
    Ok(())
}

fn sample_text(model: &Gpt, options: &Options) -> Result<(), Gpt2Error> {
    let prompt: Vec<i32> = options.prompt.bytes().map(i32::from).collect();
    if prompt.is_empty() {
        return Err(Gpt2Error::EmptyPrompt);
    }
    let device = model.device();
    let sampling = options.sampling;
    let params = from_leaves(model, leaves(model))?;
    let step = jit(
        move |(cache, ids, pos): &(KvCache, Tensor, Tensor)| -> Result<_, Gpt2Error> {
            let model = &params;
            let mut cache = cache.clone();
            let lengths = pos
                .to_dtype(DType::F32)?
                .add_scalar(1.0)?
                .to_dtype(DType::I32)?;
            let logits = model.forward_at(ids, &mut cache, pos, &lengths)?;
            let vocab = logits.dims()[2];
            let next = logits
                .reshape(&[1, vocab])?
                .sample_logits_at(&sampling, &lengths)?
                .reshape(&[1, 1])?;
            Ok((next, cache, lengths))
        },
    );
    let mut bytes = Vec::with_capacity(options.generate);
    let mut timed = None;
    for round in 0..2 {
        let launched = profiler::launches();
        let started = Instant::now();
        let mut cache = model.new_cache(1)?;
        let ids = Tensor::from_slice(&prompt, &[1, prompt.len()], &device)?;
        let logits = model.forward_cached(&ids, &mut cache, true)?;
        let vocab = logits.dims()[2];
        let first = SampleConfig {
            step: prompt.len() as u64,
            ..sampling
        };
        let mut ids = logits
            .reshape(&[1, vocab])?
            .sample_logits(&first)?
            .reshape(&[1, 1])?;
        let mut pos = Tensor::from_slice(&[prompt.len() as i32], &[1], &device)?;
        let mut drawn = ids.begin_read()?;
        bytes.clear();
        let mut first_token = None;
        let room = cache.max_seq().saturating_sub(prompt.len());
        let total = if round == 0 {
            4
        } else {
            options.generate.min(room)
        };
        for at in 0..total {
            let more = at + 1 < total;
            if more {
                (ids, cache, pos) = step.call(&(cache, ids, pos))?;
            }
            let token = drawn.wait()?;
            bytes.push(token[0]);
            first_token.get_or_insert_with(|| started.elapsed());
            if !more {
                break;
            }
            drawn = ids.begin_read()?;
        }
        let prefill = first_token.unwrap_or_default();
        let launches = profiler::launches() - launched;
        timed = Some((prefill, started.elapsed() - prefill, launches));
    }
    println!("{}{}", options.prompt, String::from_utf8_lossy(&bytes));
    if let Some((prefill, decode, launches)) = timed {
        println!(
            "{} tokens after a {}-token prompt: first in {:.1} ms, then {:.0} tokens/s, {} launches per token",
            bytes.len(),
            prompt.len(),
            prefill.as_secs_f64() * 1e3,
            bytes.len().saturating_sub(1) as f64 / decode.as_secs_f64(),
            launches / bytes.len().max(1) as u64
        );
    }
    Ok(())
}
