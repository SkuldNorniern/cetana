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
//! the head and cross entropy `N` rows at a time, so the full logits never exist), `--bucket-mb` (gradient bucket size for `--ddp`), `--prefetch` (blocks `--zero 3` gathers ahead, default 2).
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
//! `gpu:r` (or all on cpu), and `--ddp tcp` joins a group over TCP from `CETANA_MASTER_ADDR`,
//! `CETANA_RANK`, `CETANA_WORLD_SIZE` and `CETANA_JOIN_TOKEN` (64 hex digits), one process per
//! rank on the device given by `--device`. `--batch` is per rank; the global batch is
//! `batch * ranks`, so the loss curve matches one rank run with the global batch. `--ddp udp`
//! joins the same way but carries gradients in sealed UDP datagrams (`CETANA_UDP_SOCKETS`,
//! `CETANA_UDP_PAYLOAD`, `CETANA_UDP_WINDOW`), and `--ddp shm` through shared memory between
//! processes on one machine (`CETANA_SHM_SLOTS`, `CETANA_SHM_SLOT_BYTES`).
//!
//! `--zero 2|3` shards memory across the ranks of a `--ddp` group: 2 keeps a slice of the
//! Adam state per rank and reduce-scatters gradients into slices, 3 also keeps parameters as
//! slices, gathering each transformer block while it runs and again in the backward pass,
//! which recomputes the block. The loss curve matches plain
//! `--ddp`. It does not combine with `--grad-scaler`.
//!
//! `--tp N` splits every layer across N ranks (attention heads, the MLP, the embedding and
//! the output head by vocabulary), `--pp N` splits the blocks into N pipeline stages that
//! train `--microbatches M` microbatches per step under `--schedule 1f1b|gpipe`. They compose
//! with each other and with `--ddp local:D`; ranks are threads, `D * N_pp * N_tp` in all,
//! rank `r` on `gpu:r`. `--batch` is per data-parallel replica. Gradients are not clipped, and
//! these modes do not combine with `--zero`, `--jit`, `--grad-scaler`, `--load`, `--save`,
//! `--generate`, or `--remat` with `--tp`.

mod data;
mod model;
mod parallel;

const VALIDATION_BATCHES: usize = 10;

use std::cmp::Reverse;
use std::env;
use std::error::Error;
use std::path::Path;
use std::process;
use std::str::FromStr;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use cetana::DType;
use cetana::checkpoint::{load_tree, save_tree};
use cetana::collective::{
    DEFAULT_BUCKET_BYTES, Ddp, Mesh, ProcessGroup, ReduceOp, ShmConfig, TcpConfig, UdpConfig, Zero,
    clip_grad_norm_across,
};
use cetana::data::{DataLoader, DistributedSampler, TokenBuffer, TokenDataset, TokenWidth};
use cetana::device::Device;
use cetana::optim::{
    Adam, AdamConfig, Cosine, GradScaler, Hyper, LrSchedule, Optimizer, ScalerConfig, ScalerState,
    clip_grad_norm,
};
use cetana::parallel::Schedule;
use cetana::profiler;
use cetana::tensor::{SampleConfig, Tensor};
use cetana::trace::{jit, value_and_grad, value_and_grad_aux};
use cetana::tree::{Tree, from_leaves, leaves, map};

use model::{Config, Gpt, ShardedGpt};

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
    zero: Option<u8>,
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
    fn from_flags() -> Result<Options, Failure> {
        let dtype = match flag("--dtype").as_deref() {
            None | Some("f32") => DType::F32,
            Some("bf16") => DType::BF16,
            Some(other) => return Err(Failure(format!("unknown dtype {other}"))),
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
            return Err(Failure("--vocab must cover the 256 byte values".into()));
        }
        if config.embd % config.heads != 0 {
            return Err(Failure("embd must be divisible by heads".into()));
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
            zero: match flag("--zero").as_deref() {
                None => None,
                Some("2") => Some(2),
                Some("3") => Some(3),
                Some(other) => return Err(Failure(format!("bad --zero value {other}"))),
            },
            prefetch: number("--prefetch", 2)?,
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
                Some(other) => return Err(Failure(format!("unknown schedule {other}"))),
            },
        })
    }
}

fn main() {
    if let Err(Failure(message)) = run() {
        eprintln!("error: {message}");
        process::exit(1);
    }
}

fn run() -> Result<(), Failure> {
    let options = Options::from_flags()?;
    if options.tp > 1 || options.pp > 1 {
        return run_parallel(&options);
    }
    match flag("--ddp").as_deref() {
        None => train(&options, None, &pick_device()?),
        Some("tcp") => {
            let group = ProcessGroup::tcp(&TcpConfig::from_env()?)?;
            train(&options, Some(group), &pick_device()?)
        }
        Some("udp") => {
            let mut config = TcpConfig::from_env()?;
            if config.udp.is_none() {
                config.udp = Some(UdpConfig::from_env()?);
            }
            let group = ProcessGroup::tcp(&config)?;
            train(&options, Some(group), &pick_device()?)
        }
        Some("shm") => {
            let mut config = TcpConfig::from_env()?;
            if config.shm.is_none() {
                config.udp = None;
                config.shm = Some(ShmConfig::from_env()?);
            }
            let group = ProcessGroup::tcp(&config)?;
            train(&options, Some(group), &pick_device()?)
        }
        Some(local) => {
            let world = local
                .strip_prefix("local:")
                .and_then(|n| n.parse::<usize>().ok())
                .filter(|&n| n >= 1)
                .ok_or_else(|| Failure(format!("bad --ddp value {local}")))?;
            let on_gpu = flag("--device").is_none_or(|name| name != "cpu");
            queued_dispatch(on_gpu, world);
            let groups = ProcessGroup::local(world)?;
            let outcomes: Vec<Result<(), Failure>> = thread::scope(|scope| {
                let handles: Vec<_> = groups
                    .into_iter()
                    .map(|group| {
                        let options = &options;
                        scope.spawn(move || {
                            let device = rank_device(on_gpu, group.rank())?;
                            train(options, Some(group), &device)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|_| Err(Failure("rank panicked".into())))
                    })
                    .collect()
            });
            outcomes.into_iter().collect()
        }
    }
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

fn run_parallel(options: &Options) -> Result<(), Failure> {
    let (tp, pp) = (options.tp, options.pp);
    let dp = match flag("--ddp").as_deref() {
        None => 1,
        Some(local) => local
            .strip_prefix("local:")
            .and_then(|n| n.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .ok_or_else(|| Failure(format!("--tp and --pp take --ddp local:N, not {local}")))?,
    };
    let config = options.config;
    if tp == 0 || pp == 0 || config.heads % tp != 0 || (4 * config.embd) % tp != 0 {
        return Err(Failure("--tp must divide heads and 4 * embd".into()));
    }
    if config.vocab % tp != 0 || config.layers < pp {
        return Err(Failure(
            "--tp must divide 256 and --layers must reach --pp".into(),
        ));
    }
    if pp > 1 && (options.microbatches == 0 || options.batch % options.microbatches != 0) {
        return Err(Failure("--microbatches must divide --batch".into()));
    }
    if tp > 1 && config.remat {
        return Err(Failure("--remat does not combine with --tp".into()));
    }
    if options.zero.is_some()
        || options.jit
        || options.grad_scaler
        || options.master_weights
        || options.load.is_some()
        || options.save.is_some()
        || options.generate > 0
    {
        return Err(Failure(
            "--tp and --pp do not combine with --zero, --jit, --grad-scaler, --master-weights, --load, --save or --generate".into(),
        ));
    }
    let on_gpu = flag("--device").is_none_or(|name| name != "cpu");
    queued_dispatch(on_gpu, dp * pp * tp);
    let parallelism = parallel::Parallelism {
        microbatches: options.microbatches,
        schedule: options.schedule,
    };
    let meshes = Mesh::local(dp, pp, tp)?;
    let outcomes: Vec<Result<(), Failure>> = thread::scope(|scope| {
        let handles: Vec<_> = meshes
            .into_iter()
            .map(|mesh| {
                let parallelism = &parallelism;
                scope.spawn(move || {
                    let device = rank_device(on_gpu, mesh.rank())?;
                    parallel::train(options, parallelism, &mesh, &device)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(Failure("rank panicked".into())))
            })
            .collect()
    });
    outcomes.into_iter().collect()
}

#[cfg(feature = "gpu")]
fn rank_device(on_gpu: bool, rank: usize) -> Result<Device, Failure> {
    if on_gpu {
        Ok(Device::gpu(rank)?)
    } else {
        Ok(Device::cpu())
    }
}

#[cfg(not(feature = "gpu"))]
fn rank_device(_on_gpu: bool, _rank: usize) -> Result<Device, Failure> {
    Ok(Device::cpu())
}

fn mean_across_ranks(group: Option<&ProcessGroup>, value: &Tensor) -> Result<f32, Failure> {
    match group {
        Some(group) => Ok(group.all_reduce(value, ReduceOp::Mean)?.item::<f32>()?),
        None => Ok(value.item::<f32>()?),
    }
}

/// A model the training step can run: the full [`Gpt`] or its sharded form.
pub trait Model: Tree + Send + 'static {
    fn loss(&self, ids: &Tensor, targets: &Tensor) -> Result<Tensor, Failure>;
}

impl Model for Gpt {
    fn loss(&self, ids: &Tensor, targets: &Tensor) -> Result<Tensor, Failure> {
        Ok(Gpt::loss(self, ids, targets)?)
    }
}

impl Model for ShardedGpt {
    fn loss(&self, ids: &Tensor, targets: &Tensor) -> Result<Tensor, Failure> {
        ShardedGpt::loss(self, ids, targets)
    }
}

/// What happens to the gradients between the backward pass and the update.
enum GradSync {
    /// One rank: clip.
    Local,
    /// Average across ranks, then clip.
    Ddp(Ddp),
    /// The optimizer reduces and clips them itself.
    Zero,
    /// Already averaged slices: clip by the norm across ranks.
    Sharded(ProcessGroup),
}

impl GradSync {
    fn finish<P: Tree>(&self, grads: &P) -> Result<P, Failure> {
        Ok(match self {
            GradSync::Local => clip_grad_norm(grads, 1.0)?.0,
            GradSync::Ddp(ddp) => clip_grad_norm(&ddp.reduce(grads)?, 1.0)?.0,
            GradSync::Zero => from_leaves(grads, leaves(grads))?,
            GradSync::Sharded(group) => clip_grad_norm_across(group, grads, 1.0)?.0,
        })
    }
}

/// Everything one training step changes.
type Carry<M, S> = (M, S, Option<ScalerState>);
/// One step's data: token ids, targets and the learning rate.
type Batch = (Tensor, Tensor, Tensor);

struct Trainer<O> {
    optimizer: O,
    sync: GradSync,
    scaler: Option<GradScaler>,
}

impl<O: Optimizer> Trainer<O> {
    /// One training step: forward, backward, gradient sync and clipping, and the update.
    fn step<M: Model>(
        &self,
        (model, state, scaled): &Carry<M, O::State>,
        (ids, targets, lr): &Batch,
    ) -> Result<(Carry<M, O::State>, Tensor), Failure> {
        let batch = (ids.clone(), targets.clone());
        let (mut model, mut state) = (
            from_leaves(model, leaves(model))?,
            from_leaves(state, leaves(state))?,
        );
        match (&self.scaler, scaled) {
            (Some(scaler), Some(scaled)) => {
                let loss = |m: &M,
                            (ids, targets): &(Tensor, Tensor)|
                 -> Result<(Tensor, Tensor), Failure> {
                    let loss = m.loss(ids, targets)?;
                    Ok((scaler.scale(scaled, &loss)?, loss))
                };
                let ((_, loss), grads) = value_and_grad_aux(loss)(&model, &batch)?;
                let (grads, found_inf) = scaler.unscale(scaled, &self.sync.finish(&grads)?)?;
                let mut scaled = scaled.clone();
                self.optimizer
                    .update_unless_inf(&mut state, &mut model, &grads, lr, &found_inf)?;
                scaler.update(&mut scaled, &found_inf)?;
                Ok(((model, state, Some(scaled)), loss))
            }
            _ => {
                let loss = |m: &M, (ids, targets): &(Tensor, Tensor)| m.loss(ids, targets);
                let (loss, grads) = value_and_grad(loss)(&model, &batch)?;
                let grads = self.sync.finish(&grads)?;
                self.optimizer.update(&mut state, &mut model, &grads, lr)?;
                Ok(((model, state, None), loss))
            }
        }
    }
}

fn adam(options: &Options) -> Result<Adam, Failure> {
    Ok(Adam::new(AdamConfig {
        beta2: 0.99,
        decoupled_weight_decay: true,
        master_weights: options.master_weights,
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

fn train(options: &Options, group: Option<ProcessGroup>, device: &Device) -> Result<(), Failure> {
    let world = group.as_ref().map_or(1, ProcessGroup::world_size);
    if options.zero.is_some() && world == 1 {
        return Err(Failure("--zero needs --ddp with more than one rank".into()));
    }
    if options.zero.is_some() && options.grad_scaler {
        return Err(Failure("--grad-scaler does not combine with --zero".into()));
    }
    let mut model = Gpt::new(options.config, options.dtype, device)?;
    if let Some(path) = &options.load {
        model = load_tree(path, &model, device)?.0;
    }
    let scaler = options
        .grad_scaler
        .then(|| GradScaler::new(ScalerConfig::default()))
        .transpose()?;
    match (options.zero, &group) {
        (Some(3), Some(group)) => {
            let sharded = ShardedGpt::new(group, model, options.prefetch)?;
            let trainer = Trainer {
                optimizer: adam(options)?,
                sync: GradSync::Sharded(group.clone()),
                scaler,
            };
            let finish = |m: &ShardedGpt| Ok(m.full()?);
            run_steps(
                options,
                Some(group.clone()),
                device,
                trainer,
                sharded,
                finish,
            )
        }
        (Some(_), Some(group)) => {
            let ddp = Ddp::new(group, options.bucket_bytes);
            let model = ddp.broadcast(&model)?;
            let trainer = Trainer {
                optimizer: Zero::new(group, adam(options)?, options.bucket_bytes)
                    .max_grad_norm(1.0),
                sync: GradSync::Zero,
                scaler,
            };
            let finish = |m: &Gpt| Ok(from_leaves(m, leaves(m))?);
            run_steps(options, Some(group.clone()), device, trainer, model, finish)
        }
        _ => {
            let (sync, model) = match &group {
                Some(group) if world > 1 => {
                    let ddp = Ddp::new(group, options.bucket_bytes);
                    let model = ddp.broadcast(&model)?;
                    (GradSync::Ddp(ddp), model)
                }
                _ => (GradSync::Local, model),
            };
            let trainer = Trainer {
                optimizer: adam(options)?,
                sync,
                scaler,
            };
            let finish = |m: &Gpt| Ok(from_leaves(m, leaves(m))?);
            run_steps(options, group, device, trainer, model, finish)
        }
    }
}

fn run_steps<M, O>(
    options: &Options,
    group: Option<ProcessGroup>,
    device: &Device,
    trainer: Trainer<O>,
    model: M,
    finish: impl Fn(&M) -> Result<Gpt, Failure>,
) -> Result<(), Failure>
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
    let (rank, world) = group
        .as_ref()
        .map_or((0, 1), |g| (g.rank(), g.world_size()));
    let lead = rank == 0;

    let tokens = match options.data.as_deref() {
        Some(path) => TokenBuffer::from_file(path, TokenWidth::U8)?,
        None => TokenBuffer::from_bytes(data::generated(200_000, seed).as_bytes(), TokenWidth::U8)?,
    };
    let (train, validation) = tokens.split(tokens.len() / 10 * 9)?;
    let loader = |tokens: TokenBuffer, windows: usize, seed: u64| -> Result<DataLoader, Failure> {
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
                * if options.zero == Some(3) { world } else { 1 },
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
    let on_step_device = |t: &Tensor| -> Result<Tensor, Failure> {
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
        jit(move |(carry, batch): &(Carry<M, O::State>, Batch)| trainer.step(carry, batch))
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
        let [ids, targets] = batches
            .next()
            .ok_or(Failure("training data ran out".into()))??
            .into_array()?;
        let lr_now = on_step_device(&Tensor::full(&[1], rate, DType::F32, &Device::cpu())?)?;
        let (next, loss) = match &compiled {
            Some(compiled) => compiled.call(&(carry, (ids, targets, lr_now)))?,
            None => trainer.step(&carry, &(ids, targets, lr_now))?,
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

fn sample_text(model: &Gpt, options: &Options) -> Result<(), Failure> {
    let prompt: Vec<i32> = options.prompt.bytes().map(i32::from).collect();
    if prompt.is_empty() {
        return Err(Failure("--prompt is empty".into()));
    }
    let mut cache = model.new_cache(1)?;
    let mut ids = Tensor::from_slice(&prompt, &[1, prompt.len()], &model.device())?;
    let mut bytes = Vec::with_capacity(options.generate);
    let started = Instant::now();
    for step in 0..options.generate {
        let logits = model.forward_cached(&ids, &mut cache, true)?;
        let params = SampleConfig {
            step: step as u64,
            ..options.sampling
        };
        let vocab = logits.dims()[2];
        ids = logits.reshape(&[1, vocab])?.sample_logits(&params)?;
        bytes.push(ids.to(&Device::cpu())?.to_vec::<i32>()?[0] as u8);
        ids = ids.reshape(&[1, 1])?;
    }
    let secs = started.elapsed().as_secs_f64();
    println!("{}{}", options.prompt, String::from_utf8_lossy(&bytes));
    println!(
        "{} tokens after a {}-token prompt at {:.0} tokens/s",
        bytes.len(),
        prompt.len(),
        bytes.len() as f64 / secs
    );
    Ok(())
}
