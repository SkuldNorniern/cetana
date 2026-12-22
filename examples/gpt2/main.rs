//! Train a small GPT-2 on byte-level text.
//!
//! ```text
//! cargo run --release --example gpt2 --features gpu -- --device gpu --dtype bf16
//! ```
//!
//! Flags: `--device cpu|gpu|gpu:N`, `--dtype f32|bf16`, `--data FILE` (default: generated
//! sentences), `--save FILE` (checkpoint written after training), `--steps`, `--batch`, `--block`, `--layers`, `--heads`, `--embd`, `--lr`,
//! `--log-every`, `--seed`, `--bucket-mb` (gradient bucket size for `--ddp`), `--prefetch` (units `--zero 3` gathers ahead, default 2).
//!
//! `--profile FILE` records a scoped profile of the run and writes it as a Chrome trace (open in
//! `chrome://tracing` or Perfetto), then prints the kernels with the most host time. Times are
//! host wall time.
//!
//! `--load FILE` reads a checkpoint before anything else (and skips training unless `--steps`
//! is given). `--generate N` then continues `--prompt TEXT` by N bytes from a key-value cache,
//! drawn with `--temperature` (0 is greedy), `--top-k`, `--top-p` and `--gen-seed`, and reports
//! prefill and decode speed.
//!
//! `--jit` traces forward and backward once into an optimised graph (elementwise chains fused
//! into single kernels on a device); on a device its kernel launches are recorded on the first
//! step and replayed after that. The optimizer step stays eager.
//! It does not combine with `--ddp`. The run ends with the mean kernel launches per step.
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
//! `--zero 1|2|3` shards memory across the ranks of a `--ddp` group: 1 keeps only a slice of
//! the AdamW state per rank, 2 also reduce-scatters gradients so a rank holds a slice of
//! them, and 3 also keeps parameters as slices, gathering each transformer block only while
//! it runs. The loss curve matches plain `--ddp`. It does not combine with `--jit` or
//! `--grad-scaler`.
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

use std::env;
use std::error::Error;
use std::path::Path;
use std::process;
use std::str::FromStr;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use cetana::DType;
use cetana::autodiff::{Var, no_grad};
use cetana::checkpoint::{load_module, save_module};
use cetana::collective::{
    DEFAULT_BUCKET_BYTES, Ddp, Fsdp, Mesh, ProcessGroup, ReduceOp, ShmConfig, TcpConfig, UdpConfig,
    Zero, ZeroStage,
};
use cetana::data::{DataLoader, DistributedSampler, TokenBuffer, TokenDataset, TokenWidth};
use cetana::device::Device;
#[cfg(feature = "gpu")]
use cetana::device::prof_report;
use cetana::nn::Module;
use cetana::optim::{
    AdamConfig, AdamW, Cosine, GradScaler, LrSchedule, OptimResult, Optimizer, ParamGroup,
    ScalerConfig, clip_grad_norm,
};
use cetana::parallel::Schedule;
use cetana::profiler;
use cetana::tensor::{SampleParams, Tensor};
use cetana::trace::{TraceError, jit, value_and_grad};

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

#[cfg(feature = "gpu")]
use cetana::device::launches;

#[cfg(feature = "gpu")]
fn launch_count() -> u64 {
    launches()
}

#[cfg(not(feature = "gpu"))]
fn launch_count() -> u64 {
    0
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
    prefetch: usize,
    jit: bool,
    master_weights: bool,
    zero: Option<u8>,
    grad_scaler: bool,
    save: Option<String>,
    profile: Option<String>,
    load: Option<String>,
    generate: usize,
    prompt: String,
    sampling: SampleParams,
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
            vocab: 256,
            block: number("--block", 64)?,
            layers: number("--layers", 4)?,
            heads: number("--heads", 4)?,
            embd: number("--embd", 128)?,
            remat: env::args().any(|a| a == "--remat"),
        };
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
            prefetch: number("--prefetch", 2)?,
            jit: env::args().any(|a| a == "--jit"),
            master_weights: env::args().any(|a| a == "--master-weights"),
            zero: match flag("--zero").as_deref() {
                None => None,
                Some("1") => Some(1),
                Some("2") => Some(2),
                Some("3") => Some(3),
                Some(other) => return Err(Failure(format!("bad --zero value {other}"))),
            },
            grad_scaler: env::args().any(|a| a == "--grad-scaler"),
            save: flag("--save"),
            profile: flag("--profile"),
            load,
            generate: number("--generate", 0)?,
            prompt: flag("--prompt").unwrap_or_else(|| "The ".into()),
            sampling: SampleParams {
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
fn report_peak(rank: usize, device: &Device) {
    if let Device::Gpu(gpu) = device {
        let stats = gpu.memory_stats();
        println!(
            "rank {rank} peak {} MiB allocated, {} MiB reserved",
            stats.peak_allocated_bytes >> 20,
            stats.reserved_bytes >> 20
        );
    }
}

#[cfg(not(feature = "gpu"))]
fn report_peak(_rank: usize, _device: &Device) {}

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

enum Engine {
    Plain(AdamW),
    Zero(Zero<AdamW>),
    Fsdp(Fsdp<AdamW>),
}

impl Engine {
    fn optimizer_mut(&mut self) -> &mut AdamW {
        match self {
            Engine::Plain(optimizer) => optimizer,
            Engine::Zero(zero) => zero.optimizer_mut(),
            Engine::Fsdp(fsdp) => fsdp.optimizer_mut(),
        }
    }

    fn zero_grad(&self) {
        match self {
            Engine::Plain(optimizer) => optimizer.zero_grad(),
            Engine::Zero(zero) => zero.zero_grad(),
            Engine::Fsdp(fsdp) => fsdp.zero_grad(),
        }
    }
}

fn mean_across_ranks(group: Option<&ProcessGroup>, value: &Tensor) -> Result<f32, Failure> {
    match group {
        Some(group) => Ok(group.all_reduce(value, ReduceOp::Mean)?.item::<f32>()?),
        None => Ok(value.item::<f32>()?),
    }
}

fn train(options: &Options, group: Option<ProcessGroup>, device: &Device) -> Result<(), Failure> {
    let Options {
        dtype,
        steps,
        batch,
        log_every,
        lr,
        seed,
        config,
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
    let model = Arc::new(Gpt::new(config, dtype, device)?);
    if let Some(path) = &options.load {
        load_module(path, &*model, device)?;
    }
    if lead {
        println!(
            "{} bytes, {} parameters, {dtype:?} on {device:?}, {world} rank(s), global batch {}",
            tokens.len(),
            model.param_count(),
            batch * world
        );
    }

    let params = model.parameter_vars();
    let sharding = match (options.zero, &group) {
        (Some(_), Some(group)) => Some(group),
        (Some(_), None) => return Err(Failure("--zero needs --ddp".into())),
        (None, _) => None,
    };
    let ddp = match &group {
        Some(group) if world > 1 && sharding.is_none() => {
            Some(Ddp::new(group, &*model, options.bucket_bytes)?)
        }
        _ => None,
    };
    let config_adam = AdamConfig {
        lr,
        beta2: 0.99,
        ..AdamConfig::default()
    };
    let master = options.master_weights;
    let make = move |groups: Vec<ParamGroup>| -> OptimResult<AdamW> {
        let optimizer = AdamW::with_groups(groups, config_adam)?;
        Ok(if master {
            optimizer.with_master_weights()
        } else {
            optimizer
        })
    };
    let split = |vars: Vec<Var>| -> Vec<ParamGroup> {
        let (matrices, vectors): (Vec<_>, Vec<_>) =
            vars.into_iter().partition(|var| var.dims().len() >= 2);
        vec![
            ParamGroup::new(matrices, 0.01),
            ParamGroup::new(vectors, 0.0),
        ]
    };
    let mut engine = match (options.zero, sharding) {
        (Some(3), Some(group)) => {
            let fsdp = Fsdp::new(
                group,
                model.sharded_units().into_iter().map(&split).collect(),
                make,
            )?;
            fsdp.set_prefetch(options.prefetch);
            Engine::Fsdp(fsdp)
        }
        (Some(stage), Some(group)) => {
            let stage = if stage == 1 {
                ZeroStage::Optimizer
            } else {
                ZeroStage::Gradients
            };
            let vars = model.parameters().into_iter().map(|(_, var)| var).collect();
            Engine::Zero(Zero::new(
                group,
                split(vars),
                stage,
                options.bucket_bytes,
                make,
            )?)
        }
        _ => {
            let vars = model.parameters().into_iter().map(|(_, var)| var).collect();
            Engine::Plain(make(split(vars))?)
        }
    };
    let mut scaler = options
        .grad_scaler
        .then(|| GradScaler::new(ScalerConfig::default(), device))
        .transpose()?;
    let schedule = Cosine {
        base: lr,
        min: lr / 10.0,
        warmup_steps: steps / 20,
        total_steps: steps,
    };

    if options.jit && (ddp.is_some() || sharding.is_some()) {
        return Err(Failure("--jit does not combine with --ddp".into()));
    }
    if sharding.is_some() && scaler.is_some() {
        return Err(Failure("--grad-scaler does not combine with --zero".into()));
    }
    if options.jit && scaler.is_some() {
        return Err(Failure("--jit does not combine with --grad-scaler".into()));
    }
    let compiled = options.jit.then(|| {
        let model = Arc::clone(&model);
        jit(
            move |inputs: &[Tensor]| -> Result<Vec<Tensor>, TraceError> {
                let n = inputs.len() - 2;
                let argnums: Vec<usize> = (0..n).collect();
                let vg = value_and_grad(
                    |v: &[Tensor]| {
                        Ok::<_, TraceError>(vec![model.loss_with(&v[..n], &v[n], &v[n + 1])?])
                    },
                    &argnums,
                );
                let (mut outs, grads) = vg(inputs)?;
                outs.extend(grads);
                Ok(outs)
            },
        )
    });

    let tokens_per_step = batch * world * config.block;
    let profile = env::var("ZEN_PROF").is_ok();
    let warm = (steps / 4).min(10);
    let mut window = Instant::now();
    let mut timed = Instant::now();
    let mut launched = launch_count();
    let tracing = lead && options.profile.is_some();
    if tracing {
        profiler::enable();
    }
    for step in 0..steps {
        let _step = profiler::range("step");
        schedule.apply(engine.optimizer_mut(), step);
        let [ids, targets] = batches
            .next()
            .ok_or(Failure("training data ran out".into()))??
            .into_array()?;
        engine.zero_grad();
        if let Some(ddp) = &ddp {
            ddp.prepare();
        }
        if let Engine::Zero(zero) = &engine {
            zero.prepare();
        }
        let loss = match &compiled {
            Some(step) => {
                let mut inputs: Vec<Tensor> = params.iter().map(Var::value).collect();
                inputs.push(ids);
                inputs.push(targets);
                let mut outs = step.call(&inputs)?;
                let grads = outs.split_off(1);
                for (param, grad) in params.iter().zip(grads) {
                    param.set_grad(Some(grad));
                }
                outs.remove(0)
            }
            None => match &engine {
                Engine::Fsdp(fsdp) => {
                    let units: Vec<_> = (0..model.layers() + 2)
                        .map(|i| Arc::clone(fsdp.unit(i)))
                        .collect();
                    let loss = model.loss_sharded(&units, &ids, &targets)?;
                    fsdp.backward(&loss)?;
                    loss.value()
                }
                _ => {
                    let loss = model.loss(&ids, &targets)?;
                    match &scaler {
                        Some(scaler) => scaler.scale(&loss)?.backward()?,
                        None => loss.backward()?,
                    }
                    if let Some(ddp) = &ddp {
                        ddp.finish()?;
                    }
                    if let Engine::Zero(zero) = &engine {
                        zero.finish()?;
                    }
                    loss.value()
                }
            },
        };
        profiler::begin_range("optimizer");
        match &mut engine {
            Engine::Plain(optimizer) => match &mut scaler {
                Some(scaler) => {
                    scaler.clip_grad_norm(&params, 1.0)?;
                    scaler.step(optimizer, &params)?;
                    scaler.update()?;
                }
                None => {
                    clip_grad_norm(&params, 1.0)?;
                    optimizer.step()?;
                }
            },
            Engine::Zero(zero) => {
                zero.clip_grad_norm(1.0)?;
                zero.step()?;
            }
            Engine::Fsdp(fsdp) => {
                fsdp.clip_grad_norm(1.0)?;
                fsdp.step()?;
            }
        }
        profiler::end_range("optimizer")?;

        if profile {
            report_profile(step);
        }

        let logging = (step + 1) % log_every == 0 || step == 0;
        if logging || step + 1 == warm || step + 1 == steps {
            let value = mean_across_ranks(group.as_ref(), &loss)?;
            if step + 1 == warm {
                timed = Instant::now();
                launched = launch_count();
            }
            if logging && lead {
                let done = if step == 0 { 1 } else { log_every };
                let rate = (done * tokens_per_step) as f64 / window.elapsed().as_secs_f64();
                println!(
                    "step {:5}  loss {value:.4}  lr {:.2e}  {rate:.0} tokens/s",
                    step + 1,
                    engine.optimizer_mut().lr()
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
        let launches = (launch_count() - launched) as f64 / (steps - warm) as f64;
        println!("{launches:.0} kernel launches per step");
    }

    if tracing {
        profiler::disable();
        if let Some(path) = &options.profile {
            profiler::write_trace(Path::new(path))?;
            println!("wrote trace {path}");
        }
        for stat in profiler::kernel_stats().iter().take(10) {
            println!(
                "{:<32} {:>8} launches {:>10.3} ms host {:>10.3} ms device",
                stat.name,
                stat.launches,
                stat.host_ns as f64 / 1e6,
                stat.gpu_ns as f64 / 1e6
            );
        }
    }

    if let Engine::Fsdp(fsdp) = &engine {
        fsdp.gather_all()?;
    }
    report_peak(rank, device);
    let _guard = no_grad();
    let mut total = 0.0;
    for held_out in validation.iter(0) {
        let [ids, targets] = held_out?.into_array()?;
        let loss = model.loss(&ids, &targets)?.value();
        total += mean_across_ranks(group.as_ref(), &loss)?;
    }
    if lead {
        println!("validation loss {:.4}", total / VALIDATION_BATCHES as f32);
        if let Some(path) = &options.save {
            save_module(path, &*model, None)?;
            println!("saved {path}");
        }
        if options.generate > 0 {
            sample_text(&model, options)?;
        }
    }
    Ok(())
}

fn sample_text(model: &Gpt, options: &Options) -> Result<(), Failure> {
    let _guard = no_grad();
    let prompt: Vec<i32> = options.prompt.bytes().map(i32::from).collect();
    if prompt.is_empty() {
        return Err(Failure("--prompt is empty".into()));
    }
    let mut cache = model.new_cache(1)?;
    let mut ids = Tensor::from_slice(&prompt, &[1, prompt.len()], &model.device())?;
    let mut bytes = Vec::with_capacity(options.generate);
    let started = Instant::now();
    for step in 0..options.generate {
        let logits = model.forward_cached(&ids, &mut cache, true)?.value();
        let params = SampleParams {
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
