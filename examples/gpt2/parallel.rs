use std::time::Instant;

use cetana::DType;
use cetana::autodiff::{Var, functional, with_no_grad};
use cetana::collective::{Mesh, ProcessGroup, ReduceOp};
use cetana::data::{DataLoader, DistributedSampler, TokenBuffer, TokenDataset, TokenWidth};
use cetana::device::Device;
use cetana::nn::{
    BlockNorm, Embedding, LayerNorm, Linear, Module, ModuleList, NnError, NnResult,
    TransformerBlock,
};
use cetana::optim::{Adam, AdamConfig, Cosine, LrSchedule, Optimizer, ParamGroup};
use cetana::parallel::{
    ColumnParallelLinear, Pipeline, Schedule, TensorParallel, VocabParallelEmbedding,
    vocab_parallel_cross_entropy,
};
use cetana::tensor::Tensor;

use crate::model::Config;
use crate::{Failure, Options, data, report_peak};

const VALIDATION_BATCHES: usize = 10;

enum Table {
    Whole(Embedding),
    Split(VocabParallelEmbedding),
}

impl Table {
    fn lookup(&self, ids: &Tensor) -> NnResult<Var> {
        match self {
            Table::Whole(table) => table.lookup(ids),
            Table::Split(table) => table.lookup(ids),
        }
    }

    fn parameter_vars(&self) -> Vec<Var> {
        match self {
            Table::Whole(table) => table.parameter_vars(),
            Table::Split(table) => table.parameter_vars(),
        }
    }
}

/// The share of a GPT-2 that one rank of a tensor- and pipeline-parallel group holds: the
/// first stage the embeddings, every stage its slice of the blocks, the last the final norm
/// and head. Weights match [`Gpt`](crate::model::Gpt) of the same config.
pub struct StageGpt {
    tokens: Option<Table>,
    positions: Option<Embedding>,
    blocks: ModuleList<TransformerBlock>,
    ln_f: Option<LayerNorm>,
    head: Option<Box<dyn Module>>,
    tp: Option<TensorParallel>,
    device: Device,
}

impl StageGpt {
    pub fn new(
        config: Config,
        dtype: DType,
        device: &Device,
        tp: Option<&TensorParallel>,
        stage: usize,
        stages: usize,
    ) -> NnResult<StageGpt> {
        let c = config.embd;
        let (first, last) = (stage == 0, stage + 1 == stages);
        let range = stage * config.layers / stages..(stage + 1) * config.layers / stages;
        let blocks = range
            .map(|i| {
                let seed = 100 + 10 * i as u64;
                let norm = BlockNorm::Layer(1e-5);
                match tp {
                    Some(tp) => TransformerBlock::tensor_parallel(
                        c,
                        config.heads,
                        config.block,
                        norm,
                        seed,
                        dtype,
                        device,
                        tp,
                    ),
                    None => TransformerBlock::new(
                        c,
                        config.heads,
                        config.block,
                        norm,
                        seed,
                        dtype,
                        device,
                    )
                    .map(|block| block.with_remat(config.remat)),
                }
            })
            .collect::<NnResult<ModuleList<_>>>()?;
        let tokens = if first {
            let full = Embedding::new(config.vocab, c, 1, dtype, device)?;
            Some(match tp {
                Some(tp) => Table::Split(VocabParallelEmbedding::from_full(
                    &full.weight().value(),
                    tp,
                )?),
                None => Table::Whole(full),
            })
        } else {
            None
        };
        let head: Option<Box<dyn Module>> = if last {
            let full = Linear::new(c, config.vocab, false, 3, dtype, device)?;
            Some(match tp {
                Some(tp) => Box::new(ColumnParallelLinear::from_full(&full, 1, tp)?),
                None => Box::new(full),
            })
        } else {
            None
        };
        Ok(StageGpt {
            tokens,
            positions: first
                .then(|| Embedding::new(config.block, c, 2, dtype, device))
                .transpose()?,
            blocks,
            ln_f: last
                .then(|| LayerNorm::new(c, 1e-5, dtype, device))
                .transpose()?,
            head,
            tp: tp.cloned(),
            device: device.clone(),
        })
    }

    pub fn parameter_vars(&self) -> Vec<Var> {
        let mut vars = Vec::new();
        if let Some(tokens) = &self.tokens {
            vars.extend(tokens.parameter_vars());
        }
        if let Some(positions) = &self.positions {
            vars.extend(positions.parameter_vars());
        }
        vars.extend(self.blocks.parameter_vars());
        if let Some(ln_f) = &self.ln_f {
            vars.extend(ln_f.parameter_vars());
        }
        if let Some(head) = &self.head {
            vars.extend(head.parameter_vars());
        }
        vars
    }

    pub fn param_count(&self) -> usize {
        self.parameter_vars()
            .iter()
            .map(|p| p.dims().iter().product::<usize>())
            .sum()
    }

    /// This stage on one microbatch: the first stage embeds `ids`, the others take `input`;
    /// the last returns the loss against `targets`, the others the activation.
    pub fn forward(&self, input: Option<&Var>, ids: &Tensor, targets: &Tensor) -> NnResult<Var> {
        let mut x = match (input, &self.tokens, &self.positions) {
            (Some(x), _, _) => x.clone(),
            (None, Some(tokens), Some(positions)) => {
                let t = ids.dims()[1];
                let pos: Vec<i32> = (0..t as i32).collect();
                let pos = Tensor::from_vec(pos, &[1, t], &self.device)?;
                tokens.lookup(ids)?.add(&positions.lookup(&pos)?)?
            }
            _ => return Err(missing_input()),
        };
        if !self.blocks.is_empty() {
            x = self.blocks.forward(&x)?;
        }
        let (Some(ln_f), Some(head)) = (&self.ln_f, &self.head) else {
            return Ok(x);
        };
        let logits = head.forward(&ln_f.forward(&x)?)?.to_dtype(DType::F32)?;
        match &self.tp {
            Some(tp) => vocab_parallel_cross_entropy(tp, &logits, targets),
            None => Ok(functional::cross_entropy(
                &logits,
                targets,
                &functional::NllConfig::default(),
            )?),
        }
    }

    pub fn tensor_parallel(&self) -> Option<&TensorParallel> {
        self.tp.as_ref()
    }
}

fn missing_input() -> NnError {
    NnError::InvalidConfig {
        module: "StageGpt",
        field: "input",
    }
}

/// Replace each gradient by its mean over `group`, in one reduction.
fn average_grads(group: &ProcessGroup, params: &[Var]) -> Result<(), Failure> {
    let mut flats = Vec::with_capacity(params.len());
    for param in params {
        let Some(grad) = param.grad() else {
            return Err(Failure("parameter without gradient".into()));
        };
        flats.push(grad.reshape(&[grad.numel()])?);
    }
    let mean = group.all_reduce(&Tensor::cat0(&flats)?, ReduceOp::Mean)?;
    let mut at = 0;
    for param in params {
        let dims = param.dims();
        let numel: usize = dims.iter().product();
        param.set_grad(Some(mean.narrow(0, at, numel)?.reshape(&dims)?));
        at += numel;
    }
    Ok(())
}

fn mean_loss(group: &ProcessGroup, loss: &Tensor) -> Result<f32, Failure> {
    if group.world_size() == 1 {
        return Ok(loss.item::<f32>()?);
    }
    Ok(group.all_reduce(loss, ReduceOp::Mean)?.item::<f32>()?)
}

pub struct Parallelism {
    pub microbatches: usize,
    pub schedule: Schedule,
}

pub fn train(
    options: &Options,
    parallelism: &Parallelism,
    mesh: &Mesh,
    device: &Device,
) -> Result<(), Failure> {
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
    let (dp, pp, tp) = (
        mesh.dp().world_size(),
        mesh.pp().world_size(),
        mesh.tp().world_size(),
    );
    let tp_handle = (tp > 1).then(|| TensorParallel::new(mesh.tp().clone()));
    let stage = StageGpt::new(
        config,
        dtype,
        device,
        tp_handle.as_ref(),
        mesh.pp_rank(),
        pp,
    )?;
    let pipeline = (pp > 1).then(|| Pipeline::new(mesh.pp().clone(), parallelism.schedule));
    let reporter = mesh.dp_rank() == 0 && mesh.tp_rank() == 0 && mesh.pp_rank() + 1 == pp;
    let microbatches = if pp > 1 { parallelism.microbatches } else { 1 };
    let rows = batch / microbatches;

    let tokens = match options.data.as_deref() {
        Some(path) => TokenBuffer::from_file(path, TokenWidth::U8)?,
        None => TokenBuffer::from_bytes(data::generated(200_000, seed).as_bytes(), TokenWidth::U8)?,
    };
    let (train, validation) = tokens.split(tokens.len() / 10 * 9)?;
    let loader = |tokens: TokenBuffer, windows: usize, seed: u64| -> Result<DataLoader, Failure> {
        let dataset = TokenDataset::random(tokens, config.block, windows, seed)?;
        Ok(DataLoader::new(dataset, batch, device)?
            .sampler(DistributedSampler::new(mesh.dp_rank(), dp)?)
            .drop_last(true)
            .workers(1))
    };
    let train = loader(train, steps * batch * dp, seed)?;
    let validation = loader(validation, VALIDATION_BATCHES * batch * dp, seed + 1)?;
    let mut batches = train.iter(0);
    if reporter {
        println!(
            "{} bytes, dp {dp} pp {pp} tp {tp}, {} parameters on this rank, {:?} on {device:?}, global batch {}, {microbatches} microbatch(es)",
            tokens.len(),
            stage.param_count(),
            dtype,
            batch * dp
        );
    }

    let params = stage.parameter_vars();
    let (matrices, vectors): (Vec<_>, Vec<_>) = params
        .iter()
        .cloned()
        .partition(|var| var.dims().len() >= 2);
    let mut optimizer = Adam::with_groups(
        vec![
            ParamGroup::new(matrices, 0.01),
            ParamGroup::new(vectors, 0.0),
        ],
        AdamConfig {
            lr,
            beta2: 0.99,
            decoupled_weight_decay: true,
            ..AdamConfig::default()
        },
    )?;
    let schedule = Cosine {
        base: lr,
        min: lr / 10.0,
        warmup_steps: steps / 20,
        total_steps: steps,
    };

    let run = |ids: &Tensor, targets: &Tensor, training: bool| -> Result<Option<Tensor>, Failure> {
        let micro = |i: usize, input: Option<&Var>| {
            let ids = ids.narrow(0, i * rows, rows)?;
            let targets = targets.narrow(0, i * rows, rows)?;
            stage.forward(input, &ids, &targets)
        };
        match &pipeline {
            Some(pipeline) if training => Ok(pipeline.step(microbatches, device, micro)?),
            Some(pipeline) => Ok(pipeline.evaluate(microbatches, device, micro)?),
            None if training => {
                let loss = micro(0, None)?;
                let done = loss.backward();
                if let (Err(error), Some(tp)) = (&done, stage.tensor_parallel()) {
                    if let Some(cause) = tp.take_failure() {
                        return Err(Failure(format!("{error}: {cause}")));
                    }
                }
                done?;
                Ok(Some(loss.value()))
            }
            None => Ok(Some(with_no_grad(|| micro(0, None))?.value())),
        }
    };

    let tokens_per_step = batch * dp * config.block;
    let warm = (steps / 4).min(10);
    let mut window = Instant::now();
    let mut timed = Instant::now();
    for step in 0..steps {
        schedule.apply(&mut optimizer, step);
        let [ids, targets] = batches
            .next()
            .ok_or(Failure("training data ran out".into()))??
            .into_array()?;
        optimizer.zero_grad();
        let loss = run(&ids, &targets, true)?;
        if dp > 1 {
            average_grads(mesh.dp(), &params)?;
        }
        optimizer.step()?;

        let logging = (step + 1) % log_every == 0 || step == 0;
        if logging || step + 1 == warm || step + 1 == steps {
            let value = match &loss {
                Some(loss) => Some(mean_loss(mesh.dp(), loss)?),
                None => None,
            };
            if step + 1 == warm {
                timed = Instant::now();
            }
            if let (true, Some(value)) = (logging && reporter, value) {
                let done = if step == 0 { 1 } else { log_every };
                let rate = (done * tokens_per_step) as f64 / window.elapsed().as_secs_f64();
                println!(
                    "step {:5}  loss {value:.4}  lr {:.2e}  {rate:.0} tokens/s",
                    step + 1,
                    optimizer.lr()
                );
            }
            if logging {
                window = Instant::now();
            }
        }
    }
    if reporter && steps > warm {
        let rate = ((steps - warm) * tokens_per_step) as f64 / timed.elapsed().as_secs_f64();
        println!(
            "mean {rate:.0} tokens/s over the last {} steps",
            steps - warm
        );
    }

    report_peak(mesh.rank(), device);
    let mut total = 0.0;
    for held_out in validation.iter(0) {
        let [ids, targets] = held_out?.into_array()?;
        if let Some(loss) = run(&ids, &targets, false)? {
            total += mean_loss(mesh.dp(), &loss)?;
        }
    }
    if reporter {
        println!("validation loss {:.4}", total / VALIDATION_BATCHES as f32);
    }
    Ok(())
}
