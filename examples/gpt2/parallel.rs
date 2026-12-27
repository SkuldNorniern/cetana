use std::hash::{Hash, Hasher};
use std::mem::discriminant;
use std::time::Instant;

use cetana::DType;
use cetana::data::{DataLoader, DistributedSampler, TokenBuffer, TokenDataset, TokenWidth};
use cetana::device::Device;
use cetana::distributed::{
    ColumnParallelLinear, DataParallel, Group, Mesh, Pipeline, ReduceOp, Schedule, Shard,
    TensorParallel, VocabParallelEmbedding, vocab_parallel_cross_entropy,
};
use cetana::nn::loss::{NllConfig, cross_entropy};
use cetana::nn::{
    BlockNorm, Embedding, LayerNorm, Linear, Module, NnError, NnResult, TransformerBlock, fold_seed,
};
use cetana::optim::{Adam, AdamConfig, Cosine, Hyper, LrSchedule, Optimizer, lr_tensor};
use cetana::tensor::Tensor;
use cetana::trace::value_and_grad;
use cetana::tree::{Tree, TreeResult, join, leaves};

use crate::error::Gpt2Error;
use crate::model::Config;
use crate::{Options, data, report_peak};

const VALIDATION_BATCHES: usize = 10;

enum Table {
    Whole(Embedding),
    Split(VocabParallelEmbedding),
}

impl Table {
    fn lookup(&self, ids: &Tensor) -> NnResult<Tensor> {
        match self {
            Table::Whole(table) => table.lookup(ids),
            Table::Split(table) => table.lookup(ids),
        }
    }
}

impl Tree for Table {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        match self {
            Table::Whole(table) => table.leaves(out),
            Table::Split(table) => table.leaves(out),
        }
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self> {
        Ok(match self {
            Table::Whole(table) => Table::Whole(table.rebuild(leaves)?),
            Table::Split(table) => Table::Split(table.rebuild(leaves)?),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        match self {
            Table::Whole(table) => table.names(prefix, out),
            Table::Split(table) => table.names(prefix, out),
        }
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        discriminant(self).hash(&mut state);
        match self {
            Table::Whole(table) => table.statics(state),
            Table::Split(table) => table.statics(state),
        }
    }
}

/// The share of a GPT-2 that one rank of a tensor- and pipeline-parallel group holds: the
/// first stage the embeddings, every stage its slice of the blocks, the last the final norm
/// and head. Weights match [`Gpt`](crate::model::Gpt) of the same config.
pub struct StageGpt {
    tokens: Option<Table>,
    positions: Option<Embedding>,
    blocks: Vec<TransformerBlock>,
    ln_f: Option<LayerNorm>,
    head: Option<Box<dyn Module>>,
    tp: Option<TensorParallel>,
    device: Device,
}

impl Tree for StageGpt {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.tokens.leaves(out);
        self.positions.leaves(out);
        self.blocks.leaves(out);
        self.ln_f.leaves(out);
        self.head.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self> {
        Ok(StageGpt {
            tokens: self.tokens.rebuild(leaves)?,
            positions: self.positions.rebuild(leaves)?,
            blocks: self.blocks.rebuild(leaves)?,
            ln_f: self.ln_f.rebuild(leaves)?,
            head: self.head.rebuild(leaves)?,
            tp: self.tp.clone(),
            device: self.device.clone(),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.tokens.names(&join(prefix, "tokens"), out);
        self.positions.names(&join(prefix, "positions"), out);
        self.blocks.names(&join(prefix, "blocks"), out);
        self.ln_f.names(&join(prefix, "ln_f"), out);
        self.head.names(&join(prefix, "head"), out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.tokens.statics(state);
        self.positions.statics(state);
        self.blocks.statics(state);
        self.ln_f.statics(state);
        self.head.statics(state);
        self.tp.is_some().hash(&mut state);
    }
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
                let seed = fold_seed(100, i as u32);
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
                    None => {
                        let mut block = TransformerBlock::new(
                            c,
                            config.heads,
                            config.block,
                            norm,
                            seed,
                            dtype,
                            device,
                        )?;
                        block.remat = config.remat;
                        Ok(block)
                    }
                }
            })
            .collect::<NnResult<Vec<_>>>()?;
        let tokens = if first {
            let full = Embedding::new(config.vocab, c, 1, dtype, device)?;
            Some(match tp {
                Some(tp) => Table::Split(VocabParallelEmbedding::from_full(&full.weight, tp)?),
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

    pub fn param_count(&self) -> usize {
        leaves(self).iter().map(Tensor::numel).sum()
    }

    /// This stage on one microbatch: the first stage embeds `ids`, the others take `input`;
    /// the last returns the loss against `targets`, the others the activation.
    pub fn forward(
        &self,
        input: Option<&Tensor>,
        ids: &Tensor,
        targets: &Tensor,
    ) -> NnResult<Tensor> {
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
            None => cross_entropy(&logits, targets, &NllConfig::default()),
        }
    }
}

fn missing_input() -> NnError {
    NnError::InvalidConfig {
        module: "StageGpt",
        field: "input",
    }
}

fn mean_loss(group: &Group, loss: &Tensor) -> Result<f32, Gpt2Error> {
    if group.size() == 1 {
        return Ok(loss.item::<f32>()?);
    }
    Ok(group
        .all_reduce(loss, ReduceOp::Mean)
        .wait()?
        .item::<f32>()?)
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
) -> Result<(), Gpt2Error> {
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
    let (dp, pp, tp) = (mesh.dp().size(), mesh.pp().size(), mesh.tp().size());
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
    let loader =
        |tokens: TokenBuffer, windows: usize, seed: u64| -> Result<DataLoader, Gpt2Error> {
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

    let adam = Adam::new(AdamConfig {
        beta2: 0.99,
        decoupled_weight_decay: true,
        ..AdamConfig::default()
    })?;
    let optimizer =
        DataParallel::new(mesh.dp(), adam, Shard::Replicated).bucket_bytes(options.bucket_bytes);
    let mut stage = optimizer.replicate(&stage)?;
    let mut opt_state = optimizer.init_with(&stage, |_, leaf| match leaf.rank() >= 2 {
        true => Hyper::decay(0.01),
        false => Hyper::default(),
    })?;

    let schedule = Cosine {
        base: lr,
        min: lr / 10.0,
        warmup_steps: steps / 20,
        total_steps: steps,
    };

    let micro =
        |stage: &StageGpt, ids: &Tensor, targets: &Tensor, i: usize, input: Option<&Tensor>| {
            let ids = ids.narrow(0, i * rows, rows)?;
            let targets = targets.narrow(0, i * rows, rows)?;
            stage.forward(input, &ids, &targets)
        };
    let train_step = |stage: &StageGpt,
                      ids: &Tensor,
                      targets: &Tensor|
     -> Result<(Option<Tensor>, StageGpt), Gpt2Error> {
        match &pipeline {
            Some(pipeline) => Ok(pipeline.step(stage, microbatches, |s, i, input| {
                micro(s, ids, targets, i, input)
            })?),
            None => {
                let loss = |s: &StageGpt, (ids, targets): &(Tensor, Tensor)| {
                    micro(s, ids, targets, 0, None)
                };
                let (loss, grads) = value_and_grad(loss)(stage, &(ids.clone(), targets.clone()))?;
                Ok((Some(loss), grads))
            }
        }
    };
    let evaluate =
        |stage: &StageGpt, ids: &Tensor, targets: &Tensor| -> Result<Option<Tensor>, Gpt2Error> {
            match &pipeline {
                Some(pipeline) => Ok(pipeline.evaluate(microbatches, |i, input| {
                    micro(stage, ids, targets, i, input)
                })?),
                None => Ok(Some(micro(stage, ids, targets, 0, None)?)),
            }
        };

    let tokens_per_step = batch * dp * config.block;
    let warm = (steps / 4).min(10);
    let mut window = Instant::now();
    let mut timed = Instant::now();
    for step in 0..steps {
        let rate = schedule.lr(step);
        let [ids, targets] = batches.next().ok_or(Gpt2Error::DataRanOut)??.into_array()?;
        let (loss, grads) = train_step(&stage, &ids, &targets)?;
        optimizer.update(&mut opt_state, &mut stage, &grads, &lr_tensor(rate)?)?;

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
    if reporter && steps > warm {
        let rate = ((steps - warm) * tokens_per_step) as f64 / timed.elapsed().as_secs_f64();
        println!(
            "mean {rate:.0} tokens/s over the last {} steps",
            steps - warm
        );
    }

    report_peak(mesh.rank(), device, 0);
    let mut total = 0.0;
    for held_out in validation.iter(0) {
        let [ids, targets] = held_out?.into_array()?;
        if let Some(loss) = evaluate(&stage, &ids, &targets)? {
            total += mean_loss(mesh.dp(), &loss)?;
        }
    }
    if reporter {
        println!("validation loss {:.4}", total / VALIDATION_BATCHES as f32);
    }
    Ok(())
}
