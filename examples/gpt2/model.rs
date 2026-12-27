use std::hash::{Hash, Hasher};
use std::slice::from_ref;

use crate::Failure;
use cetana::DType;
use cetana::device::Device;
use cetana::distributed::{DataParallel, DistributedError, Unit};
use cetana::nn::functional::{NllConfig, cross_entropy, linear_cross_entropy};
use cetana::nn::{
    BlockNorm, Embedding, KvCache, LayerNorm, Linear, Module, NnResult, TransformerBlock, fold_seed,
};
use cetana::optim::Adam;
use cetana::tensor::Tensor;
use cetana::tree::{Tree, TreeResult, join};

#[derive(Clone, Copy, Hash)]
pub struct Config {
    pub vocab: usize,
    pub block: usize,
    pub layers: usize,
    pub heads: usize,
    pub embd: usize,
    pub remat: bool,
    /// Rows of logits the loss makes at once, or 0 for all of them.
    pub ce_chunk: usize,
}

pub struct Gpt {
    pub tokens: Embedding,
    pub positions: Embedding,
    pub blocks: Vec<TransformerBlock>,
    pub ln_f: LayerNorm,
    pub head: Linear,
    positions_index: Tensor,
    config: Config,
    dtype: DType,
    device: Device,
}

impl Tree for Gpt {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.tokens.leaves(out);
        self.positions.leaves(out);
        self.blocks.leaves(out);
        self.ln_f.leaves(out);
        self.head.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self> {
        Ok(Gpt {
            tokens: self.tokens.rebuild(leaves)?,
            positions: self.positions.rebuild(leaves)?,
            blocks: self.blocks.rebuild(leaves)?,
            ln_f: self.ln_f.rebuild(leaves)?,
            head: self.head.rebuild(leaves)?,
            positions_index: self.positions_index.clone(),
            config: self.config,
            dtype: self.dtype,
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
        self.config.hash(&mut state);
        self.dtype.hash(&mut state);
    }
}

impl Gpt {
    pub fn new(config: Config, dtype: DType, device: &Device) -> NnResult<Gpt> {
        let c = config.embd;
        let blocks = (0..config.layers)
            .map(|i| {
                let seed = fold_seed(100, i as u32);
                let norm = BlockNorm::Layer(1e-5);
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
            })
            .collect::<NnResult<Vec<_>>>()?;
        Ok(Gpt {
            tokens: Embedding::new(config.vocab, c, 1, dtype, device)?,
            positions: Embedding::new(config.block, c, 2, dtype, device)?,
            blocks,
            ln_f: LayerNorm::new(c, 1e-5, dtype, device)?,
            head: Linear::new(c, config.vocab, false, 3, dtype, device)?,
            positions_index: Tensor::from_vec(
                (0..config.block as i32).collect::<Vec<_>>(),
                &[1, config.block],
                device,
            )?,
            config,
            dtype,
            device: device.clone(),
        })
    }

    /// Token plus position embeddings of `ids` shaped `[batch, time]`.
    pub fn embed(&self, ids: &Tensor) -> NnResult<Tensor> {
        let t = ids.dims()[1];
        let pos = self.positions_index.narrow(1, 0, t)?;
        Ok(self
            .tokens
            .lookup(ids)?
            .add(&self.positions.lookup(&pos)?)?)
    }

    pub fn loss(&self, ids: &Tensor, targets: &Tensor) -> NnResult<Tensor> {
        let x = self.blocks.forward(&self.embed(ids)?)?;
        head_loss(&self.ln_f, &self.head, &x, targets, self.config.ce_chunk)
    }

    pub fn new_cache(&self, batch: usize) -> NnResult<KvCache> {
        let config = self.config;
        KvCache::new(
            config.layers,
            batch,
            config.heads,
            config.embd / config.heads,
            config.block,
            self.dtype,
            &self.device,
        )
    }

    pub fn forward_cached(
        &self,
        ids: &Tensor,
        cache: &mut KvCache,
        last_only: bool,
    ) -> NnResult<Tensor> {
        let t = ids.dims()[1];
        let positions = self.positions_index.narrow(1, cache.len(), t)?;
        let mut x = self
            .tokens
            .lookup(ids)?
            .add(&self.positions.lookup(&positions)?)?;
        for (layer, block) in self.blocks.iter().enumerate() {
            x = block.forward_cached(&x, cache, layer)?;
        }
        cache.advance(t)?;
        let x = if last_only && t > 1 {
            x.narrow(1, t - 1, 1)?
        } else {
            x
        };
        self.head.forward(&self.ln_f.forward(&x)?)
    }

    /// Logits `[batch, 1, vocab]` of one id per sequence stored in `cache` at the position
    /// held in the `I32` tensor `pos`, attending over the first `lengths` positions.
    pub fn forward_at(
        &self,
        ids: &Tensor,
        cache: &mut KvCache,
        pos: &Tensor,
        lengths: &Tensor,
    ) -> NnResult<Tensor> {
        let position = self.positions.lookup(&pos.reshape(&[1, 1])?)?;
        let mut x = self.tokens.lookup(ids)?.add(&position)?;
        for (layer, block) in self.blocks.iter().enumerate() {
            x = block.forward_at(&x, cache, layer, pos, lengths, None)?;
        }
        self.head.forward(&self.ln_f.forward(&x)?)
    }

    pub fn device(&self) -> Device {
        self.device.clone()
    }
}

/// Mean cross entropy of the head over the final norm of `x`, in chunks of `chunk` rows
/// when it is not 0.
fn head_loss(
    ln_f: &LayerNorm,
    head: &Linear,
    x: &Tensor,
    targets: &Tensor,
    chunk: usize,
) -> NnResult<Tensor> {
    let x = ln_f.forward(x)?;
    if chunk > 0 {
        return linear_cross_entropy(&x, &head.weight, targets, chunk);
    }
    let logits = head.forward(&x)?.to_dtype(DType::F32)?;
    cross_entropy(&logits, targets, &NllConfig::default())
}

/// A [`Gpt`] whose parameters are sliced across the ranks of a group: the embeddings, each
/// block, and the final norm with the head are units gathered only while they run.
/// [`Gpt`] as units of a data-parallel run: the embeddings, each block, and the final norm
/// with the head, each whole or sliced across the ranks as the [`DataParallel`] shards.
pub struct UnitGpt {
    embed: Unit<(Embedding, Embedding)>,
    blocks: Vec<Unit<TransformerBlock>>,
    top: Unit<(LayerNorm, Linear)>,
    dp: DataParallel<Adam>,
    positions_index: Tensor,
    config: Config,
    dtype: DType,
    device: Device,
}

impl Tree for UnitGpt {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.embed.leaves(out);
        self.blocks.leaves(out);
        self.top.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self> {
        Ok(UnitGpt {
            embed: self.embed.rebuild(leaves)?,
            blocks: self.blocks.rebuild(leaves)?,
            top: self.top.rebuild(leaves)?,
            dp: self.dp.clone(),
            positions_index: self.positions_index.clone(),
            config: self.config,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.embed.names(&join(prefix, "embed"), out);
        self.blocks.names(&join(prefix, "blocks"), out);
        self.top.names(&join(prefix, "top"), out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.embed.statics(state);
        self.blocks.statics(state);
        self.top.statics(state);
        self.config.hash(&mut state);
        self.dtype.hash(&mut state);
    }
}

impl UnitGpt {
    /// Rank 0's `model` as units of `dp`.
    pub fn new(dp: &DataParallel<Adam>, model: Gpt) -> Result<UnitGpt, DistributedError> {
        Ok(UnitGpt {
            embed: dp.unit(&(model.tokens, model.positions))?,
            blocks: model
                .blocks
                .iter()
                .map(|block| dp.unit(block))
                .collect::<Result<_, _>>()?,
            top: dp.unit(&(model.ln_f, model.head))?,
            dp: dp.clone(),
            positions_index: model.positions_index,
            config: model.config,
            dtype: model.dtype,
            device: model.device,
        })
    }

    pub fn loss(&self, ids: &Tensor, targets: &Tensor) -> Result<Tensor, Failure> {
        let t = ids.dims()[1];
        let pos = self.positions_index.narrow(1, 0, t)?;
        let (tokens, positions) = self.embed.gather()?;
        let x = tokens.lookup(ids)?.add(&positions.lookup(&pos)?)?;
        let block =
            |block: &TransformerBlock, h: &[Tensor]| -> Result<Vec<Tensor>, DistributedError> {
                Ok(vec![block.forward(&h[0])?])
            };
        let x = self.dp.chain(&self.blocks, from_ref(&x), block)?;
        let (ln_f, head) = self.top.gather()?;
        Ok(head_loss(
            &ln_f,
            &head,
            &x[0],
            targets,
            self.config.ce_chunk,
        )?)
    }

    /// The whole model, gathered on every rank.
    pub fn full(&self) -> Result<Gpt, DistributedError> {
        let (tokens, positions) = self.embed.full()?;
        let (ln_f, head) = self.top.full()?;
        Ok(Gpt {
            tokens,
            positions,
            blocks: self
                .blocks
                .iter()
                .map(Unit::full)
                .collect::<Result<_, _>>()?,
            ln_f,
            head,
            positions_index: self.positions_index.clone(),
            config: self.config,
            dtype: self.dtype,
            device: self.device.clone(),
        })
    }
}
