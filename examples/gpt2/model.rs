use cetana::DType;
use cetana::autodiff::{Var, functional};
use cetana::device::Device;
use cetana::nn::{Embedding, LayerNorm, Linear, Module};
use cetana::tensor::Tensor;

use crate::Failure;

#[derive(Clone, Copy)]
pub struct Config {
    pub vocab: usize,
    pub block: usize,
    pub layers: usize,
    pub heads: usize,
    pub embd: usize,
}

struct Block {
    ln1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    ln2: LayerNorm,
    up: Linear,
    down: Linear,
    heads: usize,
    mask: Var,
}

impl Block {
    fn new(
        config: &Config,
        seed: u64,
        dtype: DType,
        device: &Device,
        mask: Var,
    ) -> Result<Block, Failure> {
        let c = config.embd;
        Ok(Block {
            ln1: LayerNorm::new(c, 1e-5, dtype, device)?,
            qkv: Linear::new(c, 3 * c, true, seed, dtype, device)?,
            proj: Linear::new(c, c, true, seed + 2, dtype, device)?,
            ln2: LayerNorm::new(c, 1e-5, dtype, device)?,
            up: Linear::new(c, 4 * c, true, seed + 4, dtype, device)?,
            down: Linear::new(4 * c, c, true, seed + 6, dtype, device)?,
            heads: config.heads,
            mask,
        })
    }

    fn attention(&self, x: &Var) -> Result<Var, Failure> {
        let dims = x.dims();
        let (b, t, c) = (dims[0], dims[1], dims[2]);
        let head_dim = c / self.heads;
        let qkv = self.qkv.forward(x)?;
        let split = |i: usize| -> Result<Var, Failure> {
            Ok(qkv
                .narrow(2, i * c, c)?
                .reshape(&[b, t, self.heads, head_dim])?
                .permute(&[0, 2, 1, 3])?)
        };
        let (q, k, v) = (split(0)?, split(1)?, split(2)?);
        let scores = q
            .matmul(&k.transpose(2, 3)?)?
            .mul_scalar(1.0 / (head_dim as f64).sqrt())?;
        let mask = self.mask.narrow(0, 0, t)?.narrow(1, 0, t)?;
        let weights = scores.add(&mask)?.softmax(3)?;
        let merged = weights
            .matmul(&v)?
            .permute(&[0, 2, 1, 3])?
            .contiguous()?
            .reshape(&[b, t, c])?;
        Ok(self.proj.forward(&merged)?)
    }

    fn forward(&self, x: &Var) -> Result<Var, Failure> {
        let x = x.add(&self.attention(&self.ln1.forward(x)?)?)?;
        let hidden = self.up.forward(&self.ln2.forward(&x)?)?.gelu()?;
        Ok(x.add(&self.down.forward(&hidden)?)?)
    }

    fn modules(&self) -> [&dyn Module; 6] {
        [
            &self.ln1, &self.qkv, &self.proj, &self.ln2, &self.up, &self.down,
        ]
    }
}

pub struct Gpt {
    tokens: Embedding,
    positions: Embedding,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
    head: Linear,
    device: Device,
}

impl Gpt {
    pub fn new(config: Config, dtype: DType, device: &Device) -> Result<Gpt, Failure> {
        let c = config.embd;
        let cpu = Device::cpu();
        let causal: Vec<f32> = (0..config.block * config.block)
            .map(|i| {
                if i % config.block <= i / config.block {
                    0.0
                } else {
                    -1e9
                }
            })
            .collect();
        let mask = Tensor::from_vec(causal, &[config.block, config.block], &cpu)?
            .to_dtype(dtype)?
            .to(device)?;
        let mask = Var::new(mask);
        let blocks = (0..config.layers)
            .map(|i| Block::new(&config, 100 + 10 * i as u64, dtype, device, mask.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Gpt {
            tokens: Embedding::new(config.vocab, c, 1, dtype, device)?,
            positions: Embedding::new(config.block, c, 2, dtype, device)?,
            blocks,
            ln_f: LayerNorm::new(c, 1e-5, dtype, device)?,
            head: Linear::new(c, config.vocab, false, 3, dtype, device)?,
            device: device.clone(),
        })
    }

    /// Logits shaped `[batch, time, vocab]` for `ids` shaped `[batch, time]`.
    pub fn forward(&self, ids: &Tensor) -> Result<Var, Failure> {
        let t = ids.dims()[1];
        let pos: Vec<i32> = (0..t as i32).collect();
        let pos = Tensor::from_vec(pos, &[1, t], &self.device)?;
        let mut x = self
            .tokens
            .lookup(ids)?
            .add(&self.positions.lookup(&pos)?)?;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }
        Ok(self.head.forward(&self.ln_f.forward(&x)?)?)
    }

    pub fn parameters(&self) -> Vec<Var> {
        let mut all = self.tokens.parameter_vars();
        all.extend(self.positions.parameter_vars());
        for block in &self.blocks {
            for module in block.modules() {
                all.extend(module.parameter_vars());
            }
        }
        all.extend(self.ln_f.parameter_vars());
        all.extend(self.head.parameter_vars());
        all
    }

    pub fn param_count(&self) -> usize {
        self.parameters()
            .iter()
            .map(|p| p.dims().iter().product::<usize>())
            .sum()
    }

    pub fn loss(&self, ids: &Tensor, targets: &Tensor) -> Result<Var, Failure> {
        let logits = self.forward(ids)?.to_dtype(DType::F32)?;
        Ok(functional::cross_entropy(&logits, targets)?)
    }
}
