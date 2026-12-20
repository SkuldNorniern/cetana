use std::sync::Arc;

use cetana::DType;
use cetana::autodiff::{AutodiffError, Var, functional, with_no_grad};
use cetana::collective::{FsdpUnit, UnitFn, ZeroError};
use cetana::device::Device;
use cetana::nn::{
    BlockNorm, CausalLm, Embedding, KvCache, LayerNorm, Linear, Module, ModuleList, NnError,
    NnResult, TransformerBlock,
};
use cetana::tensor::{Tensor, TensorError};
use cetana::trace::TraceError;

#[derive(Clone, Copy)]
pub struct Config {
    pub vocab: usize,
    pub block: usize,
    pub layers: usize,
    pub heads: usize,
    pub embd: usize,
    pub remat: bool,
}

pub struct Gpt {
    tokens: Embedding,
    positions: Embedding,
    blocks: ModuleList<TransformerBlock>,
    ln_f: LayerNorm,
    head: Linear,
    positions_index: Tensor,
    config: Config,
    dtype: DType,
    device: Device,
}

impl Gpt {
    pub fn new(config: Config, dtype: DType, device: &Device) -> NnResult<Gpt> {
        let c = config.embd;
        let blocks = (0..config.layers)
            .map(|i| {
                let seed = 100 + 10 * i as u64;
                let norm = BlockNorm::Layer(1e-5);
                TransformerBlock::new(c, config.heads, config.block, norm, seed, dtype, device)
                    .map(|block| block.with_remat(config.remat))
            })
            .collect::<NnResult<ModuleList<_>>>()?;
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

    /// Logits shaped `[batch, time, vocab]` for `ids` shaped `[batch, time]`.
    pub fn logits(&self, ids: &Tensor) -> NnResult<Var> {
        let t = ids.dims()[1];
        let pos: Vec<i32> = (0..t as i32).collect();
        let pos = Tensor::from_vec(pos, &[1, t], &self.device)?;
        let x = self
            .tokens
            .lookup(ids)?
            .add(&self.positions.lookup(&pos)?)?;
        self.head
            .forward(&self.ln_f.forward(&self.blocks.forward(&x)?)?)
    }

    /// Parameters of each unit run by [`loss_sharded`](Self::loss_sharded): the embeddings,
    /// every block, then the final norm and head.
    pub fn sharded_units(&self) -> Vec<Vec<Var>> {
        let mut units = vec![self.tokens.parameter_vars()];
        units[0].extend(self.positions.parameter_vars());
        units.extend(self.blocks.iter().map(Module::parameter_vars));
        let mut last = self.ln_f.parameter_vars();
        last.extend(self.head.parameter_vars());
        units.push(last);
        units
    }

    /// [`loss`](Self::loss) with each of the [`sharded_units`](Self::sharded_units) run
    /// through its [`FsdpUnit`], which gathers the unit's parameters only while it runs.
    pub fn loss_sharded(
        self: &Arc<Self>,
        units: &[Arc<FsdpUnit>],
        ids: &Tensor,
        targets: &Tensor,
    ) -> Result<Var, ZeroError> {
        let model = Arc::clone(self);
        let ids = ids.clone();
        let embed: UnitFn = Arc::new(move |_| {
            let t = ids.dims()[1];
            let pos: Vec<i32> = (0..t as i32).collect();
            let pos = Tensor::from_vec(pos, &[1, t], &model.device)?;
            model
                .tokens
                .lookup(&ids)?
                .add(&model.positions.lookup(&pos)?)
                .map_err(NnError::from)
        });
        let mut x = units[0].run(&[], embed)?;
        for (index, unit) in units[1..=self.config.layers].iter().enumerate() {
            let model = Arc::clone(self);
            let block: UnitFn = Arc::new(move |xs| match model.blocks.get(index) {
                Some(block) => block.forward(&xs[0]),
                None => Err(NnError::MissingParameter {
                    name: format!("blocks.{index}"),
                }),
            });
            x = unit.run(&[x], block)?;
        }
        let model = Arc::clone(self);
        let targets = targets.clone();
        let head: UnitFn = Arc::new(move |xs| {
            let logits = model
                .head
                .forward(&model.ln_f.forward(&xs[0])?)?
                .to_dtype(DType::F32)?;
            Ok(functional::cross_entropy(&logits, &targets)?)
        });
        units[self.config.layers + 1].run(&[x], head)
    }

    pub fn layers(&self) -> usize {
        self.config.layers
    }

    pub fn param_count(&self) -> usize {
        self.parameter_vars()
            .iter()
            .map(|p| p.dims().iter().product::<usize>())
            .sum()
    }

    pub fn loss(&self, ids: &Tensor, targets: &Tensor) -> NnResult<Var> {
        let logits = self.logits(ids)?.to_dtype(DType::F32)?;
        Ok(functional::cross_entropy(&logits, targets)?)
    }

    /// Loss of `ids` against `targets` with `params`, in the order of
    /// [`parameter_vars`](Module::parameter_vars), standing in for the model's own values; a
    /// pure function of its arguments for tracing.
    pub fn loss_with(
        &self,
        params: &[Tensor],
        ids: &Tensor,
        targets: &Tensor,
    ) -> Result<Tensor, TraceError> {
        let vars = self.parameter_vars();
        let saved: Vec<Tensor> = vars.iter().map(Var::value).collect();
        for (var, value) in vars.iter().zip(params) {
            var.set_value(value.clone()).map_err(trace_error)?;
        }
        let loss = with_no_grad(|| self.loss(ids, targets).map(|loss| loss.value()));
        for (var, value) in vars.iter().zip(saved) {
            var.set_value(value).map_err(trace_error)?;
        }
        loss.map_err(|error| match error {
            NnError::Autodiff(error) => trace_error(error),
            NnError::Tensor(error) => TraceError::Tensor(error),
            _ => TraceError::Tensor(TensorError::NotTraceable { op: "model" }),
        })
    }
}

fn trace_error(error: AutodiffError) -> TraceError {
    match error {
        AutodiffError::Tensor(error) => TraceError::Tensor(error),
        _ => TraceError::Tensor(TensorError::NotTraceable { op: "model" }),
    }
}

impl CausalLm for Gpt {
    fn new_cache(&self, batch: usize) -> NnResult<KvCache> {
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

    fn forward_cached(&self, ids: &Tensor, cache: &mut KvCache, last_only: bool) -> NnResult<Var> {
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

    fn forward_at(&self, ids: &Tensor, pos: &Tensor, cache: &KvCache) -> NnResult<Var> {
        let bias = cache.bias_at(pos)?;
        let mut x = self
            .tokens
            .lookup(ids)?
            .add(&self.positions.lookup(&pos.reshape(&[1, 1])?)?)?;
        for (layer, block) in self.blocks.iter().enumerate() {
            x = block.forward_at(&x, cache, layer, pos, &bias)?;
        }
        self.head.forward(&self.ln_f.forward(&x)?)
    }

    fn device(&self) -> Device {
        self.device.clone()
    }
}

impl Module for Gpt {
    /// `ids` holds `I32` token ids shaped `[batch, time]`.
    fn forward(&self, ids: &Var) -> NnResult<Var> {
        self.logits(&ids.value())
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("tokens".to_string(), &self.tokens),
            ("positions".to_string(), &self.positions),
            ("blocks".to_string(), &self.blocks),
            ("ln_f".to_string(), &self.ln_f),
            ("head".to_string(), &self.head),
        ]
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![
            ("tokens".to_string(), &mut self.tokens),
            ("positions".to_string(), &mut self.positions),
            ("blocks".to_string(), &mut self.blocks),
            ("ln_f".to_string(), &mut self.ln_f),
            ("head".to_string(), &mut self.head),
        ]
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        for (_, child) in self.children_mut() {
            child.to(device)?;
        }
        self.positions_index = self.positions_index.to(device)?;
        self.device = device.clone();
        Ok(())
    }
}
