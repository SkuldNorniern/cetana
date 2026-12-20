use cetana::DType;
use cetana::autodiff::{AutodiffError, Var, functional, with_no_grad};
use cetana::device::Device;
use cetana::nn::{
    BlockNorm, Embedding, LayerNorm, Linear, Module, ModuleList, NnError, NnResult,
    TransformerBlock,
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
}

pub struct Gpt {
    tokens: Embedding,
    positions: Embedding,
    blocks: ModuleList<TransformerBlock>,
    ln_f: LayerNorm,
    head: Linear,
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
            })
            .collect::<NnResult<ModuleList<_>>>()?;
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
        self.device = device.clone();
        Ok(())
    }
}
