use std::sync::{Arc, Mutex, PoisonError};

use numina::DType;

use crate::autodiff::{AutodiffError, BackwardFn, Var, functional};
use crate::collective::{CollectiveError, ProcessGroup, ReduceOp};
use crate::device::Device;
use crate::nn::{
    BlockNorm, CausalSelfAttention, Linear, Module, NnError, NnResult, TransformerBlock,
};
use crate::tensor::Tensor;

/// A tensor-parallel group together with the autodiff-aware collectives the layers of this
/// module are built from.
///
/// Every rank of the group must run the same layers on the same activations in the same
/// order. A collective that fails during a backward pass surfaces there as
/// [`AutodiffError::CustomBackward`]; its cause is kept for [`take_failure`](Self::take_failure).
#[derive(Clone)]
pub struct TensorParallel {
    group: ProcessGroup,
    failure: Arc<Mutex<Option<CollectiveError>>>,
}

impl TensorParallel {
    pub fn new(group: ProcessGroup) -> TensorParallel {
        TensorParallel {
            group,
            failure: Arc::new(Mutex::new(None)),
        }
    }

    pub fn group(&self) -> &ProcessGroup {
        &self.group
    }

    pub fn rank(&self) -> usize {
        self.group.rank()
    }

    pub fn size(&self) -> usize {
        self.group.world_size()
    }

    /// The collective error behind the last failed backward pass, if any.
    pub fn take_failure(&self) -> Option<CollectiveError> {
        self.failure
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    /// Identity going forward, sum across the group going backward: enters a tensor-parallel
    /// region with an activation every rank holds.
    pub fn copy_in(&self, x: &Var) -> Var {
        if self.size() == 1 {
            return x.clone();
        }
        let (group, failure) = (self.group.clone(), Arc::clone(&self.failure));
        let backward: BackwardFn = Arc::new(move |grad| {
            let summed = group.all_reduce(grad, ReduceOp::Sum).map_err(|error| {
                *failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
                AutodiffError::CustomBackward
            })?;
            Ok(vec![Some(summed)])
        });
        Var::custom(&[x], x.value(), backward)
    }

    /// Sum across the group going forward, identity going backward: leaves a tensor-parallel
    /// region by adding the ranks' partial results.
    pub fn reduce_out(&self, x: &Var) -> NnResult<Var> {
        if self.size() == 1 {
            return Ok(x.clone());
        }
        let summed = self.group.all_reduce(&x.value(), ReduceOp::Sum)?;
        let backward: BackwardFn = Arc::new(|grad| Ok(vec![Some(grad.clone())]));
        Ok(Var::custom(&[x], summed, backward))
    }

    fn parts(&self, module: &'static str, field: &'static str, size: usize) -> NnResult<usize> {
        let parts = self.size();
        if size % parts != 0 {
            return Err(NnError::ShardsDoNotDivide {
                module,
                field,
                size,
                parts,
            });
        }
        Ok(size / parts)
    }

    /// This rank's share of `full` along `axis`, cut into `sections` equal sections of
    /// which each contributes its own share, as a copy.
    fn shard(
        &self,
        module: &'static str,
        field: &'static str,
        full: &Tensor,
        axis: usize,
        sections: usize,
    ) -> NnResult<Tensor> {
        let size = full.dims()[axis];
        let per_section = size / sections;
        let share = self.parts(module, field, per_section)?;
        let pieces = (0..sections)
            .map(|s| full.narrow(axis, s * per_section + self.rank() * share, share))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Tensor::cat(&pieces, axis)?.copy()?)
    }

    fn all_max(&self, t: &Tensor) -> NnResult<Tensor> {
        Ok(self.group.all_reduce(t, ReduceOp::Max)?)
    }
}

fn parameter_of(value: Tensor) -> Var {
    Var::parameter(value)
}

fn moved(var: &Var, device: &Device) -> NnResult<Var> {
    Ok(Var::leaf(var.value().to(device)?, var.requires_grad()))
}

/// A [`Linear`] whose output features are split across the group: each rank holds
/// `out / size` rows of the weight and the matching bias entries, and its output is the
/// matching slice of the full output. Feed it activations every rank holds; the backward
/// pass sums the input gradient across ranks.
pub struct ColumnParallelLinear {
    weight: Var,
    bias: Option<Var>,
    tp: TensorParallel,
}

impl ColumnParallelLinear {
    /// This rank's share of `full`. With `sections` above one the output features are that
    /// many equal blocks (a fused query-key-value projection) and each block is split.
    pub fn from_full(
        full: &Linear,
        sections: usize,
        tp: &TensorParallel,
    ) -> NnResult<ColumnParallelLinear> {
        let weight = tp.shard(
            "ColumnParallelLinear",
            "out_features",
            &full.weight().value(),
            0,
            sections,
        )?;
        let bias = full
            .bias()
            .map(|bias| {
                tp.shard(
                    "ColumnParallelLinear",
                    "out_features",
                    &bias.value(),
                    0,
                    sections,
                )
            })
            .transpose()?;
        Ok(ColumnParallelLinear {
            weight: parameter_of(weight),
            bias: bias.map(parameter_of),
            tp: tp.clone(),
        })
    }

    /// The `[out / size, in]` weight shard.
    pub fn weight(&self) -> &Var {
        &self.weight
    }
}

impl Module for ColumnParallelLinear {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let x = self.tp.copy_in(x);
        Ok(functional::linear(&x, &self.weight, self.bias.as_ref())?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        let mut parameters = vec![("weight".to_string(), self.weight.clone())];
        if let Some(bias) = &self.bias {
            parameters.push(("bias".to_string(), bias.clone()));
        }
        parameters
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.weight = moved(&self.weight, device)?;
        if let Some(bias) = &self.bias {
            self.bias = Some(moved(bias, device)?);
        }
        Ok(())
    }
}

/// A [`Linear`] whose input features are split across the group: each rank holds
/// `in / size` columns of the weight, takes the matching slice of the input and the partial
/// outputs are summed across ranks. The bias is replicated and added once after the sum.
pub struct RowParallelLinear {
    weight: Var,
    bias: Option<Var>,
    tp: TensorParallel,
}

impl RowParallelLinear {
    pub fn from_full(full: &Linear, tp: &TensorParallel) -> NnResult<RowParallelLinear> {
        let weight = tp.shard(
            "RowParallelLinear",
            "in_features",
            &full.weight().value(),
            1,
            1,
        )?;
        let bias = full.bias().map(|bias| bias.value().copy()).transpose()?;
        Ok(RowParallelLinear {
            weight: parameter_of(weight),
            bias: bias.map(parameter_of),
            tp: tp.clone(),
        })
    }

    /// The `[out, in / size]` weight shard.
    pub fn weight(&self) -> &Var {
        &self.weight
    }
}

impl Module for RowParallelLinear {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let partial = functional::linear(x, &self.weight, None)?;
        let summed = self.tp.reduce_out(&partial)?;
        match &self.bias {
            Some(bias) => Ok(summed.add(bias)?),
            None => Ok(summed),
        }
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        let mut parameters = vec![("weight".to_string(), self.weight.clone())];
        if let Some(bias) = &self.bias {
            parameters.push(("bias".to_string(), bias.clone()));
        }
        parameters
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.weight = moved(&self.weight, device)?;
        if let Some(bias) = &self.bias {
            self.bias = Some(moved(bias, device)?);
        }
        Ok(())
    }
}

/// An [`Embedding`](crate::nn::Embedding) whose rows are split across the group: rank `r`
/// holds rows `r * rows .. (r + 1) * rows`, looks up the ids it owns and the partial results
/// are summed across ranks.
pub struct VocabParallelEmbedding {
    weight: Var,
    tp: TensorParallel,
}

impl VocabParallelEmbedding {
    /// This rank's rows of the `[vocab, dim]` table `full`.
    pub fn from_full(full: &Tensor, tp: &TensorParallel) -> NnResult<VocabParallelEmbedding> {
        let weight = tp.shard("VocabParallelEmbedding", "vocab", full, 0, 1)?;
        Ok(VocabParallelEmbedding {
            weight: parameter_of(weight),
            tp: tp.clone(),
        })
    }

    pub fn weight(&self) -> &Var {
        &self.weight
    }

    /// Rows selected by an `I32` id tensor on the weight's device, shaped `ids.dims() + [dim]`.
    pub fn lookup(&self, ids: &Tensor) -> NnResult<Var> {
        let rows = self.weight.dims()[0];
        let (local, owned) = ids.shard_ids(self.tp.rank() * rows, rows)?;
        let mask = owned.to_dtype(self.weight.dtype())?.unsqueeze(ids.rank())?;
        let found = functional::embedding(&self.weight, &local)?.mul(&Var::new(mask))?;
        self.tp.reduce_out(&found)
    }
}

impl Module for VocabParallelEmbedding {
    /// `x` holds `I32` ids.
    fn forward(&self, x: &Var) -> NnResult<Var> {
        self.lookup(&x.value())
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        vec![("weight".to_string(), self.weight.clone())]
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.weight = moved(&self.weight, device)?;
        Ok(())
    }
}

/// Mean negative log-likelihood of `targets` under the softmax over the vocabulary, given
/// each rank's `[.., vocab / size]` slice of the logits (rank `r` holding the classes from
/// `r * vocab / size`), without gathering the logits. The loss is the same on every rank.
pub fn vocab_parallel_cross_entropy(
    tp: &TensorParallel,
    logits: &Var,
    targets: &Tensor,
) -> NnResult<Var> {
    let rows = targets.numel();
    let share = logits.dims().last().copied().unwrap_or(1);
    let flat = logits.reshape(&[rows, share])?;
    let peak = tp.all_max(&flat.value().max(&[1], true)?)?;
    let shifted = flat.sub(&Var::new(peak.clone()))?;
    let total = tp.reduce_out(&shifted.exp()?.sum(&[1], true)?)?;
    let log_norm = total.log()?.add(&Var::new(peak))?;

    let (local, owned) = targets
        .reshape(&[rows, 1])?
        .shard_ids(tp.rank() * share, share)?;
    let mask = owned.to_dtype(flat.dtype())?;
    let picked = flat.gather(1, &local)?.mul(&Var::new(mask))?;
    let target_logit = tp.reduce_out(&picked)?;
    Ok(log_norm.sub(&target_logit)?.mean_all()?)
}

impl TransformerBlock {
    /// A [`TransformerBlock::new`] with the same weights for the given arguments, its attention
    /// heads and MLP width split across the group. `heads` and `4 * embd` must be multiples of
    /// the group size.
    #[allow(clippy::too_many_arguments)]
    pub fn tensor_parallel(
        embd: usize,
        heads: usize,
        max_seq: usize,
        norm: BlockNorm,
        seed: u64,
        dtype: DType,
        device: &Device,
        tp: &TensorParallel,
    ) -> NnResult<TransformerBlock> {
        if heads == 0 || embd % heads != 0 {
            return Err(NnError::HeadsDoNotDivide { embd, heads });
        }
        let local_heads = tp.parts("TransformerBlock", "heads", heads)?;
        let column = |inputs, outputs, seed, sections| {
            let full = Linear::new(inputs, outputs, true, seed, dtype, device)?;
            ColumnParallelLinear::from_full(&full, sections, tp)
        };
        let row = |inputs, outputs, seed| {
            let full = Linear::new(inputs, outputs, true, seed, dtype, device)?;
            RowParallelLinear::from_full(&full, tp)
        };
        let attn = CausalSelfAttention::with_projections(
            Box::new(column(embd, 3 * embd, seed, 3)?),
            Box::new(row(embd, embd, seed + 2)?),
            local_heads,
            embd / heads,
            max_seq,
            dtype,
            device,
        )?;
        Ok(TransformerBlock::from_parts(
            norm.build(embd, dtype, device)?,
            attn,
            norm.build(embd, dtype, device)?,
            Box::new(column(embd, 4 * embd, seed + 4, 1)?),
            Box::new(row(4 * embd, embd, seed + 6)?),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;
    #[cfg(feature = "gpu")]
    use crate::device::devices;
    use crate::nn::Embedding;

    const VOCAB: usize = 32;
    const EMBD: usize = 8;

    fn ints(values: Vec<i32>, device: &Device) -> Tensor {
        Tensor::from_vec(values, &[2, 5], device).unwrap()
    }

    fn data(device: &Device) -> (Tensor, Tensor) {
        let ids = (0..10).map(|i| (i * 7 + 3) % VOCAB as i32).collect();
        let targets = (0..10).map(|i| (i * 11 + 5) % VOCAB as i32).collect();
        (ints(ids, device), ints(targets, device))
    }

    struct Tiny {
        embed: Embedding,
        block: TransformerBlock,
        head: Linear,
    }

    impl Tiny {
        fn full(device: &Device, dtype: DType) -> Tiny {
            Tiny {
                embed: Embedding::new(VOCAB, EMBD, 1, dtype, device).unwrap(),
                block: TransformerBlock::new(EMBD, 4, 6, BlockNorm::Layer(1e-5), 3, dtype, device)
                    .unwrap(),
                head: Linear::new(EMBD, VOCAB, false, 9, dtype, device).unwrap(),
            }
        }

        fn run(&self, ids: &Tensor, targets: &Tensor) -> (Tensor, Vec<(String, Var)>) {
            let x = self.embed.lookup(ids).unwrap();
            let logits = self.head.forward(&self.block.forward(&x).unwrap()).unwrap();
            let loss =
                functional::cross_entropy(&logits, targets, &functional::NllConfig::default())
                    .unwrap();
            loss.backward().unwrap();
            (loss.value(), named(&self.embed, &self.block, &self.head))
        }
    }

    fn named(embed: &dyn Module, block: &dyn Module, head: &dyn Module) -> Vec<(String, Var)> {
        let mut all = Vec::new();
        for (prefix, module) in [("embed", embed), ("block", block), ("head", head)] {
            for (name, var) in module.parameters() {
                all.push((format!("{prefix}.{name}"), var));
            }
        }
        all
    }

    fn axis_of(name: &str) -> Option<(usize, usize)> {
        match name {
            "block.attn.qkv.weight" | "block.attn.qkv.bias" => Some((0, 3)),
            "block.up.weight" | "block.up.bias" | "head.weight" | "embed.weight" => Some((0, 1)),
            "block.attn.proj.weight" | "block.down.weight" => Some((1, 1)),
            _ => None,
        }
    }

    fn host(t: &Tensor) -> Vec<f64> {
        t.to(&Device::cpu())
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
    }

    fn check_close(what: &str, got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len(), "{what}");
        let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= tol * scale, "{what}: {g} vs {w}");
        }
    }

    fn check_rank(device: &Device, dtype: DType, tp: &TensorParallel, tol: f64) {
        let (ids, targets) = data(device);
        let full = Tiny::full(device, dtype);
        let (want_loss, want) = full.run(&ids, &targets);

        let embed = VocabParallelEmbedding::from_full(&full.embed.weight().value(), tp).unwrap();
        let block = TransformerBlock::tensor_parallel(
            EMBD,
            4,
            6,
            BlockNorm::Layer(1e-5),
            3,
            dtype,
            device,
            tp,
        )
        .unwrap();
        let head = ColumnParallelLinear::from_full(
            &Linear::new(EMBD, VOCAB, false, 9, dtype, device).unwrap(),
            1,
            tp,
        )
        .unwrap();
        let x = embed.lookup(&ids).unwrap();
        let logits = head.forward(&block.forward(&x).unwrap()).unwrap();
        let loss = vocab_parallel_cross_entropy(tp, &logits, &targets).unwrap();
        loss.backward().unwrap();
        check_close("loss", &host(&loss.value()), &host(&want_loss), tol);

        let got = named(&embed, &block, &head);
        assert_eq!(got.len(), want.len());
        for ((name, got), (want_name, want)) in got.iter().zip(&want) {
            assert_eq!(name, want_name);
            let want = want.grad().unwrap();
            let want = match axis_of(name) {
                Some((axis, sections)) => tp.shard("test", "grad", &want, axis, sections).unwrap(),
                None => want,
            };
            check_close(name, &host(&got.grad().unwrap()), &host(&want), tol);
        }
        assert!(tp.take_failure().is_none());
    }

    fn run_pair(devices: [Device; 2], dtype: DType, tol: f64) {
        let groups = ProcessGroup::local(2).unwrap();
        thread::scope(|scope| {
            for (group, device) in groups.into_iter().zip(&devices) {
                scope.spawn(move || {
                    check_rank(device, dtype, &TensorParallel::new(group), tol);
                });
            }
        });
    }

    #[test]
    fn two_cpu_ranks_match_one_rank_forward_and_gradients() {
        run_pair([Device::cpu(), Device::cpu()], DType::F32, 1e-4);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn two_gpu_ranks_match_one_rank_forward_and_gradients() {
        let infos = devices();
        if infos.len() < 2 {
            println!("skipping: fewer than two adapters");
            return;
        }
        let Ok(a) = Device::gpu(infos[0].ordinal) else {
            return;
        };
        let Ok(b) = Device::gpu(infos[1].ordinal) else {
            return;
        };
        run_pair([a, b], DType::F32, 2e-3);
    }

    #[test]
    fn shards_must_divide() {
        let solo = TensorParallel::new(ProcessGroup::solo().unwrap());
        let full = Linear::new(4, 6, true, 1, DType::F32, &Device::cpu()).unwrap();
        assert!(ColumnParallelLinear::from_full(&full, 1, &solo).is_ok());
        let pair = ProcessGroup::local(2).unwrap();
        let tp = TensorParallel::new(pair.into_iter().next().unwrap());
        let odd = Linear::new(5, 3, true, 1, DType::F32, &Device::cpu()).unwrap();
        assert!(matches!(
            ColumnParallelLinear::from_full(&odd, 1, &tp),
            Err(NnError::ShardsDoNotDivide { .. })
        ));
    }
}
