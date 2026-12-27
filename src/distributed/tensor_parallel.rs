use std::slice::from_ref;

use numina::DType;

use super::group::Group;
use super::reduce::ReduceOp;
use crate::device::Device;
use crate::nn::functional::{embedding, linear};
use crate::nn::{
    BlockNorm, CausalSelfAttention, Linear, Module, NnError, NnResult, TransformerBlock, fold_seed,
};
use crate::tensor::{AttentionPath, Tensor};
use crate::trace::{TraceResult, host_op};
use crate::tree::{Tree, TreeResult, join};

/// A tensor-parallel group together with the differentiable collectives the layers of this
/// module are built from. Every rank of the group must run the same layers on the same
/// activations in the same order.
#[derive(Clone)]
pub struct TensorParallel {
    group: Group,
}

fn all_sum(group: &Group, x: &Tensor) -> TraceResult<Tensor> {
    group
        .all_reduce(x, ReduceOp::Sum)
        .wait()
        .map_err(|e| e.in_trace("reduce_out"))
}

fn copy_in_op(group: Group, x: &Tensor) -> TraceResult<Tensor> {
    let back = group.clone();
    let outs = host_op(
        "copy_in",
        from_ref(x),
        |v| Ok(vec![v[0].clone()]),
        move |_, _, gs| match &gs[0] {
            Some(g) => Ok(vec![Some(reduce_out_op(back.clone(), g)?)]),
            None => Ok(vec![None]),
        },
    )?;
    Ok(outs.into_iter().next().unwrap_or_else(|| x.clone()))
}

fn reduce_out_op(group: Group, x: &Tensor) -> TraceResult<Tensor> {
    let (forward, back) = (group.clone(), group);
    let outs = host_op(
        "reduce_out",
        from_ref(x),
        move |v| Ok(vec![all_sum(&forward, &v[0])?]),
        move |_, _, gs| match &gs[0] {
            Some(g) => Ok(vec![Some(copy_in_op(back.clone(), g)?)]),
            None => Ok(vec![None]),
        },
    )?;
    Ok(outs.into_iter().next().unwrap_or_else(|| x.clone()))
}

impl TensorParallel {
    pub fn new(group: Group) -> TensorParallel {
        TensorParallel { group }
    }

    pub fn group(&self) -> &Group {
        &self.group
    }

    pub fn rank(&self) -> usize {
        self.group.rank()
    }

    pub fn size(&self) -> usize {
        self.group.size()
    }

    /// Identity going forward, sum across the group going backward: enters a tensor-parallel
    /// region with an activation every rank holds.
    pub fn copy_in(&self, x: &Tensor) -> NnResult<Tensor> {
        if self.size() == 1 {
            return Ok(x.clone());
        }
        Ok(copy_in_op(self.group.clone(), x)?)
    }

    /// Sum across the group going forward, identity going backward: leaves a tensor-parallel
    /// region by adding the ranks' partial results.
    pub fn reduce_out(&self, x: &Tensor) -> NnResult<Tensor> {
        if self.size() == 1 {
            return Ok(x.clone());
        }
        Ok(reduce_out_op(self.group.clone(), x)?)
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

    /// Elementwise maximum across the group, with no gradient.
    fn all_max(&self, t: &Tensor) -> NnResult<Tensor> {
        let group = self.group.clone();
        let outs = host_op(
            "all_max",
            from_ref(t),
            move |v| {
                let out = group.all_reduce(&v[0], ReduceOp::Max).wait();
                Ok(vec![out.map_err(|e| e.in_trace("all_max"))?])
            },
            |_, _, _| Ok(vec![None]),
        )?;
        Ok(outs.into_iter().next().unwrap_or_else(|| t.clone()))
    }
}

/// [`Tensor::shard_ids`] as a node a trace replays on each call.
fn shard_ids(ids: &Tensor, start: usize, rows: usize) -> NnResult<(Tensor, Tensor)> {
    let outs = host_op(
        "shard_ids",
        from_ref(ids),
        move |v| {
            let (local, owned) = v[0].shard_ids(start, rows)?;
            Ok(vec![local, owned])
        },
        |_, _, _| Ok(vec![None]),
    )?;
    match <[Tensor; 2]>::try_from(outs) {
        Ok([local, owned]) => Ok((local, owned)),
        Err(_) => Ok(ids.shard_ids(start, rows)?),
    }
}

fn weight_and_bias(weight: &Tensor, bias: Option<&Tensor>, out: &mut Vec<Tensor>) {
    out.push(weight.clone());
    out.extend(bias.cloned());
}

fn weight_and_bias_names(prefix: &str, bias: bool, out: &mut Vec<String>) {
    out.push(join(prefix, "weight"));
    if bias {
        out.push(join(prefix, "bias"));
    }
}

/// A [`Linear`] whose output features are split across the group: each rank holds
/// `out / size` rows of the weight and the matching bias entries, and its output is the
/// matching slice of the full output. Feed it activations every rank holds; the backward
/// pass sums the input gradient across ranks.
pub struct ColumnParallelLinear {
    /// The `[out / size, in]` weight shard.
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub tp: TensorParallel,
}

impl ColumnParallelLinear {
    /// This rank's share of `full`. With `sections` above one the output features are that
    /// many equal blocks (a fused query-key-value projection) and each block is split.
    pub fn from_full(
        full: &Linear,
        sections: usize,
        tp: &TensorParallel,
    ) -> NnResult<ColumnParallelLinear> {
        let name = "ColumnParallelLinear";
        let weight = tp.shard(name, "out_features", &full.weight, 0, sections)?;
        let bias = full
            .bias
            .as_ref()
            .map(|bias| tp.shard(name, "out_features", bias, 0, sections))
            .transpose()?;
        Ok(ColumnParallelLinear {
            weight,
            bias,
            tp: tp.clone(),
        })
    }
}

impl Tree for ColumnParallelLinear {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        weight_and_bias(&self.weight, self.bias.as_ref(), out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self> {
        Ok(ColumnParallelLinear {
            weight: self.weight.rebuild(leaves)?,
            bias: self.bias.rebuild(leaves)?,
            tp: self.tp.clone(),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        weight_and_bias_names(prefix, self.bias.is_some(), out);
    }
}

impl Module for ColumnParallelLinear {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        let x = self.tp.copy_in(x)?;
        linear(&x, &self.weight, self.bias.as_ref())
    }
}

/// A [`Linear`] whose input features are split across the group: each rank holds
/// `in / size` columns of the weight, takes the matching slice of the input and the partial
/// outputs are summed across ranks. The bias is replicated and added once after the sum.
pub struct RowParallelLinear {
    /// The `[out, in / size]` weight shard.
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub tp: TensorParallel,
}

impl RowParallelLinear {
    pub fn from_full(full: &Linear, tp: &TensorParallel) -> NnResult<RowParallelLinear> {
        let weight = tp.shard("RowParallelLinear", "in_features", &full.weight, 1, 1)?;
        let bias = full.bias.as_ref().map(Tensor::copy).transpose()?;
        Ok(RowParallelLinear {
            weight,
            bias,
            tp: tp.clone(),
        })
    }
}

impl Tree for RowParallelLinear {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        weight_and_bias(&self.weight, self.bias.as_ref(), out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self> {
        Ok(RowParallelLinear {
            weight: self.weight.rebuild(leaves)?,
            bias: self.bias.rebuild(leaves)?,
            tp: self.tp.clone(),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        weight_and_bias_names(prefix, self.bias.is_some(), out);
    }
}

impl Module for RowParallelLinear {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        let partial = linear(x, &self.weight, None)?;
        let summed = self.tp.reduce_out(&partial)?;
        match &self.bias {
            Some(bias) => Ok(summed.add(bias)?),
            None => Ok(summed),
        }
    }
}

/// An [`Embedding`](crate::nn::Embedding) whose rows are split across the group: rank `r`
/// holds rows `r * rows .. (r + 1) * rows`, looks up the ids it owns and the partial results
/// are summed across ranks.
pub struct VocabParallelEmbedding {
    pub weight: Tensor,
    pub tp: TensorParallel,
}

impl VocabParallelEmbedding {
    /// This rank's rows of the `[vocab, dim]` table `full`.
    pub fn from_full(full: &Tensor, tp: &TensorParallel) -> NnResult<VocabParallelEmbedding> {
        let weight = tp.shard("VocabParallelEmbedding", "vocab", full, 0, 1)?;
        Ok(VocabParallelEmbedding {
            weight,
            tp: tp.clone(),
        })
    }

    /// Rows selected by an `I32` id tensor on the weight's device, shaped `ids.dims() + [dim]`.
    pub fn lookup(&self, ids: &Tensor) -> NnResult<Tensor> {
        let rows = self.weight.dims()[0];
        let (local, owned) = shard_ids(ids, self.tp.rank() * rows, rows)?;
        let mask = owned.to_dtype(self.weight.dtype())?.unsqueeze(ids.rank())?;
        let found = embedding(&self.weight, &local)?.mul(&mask)?;
        self.tp.reduce_out(&found)
    }
}

impl Tree for VocabParallelEmbedding {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self> {
        Ok(VocabParallelEmbedding {
            weight: self.weight.rebuild(leaves)?,
            tp: self.tp.clone(),
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "weight"));
    }
}

impl Module for VocabParallelEmbedding {
    /// `x` holds `I32` ids.
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        self.lookup(x)
    }
}

/// Mean negative log-likelihood of `targets` under the softmax over the vocabulary, given
/// each rank's `[.., vocab / size]` slice of the logits (rank `r` holding the classes from
/// `r * vocab / size`), without gathering the logits. The loss is the same on every rank.
pub fn vocab_parallel_cross_entropy(
    tp: &TensorParallel,
    logits: &Tensor,
    targets: &Tensor,
) -> NnResult<Tensor> {
    let rows = targets.numel();
    let share = logits.dims().last().copied().unwrap_or(1);
    let flat = logits.reshape(&[rows, share])?;
    let peak = tp.all_max(&flat.max(&[1], true)?)?;
    let shifted = flat.sub(&peak)?;
    let total = tp.reduce_out(&shifted.exp()?.sum(&[1], true)?)?;
    let log_norm = total.log()?.add(&peak)?;

    let (local, owned) = shard_ids(&targets.reshape(&[rows, 1])?, tp.rank() * share, share)?;
    let mask = owned.to_dtype(flat.dtype())?;
    let picked = flat.gather(1, &local)?.mul(&mask)?;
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
        let attn_seed = fold_seed(seed, 0);
        let attn = CausalSelfAttention {
            qkv: Box::new(column(embd, 3 * embd, fold_seed(attn_seed, 0), 3)?),
            proj: Box::new(row(embd, embd, fold_seed(attn_seed, 1))?),
            heads: local_heads,
            head_dim: embd / heads,
            max_seq,
            path: AttentionPath::default(),
        };
        Ok(TransformerBlock {
            ln1: norm.build(embd, dtype, device)?,
            attn,
            ln2: norm.build(embd, dtype, device)?,
            up: Box::new(column(embd, 4 * embd, fold_seed(seed, 1), 1)?),
            down: Box::new(row(4 * embd, embd, fold_seed(seed, 2))?),
            remat: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::group::tests::{drive, run_join};
    use super::*;
    #[cfg(feature = "gpu")]
    use crate::device::devices;
    use crate::nn::Embedding;
    use crate::nn::loss::{NllConfig, cross_entropy};
    use crate::trace::value_and_grad;
    use crate::tree::{leaves, names};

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

    struct Tiny<E, B, H> {
        embed: E,
        block: B,
        head: H,
    }

    impl<E: Tree, B: Tree, H: Tree> Tree for Tiny<E, B, H> {
        fn leaves(&self, out: &mut Vec<Tensor>) {
            self.embed.leaves(out);
            self.block.leaves(out);
            self.head.leaves(out);
        }

        fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self> {
            Ok(Tiny {
                embed: self.embed.rebuild(leaves)?,
                block: self.block.rebuild(leaves)?,
                head: self.head.rebuild(leaves)?,
            })
        }

        fn names(&self, prefix: &str, out: &mut Vec<String>) {
            self.embed.names(&join(prefix, "embed"), out);
            self.block.names(&join(prefix, "block"), out);
            self.head.names(&join(prefix, "head"), out);
        }
    }

    type Full = Tiny<Embedding, TransformerBlock, Linear>;
    type Split = Tiny<VocabParallelEmbedding, TransformerBlock, ColumnParallelLinear>;

    fn full(device: &Device, dtype: DType) -> Full {
        Tiny {
            embed: Embedding::new(VOCAB, EMBD, 1, dtype, device).unwrap(),
            block: TransformerBlock::new(EMBD, 4, 6, BlockNorm::Layer(1e-5), 3, dtype, device)
                .unwrap(),
            head: Linear::new(EMBD, VOCAB, false, 9, dtype, device).unwrap(),
        }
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
        let full = full(device, dtype);
        let loss = |m: &Full, (ids, targets): &(Tensor, Tensor)| {
            let x = m.embed.lookup(ids)?;
            let logits = m.head.forward(&m.block.forward(&x)?)?;
            cross_entropy(&logits, targets, &NllConfig::default())
        };
        let batch = (ids.clone(), targets.clone());
        let (want_loss, want) = value_and_grad(loss)(&full, &batch).unwrap();

        let split = Tiny {
            embed: VocabParallelEmbedding::from_full(&full.embed.weight, tp).unwrap(),
            block: TransformerBlock::tensor_parallel(
                EMBD,
                4,
                6,
                BlockNorm::Layer(1e-5),
                3,
                dtype,
                device,
                tp,
            )
            .unwrap(),
            head: ColumnParallelLinear::from_full(
                &Linear::new(EMBD, VOCAB, false, 9, dtype, device).unwrap(),
                1,
                tp,
            )
            .unwrap(),
        };
        let split_loss = |m: &Split, (ids, targets): &(Tensor, Tensor)| {
            let x = m.embed.lookup(ids)?;
            let logits = m.head.forward(&m.block.forward(&x)?)?;
            vocab_parallel_cross_entropy(tp, &logits, targets)
        };
        let (got_loss, got) = value_and_grad(split_loss)(&split, &batch).unwrap();
        check_close("loss", &host(&got_loss), &host(&want_loss), tol);

        let (got_names, want_names) = (names(&got), names(&want));
        assert_eq!(got_names, want_names);
        for ((name, got), want) in got_names.iter().zip(leaves(&got)).zip(leaves(&want)) {
            let want = match axis_of(name) {
                Some((axis, sections)) => tp.shard("test", "grad", &want, axis, sections).unwrap(),
                None => want,
            };
            check_close(name, &host(&got), &host(&want), tol);
        }
    }

    fn run_pair(groups: Vec<Group>, dtype: DType, tol: f64) {
        drive(groups, &|group: Group| {
            let device = group.device().clone();
            check_rank(&device, dtype, &TensorParallel::new(group), tol);
        });
    }

    #[test]
    fn two_ranks_match_one_rank_forward_and_gradients() {
        run_pair(
            Group::local(&[Device::cpu(), Device::cpu()]).unwrap(),
            DType::F32,
            1e-4,
        );
        run_join(2, 1, 2, |group| {
            let device = group.device().clone();
            check_rank(&device, DType::F32, &TensorParallel::new(group), 1e-4);
        });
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
        run_pair(Group::local(&[a, b]).unwrap(), DType::F32, 2e-3);
    }

    #[test]
    fn shards_must_divide() {
        let solo = TensorParallel::new(Group::solo(&Device::cpu()).unwrap());
        let full = Linear::new(4, 6, true, 1, DType::F32, &Device::cpu()).unwrap();
        assert!(ColumnParallelLinear::from_full(&full, 1, &solo).is_ok());
        let pair = Group::local(&[Device::cpu(), Device::cpu()]).unwrap();
        let tp = TensorParallel::new(pair.into_iter().next().unwrap());
        let odd = Linear::new(5, 3, true, 1, DType::F32, &Device::cpu()).unwrap();
        assert!(matches!(
            ColumnParallelLinear::from_full(&odd, 1, &tp),
            Err(NnError::ShardsDoNotDivide { .. })
        ));
    }
}
