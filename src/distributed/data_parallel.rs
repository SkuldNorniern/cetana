use std::path::Path;
use std::result::Result as StdResult;
use std::sync::Arc;

use super::bucket::{
    all_reduce_buckets, all_reduce_one, clip_across, no_grads, pack, plan, wait_all,
};
use super::error::DistributedResult;
use super::group::Group;
use super::reduce::ReduceOp;
use super::shard_file::{load_rank, save_rank};
use super::unit::{Prefetch, Unit, chain};
use crate::device::Device;
use crate::optim::{Hyper, OptimResult, Optimizer, clip_grad_norm};
use crate::tensor::Tensor;
use crate::trace::{TraceError, TraceResult, host_op};
use crate::tree::{self, Tree, TreeError, TreeResult, join};

/// Default bucket size: gradients are reduced in groups of about this many bytes.
pub const DEFAULT_BUCKET_BYTES: usize = 4 << 20;
/// Default number of units [`DataParallel::chain`] gathers ahead of the one running.
pub const DEFAULT_PREFETCH: usize = 2;

/// What [`DataParallel`] splits across the ranks besides the batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shard {
    /// Every rank holds everything; gradients are all-reduced (DDP).
    None,
    /// Optimizer state and gradients are split: buckets are reduce-scattered, every rank
    /// steps its slice and the parameters are all-gathered (ZeRO-2).
    Optimizer,
    /// Parameters, gradients and optimizer state are split: a [`Unit`] is gathered while it
    /// runs and its gradient reduce-scattered (FSDP, ZeRO-3). With `reshard_after_forward`
    /// a unit's gathered weights are dropped after the forward pass and gathered again in
    /// the backward pass; without, they stay until backward, costing memory but a third of
    /// the bytes.
    Parameters { reshard_after_forward: bool },
}

struct Member {
    leaf: usize,
    numel: usize,
    dims: Vec<usize>,
}

struct Bucket {
    members: Vec<Member>,
    padded: usize,
}

/// How `Shard::Optimizer` packs the parameters into buckets and slices them.
struct Layout {
    buckets: Vec<Bucket>,
    leaves: usize,
    world: usize,
}

impl Layout {
    /// The partition as text, stored beside a saved state so a file is only loaded into
    /// the same partition.
    fn signature(&self) -> String {
        let buckets: Vec<String> = self
            .buckets
            .iter()
            .map(|bucket| {
                let members: Vec<String> = bucket
                    .members
                    .iter()
                    .map(|m| format!("{}:{}", m.leaf, m.numel))
                    .collect();
                members.join(",")
            })
            .collect();
        format!("{}/{}", self.leaves, buckets.join(";"))
    }
}

/// [`DataParallel`]'s state: the inner optimizer's state and, with `Shard::Optimizer`, this
/// rank's slice of every bucket of parameters it steps. Sliced, its leaves are named
/// `shard.<i>` and `optimizer.<inner name>`; otherwise as the inner state's.
pub struct DpState<S> {
    layout: Option<Arc<Layout>>,
    shards: Vec<Tensor>,
    inner: S,
}

impl<S: Clone> Clone for DpState<S> {
    fn clone(&self) -> Self {
        DpState {
            layout: self.layout.clone(),
            shards: self.shards.clone(),
            inner: self.inner.clone(),
        }
    }
}

impl<S> DpState<S> {
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Elements of the parameter slices this rank steps, padding included; zero unless
    /// `Shard::Optimizer`.
    pub fn shard_numel(&self) -> usize {
        self.shards.iter().map(Tensor::numel).sum()
    }
}

impl<S: Tree> Tree for DpState<S> {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.shards.leaves(out);
        self.inner.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self> {
        Ok(DpState {
            layout: self.layout.clone(),
            shards: self.shards.rebuild(leaves)?,
            inner: self.inner.rebuild(leaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        match self.layout {
            Some(_) => {
                self.shards.names(&join(prefix, "shard"), out);
                self.inner.names(&join(prefix, "optimizer"), out);
            }
            None => self.inner.names(prefix, out),
        }
    }
}

/// Data-parallel training over a [`Group`]: every rank computes gradients on its share of
/// the batch and the update equals one rank stepping on the whole batch, up to float
/// reduction order. [`Shard`] picks what else is split.
///
/// Build the model from [`unit`](Self::unit)s (one per block, say), run them with
/// [`chain`](Self::chain) or [`Unit::gather`], and use the `DataParallel` as the optimizer:
///
/// ```ignore
/// let dp = DataParallel::new(&group, adam, Shard::Parameters { reshard_after_forward: true });
/// let mut units = blocks.iter().map(|b| dp.unit(b)).collect::<Result<Vec<_>, _>>()?;
/// let mut state = dp.init(&units)?;
/// let loss = |units: &Vec<Unit<TransformerBlock>>, x: &Tensor| {
///     let h = dp.chain(units, &[x.clone()], |block, h| Ok(vec![block.forward(&h[0])?]))?;
///     Ok::<_, DistributedError>(h[0].mean_all()?)
/// };
/// let (_, grads) = value_and_grad(loss)(&units, &local_batch)?;
/// dp.update(&mut state, &mut units, &grads, &lr)?;
/// ```
///
/// A plain model works with `Shard::None` and `Shard::Optimizer` after
/// [`replicate`](Self::replicate). The collectives are graph nodes, so a whole step runs
/// inside [`jit`](crate::trace::jit). Every rank must run the same steps.
pub struct DataParallel<O> {
    group: Group,
    inner: O,
    shard: Shard,
    bucket_bytes: usize,
    max_grad_norm: Option<f64>,
    prefetch: Arc<Prefetch>,
}

impl<O: Optimizer> DataParallel<O> {
    pub fn new(group: &Group, inner: O, shard: Shard) -> DataParallel<O> {
        DataParallel {
            group: group.clone(),
            inner,
            shard,
            bucket_bytes: DEFAULT_BUCKET_BYTES,
            max_grad_norm: None,
            prefetch: Arc::new(Prefetch::new(DEFAULT_PREFETCH)),
        }
    }

    /// Reduce gradients in buckets of about `bytes`; 0 gives every leaf its own.
    pub fn bucket_bytes(mut self, bytes: usize) -> DataParallel<O> {
        self.bucket_bytes = bytes;
        self
    }

    /// Gather `depth` units ahead of the one [`chain`](Self::chain) runs.
    pub fn prefetch(mut self, depth: usize) -> DataParallel<O> {
        self.prefetch = Arc::new(Prefetch::new(depth));
        self
    }

    /// Scale the averaged gradients so their norm over all ranks is at most `max_norm`
    /// before every update.
    pub fn max_grad_norm(mut self, max_norm: f64) -> DataParallel<O> {
        self.max_grad_norm = Some(max_norm);
        self
    }

    pub fn group(&self) -> &Group {
        &self.group
    }

    pub fn inner(&self) -> &O {
        &self.inner
    }

    pub fn shard(&self) -> Shard {
        self.shard
    }

    /// `tree` with rank 0's values on every rank, for the initial parameters.
    pub fn replicate<P: Tree>(&self, tree: &P) -> DistributedResult<P> {
        let leaves = tree::leaves(tree);
        if self.group.size() == 1 || leaves.is_empty() {
            return Ok(tree::from_leaves(tree, leaves)?);
        }
        let group = self.group.clone();
        let out = host_op(
            "dp_broadcast",
            &leaves,
            move |xs| {
                Ok(wait_all(
                    xs.iter().map(|x| group.broadcast(x, 0)).collect(),
                )?)
            },
            no_grads,
        )?;
        Ok(tree::from_leaves(tree, out)?)
    }

    /// Rank 0's `full` as a unit of the model: whole on every rank, or sliced with
    /// `Shard::Parameters`.
    pub fn unit<P: Tree>(&self, full: &P) -> DistributedResult<Unit<P>> {
        let leaves = tree::leaves(&self.replicate(full)?);
        let sliced = matches!(self.shard, Shard::Parameters { .. }) && self.group.size() > 1;
        Unit::new(&self.group, full, leaves, sliced)
    }

    /// Run `units` one after another on `inputs`, each through `f` with its whole tree.
    /// Sliced units are gathered ahead of their turn, in whichever direction the chain runs;
    /// with `reshard_after_forward` each is recomputed in the backward pass, so at most a
    /// unit and the units gathering ahead of it are ever whole.
    pub fn chain<P: Tree, E: From<TraceError>>(
        &self,
        units: &[Unit<P>],
        inputs: &[Tensor],
        f: impl Fn(&P, &[Tensor]) -> StdResult<Vec<Tensor>, E>,
    ) -> StdResult<Vec<Tensor>, E> {
        let remat = matches!(
            self.shard,
            Shard::Parameters {
                reshard_after_forward: true
            }
        );
        chain(units, &self.prefetch, remat, inputs, f)
    }

    /// The mean of replicated `grads` over all ranks. Float leaves are packed into buckets,
    /// every bucket's all-reduce started before the first is waited on; other leaves pass
    /// through. Inside a trace the reduction is one node with no gradient of its own.
    pub fn reduce<P: Tree>(&self, grads: &P) -> DistributedResult<P> {
        let mut leaves = tree::leaves(grads);
        if self.group.size() == 1 {
            return Ok(tree::from_leaves(grads, leaves)?);
        }
        let sets: Vec<Option<usize>> = leaves.iter().map(|t| t.is_float().then_some(0)).collect();
        let buckets = plan(&leaves, &sets, self.bucket_bytes);
        let order: Vec<usize> = buckets.iter().flatten().copied().collect();
        if order.is_empty() {
            return Ok(tree::from_leaves(grads, leaves)?);
        }
        let inputs: Vec<Tensor> = order.iter().map(|&i| leaves[i].clone()).collect();
        let sizes: Vec<usize> = buckets.iter().map(Vec::len).collect();
        let group = self.group.clone();
        let out = host_op(
            "dp_reduce",
            &inputs,
            move |xs| Ok(all_reduce_buckets(&group, &sizes, xs)?),
            no_grads,
        )?;
        for (index, reduced) in order.into_iter().zip(out) {
            leaves[index] = reduced;
        }
        Ok(tree::from_leaves(grads, leaves)?)
    }

    /// [`update`](Optimizer::update) from this rank's own gradients, skipped like
    /// [`update_unless_inf`](Optimizer::update_unless_inf) when `found_inf` on any rank is
    /// not zero. Returns the gradient norm over all ranks before clipping when clipping is on.
    pub fn step<P: Tree>(
        &self,
        state: &mut DpState<O::State>,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        found_inf: Option<&Tensor>,
    ) -> OptimResult<Option<Tensor>> {
        let found_inf = found_inf
            .map(|flag| all_reduce_one(&self.group, flag, ReduceOp::Max))
            .transpose()?;
        if let Some(layout) = state.layout.clone() {
            return self.step_sliced(state, &layout, params, grads, lr, found_inf.as_ref());
        }
        let (grads, norm) = match (self.shard, self.max_grad_norm) {
            (Shard::Parameters { .. }, Some(max_norm)) => {
                let (scaled, norm) = clip_across(&self.group, &tree::leaves(grads), max_norm)?;
                (tree::from_leaves(grads, scaled)?, Some(norm))
            }
            (Shard::Parameters { .. }, None) => {
                (tree::from_leaves(grads, tree::leaves(grads))?, None)
            }
            (_, max_norm) => {
                let reduced = self.reduce(grads)?;
                match max_norm {
                    Some(max_norm) => {
                        let (clipped, norm) = clip_grad_norm(&reduced, max_norm)?;
                        (clipped, Some(norm))
                    }
                    None => (reduced, None),
                }
            }
        };
        match &found_inf {
            Some(flag) => {
                self.inner
                    .update_unless_inf(&mut state.inner, params, &grads, lr, flag)?
            }
            None => self.inner.update(&mut state.inner, params, &grads, lr)?,
        }
        Ok(norm)
    }

    fn step_sliced<P: Tree>(
        &self,
        state: &mut DpState<O::State>,
        layout: &Arc<Layout>,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        found_inf: Option<&Tensor>,
    ) -> OptimResult<Option<Tensor>> {
        let grads = tree::leaves(grads);
        if grads.len() != layout.leaves {
            return Err(TreeError::LeafCount {
                expected: layout.leaves,
                got: grads.len(),
            }
            .into());
        }
        let mut slices = scatter_buckets(&self.group, layout, &grads)?;
        let norm = match self.max_grad_norm {
            Some(max_norm) => {
                let (scaled, norm) = clip_across(&self.group, &slices, max_norm)?;
                slices = scaled;
                Some(norm)
            }
            None => None,
        };
        let mut shards = state.shards.clone();
        match found_inf {
            Some(flag) => {
                self.inner
                    .update_unless_inf(&mut state.inner, &mut shards, &slices, lr, flag)?
            }
            None => self
                .inner
                .update(&mut state.inner, &mut shards, &slices, lr)?,
        }
        let full = gather_buckets(&self.group, layout, &shards)?;
        let mut leaves = tree::leaves(params);
        if leaves.len() != layout.leaves {
            return Err(TreeError::LeafCount {
                expected: layout.leaves,
                got: leaves.len(),
            }
            .into());
        }
        let members = layout.buckets.iter().flat_map(|b| &b.members);
        for (member, value) in members.zip(full) {
            leaves[member.leaf] = value;
        }
        *params = tree::from_leaves(params, leaves)?;
        state.shards = shards;
        Ok(norm)
    }

    fn signature(&self, state: &DpState<O::State>) -> String {
        match &state.layout {
            Some(layout) => layout.signature(),
            None => format!("{:?}", self.shard),
        }
    }

    /// Write this rank's state to `<path>.rank<R>of<N>`. Every rank calls it with the same
    /// `path`.
    pub fn save_state(
        &self,
        path: impl AsRef<Path>,
        state: &DpState<O::State>,
    ) -> DistributedResult<()> {
        save_rank(
            path.as_ref(),
            self.group.rank(),
            self.group.size(),
            &self.signature(state),
            state,
        )
    }

    /// `like` with every leaf read from what [`save_state`](Self::save_state) wrote. The
    /// file must come from the same rank of a group of the same size and the same
    /// partition. Tensors are staged on `device` and moved to the devices of `like`.
    pub fn load_state(
        &self,
        path: impl AsRef<Path>,
        like: &DpState<O::State>,
        device: &Device,
    ) -> DistributedResult<DpState<O::State>> {
        load_rank(
            path.as_ref(),
            self.group.rank(),
            self.group.size(),
            &self.signature(like),
            like,
            device,
        )
    }

    fn lay_out<P: Tree>(
        &self,
        params: &P,
        sets: &[Option<usize>],
    ) -> OptimResult<(Arc<Layout>, Vec<Tensor>)> {
        let leaves = tree::leaves(params);
        let world = self.group.size();
        let rank = self.group.rank();
        let mut buckets = Vec::new();
        let mut shards = Vec::new();
        for indices in plan(&leaves, sets, self.bucket_bytes) {
            let parts: Vec<Tensor> = indices.iter().map(|&i| leaves[i].clone()).collect();
            let numel: usize = parts.iter().map(Tensor::numel).sum();
            let padded = numel.div_ceil(world) * world;
            let len = padded / world;
            let flat = pack(&parts, padded)?;
            shards.push(flat.narrow(0, rank * len, len)?.copy()?);
            let members = indices
                .into_iter()
                .zip(&parts)
                .map(|(leaf, part)| Member {
                    leaf,
                    numel: part.numel(),
                    dims: part.dims().to_vec(),
                })
                .collect();
            buckets.push(Bucket { members, padded });
        }
        let layout = Layout {
            buckets,
            leaves: leaves.len(),
            world,
        };
        Ok((Arc::new(layout), shards))
    }
}

impl<O: Optimizer> Optimizer for DataParallel<O> {
    type State = DpState<O::State>;

    fn init<P: Tree>(&self, params: &P) -> OptimResult<Self::State> {
        self.init_with(params, |_, _| Hyper::default())
    }

    /// With `Shard::Optimizer` the inner optimizer sees one leaf per bucket, named by its
    /// position, with the [`Hyper`] every leaf of that bucket shares.
    fn init_with<P: Tree>(
        &self,
        params: &P,
        hyper: impl Fn(&str, &Tensor) -> Hyper,
    ) -> OptimResult<Self::State> {
        if self.shard != Shard::Optimizer {
            return Ok(DpState {
                layout: None,
                shards: Vec::new(),
                inner: self.inner.init_with(params, hyper)?,
            });
        }
        let mut kinds: Vec<Hyper> = Vec::new();
        let mut sets = Vec::new();
        for (name, leaf) in tree::names(params).iter().zip(tree::leaves(params)) {
            if !leaf.is_float() {
                sets.push(None);
                continue;
            }
            let h = hyper(name, &leaf);
            let set = match kinds.iter().position(|k| *k == h) {
                Some(set) => set,
                None => {
                    kinds.push(h);
                    kinds.len() - 1
                }
            };
            sets.push(Some(set));
        }
        let (layout, shards) = self.lay_out(params, &sets)?;
        let bucket_hyper: Vec<Hyper> = layout
            .buckets
            .iter()
            .map(|bucket| {
                let set = bucket
                    .members
                    .first()
                    .and_then(|m| sets[m.leaf])
                    .unwrap_or(0);
                kinds.get(set).copied().unwrap_or_default()
            })
            .collect();
        let inner = self.inner.init_with(&shards, |name, _| {
            name.parse::<usize>()
                .ok()
                .and_then(|i| bucket_hyper.get(i).copied())
                .unwrap_or_default()
        })?;
        Ok(DpState {
            layout: Some(layout),
            shards,
            inner,
        })
    }

    fn update<P: Tree>(
        &self,
        state: &mut Self::State,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
    ) -> OptimResult<()> {
        self.step(state, params, grads, lr, None).map(drop)
    }

    fn update_unless_inf<P: Tree>(
        &self,
        state: &mut Self::State,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        found_inf: &Tensor,
    ) -> OptimResult<()> {
        self.step(state, params, grads, lr, Some(found_inf))
            .map(drop)
    }
}

/// This rank's slice of the mean over ranks of every bucket of `grads`.
fn scatter_buckets(
    group: &Group,
    layout: &Arc<Layout>,
    grads: &[Tensor],
) -> TraceResult<Vec<Tensor>> {
    if layout.buckets.is_empty() {
        return Ok(Vec::new());
    }
    let inputs: Vec<Tensor> = layout
        .buckets
        .iter()
        .flat_map(|b| b.members.iter().map(|m| grads[m.leaf].clone()))
        .collect();
    let (group, layout) = (group.clone(), Arc::clone(layout));
    host_op(
        "dp_reduce_scatter",
        &inputs,
        move |xs| {
            let mut flats = Vec::with_capacity(layout.buckets.len());
            let mut at = 0;
            for bucket in &layout.buckets {
                let parts = &xs[at..at + bucket.members.len()];
                at += bucket.members.len();
                flats.push(pack(parts, bucket.padded)?);
            }
            if layout.world == 1 {
                return Ok(flats);
            }
            let works = flats
                .iter()
                .map(|flat| group.reduce_scatter(flat, ReduceOp::Mean))
                .collect();
            Ok(wait_all(works)?)
        },
        no_grads,
    )
}

/// The leaves of every bucket, in bucket order, from every rank's slices.
fn gather_buckets(
    group: &Group,
    layout: &Arc<Layout>,
    shards: &[Tensor],
) -> TraceResult<Vec<Tensor>> {
    if layout.buckets.is_empty() {
        return Ok(Vec::new());
    }
    let (group, layout) = (group.clone(), Arc::clone(layout));
    host_op(
        "dp_all_gather",
        shards,
        move |xs| {
            let full = if layout.world == 1 {
                xs.to_vec()
            } else {
                wait_all(xs.iter().map(|x| group.all_gather(x)).collect())?
            };
            let mut out = Vec::new();
            for (bucket, flat) in layout.buckets.iter().zip(&full) {
                let mut at = 0;
                for member in &bucket.members {
                    out.push(flat.narrow(0, at, member.numel)?.reshape(&member.dims)?);
                    at += member.numel;
                }
            }
            Ok(out)
        },
        no_grads,
    )
}

#[cfg(test)]
mod tests {
    use std::fs::remove_file;
    use std::net::{SocketAddr, TcpListener};
    use std::ops::Range;
    use std::slice::from_ref;
    use std::thread;
    use std::time::Duration;

    use numina::DType;

    use super::super::Config;
    use super::super::shard_file::shard_path;
    use super::*;
    use crate::checkpoint::temp_path;
    use crate::distributed::DistributedError;
    use crate::nn::functional::{Reduction, mse};
    use crate::nn::{BlockNorm, Module, TransformerBlock};
    use crate::optim::{Sgd, SgdConfig, lr_tensor};
    use crate::trace::{jit, value_and_grad};

    const BATCH: usize = 6;
    const TIME: usize = 3;
    const EMBD: usize = 8;
    const STEPS: usize = 4;
    const CLIP: f64 = 0.5;
    const MODES: [Shard; 4] = [
        Shard::None,
        Shard::Optimizer,
        Shard::Parameters {
            reshard_after_forward: true,
        },
        Shard::Parameters {
            reshard_after_forward: false,
        },
    ];

    type Blocks = Vec<TransformerBlock>;
    type Units = Vec<Unit<TransformerBlock>>;

    fn blocks(device: &Device) -> Blocks {
        (0..4)
            .map(|i| {
                let norm = BlockNorm::Layer(1e-5);
                TransformerBlock::new(EMBD, 2, TIME, norm, 20 + 10 * i, DType::F32, device).unwrap()
            })
            .collect()
    }

    fn batch(step: usize, rows: Range<usize>, device: &Device) -> (Tensor, Tensor) {
        let n = rows.len();
        let make = |salt: usize| {
            let values: Vec<f32> = rows
                .clone()
                .flat_map(|r| (0..TIME * EMBD).map(move |c| (r, c)))
                .map(|(r, c)| (((step * 131 + r * 17 + c * 7 + salt) % 23) as f32 - 11.0) / 9.0)
                .collect();
            Tensor::from_vec(values, &[n, TIME, EMBD], device).unwrap()
        };
        (make(1), make(5))
    }

    fn hyper(name: &str, _: &Tensor) -> Hyper {
        if name.ends_with("bias") || name.contains("ln") {
            Hyper::default()
        } else {
            Hyper::decay(0.1)
        }
    }

    fn sgd() -> Sgd {
        Sgd::new(SgdConfig {
            momentum: 0.9,
            ..SgdConfig::default()
        })
        .unwrap()
    }

    fn weights<P: Tree>(tree: &P) -> Vec<f32> {
        tree::leaves(tree)
            .iter()
            .flat_map(|t| t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap())
            .collect()
    }

    fn close(a: &[f32], b: &[f32], tolerance: f32) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tolerance * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    fn single_rank() -> Vec<f32> {
        let cpu = Device::cpu();
        let mut net = blocks(&cpu);
        let sgd = sgd();
        let mut state = sgd.init_with(&net, hyper).unwrap();
        let lr = lr_tensor(0.05).unwrap();
        let loss = |net: &Blocks, data: &(Tensor, Tensor)| {
            mse(&net.forward(&data.0)?, &data.1, Reduction::Mean)
        };
        for step in 0..STEPS {
            let data = batch(step, 0..BATCH, &cpu);
            let (_, grads) = value_and_grad(loss)(&net, &data).unwrap();
            let (grads, _) = clip_grad_norm(&grads, CLIP).unwrap();
            sgd.update(&mut state, &mut net, &grads, &lr).unwrap();
        }
        weights(&net)
    }

    fn loss(
        dp: &DataParallel<Sgd>,
        units: &Units,
        data: &(Tensor, Tensor),
    ) -> DistributedResult<Tensor> {
        let forward = |block: &TransformerBlock, h: &[Tensor]| -> DistributedResult<Vec<Tensor>> {
            Ok(vec![block.forward(&h[0])?])
        };
        let h = dp.chain(units, from_ref(&data.0), forward)?;
        Ok(mse(&h[0], &data.1, Reduction::Mean)?)
    }

    fn start(dp: &DataParallel<Sgd>, device: &Device) -> Units {
        let net = blocks(device);
        let net = match dp.group().rank() {
            0 => net,
            _ => tree::map(&net, |t| -> DistributedResult<Tensor> {
                Ok(t.add_scalar(0.5)?)
            })
            .unwrap(),
        };
        net.iter().map(|block| dp.unit(block).unwrap()).collect()
    }

    fn rows(group: &Group) -> Range<usize> {
        let per = BATCH / group.size();
        group.rank() * per..(group.rank() + 1) * per
    }

    /// Train with `shard`, saving and reloading the state half way when `save` is given.
    fn train_rank(group: Group, shard: Shard, save: Option<&Path>) -> Vec<f32> {
        let device = group.device().clone();
        let dp = DataParallel::new(&group, sgd(), shard)
            .bucket_bytes(256)
            .max_grad_norm(CLIP);
        let mut units = start(&dp, &device);
        let mut state = dp.init_with(&units, hyper).unwrap();
        let lr = lr_tensor(0.05).unwrap();
        for step in 0..STEPS {
            if step == STEPS / 2
                && let Some(path) = save
            {
                dp.save_state(path, &state).unwrap();
                let fresh = dp.init_with(&units, hyper).unwrap();
                state = dp.load_state(path, &fresh, &Device::cpu()).unwrap();
            }
            let data = batch(step, rows(&group), &device);
            let f = |units: &Units, data: &(Tensor, Tensor)| loss(&dp, units, data);
            let (_, grads) = value_and_grad(f)(&units, &data).unwrap();
            dp.update(&mut state, &mut units, &grads, &lr).unwrap();
        }
        let full: Blocks = units.iter().map(|u| u.full().unwrap()).collect();
        weights(&full)
    }

    fn on_ranks<T: Send>(groups: Vec<Group>, run: impl Fn(Group) -> T + Sync) -> Vec<T> {
        thread::scope(|scope| {
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| {
                    let run = &run;
                    scope.spawn(move || run(group))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    fn on_local<T: Send>(world: usize, run: impl Fn(Group) -> T + Sync) -> Vec<T> {
        on_ranks(Group::local(&vec![Device::cpu(); world]).unwrap(), run)
    }

    fn on_tcp<T: Send>(processes: usize, per: usize, run: impl Fn(Group) -> T + Sync) -> Vec<T> {
        let master: SocketAddr = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        thread::scope(|scope| {
            let handles: Vec<_> = (0..processes)
                .map(|rank| {
                    let run = &run;
                    scope.spawn(move || {
                        let config = Config {
                            timeout: Duration::from_secs(20),
                            streams: 2,
                            ..Config::new(master, rank, processes, [5; 32])
                        };
                        on_ranks(
                            Group::join(&config, &vec![Device::cpu(); per]).unwrap(),
                            run,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        })
    }

    #[test]
    fn every_shard_mode_matches_one_rank_with_the_whole_batch() {
        let want = single_rank();
        for shard in MODES {
            for world in [2, 3] {
                for got in on_local(world, |g| train_rank(g, shard, None)) {
                    close(&got, &want, 1e-4);
                }
            }
            for got in on_tcp(2, 1, |g| train_rank(g, shard, None)) {
                close(&got, &want, 1e-4);
            }
        }
        for got in on_tcp(3, 2, |g| train_rank(g, Shard::Optimizer, None)) {
            close(&got, &want, 1e-4);
        }
    }

    #[test]
    fn saved_state_resumes_the_run() {
        let want = single_rank();
        for shard in [Shard::Optimizer, MODES[2]] {
            let path = temp_path("dp");
            for got in on_local(2, |g| train_rank(g, shard, Some(&path))) {
                close(&got, &want, 1e-4);
            }
            for rank in 0..2 {
                remove_file(shard_path(&path, rank, 2)).unwrap();
            }
        }
    }

    #[test]
    fn a_whole_step_inside_jit_matches_eager() {
        type Args = (
            Units,
            DpState<<Sgd as Optimizer>::State>,
            (Tensor, Tensor),
            Tensor,
        );
        for shard in MODES {
            on_local(2, |group| {
                let cpu = Device::cpu();
                let dp = Arc::new(DataParallel::new(&group, sgd(), shard).max_grad_norm(CLIP));
                let mut units = start(&dp, &cpu);
                let mut state = dp.init_with(&units, hyper).unwrap();
                let traced = Arc::clone(&dp);
                let step = jit(move |(units, state, data, lr): &Args| {
                    let f = |units: &Units, data: &(Tensor, Tensor)| loss(&traced, units, data);
                    let (loss, grads) = value_and_grad(f)(units, data)?;
                    let (mut units, mut state) = (
                        tree::from_leaves(units, tree::leaves(units))?,
                        state.clone(),
                    );
                    traced.update(&mut state, &mut units, &grads, lr)?;
                    Ok::<_, DistributedError>((units, state, loss))
                });
                let lr = lr_tensor(0.05).unwrap();
                let mut copy = (
                    tree::from_leaves(&units, tree::leaves(&units)).unwrap(),
                    state.clone(),
                );
                for k in 0..3 {
                    let data = batch(k, rows(&group), &cpu);
                    let f = |units: &Units, data: &(Tensor, Tensor)| loss(&dp, units, data);
                    let (want_loss, grads) = value_and_grad(f)(&units, &data).unwrap();
                    dp.update(&mut state, &mut units, &grads, &lr).unwrap();
                    let (u, s, got_loss) = step.call(&(copy.0, copy.1, data, lr.clone())).unwrap();
                    copy = (u, s);
                    close(&weights(&got_loss), &weights(&want_loss), 1e-5);
                    close(&weights(&copy.0), &weights(&units), 1e-5);
                }
                assert_eq!(step.compiles(), 1);
            });
        }
    }

    #[test]
    fn units_are_named_like_the_whole_tree() {
        let group = Group::solo(&Device::cpu()).unwrap();
        let net = blocks(&Device::cpu());
        for shard in MODES {
            let dp = DataParallel::new(&group, sgd(), shard);
            let units: Units = net.iter().map(|b| dp.unit(b).unwrap()).collect();
            assert_eq!(tree::names(&units), tree::names(&net));
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn two_gpus_match_one_rank_with_the_whole_batch() {
        use crate::device::devices;

        let infos = devices();
        if infos.len() < 2 {
            println!("skipping: fewer than two adapters");
            return;
        }
        let (Ok(a), Ok(b)) = (Device::gpu(infos[0].ordinal), Device::gpu(infos[1].ordinal)) else {
            return;
        };
        let want = single_rank();
        for shard in MODES {
            for got in on_ranks(Group::local(&[a.clone(), b.clone()]).unwrap(), |g| {
                train_rank(g, shard, None)
            }) {
                close(&got, &want, 1e-3);
            }
        }
    }
}
