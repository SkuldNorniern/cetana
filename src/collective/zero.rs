use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::path::Path;
use std::result::Result as StdResult;
use std::slice::from_ref;
use std::sync::Arc;

use numina::DType;

use super::ddp::{pack, plan, wait_all};
use super::error::CollectiveError;
use super::group::ProcessGroup;
use super::reduce::ReduceOp;
use super::shard_state::{load_rank, save_rank};
use crate::checkpoint::CheckpointError;
use crate::device::Device;
use crate::nn::NnError;
use crate::optim::{Hyper, OptimError, OptimResult, Optimizer};
use crate::tensor::{Tensor, TensorError};
use crate::trace::{TraceError, TraceResult, host_op};
use crate::tree::{self, Tree, TreeError, TreeResult, join};

/// Errors from [`Zero`] and [`Sharded`](super::Sharded).
#[derive(Debug)]
pub enum ZeroError {
    Collective(CollectiveError),
    Tensor(TensorError),
    Tree(TreeError),
    Trace(TraceError),
    Optim(OptimError),
    Checkpoint(CheckpointError),
    Nn(NnError),
}

impl Display for ZeroError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Collective(error) => write!(f, "collective error: {error}"),
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
            Self::Tree(error) => write!(f, "tree error: {error}"),
            Self::Trace(error) => write!(f, "trace error: {error}"),
            Self::Optim(error) => write!(f, "optimizer error: {error}"),
            Self::Checkpoint(error) => write!(f, "checkpoint error: {error}"),
            Self::Nn(error) => write!(f, "module error: {error}"),
        }
    }
}

impl Error for ZeroError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Collective(error) => Some(error),
            Self::Tensor(error) => Some(error),
            Self::Tree(error) => Some(error),
            Self::Trace(error) => Some(error),
            Self::Optim(error) => Some(error),
            Self::Checkpoint(error) => Some(error),
            Self::Nn(error) => Some(error),
        }
    }
}

impl From<CollectiveError> for ZeroError {
    fn from(error: CollectiveError) -> Self {
        Self::Collective(error)
    }
}

impl From<TensorError> for ZeroError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<TreeError> for ZeroError {
    fn from(error: TreeError) -> Self {
        Self::Tree(error)
    }
}

impl From<TraceError> for ZeroError {
    fn from(error: TraceError) -> Self {
        match error {
            TraceError::Collective(error) => Self::Collective(error),
            error => Self::Trace(error),
        }
    }
}

impl From<OptimError> for ZeroError {
    fn from(error: OptimError) -> Self {
        Self::Optim(error)
    }
}

impl From<CheckpointError> for ZeroError {
    fn from(error: CheckpointError) -> Self {
        Self::Checkpoint(error)
    }
}

impl From<NnError> for ZeroError {
    fn from(error: NnError) -> Self {
        Self::Nn(error)
    }
}

pub(super) type Result<T> = StdResult<T, ZeroError>;

struct Member {
    leaf: usize,
    numel: usize,
    dims: Vec<usize>,
}

struct Bucket {
    members: Vec<Member>,
    padded: usize,
}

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

/// [`Zero`]'s state: this rank's slice of every bucket of parameters and the inner
/// optimizer's state over those slices. Its leaves are named `shard.<i>` and
/// `optimizer.<inner name>`.
pub struct ZeroState<S> {
    layout: Arc<Layout>,
    shards: Vec<Tensor>,
    inner: S,
}

impl<S: Clone> Clone for ZeroState<S> {
    fn clone(&self) -> Self {
        ZeroState {
            layout: Arc::clone(&self.layout),
            shards: self.shards.clone(),
            inner: self.inner.clone(),
        }
    }
}

impl<S> ZeroState<S> {
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// This rank's slices, one per bucket, padding included.
    pub fn shards(&self) -> &[Tensor] {
        &self.shards
    }

    /// Elements of every slice this rank owns, padding included.
    pub fn shard_numel(&self) -> usize {
        self.shards.iter().map(Tensor::numel).sum()
    }
}

impl<S: Tree> Tree for ZeroState<S> {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.shards.leaves(out);
        self.inner.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self> {
        Ok(ZeroState {
            layout: Arc::clone(&self.layout),
            shards: self.shards.rebuild(leaves)?,
            inner: self.inner.rebuild(leaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.shards.names(&join(prefix, "shard"), out);
        self.inner.names(&join(prefix, "optimizer"), out);
    }
}

/// ZeRO stage 2: an optimizer whose state is partitioned across the ranks of a group.
///
/// The float leaves of the parameters are packed into buckets as [`Ddp`](super::Ddp) packs
/// them, one bucket never mixing leaves of different [`Hyper`], and each bucket is cut
/// into one equal slice per rank. The inner optimizer only sees this rank's slices, so its
/// state takes `1 / world_size` of the memory. [`update`](Optimizer::update) takes this
/// rank's own, unreduced gradients: each bucket is reduce-scattered (mean), so a rank only
/// ever holds its slice of the averaged gradient, optionally clipped by the global norm,
/// then the inner step runs on the slices and the updated slices are all-gathered into the
/// replicated parameters. The result equals [`Ddp`](super::Ddp) with the inner optimizer up
/// to float reduction order.
///
/// The parameters must be equal on every rank when the state is built, for example from
/// [`Ddp::broadcast`](super::Ddp::broadcast). Other leaves, such as integer buffers, are
/// left as they are. The collectives are host nodes, so the update also runs inside
/// [`jit`](crate::trace::jit).
pub struct Zero<O> {
    group: ProcessGroup,
    inner: O,
    bucket_bytes: usize,
    max_grad_norm: Option<f64>,
}

impl<O: Optimizer> Zero<O> {
    pub fn new(group: &ProcessGroup, inner: O, bucket_bytes: usize) -> Zero<O> {
        Zero {
            group: group.clone(),
            inner,
            bucket_bytes,
            max_grad_norm: None,
        }
    }

    /// Scale the averaged gradients so their norm over all ranks is at most `max_norm`
    /// before every update, as [`clip_grad_norm`](crate::optim::clip_grad_norm) does on one.
    pub fn max_grad_norm(mut self, max_norm: f64) -> Zero<O> {
        self.max_grad_norm = Some(max_norm);
        self
    }

    pub fn inner(&self) -> &O {
        &self.inner
    }

    pub fn group(&self) -> &ProcessGroup {
        &self.group
    }

    /// [`update`](Optimizer::update), skipped like
    /// [`update_unless_inf`](Optimizer::update_unless_inf) when `found_inf` on any rank is
    /// not zero. Returns the global gradient norm before clipping when clipping is on.
    pub fn step<P: Tree>(
        &self,
        state: &mut ZeroState<O::State>,
        params: &mut P,
        grads: &P,
        lr: &Tensor,
        found_inf: Option<&Tensor>,
    ) -> OptimResult<Option<Tensor>> {
        let layout = Arc::clone(&state.layout);
        let grads = tree::leaves(grads);
        if grads.len() != layout.leaves {
            return Err(TreeError::LeafCount {
                expected: layout.leaves,
                got: grads.len(),
            }
            .into());
        }
        let mut slices = scatter_buckets(&self.group, &layout, &grads)?;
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
                let flag = all_reduce_one(&self.group, flag, ReduceOp::Max)?;
                self.inner
                    .update_unless_inf(&mut state.inner, &mut shards, &slices, lr, &flag)?;
            }
            None => self
                .inner
                .update(&mut state.inner, &mut shards, &slices, lr)?,
        }
        let full = gather_buckets(&self.group, &layout, &shards)?;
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

    /// Write this rank's state to `<path>.rank<R>of<N>`. Every rank calls it with the same
    /// `path`; the replicated parameters are saved as for one rank.
    pub fn save_state(&self, path: impl AsRef<Path>, state: &ZeroState<O::State>) -> Result<()> {
        save_rank(
            path.as_ref(),
            self.group.rank(),
            self.group.world_size(),
            &state.layout.signature(),
            state,
        )
    }

    /// `like` with every leaf read from what [`save_state`](Self::save_state) wrote. The
    /// file must come from the same rank of a group of the same size and the same
    /// partition. Tensors are staged on `device` and moved to the devices of `like`.
    pub fn load_state(
        &self,
        path: impl AsRef<Path>,
        like: &ZeroState<O::State>,
        device: &Device,
    ) -> Result<ZeroState<O::State>> {
        load_rank(
            path.as_ref(),
            self.group.rank(),
            self.group.world_size(),
            &like.layout.signature(),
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
        let world = self.group.world_size();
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

impl<O: Optimizer> Optimizer for Zero<O> {
    type State = ZeroState<O::State>;

    fn init<P: Tree>(&self, params: &P) -> OptimResult<Self::State> {
        let sets: Vec<Option<usize>> = tree::leaves(params)
            .iter()
            .map(|t| t.is_float().then_some(0))
            .collect();
        let (layout, shards) = self.lay_out(params, &sets)?;
        let inner = self.inner.init(&shards)?;
        Ok(ZeroState {
            layout,
            shards,
            inner,
        })
    }

    /// The inner optimizer sees one leaf per bucket, named by its position, with the
    /// [`Hyper`] every leaf of that bucket shares.
    fn init_with<P: Tree>(
        &self,
        params: &P,
        hyper: impl Fn(&str, &Tensor) -> Hyper,
    ) -> OptimResult<Self::State> {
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
        Ok(ZeroState {
            layout,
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

fn no_grads(
    ins: &[Tensor],
    _: &[Tensor],
    _: &[Option<Tensor>],
) -> TraceResult<Vec<Option<Tensor>>> {
    Ok(vec![None; ins.len()])
}

/// This rank's slice of the mean over ranks of every bucket of `grads`.
fn scatter_buckets(
    group: &ProcessGroup,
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
        "zero_reduce_scatter",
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
                .map(|flat| group.reduce_scatter_async(flat, ReduceOp::Mean))
                .collect();
            wait_all(works)
        },
        no_grads,
    )
}

/// The leaves of every bucket, in bucket order, from every rank's slices.
fn gather_buckets(
    group: &ProcessGroup,
    layout: &Arc<Layout>,
    shards: &[Tensor],
) -> TraceResult<Vec<Tensor>> {
    if layout.buckets.is_empty() {
        return Ok(Vec::new());
    }
    let (group, layout) = (group.clone(), Arc::clone(layout));
    host_op(
        "zero_all_gather",
        shards,
        move |xs| {
            let full = if layout.world == 1 {
                xs.to_vec()
            } else {
                wait_all(xs.iter().map(|x| group.all_gather_async(x)).collect())?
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

/// `x` reduced with `op` over the group, with no gradient.
pub(super) fn all_reduce_one(
    group: &ProcessGroup,
    x: &Tensor,
    op: ReduceOp,
) -> TraceResult<Tensor> {
    if group.world_size() == 1 {
        return Ok(x.clone());
    }
    let group = group.clone();
    let mut out = host_op(
        "all_reduce",
        from_ref(x),
        move |xs| Ok(vec![group.all_reduce(&xs[0], op)?]),
        no_grads,
    )?;
    Ok(out.pop().unwrap_or_else(|| x.clone()))
}

/// `tensors`, each a slice of a larger whole spread over the group, scaled so the norm of
/// the whole is at most `max_norm`, and that norm before scaling as one `f32` on the first
/// tensor's device. Only float tensors count and are scaled. Composed of tensor ops and a
/// one-element all-reduce, so nothing is read back to the host.
pub(super) fn clip_across(
    group: &ProcessGroup,
    tensors: &[Tensor],
    max_norm: f64,
) -> TraceResult<(Vec<Tensor>, Tensor)> {
    let device = tensors
        .first()
        .map(Tensor::device)
        .unwrap_or_else(Device::cpu);
    let mut total = Tensor::zeros(&[1], DType::F32, &device)?;
    for t in tensors.iter().filter(|t| t.is_float()) {
        let t = t.to_dtype(DType::F32)?;
        let part = t.mul(&t)?.sum_all()?.reshape(&[1])?.to(&device)?;
        total = total.add(&part)?;
    }
    let total = all_reduce_one(group, &total, ReduceOp::Sum)?;
    let one = Tensor::ones(&[1], DType::F32, &device)?;
    let norm = total.sqrt()?;
    let ratio = Tensor::full(&[1], max_norm, DType::F32, &device)?.div(&norm.add_scalar(1e-6)?)?;
    let below = ratio.lt(&one)?.where_(&ratio, &one)?;
    let scale = norm.isfinite()?.where_(&below, &one)?;
    let scaled = tensors
        .iter()
        .map(|t| {
            if !t.is_float() {
                return Ok(t.clone());
            }
            Ok(t.mul(&scale.to(&t.device())?.to_dtype(t.dtype())?)?)
        })
        .collect::<TraceResult<Vec<_>>>()?;
    Ok((scaled, norm))
}

#[cfg(test)]
mod tests {
    use std::fs::remove_file;
    use std::ops::Range;

    use super::super::ddp::tests::{batch, close, loss, model, on_local_ranks, skew, weights};
    use super::super::shard_state::shard_path;
    use super::super::{DEFAULT_BUCKET_BYTES, Ddp};
    use super::*;
    use crate::checkpoint::temp_path;
    use crate::nn::Sequential;
    use crate::optim::{Adam, AdamConfig, AdamState, clip_grad_norm, lr_tensor};
    use crate::trace::{jit, value_and_grad};

    const BATCH: usize = 12;
    const STEPS: usize = 8;
    const CLIP: f64 = 0.3;

    fn hyper(name: &str, _: &Tensor) -> Hyper {
        if name.ends_with("bias") {
            Hyper {
                lr_scale: 0.5,
                ..Hyper::default()
            }
        } else {
            Hyper::decay(0.05)
        }
    }

    fn adam() -> Adam {
        Adam::new(AdamConfig {
            decoupled_weight_decay: true,
            ..AdamConfig::default()
        })
        .unwrap()
    }

    fn start(group: &ProcessGroup, device: &Device) -> Sequential {
        let net = model(device);
        let net = if group.rank() == 0 { net } else { skew(&net) };
        Ddp::new(group, 0).broadcast(&net).unwrap()
    }

    fn rows(group: &ProcessGroup) -> Range<usize> {
        let per = BATCH / group.world_size();
        group.rank() * per..(group.rank() + 1) * per
    }

    fn ddp_rank(group: ProcessGroup, clip: Option<f64>) -> Vec<f32> {
        let cpu = Device::cpu();
        let ddp = Ddp::new(&group, 64);
        let mut net = start(&group, &cpu);
        let adam = adam();
        let mut state = adam.init_with(&net, hyper).unwrap();
        let lr = lr_tensor(0.02).unwrap();
        for step in 0..STEPS {
            let data = batch(step, rows(&group), &cpu);
            let (_, grads) = value_and_grad(loss)(&net, &data).unwrap();
            let mut grads = ddp.reduce(&grads).unwrap();
            if let Some(clip) = clip {
                grads = clip_grad_norm(&grads, clip).unwrap().0;
            }
            adam.update(&mut state, &mut net, &grads, &lr).unwrap();
        }
        weights(&net)
    }

    fn zero_rank(
        group: ProcessGroup,
        clip: Option<f64>,
        bucket_bytes: usize,
        device: &Device,
        save: Option<&Path>,
    ) -> (Vec<f32>, usize) {
        let mut zero = Zero::new(&group, adam(), bucket_bytes);
        if let Some(clip) = clip {
            zero = zero.max_grad_norm(clip);
        }
        let mut net = start(&group, device);
        let mut state = zero.init_with(&net, hyper).unwrap();
        let lr = lr_tensor(0.02).unwrap();
        for step in 0..STEPS {
            if step == STEPS / 2
                && let Some(path) = save
            {
                zero.save_state(path, &state).unwrap();
                let fresh = zero.init_with(&net, hyper).unwrap();
                let loaded = zero.load_state(path, &fresh, &Device::cpu()).unwrap();
                close(&weights(&loaded), &weights(&state), 0.0);
                state = loaded;
            }
            let data = batch(step, rows(&group), device);
            let (_, grads) = value_and_grad(loss)(&net, &data).unwrap();
            zero.update(&mut state, &mut net, &grads, &lr).unwrap();
        }
        (weights(&net), state.shard_numel())
    }

    #[test]
    fn zero_matches_ddp_with_the_same_optimizer() {
        let cpu = Device::cpu();
        for clip in [None, Some(CLIP)] {
            let want = on_local_ranks(2, |g| ddp_rank(g, clip)).remove(0);
            for world in [2, 3] {
                for bucket_bytes in [0, 64, DEFAULT_BUCKET_BYTES] {
                    for (got, numel) in
                        on_local_ranks(world, |g| zero_rank(g, clip, bucket_bytes, &cpu, None))
                    {
                        close(&got, &want, 1e-4);
                        if bucket_bytes == DEFAULT_BUCKET_BYTES {
                            assert!(numel <= want.len().div_ceil(world) + 2 * world);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn saved_state_round_trips_and_resumes_the_run() {
        let path = temp_path("zero");
        let cpu = Device::cpu();
        let want = on_local_ranks(2, |g| zero_rank(g, Some(CLIP), 64, &cpu, None));
        let got = on_local_ranks(2, |g| zero_rank(g, Some(CLIP), 64, &cpu, Some(&path)));
        for ((got, _), (want, _)) in got.iter().zip(&want) {
            close(got, want, 0.0);
        }
        for rank in 0..2 {
            remove_file(shard_path(&path, rank, 2)).unwrap();
        }
    }

    #[test]
    fn update_inside_jit_matches_eager() {
        on_local_ranks(2, |group| {
            let cpu = Device::cpu();
            let zero = Zero::new(&group, adam(), 64).max_grad_norm(CLIP);
            let mut net = start(&group, &cpu);
            let mut state = zero.init_with(&net, hyper).unwrap();
            let traced = Zero::new(&group, adam(), 64).max_grad_norm(CLIP);
            type Args = (Sequential, ZeroState<AdamState>, Sequential, Tensor);
            let step = jit(
                move |(net, state, grads, lr): &Args| -> OptimResult<(Sequential, ZeroState<AdamState>)> {
                    let (mut net, mut state) = (tree::from_leaves(net, tree::leaves(net))?, state.clone());
                    traced.update(&mut state, &mut net, grads, lr)?;
                    Ok((net, state))
                },
            );
            let lr = lr_tensor(0.02).unwrap();
            for k in 0..3 {
                let data = batch(k, rows(&group), &cpu);
                let (_, grads) = value_and_grad(loss)(&net, &data).unwrap();
                let copy = tree::from_leaves(&net, tree::leaves(&net)).unwrap();
                let (got, got_state) = step
                    .call(&(
                        copy,
                        state.clone(),
                        tree::from_leaves(&grads, tree::leaves(&grads)).unwrap(),
                        lr.clone(),
                    ))
                    .unwrap();
                zero.update(&mut state, &mut net, &grads, &lr).unwrap();
                close(&weights(&got), &weights(&net), 1e-6);
                close(&weights(&got_state.shards), &weights(&state.shards), 1e-6);
            }
            assert_eq!(step.compiles(), 1);
        });
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn two_gpu_zero_matches_ddp() {
        use crate::device::devices;

        let infos = devices();
        if infos.len() < 2 {
            println!("skipping: fewer than two adapters");
            return;
        }
        let (Ok(a), Ok(b)) = (Device::gpu(infos[0].ordinal), Device::gpu(infos[1].ordinal)) else {
            return;
        };
        let devices = [a, b];
        let want = on_local_ranks(2, |g| ddp_rank(g, Some(CLIP))).remove(0);
        for (got, _) in on_local_ranks(2, |g| {
            let device = devices[g.rank()].clone();
            zero_rank(g, Some(CLIP), 64, &device, None)
        }) {
            close(&got, &want, 1e-3);
        }
    }
}
