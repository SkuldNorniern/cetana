use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::result::Result as StdResult;

use super::error::CollectiveError;
use super::group::ProcessGroup;
use super::reduce::ReduceOp;
use super::work::Work;
use crate::nn::NnError;
use crate::tensor::{Tensor, TensorError, TensorResult};
use crate::trace::{TraceError, TraceResult, host_op};
use crate::tree::{self, Tree, TreeError};

/// Default bucket size: gradients are reduced in groups of about this many bytes.
pub const DEFAULT_BUCKET_BYTES: usize = 4 << 20;

/// Errors from [`Ddp`].
#[derive(Debug)]
pub enum DdpError {
    Collective(CollectiveError),
    Tensor(TensorError),
    Tree(TreeError),
    Trace(TraceError),
    Nn(NnError),
}

impl Display for DdpError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Collective(error) => write!(f, "collective error: {error}"),
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
            Self::Tree(error) => write!(f, "tree error: {error}"),
            Self::Trace(error) => write!(f, "trace error: {error}"),
            Self::Nn(error) => write!(f, "module error: {error}"),
        }
    }
}

impl Error for DdpError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Collective(error) => Some(error),
            Self::Tensor(error) => Some(error),
            Self::Tree(error) => Some(error),
            Self::Trace(error) => Some(error),
            Self::Nn(error) => Some(error),
        }
    }
}

impl From<CollectiveError> for DdpError {
    fn from(error: CollectiveError) -> Self {
        Self::Collective(error)
    }
}

impl From<TensorError> for DdpError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<TreeError> for DdpError {
    fn from(error: TreeError) -> Self {
        Self::Tree(error)
    }
}

impl From<TraceError> for DdpError {
    fn from(error: TraceError) -> Self {
        match error {
            TraceError::Collective(error) => Self::Collective(error),
            error => Self::Trace(error),
        }
    }
}

impl From<NnError> for DdpError {
    fn from(error: NnError) -> Self {
        Self::Nn(error)
    }
}

type Result<T> = StdResult<T, DdpError>;

/// Data-parallel gradient averaging over a [`ProcessGroup`]: every rank holds the same
/// parameters, computes gradients on its share of the batch, and [`reduce`](Self::reduce)
/// turns them into the mean over all ranks, so the same optimizer update keeps the
/// replicas equal.
///
/// A step on every rank:
///
/// ```ignore
/// let ddp = Ddp::new(&group, DEFAULT_BUCKET_BYTES);
/// let mut params = ddp.broadcast(&params)?;
/// let (_, grads) = value_and_grad(loss)(&params, &local_batch)?;
/// let grads = ddp.reduce(&grads)?;
/// sgd.update(&mut state, &mut params, &grads, &lr)?;
/// ```
///
/// To accumulate over micro-batches, sum the gradient trees of all of them (each loss
/// divided by their count) and call `reduce` once. Every rank must call `reduce` with a
/// tree of the same structure.
#[derive(Clone)]
pub struct Ddp {
    group: ProcessGroup,
    bucket_bytes: usize,
}

impl Ddp {
    /// Reduce gradients in buckets of about `bucket_bytes`; 0 gives every leaf its own.
    pub fn new(group: &ProcessGroup, bucket_bytes: usize) -> Ddp {
        Ddp {
            group: group.clone(),
            bucket_bytes,
        }
    }

    pub fn group(&self) -> &ProcessGroup {
        &self.group
    }

    /// `tree` with rank 0's values on every rank, for the initial parameters.
    pub fn broadcast<P: Tree>(&self, tree: &P) -> Result<P> {
        let leaves = tree::leaves(tree);
        if self.group.world_size() == 1 || leaves.is_empty() {
            return Ok(tree::from_leaves(tree, leaves)?);
        }
        let group = self.group.clone();
        let out = host_op(
            "ddp_broadcast",
            &leaves,
            move |xs| {
                let works = xs.iter().map(|x| group.broadcast_async(x, 0)).collect();
                wait_all(works)
            },
            no_grads,
        )?;
        Ok(tree::from_leaves(tree, out)?)
    }

    /// The mean of `grads` over all ranks. Float leaves are packed into buckets, every
    /// bucket's all-reduce is started before the first is waited on, and other leaves pass
    /// through. Inside a trace the reduction is one host node that [`jit`](crate::trace::jit)
    /// replays; it has no gradient of its own.
    pub fn reduce<P: Tree>(&self, grads: &P) -> Result<P> {
        let mut leaves = tree::leaves(grads);
        if self.group.world_size() == 1 {
            return Ok(tree::from_leaves(grads, leaves)?);
        }
        let buckets = self.plan(&leaves);
        let order: Vec<usize> = buckets.iter().flatten().copied().collect();
        if order.is_empty() {
            return Ok(tree::from_leaves(grads, leaves)?);
        }
        let inputs: Vec<Tensor> = order.iter().map(|&i| leaves[i].clone()).collect();
        let sizes: Vec<usize> = buckets.iter().map(Vec::len).collect();
        let group = self.group.clone();
        let out = host_op(
            "ddp_reduce",
            &inputs,
            move |xs| all_reduce_buckets(&group, &sizes, xs),
            no_grads,
        )?;
        for (index, reduced) in order.into_iter().zip(out) {
            leaves[index] = reduced;
        }
        Ok(tree::from_leaves(grads, leaves)?)
    }

    /// Leaf indices of each bucket of `tree` in reduction order.
    pub fn buckets<P: Tree>(&self, tree: &P) -> Vec<Vec<usize>> {
        self.plan(&tree::leaves(tree))
    }

    fn plan(&self, leaves: &[Tensor]) -> Vec<Vec<usize>> {
        let sets: Vec<Option<usize>> = leaves.iter().map(|t| t.is_float().then_some(0)).collect();
        plan(leaves, &sets, self.bucket_bytes)
    }
}

fn no_grads(
    ins: &[Tensor],
    _: &[Tensor],
    _: &[Option<Tensor>],
) -> TraceResult<Vec<Option<Tensor>>> {
    Ok(vec![None; ins.len()])
}

/// Wait for every one of `works`, failing with the first error once all are done.
pub(super) fn wait_all(works: Vec<Work<Tensor>>) -> TraceResult<Vec<Tensor>> {
    let mut out = Vec::with_capacity(works.len());
    let mut first_error = None;
    for work in works {
        match work.wait() {
            Ok(tensor) => out.push(tensor),
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
    }
    match first_error {
        Some(error) => Err(error.into()),
        None => Ok(out),
    }
}

fn all_reduce_buckets(
    group: &ProcessGroup,
    sizes: &[usize],
    xs: &[Tensor],
) -> TraceResult<Vec<Tensor>> {
    let mut works = Vec::with_capacity(sizes.len());
    let mut at = 0;
    for &size in sizes {
        let parts = &xs[at..at + size];
        let numel = parts.iter().map(Tensor::numel).sum();
        works.push(group.all_reduce_async(&pack(parts, numel)?, ReduceOp::Mean));
        at += size;
    }
    let mut out = Vec::with_capacity(xs.len());
    let mut at = 0;
    for (flat, &size) in wait_all(works)?.iter().zip(sizes) {
        out.extend(unpack(flat, &xs[at..at + size])?);
        at += size;
    }
    Ok(out)
}

/// Leaf indices per bucket, last leaf first. A bucket holds leaves of one dtype, device and
/// set and grows to about `bucket_bytes`; leaves whose set is `None` are left out.
pub(super) fn plan(
    leaves: &[Tensor],
    sets: &[Option<usize>],
    bucket_bytes: usize,
) -> Vec<Vec<usize>> {
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    let mut size = 0usize;
    for index in (0..leaves.len()).rev() {
        let Some(set) = sets[index] else { continue };
        let leaf = &leaves[index];
        let bytes = leaf
            .numel()
            .saturating_mul(leaf.dtype().byte_len(1).unwrap_or(8));
        let fits = buckets.last().is_some_and(|bucket| {
            let first = bucket[0];
            let head = &leaves[first];
            head.dtype() == leaf.dtype()
                && head.device() == leaf.device()
                && sets[first] == Some(set)
                && size.saturating_add(bytes) <= bucket_bytes
        });
        match buckets.last_mut() {
            Some(bucket) if fits => {
                size += bytes;
                bucket.push(index);
            }
            _ => {
                size = bytes;
                buckets.push(vec![index]);
            }
        }
    }
    buckets
}

/// `parts` flattened one after another and zero padded to `padded` elements.
pub(super) fn pack(parts: &[Tensor], padded: usize) -> TensorResult<Tensor> {
    let mut flat = parts
        .iter()
        .map(|part| part.reshape(&[part.numel()]))
        .collect::<TensorResult<Vec<_>>>()?;
    let numel: usize = flat.iter().map(Tensor::numel).sum();
    if padded > numel
        && let Some(first) = parts.first()
    {
        flat.push(Tensor::zeros(
            &[padded - numel],
            first.dtype(),
            &first.device(),
        )?);
    }
    match flat.as_slice() {
        [only] => Ok(only.clone()),
        _ => Tensor::cat0(&flat),
    }
}

/// The leading elements of `flat` cut into tensors shaped like `like`.
pub(super) fn unpack(flat: &Tensor, like: &[Tensor]) -> TensorResult<Vec<Tensor>> {
    let mut at = 0;
    like.iter()
        .map(|part| {
            let piece = flat.narrow(0, at, part.numel())?.reshape(part.dims())?;
            at += part.numel();
            Ok(piece)
        })
        .collect()
}

#[cfg(test)]
pub(super) mod tests {
    use std::net::{SocketAddr, TcpListener};
    use std::ops::Range;
    use std::thread;
    use std::time::Duration;

    use numina::DType;

    use super::super::TcpConfig;
    use super::*;
    use crate::device::Device;
    use crate::nn::functional::{Reduction, mse};
    use crate::nn::{Activation, Linear, Module, NnResult, Sequential};
    use crate::optim::{Optimizer, Sgd, SgdConfig, lr_tensor};
    use crate::trace::{jit, value_and_grad};

    const BATCH: usize = 8;
    const STEPS: usize = 6;

    pub(in crate::collective) fn model(device: &Device) -> Sequential {
        Sequential::new()
            .push(Linear::new(3, 5, true, 11, DType::F32, device).unwrap())
            .push(Activation::Tanh)
            .push(Linear::new(5, 2, true, 12, DType::F32, device).unwrap())
    }

    pub(in crate::collective) fn batch(
        step: usize,
        rows: Range<usize>,
        device: &Device,
    ) -> (Tensor, Tensor) {
        let value = |row: usize, col: usize, salt: usize| {
            (((step * 131 + row * 17 + col * 7 + salt) % 23) as f32 - 11.0) / 7.0
        };
        let n = rows.len();
        let x: Vec<f32> = rows
            .clone()
            .flat_map(|r| (0..3).map(move |c| value(r, c, 1)))
            .collect();
        let y: Vec<f32> = rows
            .flat_map(|r| (0..2).map(move |c| value(r, c, 5)))
            .collect();
        (
            Tensor::from_vec(x, &[n, 3], device).unwrap(),
            Tensor::from_vec(y, &[n, 2], device).unwrap(),
        )
    }

    pub(in crate::collective) fn loss(
        net: &Sequential,
        data: &(Tensor, Tensor),
    ) -> NnResult<Tensor> {
        mse(&net.forward(&data.0)?, &data.1, Reduction::Mean)
    }

    pub(in crate::collective) fn weights<P: Tree>(net: &P) -> Vec<f32> {
        tree::leaves(net)
            .iter()
            .flat_map(|t| t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap())
            .collect()
    }

    pub(in crate::collective) fn skew<P: Tree>(tree: &P) -> P {
        tree::map(tree, |t| -> Result<Tensor> { Ok(t.add_scalar(0.5)?) }).unwrap()
    }

    fn sgd() -> Sgd {
        Sgd::new(SgdConfig::default()).unwrap()
    }

    fn single_rank() -> Vec<f32> {
        let cpu = Device::cpu();
        let mut net = model(&cpu);
        let sgd = sgd();
        let mut state = sgd.init(&net).unwrap();
        let lr = lr_tensor(0.1).unwrap();
        for step in 0..STEPS {
            let (_, grads) = value_and_grad(loss)(&net, &batch(step, 0..BATCH, &cpu)).unwrap();
            sgd.update(&mut state, &mut net, &grads, &lr).unwrap();
        }
        weights(&net)
    }

    fn train_rank(group: ProcessGroup, bucket_bytes: usize, device: &Device) -> Vec<f32> {
        let mut net = model(device);
        if group.rank() != 0 {
            net = skew(&net);
        }
        let ddp = Ddp::new(&group, bucket_bytes);
        let mut net = ddp.broadcast(&net).unwrap();
        let sgd = sgd();
        let mut state = sgd.init(&net).unwrap();
        let lr = lr_tensor(0.1).unwrap();
        let half = BATCH / group.world_size();
        let rows = group.rank() * half..(group.rank() + 1) * half;
        for step in 0..STEPS {
            let data = batch(step, rows.clone(), device);
            let (_, grads) = value_and_grad(loss)(&net, &data).unwrap();
            let grads = ddp.reduce(&grads).unwrap();
            sgd.update(&mut state, &mut net, &grads, &lr).unwrap();
        }
        weights(&net)
    }

    pub(in crate::collective) fn close(a: &[f32], b: &[f32], tolerance: f32) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tolerance * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    pub(in crate::collective) fn on_local_ranks<T: Send>(
        world: usize,
        run: impl Fn(ProcessGroup) -> T + Send + Sync,
    ) -> Vec<T> {
        let groups = ProcessGroup::local(world).unwrap();
        thread::scope(|scope| {
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| scope.spawn(|| run(group)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    #[test]
    fn local_ddp_matches_one_rank_with_the_whole_batch() {
        let want = single_rank();
        for bucket_bytes in [0, 64, DEFAULT_BUCKET_BYTES] {
            for got in on_local_ranks(2, |g| train_rank(g, bucket_bytes, &Device::cpu())) {
                close(&got, &want, 1e-5);
            }
        }
    }

    fn free_addr() -> SocketAddr {
        TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
    }

    #[test]
    fn tcp_ddp_matches_one_rank_with_the_whole_batch() {
        let want = single_rank();
        let master = free_addr();
        let got: Vec<Vec<f32>> = thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|rank| {
                    scope.spawn(move || {
                        let group = ProcessGroup::tcp(&TcpConfig {
                            connect_timeout: Duration::from_secs(20),
                            collective_timeout: Duration::from_secs(20),
                            ..TcpConfig::new(master, rank, 2, [5; 32])
                        })
                        .unwrap();
                        train_rank(group, 64, &Device::cpu())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for weights in &got {
            close(weights, &want, 1e-5);
        }
    }

    #[test]
    fn reduce_inside_jit_matches_eager() {
        on_local_ranks(2, |group| {
            let cpu = Device::cpu();
            let net = model(&cpu);
            let ddp = Ddp::new(&group, 64);
            let traced = ddp.clone();
            let step = jit(move |(net, data): &(Sequential, (Tensor, Tensor))| {
                let (_, grads) = value_and_grad(loss)(net, data)?;
                traced.reduce(&grads)
            });
            let half = BATCH / 2;
            let rows = group.rank() * half..(group.rank() + 1) * half;
            for k in 0..3 {
                let data = batch(k, rows.clone(), &cpu);
                let (_, local) = value_and_grad(loss)(&net, &data).unwrap();
                let want = ddp.reduce(&local).unwrap();
                let net = tree::from_leaves(&net, tree::leaves(&net)).unwrap();
                let got = step.call(&(net, data)).unwrap();
                close(&weights(&got), &weights(&want), 1e-6);
            }
            assert_eq!(step.compiles(), 1);
        });
    }

    #[test]
    fn buckets_cover_every_leaf_once() {
        let group = ProcessGroup::solo().unwrap();
        let net = model(&Device::cpu());
        let count = tree::leaf_count(&net);
        for bucket_bytes in [0, 40, 100, 1 << 20] {
            let ddp = Ddp::new(&group, bucket_bytes);
            let buckets = ddp.buckets(&net);
            let mut seen: Vec<usize> = buckets.iter().flatten().copied().collect();
            assert_eq!(seen[0], count - 1, "last leaf goes first");
            seen.sort_unstable();
            assert_eq!(seen, (0..count).collect::<Vec<_>>());
            if bucket_bytes == 0 {
                assert_eq!(buckets.len(), count);
            }
            if bucket_bytes == 1 << 20 {
                assert_eq!(buckets.len(), 1);
            }
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn two_gpu_ddp_matches_one_rank_with_the_whole_batch() {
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
        let want = single_rank();
        for got in on_local_ranks(2, |g| {
            let device = devices[g.rank()].clone();
            train_rank(g, 64, &device)
        }) {
            close(&got, &want, 1e-4);
        }
    }
}
