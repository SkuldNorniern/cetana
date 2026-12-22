use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::mem::take;
use std::result::Result as StdResult;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use numina::DType;

use super::error::CollectiveError;
use super::group::ProcessGroup;
use super::reduce::ReduceOp;
use super::work::Work;
use crate::autodiff::{AutodiffError, Var};
use crate::device::Device;
use crate::nn::{Module, NnError};
use crate::tensor::{Tensor, TensorError};

/// Default bucket size: gradients are reduced in groups of about this many bytes.
pub const DEFAULT_BUCKET_BYTES: usize = 4 << 20;

/// Errors from [`Ddp`].
#[derive(Debug)]
pub enum DdpError {
    Collective(CollectiveError),
    Tensor(TensorError),
    Nn(NnError),
    Autodiff(AutodiffError),
    /// A parameter's gradient became final twice between `prepare` and `finish`.
    GradReadyTwice {
        index: usize,
    },
    NotPrepared,
    /// Parameter `index` holds a row-list gradient, which the reduction does not carry.
    RowGrad {
        index: usize,
    },
}

impl Display for DdpError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Collective(error) => write!(f, "collective error: {error}"),
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
            Self::Nn(error) => write!(f, "module error: {error}"),
            Self::Autodiff(error) => write!(f, "autodiff error: {error}"),
            Self::GradReadyTwice { index } => write!(
                f,
                "parameter {index} finished two backward passes in one reduction window"
            ),
            Self::NotPrepared => write!(f, "finish called without prepare"),
            Self::RowGrad { index } => {
                write!(
                    f,
                    "parameter {index} has a row-list gradient ddp cannot reduce"
                )
            }
        }
    }
}

impl Error for DdpError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Collective(error) => Some(error),
            Self::Tensor(error) => Some(error),
            Self::Nn(error) => Some(error),
            Self::Autodiff(error) => Some(error),
            _ => None,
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

impl From<NnError> for DdpError {
    fn from(error: NnError) -> Self {
        Self::Nn(error)
    }
}

impl From<AutodiffError> for DdpError {
    fn from(error: AutodiffError) -> Self {
        Self::Autodiff(error)
    }
}

type Result<T> = StdResult<T, DdpError>;

struct Member {
    slot: usize,
    numel: usize,
    dims: Vec<usize>,
    dtype: DType,
    device: Device,
}

struct Bucket {
    members: Vec<Member>,
    set: usize,
}

#[derive(Default)]
struct Window {
    active: bool,
    skipped: bool,
    grads: Vec<Option<Tensor>>,
    remaining: Vec<usize>,
    next: usize,
    works: Vec<Work<Tensor>>,
    error: Option<DdpError>,
}

struct Shared {
    group: ProcessGroup,
    scatter: bool,
    buckets: Vec<Bucket>,
    bucket_of: Vec<usize>,
    window: Mutex<Window>,
    no_sync: AtomicUsize,
}

/// Data-parallel training over a [`ProcessGroup`]: every rank holds a full replica,
/// gradients are averaged across ranks, and the usual optimizer step then keeps the
/// replicas identical.
///
/// Parameters are grouped into buckets, last parameter first, because backward finishes
/// those first. Each bucket is all-reduced (mean) on the group's worker as soon as every
/// gradient in it is final, so communication overlaps the rest of backward.
///
/// Per step on every rank: [`prepare`](Self::prepare), forward, `backward`,
/// [`finish`](Self::finish), optimizer step. To accumulate gradients over several
/// micro-batches, run all but the last under [`no_sync`](Self::no_sync). Every rank must run the same graph. Build it
/// after the module is on its device and before the optimizer is used; it installs grad-ready
/// hooks on the parameters.
pub struct Ddp {
    shared: Arc<Shared>,
    params: Vec<Var>,
}

fn dtype_bytes(dtype: DType) -> usize {
    dtype.byte_len(1).unwrap_or(8)
}

fn plan(params: &[Var], sets: &[usize], bucket_bytes: usize) -> Vec<Bucket> {
    let mut buckets: Vec<Bucket> = Vec::new();
    let mut size = 0usize;
    for slot in (0..params.len()).rev() {
        let param = &params[slot];
        let member = Member {
            slot,
            numel: param.value().numel(),
            dims: param.dims(),
            dtype: param.dtype(),
            device: param.device(),
        };
        let bytes = member.numel * dtype_bytes(member.dtype);
        let fits = buckets.last().is_some_and(|bucket| {
            let last = &bucket.members[0];
            last.dtype == member.dtype
                && last.device == member.device
                && bucket.set == sets[slot]
                && size + bytes <= bucket_bytes
        });
        if fits {
            size += bytes;
            if let Some(bucket) = buckets.last_mut() {
                bucket.members.push(member);
            }
        } else {
            size = bytes;
            buckets.push(Bucket {
                members: vec![member],
                set: sets[slot],
            });
        }
    }
    buckets
}

impl Ddp {
    /// Broadcast the parameters and buffers of `module` from rank 0 and hook its parameters
    /// for gradient reduction in buckets of about `bucket_bytes`.
    pub fn new(group: &ProcessGroup, module: &impl Module, bucket_bytes: usize) -> Result<Ddp> {
        let ddp = Self::from_params(group, module.parameter_vars(), bucket_bytes)?;
        ddp.sync_buffers(module)?;
        Ok(ddp)
    }

    /// Like [`new`](Self::new) for a model that is not a [`Module`]: broadcast `params` from
    /// rank 0 and hook them. Parameters that do not require grad are left out.
    pub fn from_params(group: &ProcessGroup, params: Vec<Var>, bucket_bytes: usize) -> Result<Ddp> {
        let params: Vec<Var> = params.into_iter().filter(Var::requires_grad).collect();
        let sets = vec![0; params.len()];
        Self::build(group, params, &sets, bucket_bytes, false)
    }

    /// Hook `params`, which must all require grad, so that every bucket holds parameters of
    /// one entry of `sets`. With `scatter`, gradients are reduce-scattered into shards and
    /// freed from the parameters rather than all-reduced.
    pub(super) fn by_sets(
        group: &ProcessGroup,
        params: Vec<Var>,
        sets: &[usize],
        bucket_bytes: usize,
        scatter: bool,
    ) -> Result<Ddp> {
        Self::build(group, params, sets, bucket_bytes, scatter)
    }

    fn build(
        group: &ProcessGroup,
        params: Vec<Var>,
        sets: &[usize],
        bucket_bytes: usize,
        scatter: bool,
    ) -> Result<Ddp> {
        let buckets = plan(&params, sets, bucket_bytes);
        let mut bucket_of = vec![0; params.len()];
        for (index, bucket) in buckets.iter().enumerate() {
            for member in &bucket.members {
                bucket_of[member.slot] = index;
            }
        }
        let pending: Vec<_> = params
            .iter()
            .map(|var| group.broadcast_async(&var.value(), 0))
            .collect();
        for (var, work) in params.iter().zip(pending) {
            var.set_value(work.wait()?)?;
        }
        let shared = Arc::new(Shared {
            group: group.clone(),
            scatter,
            buckets,
            bucket_of,
            window: Mutex::new(Window::default()),
            no_sync: AtomicUsize::new(0),
        });
        for (slot, param) in params.iter().enumerate() {
            let shared = Arc::clone(&shared);
            param.on_grad_ready(Some(Arc::new(move |leaf: &Var| shared.ready(slot, leaf))));
        }
        Ok(Ddp { shared, params })
    }

    /// Make the buffers of `module`, such as running statistics, equal to rank 0's. Called by
    /// [`new`](Self::new); call it again after steps that update them.
    pub fn sync_buffers(&self, module: &impl Module) -> Result<()> {
        let buffers = module.buffers();
        let pending: Vec<_> = buffers
            .iter()
            .map(|(_, tensor)| self.shared.group.broadcast_async(tensor, 0))
            .collect();
        for ((name, _), work) in buffers.iter().zip(pending) {
            module.set_buffer(name, work.wait()?)?;
        }
        Ok(())
    }

    /// Parameter indices of each bucket in reduction order.
    pub fn buckets(&self) -> Vec<Vec<usize>> {
        self.shared
            .buckets
            .iter()
            .map(|bucket| bucket.members.iter().map(|member| member.slot).collect())
            .collect()
    }

    /// While the returned guard lives, [`prepare`](Self::prepare) and
    /// [`finish`](Self::finish) leave gradients local, so `backward` passes accumulate on the
    /// parameters. The first window opened after the guard drops reduces the accumulated sum:
    /// every rank must run the same number of micro-batches, and the loss of each should be
    /// divided by that number for the result to equal one pass over the whole batch.
    pub fn no_sync(&self) -> NoSync<'_> {
        self.shared.no_sync.fetch_add(1, Ordering::SeqCst);
        NoSync { ddp: self }
    }

    /// Start a reduction window; call before `backward`.
    pub fn prepare(&self) {
        let mut window = self.shared.lock();
        if self.shared.no_sync.load(Ordering::SeqCst) > 0 {
            *window = Window {
                skipped: true,
                ..Window::default()
            };
            return;
        }
        let buckets = &self.shared.buckets;
        *window = Window {
            active: true,
            grads: vec![None; self.params.len()],
            remaining: buckets.iter().map(|bucket| bucket.members.len()).collect(),
            ..Window::default()
        };
    }

    /// Wait for every bucket and store the averaged gradients on the parameters. A
    /// parameter that received no gradient takes part as zeros.
    pub fn finish(&self) -> Result<()> {
        if let Some(reduced) = self.reduce()? {
            self.store(reduced)?;
        }
        Ok(())
    }

    pub(super) fn members(&self, bucket: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.shared.buckets[bucket]
            .members
            .iter()
            .map(|member| (member.slot, member.numel))
    }

    pub(super) fn bucket_set(&self, bucket: usize) -> usize {
        self.shared.buckets[bucket].set
    }

    pub(super) fn bucket_count(&self) -> usize {
        self.shared.buckets.len()
    }

    /// Wait for every bucket's reduction; `None` when the window was a `no_sync` one. For a
    /// scattering reducer each result is this rank's shard of the bucket, otherwise the whole
    /// bucket. A row-list gradient on any parameter fails with [`DdpError::RowGrad`] once the
    /// collectives have finished, so no rank is left waiting.
    pub(super) fn reduce(&self) -> Result<Option<Vec<Tensor>>> {
        let (works, error) = {
            let mut window = self.shared.lock();
            if window.skipped {
                window.skipped = false;
                return Ok(None);
            }
            if !window.active {
                return Err(DdpError::NotPrepared);
            }
            window.active = false;
            self.shared.launch(&mut window, true);
            (take(&mut window.works), window.error.take())
        };
        let mut reduced = Vec::with_capacity(works.len());
        let mut first_error = error;
        for work in works {
            match work.wait() {
                Ok(tensor) => reduced.push(tensor),
                Err(error) => {
                    first_error.get_or_insert(error.into());
                }
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        if let Some(index) = self.params.iter().position(|p| p.row_grad().is_some()) {
            return Err(DdpError::RowGrad { index });
        }
        Ok(Some(reduced))
    }

    fn store(&self, reduced: Vec<Tensor>) -> Result<()> {
        for (bucket, flat) in self.shared.buckets.iter().zip(reduced) {
            let mut at = 0;
            for member in &bucket.members {
                let grad = flat.narrow(0, at, member.numel)?.reshape(&member.dims)?;
                at += member.numel;
                self.params[member.slot].set_grad(Some(grad));
            }
        }
        Ok(())
    }
}

/// Guard returned by [`Ddp::no_sync`].
pub struct NoSync<'a> {
    ddp: &'a Ddp,
}

impl Drop for NoSync<'_> {
    fn drop(&mut self) {
        self.ddp.shared.no_sync.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Drop for Ddp {
    fn drop(&mut self) {
        for param in &self.params {
            param.on_grad_ready(None);
        }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Window> {
        self.window.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn ready(&self, slot: usize, leaf: &Var) {
        let mut window = self.lock();
        if !window.active || window.error.is_some() {
            return;
        }
        let Some(grad) = leaf.grad() else { return };
        if window.grads[slot].is_some() {
            window.error = Some(DdpError::GradReadyTwice { index: slot });
            return;
        }
        if self.scatter {
            leaf.set_grad(None);
        }
        window.grads[slot] = Some(grad);
        window.remaining[self.bucket_of[slot]] -= 1;
        self.launch(&mut window, false);
    }

    /// Submit buckets in order while they are complete; with `force`, submit the rest too.
    fn launch(&self, window: &mut Window, force: bool) {
        while window.error.is_none()
            && window.next < self.buckets.len()
            && (force || window.remaining[window.next] == 0)
        {
            let index = window.next;
            match self.submit(window, index) {
                Ok(work) => window.works.push(work),
                Err(error) => window.error = Some(error),
            }
            window.next += 1;
        }
    }

    fn submit(&self, window: &mut Window, index: usize) -> Result<Work<Tensor>> {
        let bucket = &self.buckets[index];
        let mut parts = Vec::with_capacity(bucket.members.len());
        for member in &bucket.members {
            let grad = match window.grads[member.slot].take() {
                Some(grad) => grad,
                None => Tensor::zeros(&member.dims, member.dtype, &member.device)?,
            };
            parts.push(grad.reshape(&[member.numel])?);
        }
        let flat = match parts.as_slice() {
            [only] => only.clone(),
            _ => Tensor::cat0(&parts)?,
        };
        if !self.scatter {
            return Ok(self.group.all_reduce_async(&flat, ReduceOp::Mean));
        }
        let world = self.group.world_size();
        let numel = flat.numel();
        let padded = numel.div_ceil(world) * world;
        let flat = if padded == numel {
            flat
        } else {
            let pad = Tensor::zeros(&[padded - numel], flat.dtype(), &flat.device())?;
            Tensor::cat0(&[flat, pad])?
        };
        Ok(self.group.reduce_scatter_async(&flat, ReduceOp::Mean))
    }
}

#[cfg(test)]
mod tests {
    use std::net::{SocketAddr, TcpListener};
    use std::ops::Range;
    use std::thread;
    use std::time::Duration;

    use super::super::TcpConfig;
    use super::*;
    use crate::autodiff::{RowGrad, functional};
    use crate::nn::{Activation, Linear, Sequential};
    use crate::optim::{Optimizer, Sgd, SgdConfig};

    const BATCH: usize = 8;
    const STEPS: usize = 6;

    fn model() -> Sequential {
        let cpu = Device::cpu();
        Sequential::new()
            .push(Linear::new(3, 5, true, 11, DType::F32, &cpu).unwrap())
            .push(Activation::Tanh)
            .push(Linear::new(5, 2, true, 12, DType::F32, &cpu).unwrap())
    }

    fn batch(step: usize, rows: Range<usize>, device: &Device) -> (Var, Var) {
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
            Var::new(Tensor::from_vec(x, &[n, 3], device).unwrap()),
            Var::new(Tensor::from_vec(y, &[n, 2], device).unwrap()),
        )
    }

    fn weights(net: &Sequential) -> Vec<f32> {
        net.parameters()
            .into_iter()
            .flat_map(|(_, var)| var.value().to_vec::<f32>().unwrap())
            .collect()
    }

    fn single_rank() -> Vec<f32> {
        let net = model();
        let mut sgd = Sgd::new(
            net.parameter_vars(),
            SgdConfig {
                lr: 0.1,
                ..SgdConfig::default()
            },
        )
        .unwrap();
        for step in 0..STEPS {
            let (x, y) = batch(step, 0..BATCH, &Device::cpu());
            sgd.zero_grad();
            functional::mse(&net.forward(&x).unwrap(), &y, functional::Reduction::Mean)
                .unwrap()
                .backward()
                .unwrap();
            sgd.step().unwrap();
        }
        weights(&net)
    }

    fn train_rank(group: ProcessGroup, bucket_bytes: usize, device: &Device) -> Vec<f32> {
        let mut net = model();
        net.to(device).unwrap();
        if group.rank() != 0 {
            for (_, var) in net.parameters() {
                let skewed = var.value().add_scalar(0.5).unwrap();
                var.set_value(skewed).unwrap();
            }
        }
        let ddp = Ddp::new(&group, &net, bucket_bytes).unwrap();
        let mut sgd = Sgd::new(
            net.parameter_vars(),
            SgdConfig {
                lr: 0.1,
                ..SgdConfig::default()
            },
        )
        .unwrap();
        let half = BATCH / group.world_size();
        let rows = group.rank() * half..(group.rank() + 1) * half;
        for step in 0..STEPS {
            let (x, y) = batch(step, rows.clone(), device);
            sgd.zero_grad();
            ddp.prepare();
            functional::mse(&net.forward(&x).unwrap(), &y, functional::Reduction::Mean)
                .unwrap()
                .backward()
                .unwrap();
            ddp.finish().unwrap();
            sgd.step().unwrap();
        }
        weights(&net)
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-5 * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    fn free_addr() -> SocketAddr {
        TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
    }

    #[test]
    fn local_ddp_matches_one_rank_with_the_whole_batch() {
        let want = single_rank();
        for bucket_bytes in [0, 64, DEFAULT_BUCKET_BYTES] {
            let groups = ProcessGroup::local(2).unwrap();
            let got: Vec<Vec<f32>> = thread::scope(|scope| {
                let handles: Vec<_> = groups
                    .into_iter()
                    .map(|group| {
                        scope.spawn(move || train_rank(group, bucket_bytes, &Device::cpu()))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            close(&got[0], &want);
            close(&got[1], &want);
        }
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
        close(&got[0], &want);
        close(&got[1], &want);
    }

    fn train_accumulating(group: ProcessGroup) -> Vec<f32> {
        const MICRO: usize = 2;
        let net = model();
        let ddp = Ddp::new(&group, &net, 64).unwrap();
        let mut sgd = Sgd::new(
            net.parameter_vars(),
            SgdConfig {
                lr: 0.1,
                ..SgdConfig::default()
            },
        )
        .unwrap();
        let half = BATCH / group.world_size();
        let per = half / MICRO;
        for step in 0..STEPS {
            sgd.zero_grad();
            for micro in 0..MICRO {
                let start = group.rank() * half + micro * per;
                let (x, y) = batch(step, start..start + per, &Device::cpu());
                let _skip = (micro + 1 < MICRO).then(|| ddp.no_sync());
                ddp.prepare();
                let loss =
                    functional::mse(&net.forward(&x).unwrap(), &y, functional::Reduction::Mean)
                        .unwrap();
                loss.mul_scalar(1.0 / MICRO as f64)
                    .unwrap()
                    .backward()
                    .unwrap();
                ddp.finish().unwrap();
            }
            sgd.step().unwrap();
        }
        weights(&net)
    }

    #[test]
    fn no_sync_accumulation_matches_one_rank_with_the_whole_batch() {
        let want = single_rank();
        let groups = ProcessGroup::local(2).unwrap();
        let got: Vec<Vec<f32>> = thread::scope(|scope| {
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| scope.spawn(move || train_accumulating(group)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        close(&got[0], &want);
        close(&got[1], &want);
    }

    #[test]
    fn buckets_cover_every_parameter_once() {
        let group = ProcessGroup::solo().unwrap();
        let net = model();
        let count = net.parameters().len();
        for bucket_bytes in [0, 40, 100, 1 << 20] {
            let ddp = Ddp::new(&group, &net, bucket_bytes).unwrap();
            let mut seen: Vec<usize> = ddp.buckets().into_iter().flatten().collect();
            assert_eq!(seen[0], count - 1, "last parameter goes first");
            seen.sort_unstable();
            assert_eq!(seen, (0..count).collect::<Vec<_>>());
            if bucket_bytes == 0 {
                assert_eq!(ddp.buckets().len(), count);
            }
            if bucket_bytes == 1 << 20 {
                assert_eq!(ddp.buckets().len(), 1);
            }
        }
    }

    #[test]
    fn finish_requires_prepare_and_unused_parameters_reduce_as_zeros() {
        let group = ProcessGroup::solo().unwrap();
        let net = model();
        let ddp = Ddp::new(&group, &net, DEFAULT_BUCKET_BYTES).unwrap();
        assert!(matches!(ddp.finish(), Err(DdpError::NotPrepared)));
        ddp.prepare();
        ddp.finish().unwrap();
        for (_, var) in net.parameters() {
            let grad = var.grad().unwrap();
            assert!(grad.to_vec::<f32>().unwrap().iter().all(|v| *v == 0.0));
        }
        let cpu = Device::cpu();
        let stray = RowGrad::new(
            Tensor::from_slice(&[0i32], &[1], &cpu).unwrap(),
            Tensor::zeros(&[1, 1], DType::F32, &cpu).unwrap(),
        )
        .unwrap();
        let held = net.parameter_vars()[1].clone();
        held.zero_grad();
        held.set_row_grad(Some(stray));
        ddp.prepare();
        assert!(matches!(ddp.finish(), Err(DdpError::RowGrad { index: 1 })));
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
        let groups = ProcessGroup::local(2).unwrap();
        let got: Vec<Vec<f32>> = thread::scope(|scope| {
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| {
                    let device = &devices[group.rank()];
                    scope.spawn(move || train_rank(group, 64, device))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for weights in &got {
            assert_eq!(weights.len(), want.len());
            for (x, y) in weights.iter().zip(&want) {
                assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "{x} vs {y}");
            }
        }
    }
}
