use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::path::Path;
use std::result::Result as StdResult;

use numina::DType;

use super::ddp::{Ddp, DdpError};
use super::error::CollectiveError;
use super::group::ProcessGroup;
use super::reduce::ReduceOp;
use super::shard_state::{load_shards, save_shards};
use crate::autodiff::{AutodiffError, Var};
use crate::checkpoint::CheckpointError;
use crate::device::Device;
use crate::nn::NnError;
use crate::optim::{OptimError, OptimResult, Optimizer, ParamGroup, reject_row_grads};
use crate::tensor::{Tensor, TensorError, clip_factor, scale_many_by, sum_of_squares_tensor};

/// What is partitioned across the ranks of a [`Zero`] optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroStage {
    /// Optimizer state only: gradients are all-reduced as in [`Ddp`] and each rank keeps
    /// the state of its slice.
    Optimizer,
    /// Optimizer state and gradients: gradients are reduce-scattered and freed from the
    /// parameters as soon as they are final, so a rank only keeps its slice.
    Gradients,
}

/// Errors from [`Zero`] and [`Fsdp`](super::Fsdp).
#[derive(Debug)]
pub enum ZeroError {
    Ddp(DdpError),
    Collective(CollectiveError),
    Tensor(TensorError),
    Autodiff(AutodiffError),
    Optim(OptimError),
    Nn(NnError),
    Checkpoint(CheckpointError),
}

impl Display for ZeroError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Ddp(error) => write!(f, "reduction error: {error}"),
            Self::Collective(error) => write!(f, "collective error: {error}"),
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
            Self::Autodiff(error) => write!(f, "autodiff error: {error}"),
            Self::Optim(error) => write!(f, "optimizer error: {error}"),
            Self::Nn(error) => write!(f, "module error: {error}"),
            Self::Checkpoint(error) => write!(f, "checkpoint error: {error}"),
        }
    }
}

impl Error for ZeroError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Ddp(error) => Some(error),
            Self::Collective(error) => Some(error),
            Self::Tensor(error) => Some(error),
            Self::Autodiff(error) => Some(error),
            Self::Optim(error) => Some(error),
            Self::Nn(error) => Some(error),
            Self::Checkpoint(error) => Some(error),
        }
    }
}

impl From<DdpError> for ZeroError {
    fn from(error: DdpError) -> Self {
        Self::Ddp(error)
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

impl From<AutodiffError> for ZeroError {
    fn from(error: AutodiffError) -> Self {
        Self::Autodiff(error)
    }
}

impl From<NnError> for ZeroError {
    fn from(error: NnError) -> Self {
        Self::Nn(error)
    }
}

impl From<OptimError> for ZeroError {
    fn from(error: OptimError) -> Self {
        Self::Optim(error)
    }
}

pub(super) type Result<T> = StdResult<T, ZeroError>;

struct Shard {
    var: Var,
    members: Vec<Member>,
    padded: usize,
}

struct Member {
    slot: usize,
    numel: usize,
}

/// An optimizer whose state is partitioned across the ranks of a group.
///
/// Parameters are packed into the same buckets [`Ddp`] uses, one bucket never mixing
/// [`ParamGroup`]s, and each bucket is cut into one equal slice per rank. A rank builds
/// the inner optimizer over its slices alone, so Adam's moments and any master weights take
/// `1 / world_size` of the memory. After the inner step every rank all-gathers the updated
/// slices back into its full parameters; the model itself stays replicated.
///
/// Per step on every rank: [`prepare`](Self::prepare), forward, `backward`,
/// [`finish`](Self::finish), optionally [`clip_grad_norm`](Self::clip_grad_norm), then
/// [`step`](Self::step). The result equals [`Ddp`] with the same optimizer up to the order
/// float reductions run in. Gradient scaling is not supported.
pub struct Zero<O> {
    group: ProcessGroup,
    stage: ZeroStage,
    ddp: Ddp,
    params: Vec<Var>,
    shards: Vec<Shard>,
    optimizer: O,
}

impl<O: Optimizer> Zero<O> {
    /// Broadcast the parameters of `groups` from rank 0, cut them into slices and build the
    /// inner optimizer with `make` over one [`ParamGroup`] per input group holding this
    /// rank's slices. Parameters that do not require grad are left out.
    pub fn new(
        group: &ProcessGroup,
        groups: Vec<ParamGroup>,
        stage: ZeroStage,
        bucket_bytes: usize,
        make: impl FnOnce(Vec<ParamGroup>) -> OptimResult<O>,
    ) -> Result<Self> {
        let mut params = Vec::new();
        let mut sets = Vec::new();
        for (set, each) in groups.iter().enumerate() {
            for var in each.params.iter().filter(|var| var.requires_grad()) {
                params.push(var.clone());
                sets.push(set);
            }
        }
        let ddp = Ddp::by_sets(
            group,
            params.clone(),
            &sets,
            bucket_bytes,
            stage == ZeroStage::Gradients,
        )?;
        let world = group.world_size();
        let mut inner: Vec<ParamGroup> = groups
            .iter()
            .map(|each| ParamGroup {
                params: Vec::new(),
                ..each.clone()
            })
            .collect();
        let mut shards = Vec::with_capacity(ddp.bucket_count());
        for bucket in 0..ddp.bucket_count() {
            let members: Vec<Member> = ddp
                .members(bucket)
                .map(|(slot, numel)| Member { slot, numel })
                .collect();
            let parts = flatten_parts(&params, &members, Var::value)?;
            let (flat, padded) = pack(&parts, world)?;
            let len = padded / world;
            let own = flat.narrow(0, group.rank() * len, len)?.copy()?;
            let var = Var::parameter(own);
            inner[ddp.bucket_set(bucket)].params.push(var.clone());
            shards.push(Shard {
                var,
                members,
                padded,
            });
        }
        Ok(Self {
            group: group.clone(),
            stage,
            ddp,
            params,
            shards,
            optimizer: make(inner)?,
        })
    }

    /// Start a reduction window; call before `backward`.
    pub fn prepare(&self) {
        self.ddp.prepare();
    }

    /// Wait for the gradient reduction and leave this rank's slice of every bucket as the
    /// gradient of its inner parameter. Does nothing for a window opened under
    /// [`no_sync`](Self::no_sync).
    pub fn finish(&self) -> Result<()> {
        match self.stage {
            ZeroStage::Gradients => {
                if let Some(reduced) = self.ddp.reduce()? {
                    for (shard, grad) in self.shards.iter().zip(reduced) {
                        shard.var.set_grad(Some(grad));
                    }
                }
            }
            ZeroStage::Optimizer => {
                self.ddp.finish()?;
                let world = self.group.world_size();
                for shard in &self.shards {
                    if shard
                        .members
                        .iter()
                        .any(|m| self.params[m.slot].grad().is_none())
                    {
                        continue;
                    }
                    let parts = flatten_parts(&self.params, &shard.members, |v| {
                        v.grad().unwrap_or_else(|| v.value())
                    })?;
                    let (flat, _) = pack(&parts, world)?;
                    let len = shard.padded / world;
                    let grad = flat.narrow(0, self.group.rank() * len, len)?.copy()?;
                    shard.var.set_grad(Some(grad));
                }
            }
        }
        Ok(())
    }

    /// While the guard lives, windows leave gradients local so `backward` passes accumulate;
    /// see [`Ddp::no_sync`].
    pub fn no_sync(&self) -> super::NoSync<'_> {
        self.ddp.no_sync()
    }

    /// Scale the slices of the gradients so their norm across all ranks is at most
    /// `max_norm`, as [`clip_grad_norm`](crate::optim::clip_grad_norm) does. Returns the
    /// norm before scaling on the gradients' device.
    pub fn clip_grad_norm(&self, max_norm: f64) -> Result<Tensor> {
        clip_sharded(&self.group, &self.shard_vars(), max_norm)
    }

    /// Update this rank's slices with the inner optimizer, then all-gather them into every
    /// parameter.
    pub fn step(&mut self) -> Result<()> {
        reject_row_grads(&self.params)?;
        self.optimizer.step()?;
        self.gather_params()
    }

    fn gather_params(&self) -> Result<()> {
        let pending: Vec<_> = self
            .shards
            .iter()
            .map(|shard| self.group.all_gather_async(&shard.var.value()))
            .collect();
        for (shard, work) in self.shards.iter().zip(pending) {
            let flat = work.wait()?;
            let mut at = 0;
            for member in &shard.members {
                let var = &self.params[member.slot];
                let value = flat.narrow(0, at, member.numel)?.reshape(&var.dims())?;
                at += member.numel;
                var.set_value(value)?;
            }
        }
        Ok(())
    }

    fn shard_vars(&self) -> Vec<Var> {
        self.shards.iter().map(|s| s.var.clone()).collect()
    }

    /// Write this rank's slices and the inner optimizer's state over them to
    /// `<path>.rank<R>of<N>`. Every rank calls it with the same `path`; the model's own
    /// parameters are saved as for any module.
    pub fn save_state(&self, path: impl AsRef<Path>) -> Result<()> {
        save_shards(
            path.as_ref(),
            self.group.rank(),
            self.group.world_size(),
            &self.shard_vars(),
            &self.optimizer,
        )
    }

    /// Restore what [`save_state`](Self::save_state) wrote and all-gather the slices into
    /// the parameters, so every rank must call it. The file must come from the same rank of
    /// a group of the same size and the same partition; nothing is changed if it does not
    /// match. Tensors are staged on `device` and moved to each slice's device.
    pub fn load_state(&mut self, path: impl AsRef<Path>, device: &Device) -> Result<()> {
        load_shards(
            path.as_ref(),
            self.group.rank(),
            self.group.world_size(),
            &self.shard_vars(),
            &mut self.optimizer,
            device,
        )?;
        self.gather_params()
    }

    /// Drop the gradients of the parameters and of the slices.
    pub fn zero_grad(&self) {
        for var in &self.params {
            var.zero_grad();
        }
        for shard in &self.shards {
            shard.var.zero_grad();
        }
    }

    pub fn optimizer(&self) -> &O {
        &self.optimizer
    }

    pub fn optimizer_mut(&mut self) -> &mut O {
        &mut self.optimizer
    }

    /// Elements of every slice this rank owns, padding included.
    pub fn shard_numel(&self) -> usize {
        self.shards.iter().map(|s| s.var.value().numel()).sum()
    }
}

/// Concatenate the 1-D `parts`, zero padded to a multiple of `world`, and the padded length.
pub(super) fn pack(parts: &[Tensor], world: usize) -> Result<(Tensor, usize)> {
    let numel: usize = parts.iter().map(Tensor::numel).sum();
    let padded = numel.div_ceil(world) * world;
    let flat = match parts {
        [only] if padded == numel => only.clone(),
        _ => {
            let mut all = parts.to_vec();
            if padded > numel {
                let first = &parts[0];
                all.push(Tensor::zeros(
                    &[padded - numel],
                    first.dtype(),
                    &first.device(),
                )?);
            }
            Tensor::cat0(&all)?
        }
    };
    Ok((flat, padded))
}

fn flatten_parts(
    params: &[Var],
    members: &[Member],
    take: impl Fn(&Var) -> Tensor,
) -> Result<Vec<Tensor>> {
    members
        .iter()
        .map(|m| Ok(take(&params[m.slot]).reshape(&[m.numel])?))
        .collect()
}

/// Scale the gradients of `shards` so their norm over all ranks is at most `max_norm`;
/// returns the norm before scaling.
pub(super) fn clip_sharded(group: &ProcessGroup, shards: &[Var], max_norm: f64) -> Result<Tensor> {
    let grads: Vec<Tensor> = shards.iter().filter_map(Var::grad).collect();
    if grads.is_empty() {
        return Ok(Tensor::zeros(&[1], DType::F32, &Device::cpu())?);
    }
    let local = sum_of_squares_tensor(&grads)?;
    let total = if group.world_size() > 1 {
        group.all_reduce(&local, ReduceOp::Sum)?
    } else {
        local
    };
    let (norm, scale) = clip_factor(&total, max_norm, 1e-6)?;
    let scaled = scale_many_by(&grads, &scale)?;
    let owners = shards.iter().filter(|s| s.grad().is_some());
    for (shard, grad) in owners.zip(scaled) {
        shard.set_grad(Some(grad));
    }
    Ok(norm)
}

#[cfg(test)]
pub(super) mod tests {
    use std::fs::remove_file;
    use std::ops::Range;
    use std::thread;

    use super::super::DEFAULT_BUCKET_BYTES;
    use super::super::shard_state::shard_path;
    use super::*;
    use crate::autodiff::{RowGrad, functional};
    use crate::checkpoint::temp_path;
    use crate::nn::{Activation, Linear, Module, Sequential};
    use crate::optim::{Adam, AdamConfig, clip_grad_norm};

    pub(in crate::collective) const BATCH: usize = 12;
    pub(in crate::collective) const STEPS: usize = 8;
    pub(in crate::collective) const CLIP: f64 = 0.3;

    pub(in crate::collective) fn model(device: &Device) -> Sequential {
        let cpu = Device::cpu();
        let mut net = Sequential::new()
            .push(Linear::new(3, 5, true, 11, DType::F32, &cpu).unwrap())
            .push(Activation::Tanh)
            .push(Linear::new(5, 2, true, 12, DType::F32, &cpu).unwrap());
        net.to(device).unwrap();
        net
    }

    pub(in crate::collective) fn param_groups(net: &Sequential) -> Vec<ParamGroup> {
        let (matrices, vectors): (Vec<_>, Vec<_>) = net
            .parameter_vars()
            .into_iter()
            .partition(|var| var.dims().len() >= 2);
        vec![
            ParamGroup::new(matrices, 0.05),
            ParamGroup::new(vectors, 0.0).with_lr_scale(0.5),
        ]
    }

    pub(in crate::collective) fn adam() -> AdamConfig {
        AdamConfig {
            lr: 0.02,
            decoupled_weight_decay: true,
            ..AdamConfig::default()
        }
    }

    pub(in crate::collective) fn batch(
        step: usize,
        rows: Range<usize>,
        device: &Device,
    ) -> (Var, Var) {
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

    pub(in crate::collective) fn weights(net: &Sequential) -> Vec<f32> {
        net.parameters()
            .into_iter()
            .flat_map(|(_, var)| var.value().to_vec::<f32>().unwrap())
            .collect()
    }

    pub(in crate::collective) fn single_rank(device: &Device) -> Vec<f32> {
        let net = model(device);
        let mut adam = Adam::with_groups(param_groups(&net), adam()).unwrap();
        let params = net.parameter_vars();
        for step in 0..STEPS {
            let (x, y) = batch(step, 0..BATCH, device);
            adam.zero_grad();
            functional::mse(&net.forward(&x).unwrap(), &y, functional::Reduction::Mean)
                .unwrap()
                .backward()
                .unwrap();
            clip_grad_norm(&params, CLIP).unwrap();
            adam.step().unwrap();
        }
        weights(&net)
    }

    struct Run {
        weights: Vec<f32>,
        shard_numel: usize,
    }

    fn train_rank(
        group: ProcessGroup,
        stage: ZeroStage,
        bucket_bytes: usize,
        device: &Device,
    ) -> Run {
        let net = model(device);
        if group.rank() != 0 {
            for (_, var) in net.parameters() {
                var.set_value(var.value().add_scalar(0.5).unwrap()).unwrap();
            }
        }
        let mut zero = Zero::new(&group, param_groups(&net), stage, bucket_bytes, |groups| {
            Adam::with_groups(groups, adam())
        })
        .unwrap();
        let per = BATCH / group.world_size();
        let rows = group.rank() * per..(group.rank() + 1) * per;
        for step in 0..STEPS {
            let (x, y) = batch(step, rows.clone(), device);
            zero.zero_grad();
            zero.prepare();
            functional::mse(&net.forward(&x).unwrap(), &y, functional::Reduction::Mean)
                .unwrap()
                .backward()
                .unwrap();
            zero.finish().unwrap();
            zero.clip_grad_norm(CLIP).unwrap();
            zero.step().unwrap();
        }
        let cpu = Device::cpu();
        let stray = RowGrad::new(
            Tensor::from_slice(&[0i32], &[1], &cpu).unwrap(),
            Tensor::zeros(&[1, 1], DType::F32, &cpu).unwrap(),
        )
        .unwrap();
        let row_param = net.parameter_vars()[0].clone();
        row_param.set_row_grad(Some(stray));
        assert!(matches!(
            zero.step(),
            Err(ZeroError::Optim(OptimError::RowGradUnsupported {
                param: 0
            }))
        ));
        row_param.zero_grad();
        if stage == ZeroStage::Gradients {
            for var in net.parameter_vars() {
                assert!(var.grad().is_none(), "gradients are freed after reduction");
            }
        }
        Run {
            weights: weights(&net),
            shard_numel: zero.shard_numel(),
        }
    }

    fn run_local(
        world: usize,
        stage: ZeroStage,
        bucket_bytes: usize,
        devices: &[Device],
    ) -> Vec<Run> {
        let groups = ProcessGroup::local(world).unwrap();
        thread::scope(|scope| {
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| {
                    let device = &devices[group.rank()];
                    scope.spawn(move || train_rank(group, stage, bucket_bytes, device))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    pub(in crate::collective) fn close(a: &[f32], b: &[f32], tolerance: f32) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tolerance * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    fn run_resumable(
        group: ProcessGroup,
        stage: ZeroStage,
        path: &Path,
        steps: Range<usize>,
        resume: bool,
        save: bool,
    ) -> Vec<f32> {
        let device = Device::cpu();
        let net = model(&device);
        if group.rank() != 0 {
            for (_, var) in net.parameters() {
                var.set_value(var.value().add_scalar(0.5).unwrap()).unwrap();
            }
        }
        let mut zero = Zero::new(&group, param_groups(&net), stage, 64, |groups| {
            Adam::with_groups(groups, adam())
        })
        .unwrap();
        if resume {
            zero.load_state(path, &device).unwrap();
        }
        let per = BATCH / group.world_size();
        let rows = group.rank() * per..(group.rank() + 1) * per;
        for step in steps {
            let (x, y) = batch(step, rows.clone(), &device);
            zero.zero_grad();
            zero.prepare();
            functional::mse(&net.forward(&x).unwrap(), &y, functional::Reduction::Mean)
                .unwrap()
                .backward()
                .unwrap();
            zero.finish().unwrap();
            zero.clip_grad_norm(CLIP).unwrap();
            zero.step().unwrap();
        }
        if save {
            zero.save_state(path).unwrap();
        }
        weights(&net)
    }

    #[test]
    fn resuming_from_saved_slices_continues_the_same_run() {
        let path = temp_path("zero");
        let run = |steps: Range<usize>, resume: bool, save: bool| -> Vec<Vec<f32>> {
            let groups = ProcessGroup::local(2).unwrap();
            thread::scope(|scope| {
                let handles: Vec<_> = groups
                    .into_iter()
                    .map(|group| {
                        let (path, steps) = (&path, steps.clone());
                        scope.spawn(move || {
                            run_resumable(group, ZeroStage::Gradients, path, steps, resume, save)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            })
        };
        let straight = run(0..STEPS, false, false);
        run(0..STEPS / 2, false, true);
        let resumed = run(STEPS / 2..STEPS, true, false);
        for (a, b) in straight.iter().zip(&resumed) {
            close(a, b, 1e-6);
        }
        for rank in 0..2 {
            remove_file(shard_path(&path, rank, 2)).unwrap();
        }
    }

    #[test]
    fn sharded_training_matches_one_rank_with_the_whole_batch() {
        let cpu = Device::cpu();
        let want = single_rank(&cpu);
        let params = want.len();
        for world in [2, 3] {
            let devices = vec![cpu.clone(); world];
            for stage in [ZeroStage::Optimizer, ZeroStage::Gradients] {
                for bucket_bytes in [0, 64, DEFAULT_BUCKET_BYTES] {
                    for run in run_local(world, stage, bucket_bytes, &devices) {
                        close(&run.weights, &want, 1e-4);
                        if bucket_bytes == DEFAULT_BUCKET_BYTES {
                            assert!(run.shard_numel <= params.div_ceil(world) + 2 * world);
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn two_gpu_sharded_training_matches_one_rank_with_the_whole_batch() {
        use crate::device::devices;

        let infos = devices();
        if infos.len() < 2 {
            println!("skipping: fewer than two adapters");
            return;
        }
        let (Ok(a), Ok(b)) = (Device::gpu(infos[0].ordinal), Device::gpu(infos[1].ordinal)) else {
            return;
        };
        let want = single_rank(&Device::cpu());
        let devices = [a, b];
        for stage in [ZeroStage::Optimizer, ZeroStage::Gradients] {
            for run in run_local(2, stage, 64, &devices) {
                close(&run.weights, &want, 1e-3);
            }
        }
    }
}
