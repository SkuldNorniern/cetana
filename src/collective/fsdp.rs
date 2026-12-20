use std::sync::{Arc, Mutex, PoisonError};

use super::group::ProcessGroup;
use super::reduce::ReduceOp;
use super::zero::{Result, ZeroError, clip_sharded, pack};
use crate::autodiff::{AutodiffError, BackwardFn, Var, is_grad_enabled, with_no_grad};
use crate::nn::NnResult;
use crate::optim::{OptimResult, Optimizer, ParamGroup};
use crate::tensor::Tensor;

/// Forward computation of one [`FsdpUnit`]: the module's own forward, closed over the
/// module and whatever constant inputs it needs.
pub type UnitFn = Arc<dyn Fn(&[Var]) -> NnResult<Var> + Send + Sync>;

struct Slice {
    param: usize,
    numel: usize,
    dims: Vec<usize>,
}

struct Bucket {
    slices: Vec<Slice>,
    padded: usize,
    shard: Var,
    empty: Tensor,
}

/// The parameters of one module that are gathered together, used, and freed together.
pub struct FsdpUnit {
    group: ProcessGroup,
    params: Vec<Var>,
    buckets: Vec<Bucket>,
    failure: Mutex<Option<ZeroError>>,
}

impl FsdpUnit {
    /// Rebuild the full parameters from every rank's slices.
    fn gather(&self) -> Result<()> {
        let pending: Vec<_> = self
            .buckets
            .iter()
            .map(|bucket| self.group.all_gather_async(&bucket.shard.value()))
            .collect();
        for (bucket, work) in self.buckets.iter().zip(pending) {
            let flat = work.wait()?;
            let mut at = 0;
            for slice in &bucket.slices {
                let value = flat.narrow(0, at, slice.numel)?.reshape(&slice.dims)?;
                at += slice.numel;
                self.params[slice.param].replace_value(value)?;
            }
        }
        Ok(())
    }

    /// Drop the full parameters and their gradients, keeping only the slices.
    fn release(&self) -> Result<()> {
        for bucket in &self.buckets {
            for slice in &bucket.slices {
                let param = &self.params[slice.param];
                param.replace_value(bucket.empty.clone())?;
                param.zero_grad();
            }
        }
        Ok(())
    }

    /// Run `f` on `inputs` with the unit's parameters gathered, free them again, and return
    /// the output as a node whose backward gathers them once more, recomputes `f` with
    /// recording on, and reduce-scatters the parameter gradients into the slices' gradients.
    /// Nothing `f` computed is kept between the two passes, only `inputs`.
    ///
    /// Every rank must run the same units in the same order.
    pub fn run(self: &Arc<Self>, inputs: &[Var], f: UnitFn) -> Result<Var> {
        self.gather()?;
        let out = with_no_grad(|| f(inputs));
        self.release()?;
        let out = out?;
        let shards: Vec<Var> = self.buckets.iter().map(|b| b.shard.clone()).collect();
        let mut nodes: Vec<&Var> = inputs.iter().collect();
        nodes.extend(&shards);
        if !is_grad_enabled() {
            return Ok(Var::new(out.value()));
        }
        let unit = Arc::clone(self);
        let values: Vec<(Tensor, bool)> = inputs
            .iter()
            .map(|input| (input.value(), input.requires_grad()))
            .collect();
        let backward: BackwardFn = Arc::new(move |grad| {
            unit.backward(&values, &f, grad).map_err(|error| {
                *unit.failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
                AutodiffError::CustomBackward
            })
        });
        Ok(Var::custom(&nodes, out.value(), backward))
    }

    fn backward(
        &self,
        values: &[(Tensor, bool)],
        f: &UnitFn,
        grad: &Tensor,
    ) -> Result<Vec<Option<Tensor>>> {
        self.gather()?;
        let xs: Vec<Var> = values
            .iter()
            .map(|(value, needs)| Var::leaf(value.clone(), *needs))
            .collect();
        for param in &self.params {
            param.zero_grad();
        }
        f(&xs)?.backward_with(grad.clone())?;
        let world = self.group.world_size();
        let mut pending = Vec::with_capacity(self.buckets.len());
        for bucket in &self.buckets {
            let mut parts = Vec::with_capacity(bucket.slices.len());
            for slice in &bucket.slices {
                let param = &self.params[slice.param];
                let part = match param.grad() {
                    Some(grad) => grad,
                    None => Tensor::zeros(&slice.dims, param.dtype(), &param.device())?,
                };
                parts.push(part.reshape(&[slice.numel])?);
            }
            let (flat, _) = pack(&parts, world)?;
            pending.push(self.group.reduce_scatter_async(&flat, ReduceOp::Mean));
        }
        self.release()?;
        let mut grads: Vec<Option<Tensor>> = xs.iter().map(Var::grad).collect();
        for work in pending {
            grads.push(Some(work.wait()?));
        }
        Ok(grads)
    }
}

/// Fully sharded data parallelism: parameters live only as one slice per rank, and the
/// forward and backward of each [`FsdpUnit`] gather the unit's full parameters just
/// before they are needed and free them right after, so a rank holds the full parameters
/// of one unit at a time instead of the whole model.
///
/// Slices, their gradients and the inner optimizer's state are `1 / world_size` of the
/// model. The wrapped modules keep their own parameter [`Var`]s, which hold an empty tensor
/// between uses, so run the model through [`FsdpUnit::run`] for every parameter and call
/// [`gather_all`](Self::gather_all) before reading the parameters directly, for example to save
/// a checkpoint.
///
/// Per step on every rank: forward through the units, [`backward`](Self::backward) on the
/// loss, optionally [`clip_grad_norm`](Self::clip_grad_norm), [`step`](Self::step).
pub struct Fsdp<O> {
    group: ProcessGroup,
    units: Vec<Arc<FsdpUnit>>,
    optimizer: O,
}

impl<O: Optimizer> Fsdp<O> {
    /// Broadcast the parameters of every unit from rank 0, keep this rank's slice of each
    /// and free the rest. A unit is a list of [`ParamGroup`]s; its parameters are cut into
    /// one slice per group, which the inner optimizer built by `make` sees as one
    /// [`ParamGroup`] with that group's hyperparameters. Parameters that do not require
    /// grad are left out.
    pub fn new(
        group: &ProcessGroup,
        units: Vec<Vec<ParamGroup>>,
        make: impl FnOnce(Vec<ParamGroup>) -> OptimResult<O>,
    ) -> Result<Self> {
        let world = group.world_size();
        let mut inner = Vec::new();
        let mut built = Vec::with_capacity(units.len());
        for spec in units {
            let mut params = Vec::new();
            let mut buckets = Vec::new();
            let mut sets = Vec::new();
            for each in &spec {
                let vars: Vec<Var> = each
                    .params
                    .iter()
                    .filter(|v| v.requires_grad())
                    .cloned()
                    .collect();
                sets.push(params.len()..params.len() + vars.len());
                params.extend(vars);
            }
            let pending: Vec<_> = params
                .iter()
                .map(|var| group.broadcast_async(&var.value(), 0))
                .collect();
            for (var, work) in params.iter().zip(pending) {
                var.set_value(work.wait()?)?;
            }
            for (each, range) in spec.iter().zip(sets) {
                if range.is_empty() {
                    continue;
                }
                let slices: Vec<Slice> = range
                    .clone()
                    .map(|param| Slice {
                        param,
                        numel: params[param].value().numel(),
                        dims: params[param].dims(),
                    })
                    .collect();
                let parts = slices
                    .iter()
                    .map(|s| Ok(params[s.param].value().reshape(&[s.numel])?))
                    .collect::<Result<Vec<_>>>()?;
                let (flat, padded) = pack(&parts, world)?;
                let len = padded / world;
                let own = flat.narrow(0, group.rank() * len, len)?.copy()?;
                let first = &params[range.start];
                let shard = Var::parameter(own);
                inner.push(ParamGroup {
                    params: vec![shard.clone()],
                    ..each.clone()
                });
                buckets.push(Bucket {
                    slices,
                    padded,
                    shard,
                    empty: Tensor::zeros(&[0], first.dtype(), &first.device())?,
                });
            }
            let unit = FsdpUnit {
                group: group.clone(),
                params,
                buckets,
                failure: Mutex::new(None),
            };
            unit.release()?;
            built.push(Arc::new(unit));
        }
        Ok(Self {
            group: group.clone(),
            units: built,
            optimizer: make(inner)?,
        })
    }

    /// Unit `index`, in the order given to [`new`](Self::new).
    pub fn unit(&self, index: usize) -> &Arc<FsdpUnit> {
        &self.units[index]
    }

    /// Backpropagate from `loss`, which was computed through the units' `run`.
    pub fn backward(&self, loss: &Var) -> Result<()> {
        let result = loss.backward();
        for unit in &self.units {
            if let Some(error) = unit
                .failure
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                return Err(error);
            }
        }
        Ok(result?)
    }

    fn shard_vars(&self) -> Vec<Var> {
        self.units
            .iter()
            .flat_map(|u| u.buckets.iter().map(|b| b.shard.clone()))
            .collect()
    }

    /// Scale the slices of the gradients so their norm over all ranks is at most
    /// `max_norm`; returns the norm before scaling.
    pub fn clip_grad_norm(&self, max_norm: f64) -> Result<Tensor> {
        clip_sharded(&self.group, &self.shard_vars(), max_norm)
    }

    /// Update this rank's slices with the inner optimizer.
    pub fn step(&mut self) -> Result<()> {
        Ok(self.optimizer.step()?)
    }

    /// Drop the gradients of every slice.
    pub fn zero_grad(&self) {
        for shard in self.shard_vars() {
            shard.zero_grad();
        }
    }

    /// Materialize the full parameters of every unit and keep them, for saving or
    /// running the model outside the units. [`release_all`](Self::release_all) frees them.
    pub fn gather_all(&self) -> Result<()> {
        self.units.iter().try_for_each(|unit| unit.gather())
    }

    pub fn release_all(&self) -> Result<()> {
        self.units.iter().try_for_each(|unit| unit.release())
    }

    pub fn optimizer(&self) -> &O {
        &self.optimizer
    }

    pub fn optimizer_mut(&mut self) -> &mut O {
        &mut self.optimizer
    }

    /// Elements of every slice this rank owns, padding included.
    pub fn shard_numel(&self) -> usize {
        self.units
            .iter()
            .flat_map(|u| &u.buckets)
            .map(|b| b.padded / self.group.world_size())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use numina::DType;

    use super::super::zero::tests::{
        BATCH, CLIP, STEPS, adam, batch, close, param_groups, single_rank,
    };
    use super::*;
    use crate::autodiff::functional;
    use crate::device::Device;
    use crate::nn::{Linear, Module};
    use crate::optim::AdamW;

    struct Net {
        first: Arc<Linear>,
        second: Arc<Linear>,
    }

    impl Net {
        fn new(device: &Device) -> Net {
            let cpu = Device::cpu();
            let mut first = Linear::new(3, 5, true, 11, DType::F32, &cpu).unwrap();
            let mut second = Linear::new(5, 2, true, 12, DType::F32, &cpu).unwrap();
            first.to(device).unwrap();
            second.to(device).unwrap();
            Net {
                first: Arc::new(first),
                second: Arc::new(second),
            }
        }

        fn weights(&self) -> Vec<f32> {
            [&self.first, &self.second]
                .iter()
                .flat_map(|layer| layer.parameters())
                .flat_map(|(_, var)| var.value().to_vec::<f32>().unwrap())
                .collect()
        }
    }

    fn groups_of(layer: &Linear) -> Vec<ParamGroup> {
        let (matrices, vectors): (Vec<_>, Vec<_>) = layer
            .parameter_vars()
            .into_iter()
            .partition(|var| var.dims().len() >= 2);
        let template = param_groups_template();
        vec![
            ParamGroup {
                params: matrices,
                ..template[0].clone()
            },
            ParamGroup {
                params: vectors,
                ..template[1].clone()
            },
        ]
    }

    fn param_groups_template() -> Vec<ParamGroup> {
        let net = super::super::zero::tests::model(&Device::cpu());
        param_groups(&net)
    }

    fn train_rank(group: ProcessGroup, device: &Device) -> (Vec<f32>, usize, usize) {
        let net = Net::new(device);
        if group.rank() != 0 {
            for layer in [&net.first, &net.second] {
                for (_, var) in layer.parameters() {
                    var.set_value(var.value().add_scalar(0.5).unwrap()).unwrap();
                }
            }
        }
        let mut fsdp = Fsdp::new(
            &group,
            vec![groups_of(&net.first), groups_of(&net.second)],
            |groups| AdamW::with_groups(groups, adam()),
        )
        .unwrap();
        let first = Arc::clone(&net.first);
        let second = Arc::clone(&net.second);
        let up: UnitFn = Arc::new(move |xs| Ok(first.forward(&xs[0])?.tanh()?));
        let down: UnitFn = Arc::new(move |xs| second.forward(&xs[0]));
        let per = BATCH / group.world_size();
        let rows = group.rank() * per..(group.rank() + 1) * per;
        for step in 0..STEPS {
            let (x, y) = batch(step, rows.clone(), device);
            fsdp.zero_grad();
            let hidden = fsdp.unit(0).run(&[x], up.clone()).unwrap();
            let out = fsdp.unit(1).run(&[hidden], down.clone()).unwrap();
            let loss = functional::mse(&out, &y).unwrap();
            fsdp.backward(&loss).unwrap();
            fsdp.clip_grad_norm(CLIP).unwrap();
            fsdp.step().unwrap();
        }
        let resting = net.first.parameter_vars()[0].value().numel();
        let shard = fsdp.shard_numel();
        fsdp.gather_all().unwrap();
        (net.weights(), resting, shard)
    }

    fn run_local(world: usize, devices: &[Device]) -> Vec<(Vec<f32>, usize, usize)> {
        let groups = ProcessGroup::local(world).unwrap();
        thread::scope(|scope| {
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| {
                    let device = &devices[group.rank()];
                    scope.spawn(move || train_rank(group, device))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    #[test]
    fn fsdp_training_matches_one_rank_with_the_whole_batch() {
        let cpu = Device::cpu();
        let want = single_rank(&cpu);
        for world in [2, 3] {
            let devices = vec![cpu.clone(); world];
            for (weights, resting, shard) in run_local(world, &devices) {
                close(&weights, &want, 1e-4);
                assert_eq!(resting, 0, "parameters are freed between uses");
                assert!(shard <= want.len().div_ceil(world) + 4 * world);
            }
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn two_gpu_fsdp_training_matches_one_rank_with_the_whole_batch() {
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
        for (weights, resting, _) in run_local(2, &[a, b]) {
            close(&weights, &want, 1e-3);
            assert_eq!(resting, 0);
        }
    }
}
