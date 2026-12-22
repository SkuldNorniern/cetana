use std::collections::HashMap;
use std::result::Result as StdResult;
use std::sync::{Arc, Mutex, PoisonError};

use numina::DType;

use super::ddp::{pack, wait_all};
use super::group::ProcessGroup;
use super::reduce::ReduceOp;
use super::work::Work;
use super::zero::{Result, clip_across};
use crate::device::Device;
use crate::tensor::{Tensor, TensorResult};
use crate::trace::{TraceError, TraceResult, checkpoint, host_op, recording};
use crate::tree::{self, Tree, TreeResult, join};

struct Leaf {
    dims: Vec<usize>,
    numel: usize,
    dtype: DType,
    device: Device,
    /// The packed vector of leaves of this dtype and device that holds the leaf.
    kind: usize,
    /// Where the leaf starts in that vector.
    offset: usize,
    /// This rank's piece of the leaf: where it starts in the rank's chunk and in the leaf,
    /// and its length, zero when the leaf lies wholly in other ranks' chunks.
    at: usize,
    from: usize,
    len: usize,
}

struct Layout {
    leaves: Vec<Leaf>,
    names: Vec<String>,
    world: usize,
    /// Elements of one rank's chunk of each packed vector.
    chunks: Vec<usize>,
}

/// A tree whose leaves are split across the ranks of a group (fully sharded data
/// parallelism, ZeRO stage 3).
///
/// The leaves of the full tree of one dtype and device are flattened and packed end to
/// end, the packed vector zero padded to a multiple of the world size and cut into one
/// equal chunk per rank; a rank keeps only its own, as one 1-D slice per leaf (empty where
/// the leaf lies wholly in other ranks' chunks). As a [`Tree`] its leaves are these slices,
/// named like the full tree's leaves, so an optimizer trains them like any parameters and
/// `init_with` can choose [`Hyper`](crate::optim::Hyper) by name (not by shape: every slice
/// is 1-D). Gathering a unit is one all-gather per packed vector, and its full leaves are
/// views of the result.
///
/// [`gather`](Self::gather) rebuilds the full tree inside the loss, and its gradient
/// arrives as slice gradients already averaged over the ranks:
///
/// ```ignore
/// let units: Vec<Sharded<TransformerBlock>> = ...;
/// let loss = |units: &Vec<Sharded<TransformerBlock>>, x: &Tensor| -> Result<Tensor, ZeroError> {
///     let mut h = x.clone();
///     for unit in units {
///         h = unit.gather()?.forward(&h)?;
///     }
///     Ok(h.mean_all()?)
/// };
/// let (_, grads) = value_and_grad(loss)(&units, &local_batch)?;
/// sgd.update(&mut state, &mut units, &grads, &lr)?;
/// ```
///
/// A gathered unit's weights stay alive until the backward pass has used them; wrap each
/// unit's forward in [`checkpoint`](crate::trace::checkpoint) to drop them after the
/// forward and gather again during backward.
pub struct Sharded<P> {
    group: ProcessGroup,
    skeleton: P,
    layout: Arc<Layout>,
    slices: Vec<Tensor>,
}

impl<P: Tree> Sharded<P> {
    /// Rank 0's `full` split across `group`; this rank keeps its slice of every leaf.
    pub fn new(group: &ProcessGroup, full: &P) -> Result<Sharded<P>> {
        let mut leaves = tree::leaves(full);
        let world = group.world_size();
        let rank = group.rank();
        if world > 1 && !leaves.is_empty() {
            let works = leaves.iter().map(|t| group.broadcast_async(t, 0)).collect();
            leaves = wait_all(works)?;
        }
        let mut kinds: Vec<(DType, Device, usize)> = Vec::new();
        let mut layout = Vec::with_capacity(leaves.len());
        for leaf in &leaves {
            let (dtype, device) = (leaf.dtype(), leaf.device());
            let kind = match kinds
                .iter()
                .position(|(t, d, _)| *t == dtype && *d == device)
            {
                Some(kind) => kind,
                None => {
                    kinds.push((dtype, device.clone(), 0));
                    kinds.len() - 1
                }
            };
            let numel = leaf.numel();
            let offset = kinds[kind].2;
            kinds[kind].2 += numel;
            layout.push(Leaf {
                dims: leaf.dims().to_vec(),
                numel,
                dtype,
                device,
                kind,
                offset,
                at: 0,
                from: 0,
                len: 0,
            });
        }
        let chunks: Vec<usize> = kinds.iter().map(|k| k.2.div_ceil(world)).collect();
        let mut slices = Vec::with_capacity(leaves.len());
        let mut placeholders = Vec::with_capacity(leaves.len());
        for (leaf, info) in leaves.iter().zip(&mut layout) {
            let chunk = chunks[info.kind];
            let (lo, hi) = (rank * chunk, (rank + 1) * chunk);
            let (first, last) = (info.offset, info.offset + info.numel);
            let (start, end) = (lo.clamp(first, last), hi.clamp(first, last));
            if start < end {
                info.at = start - lo;
                info.from = start - first;
                info.len = end - start;
            }
            let flat = leaf.reshape(&[info.numel])?;
            slices.push(flat.narrow(0, info.from, info.len)?.copy()?);
            placeholders.push(Tensor::zeros(&[0], leaf.dtype(), &Device::cpu())?);
        }
        Ok(Sharded {
            group: group.clone(),
            skeleton: tree::from_leaves(full, placeholders)?,
            layout: Arc::new(Layout {
                leaves: layout,
                names: tree::names(full),
                world,
                chunks,
            }),
            slices,
        })
    }

    /// The full tree, gathered from every rank's slices. Inside a gradient it is one node
    /// whose backward reduce-scatters the full gradients (mean over ranks) into slice
    /// gradients; [`jit`](crate::trace::jit) replays both collectives. Every rank must
    /// gather the same units in the same order.
    pub fn gather(&self) -> Result<P> {
        let indices: Arc<[usize]> = (0..self.slices.len()).collect();
        let full = gather_op(&self.group, &self.layout, indices, &self.slices)?;
        Ok(tree::from_leaves(&self.skeleton, full)?)
    }

    /// The full tree gathered eagerly with no gradient, for evaluation or saving.
    pub fn full(&self) -> Result<P> {
        let indices: Vec<usize> = (0..self.slices.len()).collect();
        let full = gather_slices(&self.group, &self.layout, &indices, &self.slices)?;
        Ok(tree::from_leaves(&self.skeleton, full)?)
    }

    pub fn group(&self) -> &ProcessGroup {
        &self.group
    }

    /// Elements of every slice this rank owns, padding included.
    pub fn slice_numel(&self) -> usize {
        self.slices.iter().map(Tensor::numel).sum()
    }
}

/// The outputs of a unit of a [`Sharded::chain`].
type Outputs<E> = StdResult<Vec<Tensor>, E>;

/// Gathers of [`Sharded::chain`] units started ahead of their turn, and where the chain
/// last ran, which tells the forward pass from the backward one.
pub struct Prefetch {
    depth: usize,
    state: Mutex<Ahead>,
}

#[derive(Default)]
struct Ahead {
    last: usize,
    /// Bumped each time the first unit runs forward; a gather started in an earlier
    /// round holds stale weights.
    round: u64,
    started: HashMap<usize, (u64, Gathering)>,
}

impl Prefetch {
    /// Gather `depth` units ahead of the one running, in whichever direction the chain
    /// runs: later units during the forward pass, earlier ones during the backward pass.
    pub fn new(depth: usize) -> Arc<Prefetch> {
        Arc::new(Prefetch {
            depth,
            state: Mutex::new(Ahead::default()),
        })
    }
}

impl<P: Tree> Sharded<P> {
    /// Run `units` one after another on `inputs`, each through `f` with its full tree.
    ///
    /// Inside a gradient each unit is one rematerialized node: its gathered weights and
    /// everything `f` computes are dropped after the forward pass and gathered and
    /// computed again during the backward pass, so at most a unit and the `prefetch` units
    /// gathering ahead of it are ever whole. Every rank must run the same chain.
    pub fn chain<E: From<TraceError>>(
        units: &[Sharded<P>],
        prefetch: &Arc<Prefetch>,
        inputs: &[Tensor],
        f: impl Fn(&P, &[Tensor]) -> Outputs<E>,
    ) -> Outputs<E> {
        let mut h = inputs.to_vec();
        for at in 0..units.len() {
            let body = |xs: &[Tensor]| -> Outputs<E> {
                let full = units[at].gather_in(units, at, prefetch)?;
                f(&full, xs)
            };
            h = if recording() {
                checkpoint(body)(&h)?
            } else {
                body(&h)?
            };
        }
        Ok(h)
    }

    /// [`gather`](Self::gather) of unit `at` of `units`, starting the gathers of the units
    /// next in line.
    fn gather_in(
        &self,
        units: &[Sharded<P>],
        at: usize,
        prefetch: &Arc<Prefetch>,
    ) -> TraceResult<P> {
        let depth = if self.layout.world > 1 {
            prefetch.depth
        } else {
            0
        };
        let near: Vec<usize> = (1..=depth)
            .flat_map(|by| [at.checked_add(by), at.checked_sub(by)])
            .flatten()
            .filter(|&j| j < units.len())
            .collect();
        let mut inputs = self.slices.clone();
        let mut spans = Vec::with_capacity(near.len());
        for &j in &near {
            spans.push((j, inputs.len(), units[j].slices.len()));
            inputs.extend(units[j].slices.iter().cloned());
        }
        let layouts: HashMap<usize, Arc<Layout>> = near
            .iter()
            .map(|&j| (j, Arc::clone(&units[j].layout)))
            .collect();
        let (group, layout, prefetch) = (
            self.group.clone(),
            Arc::clone(&self.layout),
            Arc::clone(prefetch),
        );
        let own: Arc<[usize]> = (0..self.slices.len()).collect();
        let indices = Arc::clone(&own);
        let forward = move |xs: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let mut ahead = prefetch
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let forward = at > ahead.last || (at == 0 && ahead.last != 1);
            if at == 0 && forward {
                ahead.round += 1;
            }
            ahead.last = at;
            let round = ahead.round;
            for &(j, start, len) in &spans {
                if (j > at) != forward || ahead.started.contains_key(&j) {
                    continue;
                }
                let layout = &layouts[&j];
                let all: Vec<usize> = (0..len).collect();
                let started = start_gather(&group, layout, &all, &xs[start..start + len])?;
                ahead.started.insert(j, (round, started));
            }
            let mine = ahead.started.remove(&at).filter(|(r, _)| *r == round);
            drop(ahead);
            let own = &xs[..indices.len()];
            let gathering = match mine {
                Some((_, started)) => started,
                None => start_gather(&group, &layout, &indices, own)?,
            };
            finish_gather(&layout, &indices, gathering)
        };
        let full = gather_node(&self.group, &self.layout, own, &inputs, forward)?;
        Ok(tree::from_leaves(&self.skeleton, full)?)
    }
}

impl<P: Tree> Tree for Sharded<P> {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.extend(self.slices.iter().cloned());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Sharded<P>> {
        let placeholders = tree::leaves(&self.skeleton);
        Ok(Sharded {
            group: self.group.clone(),
            skeleton: self.skeleton.rebuild(&mut placeholders.into_iter())?,
            layout: Arc::clone(&self.layout),
            slices: self.slices.rebuild(leaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for name in &self.layout.names {
            out.push(if name.is_empty() {
                prefix.to_string()
            } else {
                join(prefix, name)
            });
        }
    }
}

/// `grads`, slice gradients of [`Sharded`] trees, scaled so the norm of the full gradient
/// over all ranks is at most `max_norm`, and that norm before scaling. Padding entries are
/// zero, so they do not count. Every rank must call it with a tree of the same structure.
pub fn clip_grad_norm_across<P: Tree>(
    group: &ProcessGroup,
    grads: &P,
    max_norm: f64,
) -> Result<(P, Tensor)> {
    let (scaled, norm) = clip_across(group, &tree::leaves(grads), max_norm)?;
    Ok((tree::from_leaves(grads, scaled)?, norm))
}

/// Positions into `indices`, grouped by the packed vector their leaves belong to, each
/// group with that vector's index and in packing order. `indices` must name every leaf of
/// each vector it touches, in order.
fn by_kind(layout: &Layout, indices: &[usize]) -> Vec<(usize, Vec<usize>)> {
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for (k, &leaf) in indices.iter().enumerate() {
        let kind = layout.leaves[leaf].kind;
        match groups.iter_mut().find(|(g, _)| *g == kind) {
            Some((_, group)) => group.push(k),
            None => groups.push((kind, vec![k])),
        }
    }
    groups
}

/// An all-gather of some leaves of one tree, started or done.
enum Gathering {
    Done(Vec<Tensor>),
    Started(Vec<Work<Tensor>>),
}

/// Start gathering the full leaves `indices` of `layout` from this rank's `slices` of
/// them: one all-gather per packed vector.
fn start_gather(
    group: &ProcessGroup,
    layout: &Layout,
    indices: &[usize],
    slices: &[Tensor],
) -> TraceResult<Gathering> {
    let packed = by_kind(layout, indices)
        .iter()
        .map(|(kind, members)| {
            let parts: Vec<Tensor> = members
                .iter()
                .filter(|&&k| layout.leaves[indices[k]].len > 0)
                .map(|&k| slices[k].clone())
                .collect();
            if parts.is_empty() {
                let head = &layout.leaves[indices[members[0]]];
                return Tensor::zeros(&[layout.chunks[*kind]], head.dtype, &head.device);
            }
            pack(&parts, layout.chunks[*kind])
        })
        .collect::<TensorResult<Vec<_>>>()?;
    Ok(if layout.world == 1 {
        Gathering::Done(packed)
    } else {
        Gathering::Started(packed.iter().map(|p| group.all_gather_async(p)).collect())
    })
}

/// The full leaves a [`start_gather`] of the same `indices` began, as views of the
/// gathered vectors.
fn finish_gather(
    layout: &Layout,
    indices: &[usize],
    gathering: Gathering,
) -> TraceResult<Vec<Tensor>> {
    let gathered = match gathering {
        Gathering::Done(packed) => packed,
        Gathering::Started(works) => wait_all(works)?,
    };
    let mut out: Vec<Option<Tensor>> = vec![None; indices.len()];
    for ((_, members), flat) in by_kind(layout, indices).iter().zip(&gathered) {
        for &k in members {
            let leaf = &layout.leaves[indices[k]];
            out[k] = Some(
                flat.narrow(0, leaf.offset, leaf.numel)?
                    .reshape(&leaf.dims)?,
            );
        }
    }
    Ok(out.into_iter().flatten().collect())
}

/// The full leaves `indices` of `layout` from this rank's `slices` of them.
fn gather_slices(
    group: &ProcessGroup,
    layout: &Layout,
    indices: &[usize],
    slices: &[Tensor],
) -> TraceResult<Vec<Tensor>> {
    finish_gather(
        layout,
        indices,
        start_gather(group, layout, indices, slices)?,
    )
}

/// This rank's slices of the mean over ranks of the full leaves `fulls`, which are the
/// leaves `indices` of `layout`: one reduce-scatter per packed vector.
fn scatter_fulls(
    group: &ProcessGroup,
    layout: &Layout,
    indices: &[usize],
    fulls: &[Tensor],
) -> TraceResult<Vec<Tensor>> {
    let kinds = by_kind(layout, indices);
    let packed = kinds
        .iter()
        .map(|(kind, members)| {
            let parts: Vec<Tensor> = members.iter().map(|&k| fulls[k].clone()).collect();
            pack(&parts, layout.chunks[*kind] * layout.world)
        })
        .collect::<TensorResult<Vec<_>>>()?;
    let reduced = if layout.world == 1 {
        packed
    } else {
        let works = packed
            .iter()
            .map(|p| group.reduce_scatter_async(p, ReduceOp::Mean))
            .collect();
        wait_all(works)?
    };
    let mut out: Vec<Option<Tensor>> = vec![None; indices.len()];
    for ((_, members), chunk) in kinds.iter().zip(&reduced) {
        for &k in members {
            let leaf = &layout.leaves[indices[k]];
            out[k] = Some(chunk.narrow(0, leaf.at, leaf.len)?);
        }
    }
    Ok(out.into_iter().flatten().collect())
}

fn gather_op(
    group: &ProcessGroup,
    layout: &Arc<Layout>,
    indices: Arc<[usize]>,
    slices: &[Tensor],
) -> TraceResult<Vec<Tensor>> {
    let (group_f, layout_f, indices_f) = (group.clone(), Arc::clone(layout), Arc::clone(&indices));
    let forward = move |xs: &[Tensor]| gather_slices(&group_f, &layout_f, &indices_f, xs);
    gather_node(group, layout, indices, slices, forward)
}

/// A node that gathers the full leaves `indices` of `layout` with `forward` from the
/// first `indices.len()` of `inputs`, this rank's slices of them; the rest of `inputs` get
/// no gradient. Its backward reduce-scatters the full gradients into slice gradients.
fn gather_node(
    group: &ProcessGroup,
    layout: &Arc<Layout>,
    indices: Arc<[usize]>,
    inputs: &[Tensor],
    forward: impl Fn(&[Tensor]) -> TraceResult<Vec<Tensor>> + Send + Sync + 'static,
) -> TraceResult<Vec<Tensor>> {
    let (group_b, layout_b) = (group.clone(), Arc::clone(layout));
    host_op("fsdp_gather", inputs, forward, move |ins, outs, gs| {
        let float: Vec<usize> = (0..indices.len()).filter(|&k| ins[k].is_float()).collect();
        let mut grads = vec![None; ins.len()];
        if float.iter().all(|&k| gs.get(k).is_none_or(Option::is_none)) {
            return Ok(grads);
        }
        let fulls = float
            .iter()
            .map(|&k| match gs.get(k).cloned().flatten() {
                Some(g) => Ok(g),
                None => Ok(Tensor::zeros(
                    outs[k].dims(),
                    outs[k].dtype(),
                    &outs[k].device(),
                )?),
            })
            .collect::<TraceResult<Vec<_>>>()?;
        let sub: Arc<[usize]> = float.iter().map(|&k| indices[k]).collect();
        let sliced = scatter_op(&group_b, &layout_b, sub, &fulls)?;
        for (k, grad) in float.into_iter().zip(sliced) {
            grads[k] = Some(grad);
        }
        Ok(grads)
    })
}

fn scatter_op(
    group: &ProcessGroup,
    layout: &Arc<Layout>,
    indices: Arc<[usize]>,
    fulls: &[Tensor],
) -> TraceResult<Vec<Tensor>> {
    let (group_f, layout_f, indices_f) = (group.clone(), Arc::clone(layout), Arc::clone(&indices));
    let (group_b, layout_b) = (group.clone(), Arc::clone(layout));
    host_op(
        "fsdp_reduce_scatter",
        fulls,
        move |xs| scatter_fulls(&group_f, &layout_f, &indices_f, xs),
        move |ins, outs, gs| {
            if gs.iter().all(Option::is_none) {
                return Ok(vec![None; ins.len()]);
            }
            let slices = outs
                .iter()
                .enumerate()
                .map(|(k, out)| match gs.get(k).cloned().flatten() {
                    Some(g) => Ok(g),
                    None => Ok(Tensor::zeros(out.dims(), out.dtype(), &out.device())?),
                })
                .collect::<TraceResult<Vec<_>>>()?;
            let full = gather_op(&group_b, &layout_b, Arc::clone(&indices), &slices)?;
            let scale = 1.0 / layout_b.world as f64;
            full.iter()
                .map(|g| Ok(Some(g.mul_scalar(scale)?)))
                .collect()
        },
    )
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use std::slice::from_ref;

    use super::super::ddp::tests::{close, on_local_ranks, skew, weights};
    use super::*;
    use crate::nn::functional::{Reduction, mse};
    use crate::nn::{BlockNorm, Module, NnResult, TransformerBlock};
    use crate::optim::{Hyper, Optimizer, Sgd, SgdConfig, clip_grad_norm, lr_tensor};
    use crate::trace::{jit, value_and_grad};

    const BATCH: usize = 6;
    const TIME: usize = 3;
    const EMBD: usize = 8;
    const STEPS: usize = 4;
    const CLIP: f64 = 0.5;

    type Blocks = Vec<TransformerBlock>;
    type Units = Vec<Sharded<TransformerBlock>>;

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

    fn full_loss(blocks: &Blocks, data: &(Tensor, Tensor)) -> NnResult<Tensor> {
        mse(&blocks.forward(&data.0)?, &data.1, Reduction::Mean)
    }

    fn sharded_loss(units: &Units, data: &(Tensor, Tensor)) -> Result<Tensor> {
        let mut h = data.0.clone();
        for unit in units {
            h = unit.gather()?.forward(&h)?;
        }
        Ok(mse(&h, &data.1, Reduction::Mean)?)
    }

    fn single_rank() -> Vec<f32> {
        let cpu = Device::cpu();
        let mut net = blocks(&cpu);
        let sgd = sgd();
        let mut state = sgd.init_with(&net, hyper).unwrap();
        let lr = lr_tensor(0.05).unwrap();
        for step in 0..STEPS {
            let data = batch(step, 0..BATCH, &cpu);
            let (_, grads) = value_and_grad(full_loss)(&net, &data).unwrap();
            let (grads, _) = clip_grad_norm(&grads, CLIP).unwrap();
            sgd.update(&mut state, &mut net, &grads, &lr).unwrap();
        }
        weights(&net)
    }

    /// Train with every unit gathered by [`Sharded::gather`], or run as a
    /// [`Sharded::chain`] prefetching `chain` units ahead.
    fn train_rank(group: ProcessGroup, device: &Device, chain: Option<usize>) -> (Vec<f32>, usize) {
        let net = blocks(device);
        let net = if group.rank() == 0 { net } else { skew(&net) };
        let mut units: Units = net
            .iter()
            .map(|block| Sharded::new(&group, block))
            .collect::<Result<_>>()
            .unwrap();
        let sgd = sgd();
        let mut state = sgd.init_with(&units, hyper).unwrap();
        let lr = lr_tensor(0.05).unwrap();
        let per = BATCH / group.world_size();
        let rows = group.rank() * per..(group.rank() + 1) * per;
        let ahead = Prefetch::new(chain.unwrap_or(0));
        let chained = |units: &Units, data: &(Tensor, Tensor)| -> Result<Tensor> {
            let forward = |block: &TransformerBlock, h: &[Tensor]| -> Result<Vec<Tensor>> {
                Ok(vec![block.forward(&h[0])?])
            };
            let h = Sharded::chain(units, &ahead, from_ref(&data.0), forward)?;
            Ok(mse(&h[0], &data.1, Reduction::Mean)?)
        };
        for step in 0..STEPS {
            let data = batch(step, rows.clone(), device);
            let (_, grads) = match chain {
                Some(_) => value_and_grad(chained)(&units, &data).unwrap(),
                None => value_and_grad(sharded_loss)(&units, &data).unwrap(),
            };
            let (grads, _) = clip_grad_norm_across(&group, &grads, CLIP).unwrap();
            sgd.update(&mut state, &mut units, &grads, &lr).unwrap();
        }
        let full: Blocks = units
            .iter()
            .map(Sharded::full)
            .collect::<Result<_>>()
            .unwrap();
        let numel = units.iter().map(Sharded::slice_numel).sum();
        (weights(&full), numel)
    }

    #[test]
    fn sharded_training_matches_one_rank_with_the_whole_batch() {
        let want = single_rank();
        for world in [2, 3] {
            for chain in [None, Some(0), Some(2)] {
                let cpu = Device::cpu();
                for (got, numel) in on_local_ranks(world, |g| train_rank(g, &cpu, chain)) {
                    close(&got, &want, 1e-4);
                    assert!(numel < want.len().div_ceil(world) + 64 * world);
                }
            }
        }
    }

    #[test]
    fn gradient_through_gather_inside_jit_matches_eager() {
        on_local_ranks(2, |group| {
            let cpu = Device::cpu();
            let units: Units = blocks(&cpu)
                .iter()
                .map(|b| Sharded::new(&group, b).unwrap())
                .collect();
            let step = jit(|(units, data): &(Units, (Tensor, Tensor))| {
                value_and_grad(sharded_loss)(units, data)
            });
            for k in 0..2 {
                let data = batch(k, group.rank() * 3..group.rank() * 3 + 3, &cpu);
                let (want_loss, want) = value_and_grad(sharded_loss)(&units, &data).unwrap();
                let copy = tree::from_leaves(&units, tree::leaves(&units)).unwrap();
                let (got_loss, got) = step.call(&(copy, data)).unwrap();
                close(&weights(&got_loss), &weights(&want_loss), 1e-6);
                close(&weights(&got), &weights(&want), 1e-6);
            }
            assert_eq!(step.compiles(), 1);
        });
    }

    #[test]
    fn slices_are_named_like_the_full_tree() {
        let group = ProcessGroup::solo().unwrap();
        let net = blocks(&Device::cpu());
        let units: Units = net
            .iter()
            .map(|b| Sharded::new(&group, b).unwrap())
            .collect();
        assert_eq!(tree::names(&units), tree::names(&net));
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
        let devices = [a, b];
        let want = single_rank();
        for (got, _) in on_local_ranks(2, |g| {
            let device = devices[g.rank()].clone();
            train_rank(g, &device, Some(2))
        }) {
            close(&got, &want, 1e-3);
        }
    }
}
