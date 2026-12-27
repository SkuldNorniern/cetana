use std::collections::HashMap;
use std::result::Result as StdResult;
use std::sync::{Arc, Mutex, PoisonError};

use numina::DType;

use super::bucket::{pack, wait_all};
use super::error::DistributedResult;
use super::group::Group;
use super::reduce::ReduceOp;
use super::work::Work;
use crate::device::Device;
use crate::tensor::{Tensor, TensorResult};
use crate::trace::{TraceError, TraceResult, host_op, recording, remat as traced_remat};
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
    world: usize,
    /// Elements of one rank's chunk of each packed vector.
    chunks: Vec<usize>,
}

/// A part of a model that [`DataParallel`](super::DataParallel) runs as one piece, such as
/// one transformer block.
///
/// Replicated (`Shard::Replicated` and `Shard::Optimizer`), a unit holds the whole tree. With
/// `Shard::Parameters` the leaves of one dtype and device are flattened and packed end to
/// end, the packed vector padded to a multiple of the group size and cut into one chunk per
/// rank; a rank keeps only its own, as one 1-D slice per leaf (empty where the leaf lies
/// wholly in other ranks' chunks), and gathering the unit is one all-gather per packed
/// vector. Either way, as a [`Tree`] its leaves are what the rank holds, named like the
/// whole tree's leaves, so an optimizer trains them like any parameters.
pub struct Unit<P> {
    group: Group,
    skeleton: P,
    layout: Option<Arc<Layout>>,
    names: Arc<[String]>,
    leaves: Vec<Tensor>,
}

impl<P: Tree> Unit<P> {
    /// `full`, already equal on every rank, held whole or sliced across `group`.
    pub(super) fn new(
        group: &Group,
        full: &P,
        leaves: Vec<Tensor>,
        sliced: bool,
    ) -> DistributedResult<Unit<P>> {
        let placeholders = leaves
            .iter()
            .map(|leaf| Tensor::zeros(&[0], leaf.dtype(), &Device::cpu()))
            .collect::<TensorResult<Vec<_>>>()?;
        let skeleton = tree::from_leaves(full, placeholders)?;
        let names: Arc<[String]> = tree::names(full).into();
        if !sliced {
            return Ok(Unit {
                group: group.clone(),
                skeleton,
                layout: None,
                names,
                leaves,
            });
        }
        let (world, rank) = (group.size(), group.rank());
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
        }
        Ok(Unit {
            group: group.clone(),
            skeleton,
            layout: Some(Arc::new(Layout {
                leaves: layout,
                world,
                chunks,
            })),
            names,
            leaves: slices,
        })
    }

    /// The whole tree. Sliced, inside a gradient it is one node whose backward
    /// reduce-scatters the full gradients (mean over ranks) into slice gradients, which
    /// [`jit`](crate::trace::jit) replays. Every rank must gather the same units in the
    /// same order.
    pub fn gather(&self) -> DistributedResult<P> {
        let full = match &self.layout {
            None => self.leaves.clone(),
            Some(layout) => {
                let indices: Arc<[usize]> = (0..self.leaves.len()).collect();
                gather_op(&self.group, layout, indices, &self.leaves)?
            }
        };
        Ok(tree::from_leaves(&self.skeleton, full)?)
    }

    /// The whole tree gathered eagerly with no gradient, for evaluation or saving.
    pub fn full(&self) -> DistributedResult<P> {
        let full = match &self.layout {
            None => self.leaves.clone(),
            Some(layout) => {
                let indices: Vec<usize> = (0..self.leaves.len()).collect();
                gather_slices(&self.group, layout, &indices, &self.leaves)?
            }
        };
        Ok(tree::from_leaves(&self.skeleton, full)?)
    }

    /// Elements this rank holds, padding included.
    pub fn numel(&self) -> usize {
        self.leaves.iter().map(Tensor::numel).sum()
    }
}

impl<P: Tree> Tree for Unit<P> {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.extend(self.leaves.iter().cloned());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Unit<P>> {
        let placeholders = tree::leaves(&self.skeleton);
        Ok(Unit {
            group: self.group.clone(),
            skeleton: self.skeleton.rebuild(&mut placeholders.into_iter())?,
            layout: self.layout.clone(),
            names: Arc::clone(&self.names),
            leaves: self.leaves.rebuild(leaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for name in self.names.iter() {
            out.push(if name.is_empty() {
                prefix.to_string()
            } else {
                join(prefix, name)
            });
        }
    }
}

/// Gathers of chained units started ahead of their turn, and where the chain last ran,
/// which tells the forward pass from the backward one.
pub(super) struct Prefetch {
    depth: usize,
    state: Mutex<Ahead>,
}

#[derive(Default)]
struct Ahead {
    last: usize,
    /// Bumped each time the first unit runs forward; a gather started in an earlier round
    /// holds stale weights.
    round: u64,
    started: HashMap<usize, (u64, Gathering)>,
}

impl Prefetch {
    pub(super) fn new(depth: usize) -> Prefetch {
        Prefetch {
            depth,
            state: Mutex::new(Ahead::default()),
        }
    }
}

type Outputs<E> = StdResult<Vec<Tensor>, E>;

/// Run `units` one after another on `inputs`, each through `f` with its whole tree. Sliced
/// units gather `prefetch` units ahead, in whichever direction the chain runs; with `remat`
/// each unit is one rematerialized node inside a gradient, so its gathered weights and
/// everything `f` computes are dropped after the forward pass and gathered and computed
/// again during the backward pass.
pub(super) fn chain<P: Tree, E: From<TraceError>>(
    units: &[Unit<P>],
    prefetch: &Arc<Prefetch>,
    remat: bool,
    inputs: &[Tensor],
    f: impl Fn(&P, &[Tensor]) -> Outputs<E>,
) -> Outputs<E> {
    let mut h = inputs.to_vec();
    for at in 0..units.len() {
        let body = |xs: &[Tensor]| -> Outputs<E> {
            let full = gather_in(units, at, prefetch)?;
            f(&full, xs)
        };
        h = if remat && recording() && units[at].layout.is_some() {
            traced_remat(body)(&h)?
        } else {
            body(&h)?
        };
    }
    Ok(h)
}

/// The whole tree of unit `at` of `units`, starting the gathers of the units next in line.
fn gather_in<P: Tree>(units: &[Unit<P>], at: usize, prefetch: &Arc<Prefetch>) -> TraceResult<P> {
    let unit = &units[at];
    let Some(layout) = &unit.layout else {
        return Ok(tree::from_leaves(&unit.skeleton, unit.leaves.clone())?);
    };
    let depth = if layout.world > 1 { prefetch.depth } else { 0 };
    let near: Vec<usize> = (1..=depth)
        .flat_map(|by| [at.checked_add(by), at.checked_sub(by)])
        .flatten()
        .filter(|&j| j < units.len() && units[j].layout.is_some())
        .collect();
    let mut inputs = unit.leaves.clone();
    let mut spans = Vec::with_capacity(near.len());
    let mut layouts = HashMap::new();
    for &j in &near {
        spans.push((j, inputs.len(), units[j].leaves.len()));
        inputs.extend(units[j].leaves.iter().cloned());
        if let Some(layout) = &units[j].layout {
            layouts.insert(j, Arc::clone(layout));
        }
    }
    let (group, own_layout, prefetch) =
        (unit.group.clone(), Arc::clone(layout), Arc::clone(prefetch));
    let own: Arc<[usize]> = (0..unit.leaves.len()).collect();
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
            let Some(layout) = layouts.get(&j) else {
                continue;
            };
            let all: Vec<usize> = (0..len).collect();
            let started = start_gather(&group, layout, &all, &xs[start..start + len])?;
            ahead.started.insert(j, (round, started));
        }
        let mine = ahead.started.remove(&at).filter(|(r, _)| *r == round);
        drop(ahead);
        let own = &xs[..indices.len()];
        let gathering = match mine {
            Some((_, started)) => started,
            None => start_gather(&group, &own_layout, &indices, own)?,
        };
        finish_gather(&own_layout, &indices, gathering)
    };
    let full = gather_node(&unit.group, layout, own, &inputs, forward)?;
    Ok(tree::from_leaves(&unit.skeleton, full)?)
}

/// Positions into `indices`, grouped by the packed vector their leaves belong to, each
/// group with that vector's index and in packing order.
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

/// An all-gather of some leaves of one unit, started or done.
enum Gathering {
    Done(Vec<Tensor>),
    Started(Vec<Work<Tensor>>),
}

/// Start gathering the whole leaves `indices` of `layout` from this rank's `slices` of
/// them: one all-gather per packed vector.
fn start_gather(
    group: &Group,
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
        Gathering::Started(packed.iter().map(|p| group.all_gather(p)).collect())
    })
}

/// The whole leaves a [`start_gather`] of the same `indices` began, as views of the
/// gathered vectors.
fn finish_gather(
    layout: &Layout,
    indices: &[usize],
    gathering: Gathering,
) -> TraceResult<Vec<Tensor>> {
    let gathered = match gathering {
        Gathering::Done(packed) => packed,
        Gathering::Started(works) => wait_all(works).map_err(|e| e.in_trace("fsdp_gather"))?,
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

fn gather_slices(
    group: &Group,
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

/// This rank's slices of the mean over ranks of the whole leaves `fulls`, which are the
/// leaves `indices` of `layout`: one reduce-scatter per packed vector.
fn scatter_fulls(
    group: &Group,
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
            .map(|p| group.reduce_scatter(p, ReduceOp::Mean))
            .collect();
        wait_all(works).map_err(|e| e.in_trace("fsdp_reduce_scatter"))?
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
    group: &Group,
    layout: &Arc<Layout>,
    indices: Arc<[usize]>,
    slices: &[Tensor],
) -> TraceResult<Vec<Tensor>> {
    let (group_f, layout_f, indices_f) = (group.clone(), Arc::clone(layout), Arc::clone(&indices));
    let forward = move |xs: &[Tensor]| gather_slices(&group_f, &layout_f, &indices_f, xs);
    gather_node(group, layout, indices, slices, forward)
}

/// A node that gathers the whole leaves `indices` of `layout` with `forward` from the
/// first `indices.len()` of `inputs`, this rank's slices of them; the rest of `inputs` get
/// no gradient. Its backward reduce-scatters the whole gradients into slice gradients.
fn gather_node(
    group: &Group,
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
    group: &Group,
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
