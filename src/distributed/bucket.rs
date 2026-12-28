use std::slice::from_ref;

use super::error::CollectiveResult;
use super::group::Group;
use super::reduce::ReduceOp;
use super::work::Work;
use crate::device::Device;
use crate::optim::{CLIP_EPS, OptimResult, clip_scale, joint_sum_of_squares, scale_all};
use crate::tensor::{Tensor, TensorResult};
use crate::trace::{TraceResult, host_op};

pub(super) fn no_grads(
    ins: &[Tensor],
    _: &[Tensor],
    _: &[Option<Tensor>],
) -> TraceResult<Vec<Option<Tensor>>> {
    Ok(vec![None; ins.len()])
}

/// Wait for every one of `works`, failing with the first error once all are done.
pub(super) fn wait_all(works: Vec<Work<Tensor>>) -> CollectiveResult<Vec<Tensor>> {
    let mut out = Vec::with_capacity(works.len());
    let mut first_error = None;
    for work in works {
        match work.finish() {
            Ok(tensor) => out.push(tensor),
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(out),
    }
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
            let piece = flat.narrow(at, part.numel(), 0)?.reshape(part.dims())?;
            at += part.numel();
            Ok(piece)
        })
        .collect()
}

/// The mean over ranks of `xs`, packed into buckets of `sizes` leaves, every bucket's
/// all-reduce started before the first is waited on.
pub(super) fn all_reduce_buckets(
    group: &Group,
    sizes: &[usize],
    xs: &[Tensor],
) -> CollectiveResult<Vec<Tensor>> {
    let mut works = Vec::with_capacity(sizes.len());
    let mut at = 0;
    for &size in sizes {
        let parts = &xs[at..at + size];
        let numel = parts.iter().map(Tensor::numel).sum();
        works.push(group.all_reduce(&pack(parts, numel)?, ReduceOp::Mean));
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

/// `x` reduced with `op` over the group, as a node with no gradient.
pub(super) fn all_reduce_one(group: &Group, x: &Tensor, op: ReduceOp) -> TraceResult<Tensor> {
    if group.size() == 1 {
        return Ok(x.clone());
    }
    let group = group.clone();
    let mut out = host_op(
        "all_reduce",
        from_ref(x),
        move |xs| {
            let out = group.all_reduce(&xs[0], op).finish();
            Ok(vec![out.map_err(|e| e.in_trace("all_reduce"))?])
        },
        no_grads,
    )?;
    Ok(out.pop().unwrap_or_else(|| x.clone()))
}

/// `tensors`, each a slice of a larger whole spread over the group, scaled so the norm of
/// the whole is at most `max_norm`, and that norm before scaling as one `f32` on the first
/// tensor's device. Only float tensors count and are scaled. Nothing is read back to the
/// host.
pub(super) fn clip_across(
    group: &Group,
    tensors: &[Tensor],
    max_norm: f64,
) -> OptimResult<(Vec<Tensor>, Tensor)> {
    let device = tensors
        .first()
        .map(Tensor::device)
        .unwrap_or_else(Device::cpu);
    let float: Vec<usize> = (0..tensors.len())
        .filter(|&i| tensors[i].is_float())
        .collect();
    let floats: Vec<Tensor> = float.iter().map(|&i| tensors[i].clone()).collect();
    let total = joint_sum_of_squares(&floats, &device)?;
    let total = all_reduce_one(group, &total, ReduceOp::Sum)?;
    let (norm, scale) = clip_scale(&total, max_norm, CLIP_EPS)?;
    let mut scaled = tensors.to_vec();
    for (i, t) in float.into_iter().zip(scale_all(&floats, &scale)?) {
        scaled[i] = t;
    }
    Ok((scaled, norm))
}
