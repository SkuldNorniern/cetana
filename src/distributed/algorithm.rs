use numina::DType;

use super::comm::Comm;
use super::error::DistributedResult;
use super::reduce::{ReduceOp, chunk_bounds, combine_bytes, scale_mean_f32};
use super::wire::Op;

/// Ranks in ring order, as global ranks, and this rank's position among them.
#[derive(Clone, Copy)]
pub(super) struct Ring<'a> {
    pub(super) ranks: &'a [usize],
    pub(super) at: usize,
}

impl Ring<'_> {
    fn size(&self) -> usize {
        self.ranks.len()
    }

    fn next(&self) -> usize {
        self.ranks[(self.at + 1) % self.size()]
    }

    fn prev(&self) -> usize {
        self.ranks[(self.at + self.size() - 1) % self.size()]
    }
}

/// Byte range of each position's chunk.
pub(super) type Bounds<'a> = &'a dyn Fn(usize) -> (usize, usize);

/// Ring reduce-scatter: afterwards chunk `at` of `buf` holds the reduction of every rank's.
pub(super) fn reduce_scatter(
    comm: &mut Comm,
    ring: Ring<'_>,
    buf: &mut [u8],
    dtype: DType,
    op: ReduceOp,
    bounds: Bounds<'_>,
) -> DistributedResult<()> {
    let n = ring.size();
    for step in 0..n.saturating_sub(1) {
        let send = bounds((ring.at + 2 * n - 1 - step) % n);
        let recv = bounds((ring.at + 2 * n - 2 - step) % n);
        comm.send(ring.next(), Op::ReduceScatter, &buf[send.0..send.1])?;
        let target = &mut buf[recv.0..recv.1];
        comm.recv(
            ring.prev(),
            Op::ReduceScatter,
            target.len(),
            &mut |at, piece| combine_bytes(&mut target[at..at + piece.len()], piece, dtype, op),
        )?;
    }
    comm.flush()
}

/// Ring all-gather: every rank starts owning chunk `at` and ends with all of them.
pub(super) fn all_gather(
    comm: &mut Comm,
    ring: Ring<'_>,
    buf: &mut [u8],
    bounds: Bounds<'_>,
) -> DistributedResult<()> {
    let n = ring.size();
    for step in 0..n.saturating_sub(1) {
        let send = bounds((ring.at + n - step) % n);
        let recv = bounds((ring.at + 2 * n - 1 - step) % n);
        comm.send(ring.next(), Op::AllGather, &buf[send.0..send.1])?;
        comm.recv_into(ring.prev(), Op::AllGather, &mut buf[recv.0..recv.1])?;
    }
    comm.flush()
}

/// Reduce `buf` of element width `es` in place over `ring`; `Mean` divides by `divisor`
/// once the sum is complete.
pub(super) fn all_reduce(
    comm: &mut Comm,
    ring: Ring<'_>,
    buf: &mut [u8],
    dtype: DType,
    op: ReduceOp,
    es: usize,
    divisor: Option<usize>,
) -> DistributedResult<()> {
    let n = buf.len() / es;
    let parts = ring.size();
    let bounds = |i: usize| {
        let (a, b) = chunk_bounds(n, parts, i);
        (a * es, b * es)
    };
    reduce_scatter(comm, ring, buf, dtype, op, &bounds)?;
    if let Some(divisor) = divisor {
        let (a, b) = bounds(ring.at);
        scale_mean_f32(&mut buf[a..b], divisor);
    }
    all_gather(comm, ring, buf, &bounds)
}

/// All-reduce across hosts: reduce-scatter among the ranks of this host, all-reduce each
/// rank's share with the ranks of the same local index on the other hosts, then all-gather
/// on this host. Every rank drives its own share of the network.
#[allow(clippy::too_many_arguments)]
pub(super) fn hierarchical_all_reduce(
    comm: &mut Comm,
    local: Ring<'_>,
    cross: Ring<'_>,
    buf: &mut [u8],
    dtype: DType,
    op: ReduceOp,
    es: usize,
    divisor: Option<usize>,
) -> DistributedResult<()> {
    let n = buf.len() / es;
    let parts = local.size();
    let bounds = |i: usize| {
        let (a, b) = chunk_bounds(n, parts, i);
        (a * es, b * es)
    };
    reduce_scatter(comm, local, buf, dtype, op, &bounds)?;
    let (a, b) = bounds(local.at);
    all_reduce(comm, cross, &mut buf[a..b], dtype, op, es, divisor)?;
    all_gather(comm, local, buf, &bounds)
}

/// Pipeline `buf` from position `root` around the ring.
pub(super) fn broadcast(
    comm: &mut Comm,
    ring: Ring<'_>,
    buf: &mut [u8],
    root: usize,
) -> DistributedResult<()> {
    if ring.at != root {
        comm.recv_into(ring.prev(), Op::Broadcast, buf)?;
    }
    if (ring.at + 1) % ring.size() != root {
        comm.send(ring.next(), Op::Broadcast, buf)?;
    }
    comm.flush()
}

/// Two token laps around the ring: all arrived, then all released.
pub(super) fn barrier(comm: &mut Comm, ring: Ring<'_>) -> DistributedResult<()> {
    for _ in 0..2 {
        if ring.at == 0 {
            comm.send(ring.next(), Op::Barrier, &[])?;
            comm.recv_into(ring.prev(), Op::Barrier, &mut [])?;
        } else {
            comm.recv_into(ring.prev(), Op::Barrier, &mut [])?;
            comm.send(ring.next(), Op::Barrier, &[])?;
        }
    }
    comm.flush()
}
