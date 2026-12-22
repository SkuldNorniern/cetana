use numina::DType;

use super::error::CollectiveResult;
use super::lanes::Staging;
use super::reduce::{ReduceOp, combine_bytes};
use super::wire::Kind;

/// Ordered byte stream to the next rank and from the previous one, which the ring
/// collectives run over.
pub(super) trait RingLink {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    /// Queue `data` for the next rank without waiting for it to be received.
    fn send_bytes(&mut self, kind: Kind, dtype: DType, data: &[u8]) -> CollectiveResult<()>;
    /// Receive `len` bytes from the previous rank, handing them to `f` as `(offset, piece)`.
    fn recv_bytes(
        &mut self,
        kind: Kind,
        dtype: DType,
        len: usize,
        f: &mut dyn FnMut(usize, &[u8]) -> CollectiveResult<()>,
    ) -> CollectiveResult<()>;
    /// Block until everything queued by `send_bytes` was handed over.
    fn flush_sent(&mut self) -> CollectiveResult<()>;
    /// Send `data` to the next rank while receiving `len` bytes from the previous one,
    /// handing them to `f` as in [`recv_bytes`](Self::recv_bytes).
    fn exchange(
        &mut self,
        kind: Kind,
        dtype: DType,
        data: &[u8],
        len: usize,
        f: &mut dyn FnMut(usize, &[u8]) -> CollectiveResult<()>,
    ) -> CollectiveResult<()> {
        self.send_bytes(kind, dtype, data)?;
        self.recv_bytes(kind, dtype, len, f)
    }

    /// Receive `buf.len()` bytes into `buf`, also passing them on to the next rank when
    /// `forward` is set.
    fn relay_bytes(
        &mut self,
        kind: Kind,
        dtype: DType,
        buf: &mut [u8],
        forward: bool,
    ) -> CollectiveResult<()> {
        self.recv_bytes(kind, dtype, buf.len(), &mut |offset, piece| {
            buf[offset..offset + piece.len()].copy_from_slice(piece);
            Ok(())
        })?;
        if forward {
            self.send_bytes(kind, dtype, buf)?;
        }
        Ok(())
    }
}

/// A network link that keeps host staging buffers between collectives.
pub(super) trait StagedLink: RingLink {
    fn staging(&mut self) -> &mut Staging;
}

/// Byte range of each rank's chunk.
pub(super) type Bounds<'a> = &'a dyn Fn(usize) -> (usize, usize);

/// The chunk at `send` to read and the disjoint chunk at `recv` to write.
fn split(buf: &mut [u8], send: (usize, usize), recv: (usize, usize)) -> (&[u8], &mut [u8]) {
    if send.1 <= recv.0 {
        let (head, tail) = buf.split_at_mut(recv.0);
        (&head[send.0..send.1], &mut tail[..recv.1 - recv.0])
    } else {
        let (head, tail) = buf.split_at_mut(send.0);
        (&tail[..send.1 - send.0], &mut head[recv.0..recv.1])
    }
}

/// Ring reduce-scatter: afterwards chunk `rank` of `buf` holds the reduction of every rank's chunk.
pub(super) fn reduce_scatter(
    link: &mut impl RingLink,
    buf: &mut [u8],
    dtype: DType,
    op: ReduceOp,
    bounds: Bounds<'_>,
) -> CollectiveResult<()> {
    let world = link.world_size();
    for step in 0..world - 1 {
        let send = (link.rank() + 2 * world - 1 - step) % world;
        let recv = (link.rank() + 2 * world - 2 - step) % world;
        let (data, target) = split(buf, bounds(send), bounds(recv));
        link.exchange(
            Kind::ReduceScatter,
            dtype,
            data,
            target.len(),
            &mut |offset, piece| {
                combine_bytes(&mut target[offset..offset + piece.len()], piece, dtype, op)
            },
        )?;
    }
    link.flush_sent()
}

/// Ring all-gather: every rank starts owning chunk `rank` and ends with all chunks.
pub(super) fn all_gather(
    link: &mut impl RingLink,
    buf: &mut [u8],
    dtype: DType,
    bounds: Bounds<'_>,
) -> CollectiveResult<()> {
    let world = link.world_size();
    for step in 0..world - 1 {
        let send = (link.rank() + world - step) % world;
        let recv = (link.rank() + 2 * world - 1 - step) % world;
        let (data, target) = split(buf, bounds(send), bounds(recv));
        let len = target.len();
        link.exchange(Kind::AllGather, dtype, data, len, &mut |offset, piece| {
            target[offset..offset + piece.len()].copy_from_slice(piece);
            Ok(())
        })?;
    }
    link.flush_sent()
}

/// Pipeline `buf` from `root` around the ring, forwarding piece by piece.
pub(super) fn broadcast(
    link: &mut impl RingLink,
    buf: &mut [u8],
    dtype: DType,
    root: usize,
) -> CollectiveResult<()> {
    if link.rank() == root {
        link.send_bytes(Kind::Broadcast, dtype, buf)?;
    } else {
        let forward = (link.rank() + 1) % link.world_size() != root;
        link.relay_bytes(Kind::Broadcast, dtype, buf, forward)?;
    }
    link.flush_sent()
}

/// Two token laps around the ring: all arrived, then all released.
pub(super) fn barrier(link: &mut impl RingLink) -> CollectiveResult<()> {
    let dtype = DType::F32;
    if link.rank() == 0 {
        for _ in 0..2 {
            link.send_bytes(Kind::Barrier, dtype, &[])?;
            link.recv_bytes(Kind::Barrier, dtype, 0, &mut |_, _| Ok(()))?;
        }
    } else {
        for _ in 0..2 {
            link.recv_bytes(Kind::Barrier, dtype, 0, &mut |_, _| Ok(()))?;
            link.send_bytes(Kind::Barrier, dtype, &[])?;
        }
    }
    link.flush_sent()
}
