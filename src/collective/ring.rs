use numina::DType;

use super::error::Result;
use super::reduce::{ReduceOp, combine_bytes};
use super::tcp::TcpLink;
use super::wire::Kind;

/// Ordered byte stream to the next rank and from the previous one, which the ring
/// collectives run over.
pub(super) trait RingLink {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    /// Queue `data` for the next rank without waiting for it to be received.
    fn send_bytes(&mut self, kind: Kind, dtype: DType, data: &[u8]) -> Result<()>;
    /// Receive `len` bytes from the previous rank, handing them to `f` as `(offset, piece)`.
    fn recv_bytes(
        &mut self,
        kind: Kind,
        dtype: DType,
        len: usize,
        f: &mut dyn FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()>;
    /// Block until everything queued by `send_bytes` was handed over.
    fn flush_sent(&mut self) -> Result<()>;
}

/// Byte range of each rank's chunk.
pub(super) type Bounds<'a> = &'a dyn Fn(usize) -> (usize, usize);

/// Ring reduce-scatter: afterwards chunk `rank` of `buf` holds the reduction of every rank's chunk.
pub(super) fn reduce_scatter(
    link: &mut impl RingLink,
    buf: &mut [u8],
    dtype: DType,
    op: ReduceOp,
    bounds: Bounds<'_>,
) -> Result<()> {
    let world = link.world_size();
    for step in 0..world - 1 {
        let send = (link.rank() + 2 * world - 1 - step) % world;
        let recv = (link.rank() + 2 * world - 2 - step) % world;
        let (start, end) = bounds(send);
        link.send_bytes(Kind::ReduceScatter, dtype, &buf[start..end])?;
        let (start, end) = bounds(recv);
        let target = &mut buf[start..end];
        link.recv_bytes(
            Kind::ReduceScatter,
            dtype,
            end - start,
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
) -> Result<()> {
    let world = link.world_size();
    for step in 0..world - 1 {
        let send = (link.rank() + world - step) % world;
        let recv = (link.rank() + 2 * world - 1 - step) % world;
        let (start, end) = bounds(send);
        link.send_bytes(Kind::AllGather, dtype, &buf[start..end])?;
        let (start, end) = bounds(recv);
        let target = &mut buf[start..end];
        link.recv_bytes(Kind::AllGather, dtype, end - start, &mut |offset, piece| {
            target[offset..offset + piece.len()].copy_from_slice(piece);
            Ok(())
        })?;
    }
    link.flush_sent()
}

/// Pipeline `buf` from `root` around the ring, forwarding piece by piece.
pub(super) fn broadcast(
    link: &mut TcpLink,
    buf: &mut [u8],
    dtype: DType,
    root: usize,
) -> Result<()> {
    if link.rank == root {
        link.send_chunk(Kind::Broadcast, dtype, buf)?;
        return link.flush();
    }
    let forward = link.next != root;
    let len = buf.len();
    let mut offset = 0;
    loop {
        let take = super::wire::PIECE.min(len - offset);
        let piece = link.recv_frame(Kind::Broadcast, dtype, take)?;
        buf[offset..offset + take].copy_from_slice(piece);
        if forward {
            link.send_frame(
                Kind::Broadcast,
                dtype,
                link.frame_from(&buf[offset..offset + take]),
            )?;
        }
        offset += take;
        if offset >= len {
            break;
        }
    }
    link.flush()
}

/// Two token laps around the ring: all arrived, then all released.
pub(super) fn barrier(link: &mut TcpLink) -> Result<()> {
    let dtype = DType::F32;
    if link.rank == 0 {
        link.send_frame(Kind::Barrier, dtype, Vec::new())?;
        link.recv_frame(Kind::Barrier, dtype, 0)?;
        link.send_frame(Kind::Barrier, dtype, Vec::new())?;
        link.recv_frame(Kind::Barrier, dtype, 0)?;
    } else {
        for _ in 0..2 {
            link.recv_frame(Kind::Barrier, dtype, 0)?;
            link.send_frame(Kind::Barrier, dtype, Vec::new())?;
        }
    }
    link.flush()
}
