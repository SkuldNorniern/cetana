use std::iter::once;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::Duration;

use numina::DType;

use super::error::{CollectiveError, CollectiveResult};
use super::lanes::Staging;
use super::reduce::{ReduceOp, check_reduce, chunk_bounds, wire_dtype};
use super::ring::{RingLink, StagedLink};
use super::wire::{Kind, PIECE};
use crate::device::Device;
#[cfg(feature = "gpu")]
use crate::device::copy_lane_enabled;
use crate::tensor::Tensor;

/// One rank's ring links inside a single process. Tensors travel by handle; moving
/// one to another device uses a direct peer copy when the backend has one and is
/// otherwise staged through host memory.
pub(super) struct LocalLink {
    pub(super) rank: usize,
    pub(super) world_size: usize,
    to_next: Sender<Tensor>,
    from_prev: Receiver<Tensor>,
    bytes_to_next: Sender<Vec<u8>>,
    bytes_from_prev: Receiver<Vec<u8>>,
    spent_to_prev: Sender<Vec<u8>>,
    spent_from_next: Receiver<Vec<u8>>,
    to_peer: Vec<Sender<Tensor>>,
    from_peer: Vec<Receiver<Tensor>>,
    staging: Staging,
    timeout: Duration,
}

pub(super) fn ring(world_size: usize, timeout: Duration) -> Vec<LocalLink> {
    let (senders, receivers): (Vec<_>, Vec<_>) = (0..world_size).map(|_| channel()).unzip();
    let (byte_senders, byte_receivers): (Vec<_>, Vec<_>) =
        (0..world_size).map(|_| channel()).unzip();
    let (spent_senders, spent_receivers): (Vec<_>, Vec<_>) =
        (0..world_size).map(|_| channel()).unzip();
    let mut spent_receivers: Vec<_> = spent_receivers.into_iter().map(Some).collect();
    let mut peer_senders: Vec<Vec<Sender<Tensor>>> = (0..world_size).map(|_| Vec::new()).collect();
    let mut peer_receivers: Vec<Vec<Receiver<Tensor>>> =
        (0..world_size).map(|_| Vec::new()).collect();
    for senders in peer_senders.iter_mut() {
        for receivers in peer_receivers.iter_mut() {
            let (tx, rx) = channel();
            senders.push(tx);
            receivers.push(rx);
        }
    }
    let mut peers = peer_senders.into_iter().zip(peer_receivers);
    receivers
        .into_iter()
        .zip(byte_receivers)
        .enumerate()
        .map(|(rank, (from_prev, bytes_from_prev))| {
            let (to_peer, from_peer) = peers.next().unwrap_or_default();
            LocalLink {
                rank,
                world_size,
                to_next: senders[(rank + 1) % world_size].clone(),
                from_prev,
                bytes_to_next: byte_senders[(rank + 1) % world_size].clone(),
                bytes_from_prev,
                spent_to_prev: spent_senders[(rank + world_size - 1) % world_size].clone(),
                spent_from_next: spent_receivers[rank].take().unwrap_or_else(|| channel().1),
                to_peer,
                from_peer,
                staging: Staging::default(),
                timeout,
            }
        })
        .collect()
}

fn transfer(t: &Tensor, device: &Device) -> CollectiveResult<Tensor> {
    #[cfg(feature = "gpu")]
    {
        Ok(t.to_peer(device)?)
    }
    #[cfg(not(feature = "gpu"))]
    {
        Ok(t.to(device)?)
    }
}

fn join_by_copies(chunks: &[Tensor], device: &Device) -> CollectiveResult<Option<Tensor>> {
    #[cfg(feature = "gpu")]
    {
        if copy_lane_enabled() {
            return Ok(Tensor::cat0_by_copies(chunks, device)?);
        }
        let _ = (chunks, device);
        Ok(None)
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (chunks, device);
        Ok(None)
    }
}

impl LocalLink {
    fn prev(&self) -> usize {
        (self.rank + self.world_size - 1) % self.world_size
    }

    fn send(&self, t: Tensor) -> CollectiveResult<()> {
        self.to_next
            .send(t)
            .map_err(|_| CollectiveError::PeerClosed {
                peer: (self.rank + 1) % self.world_size,
            })
    }

    fn recv(&self, device: &Device) -> CollectiveResult<Tensor> {
        transfer(&self.recv_handle()?, device)
    }

    fn recv_handle(&self) -> CollectiveResult<Tensor> {
        match self.from_prev.recv_timeout(self.timeout) {
            Ok(t) => Ok(t),
            Err(RecvTimeoutError::Timeout) => Err(CollectiveError::Timeout { peer: self.prev() }),
            Err(RecvTimeoutError::Disconnected) => {
                Err(CollectiveError::PeerClosed { peer: self.prev() })
            }
        }
    }

    pub(super) fn send_to(&self, dst: usize, t: Tensor) -> CollectiveResult<()> {
        let sender = self.peer_sender(dst)?;
        sender
            .send(t)
            .map_err(|_| CollectiveError::PeerClosed { peer: dst })
    }

    pub(super) fn recv_from(&self, src: usize, device: &Device) -> CollectiveResult<Tensor> {
        let receiver = self
            .from_peer
            .get(src)
            .filter(|_| src != self.rank)
            .ok_or(self.bad_peer(src))?;
        match receiver.recv_timeout(self.timeout) {
            Ok(t) => transfer(&t, device),
            Err(RecvTimeoutError::Timeout) => Err(CollectiveError::Timeout { peer: src }),
            Err(RecvTimeoutError::Disconnected) => Err(CollectiveError::PeerClosed { peer: src }),
        }
    }

    fn peer_sender(&self, dst: usize) -> CollectiveResult<&Sender<Tensor>> {
        self.to_peer
            .get(dst)
            .filter(|_| dst != self.rank)
            .ok_or(self.bad_peer(dst))
    }

    fn bad_peer(&self, peer: usize) -> CollectiveError {
        if peer == self.rank {
            CollectiveError::SelfTransfer { rank: peer }
        } else {
            CollectiveError::RankOutOfRange {
                rank: peer,
                world_size: self.world_size,
            }
        }
    }

    fn chunks(&self, flat: &Tensor, parts: usize) -> CollectiveResult<Vec<Tensor>> {
        let n = flat.numel();
        (0..parts)
            .map(|i| {
                let (start, end) = chunk_bounds(n, parts, i);
                Ok(flat.narrow(0, start, end - start)?.contiguous()?)
            })
            .collect()
    }

    fn reduce_scatter_phase(
        &self,
        chunks: &mut [Tensor],
        op: ReduceOp,
        device: &Device,
    ) -> CollectiveResult<()> {
        let world = self.world_size;
        for step in 0..world - 1 {
            let send = (self.rank + 2 * world - 1 - step) % world;
            let recv = (self.rank + 2 * world - 2 - step) % world;
            self.send(chunks[send].clone())?;
            let incoming = self.recv(device)?;
            let mine = &chunks[recv];
            if mine.dims() != incoming.dims() {
                return Err(CollectiveError::ShapeMismatch {
                    expected: mine.dims().to_vec(),
                    got: incoming.dims().to_vec(),
                });
            }
            if mine.numel() > 0 {
                chunks[recv] = match op {
                    ReduceOp::Sum | ReduceOp::Mean => mine.add(&incoming)?,
                    ReduceOp::Max => mine.maximum(&incoming)?,
                    ReduceOp::Min => mine.minimum(&incoming)?,
                    ReduceOp::Prod => {
                        return Err(CollectiveError::UnsupportedReduce {
                            op,
                            dtype: mine.dtype(),
                        });
                    }
                };
            }
        }
        Ok(())
    }

    /// Pass every rank's tensor around the ring by handle, leaving the data where it is.
    fn all_gather_handles(&self, chunks: &mut [Tensor]) -> CollectiveResult<()> {
        let world = self.world_size;
        for step in 0..world - 1 {
            let send = (self.rank + world - step) % world;
            let recv = (self.rank + 2 * world - 1 - step) % world;
            self.send(chunks[send].clone())?;
            let incoming = self.recv_handle()?;
            if incoming.dims() != chunks[recv].dims() {
                return Err(CollectiveError::ShapeMismatch {
                    expected: chunks[recv].dims().to_vec(),
                    got: incoming.dims().to_vec(),
                });
            }
            chunks[recv] = incoming;
        }
        Ok(())
    }

    fn prepare(&self, t: &Tensor, op: ReduceOp) -> CollectiveResult<(Tensor, DType)> {
        check_reduce(op, t.dtype())?;
        let work = t.to_dtype(wire_dtype(t.dtype()))?;
        Ok((work.contiguous()?.reshape(&[t.numel()])?, t.dtype()))
    }

    fn scale_own(&self, chunks: &mut [Tensor], op: ReduceOp) -> CollectiveResult<()> {
        if op == ReduceOp::Mean && chunks[self.rank].numel() > 0 {
            chunks[self.rank] = chunks[self.rank].div_scalar(self.world_size as f64)?;
        }
        Ok(())
    }

    fn finish(&self, flat: Tensor, dtype: DType, dims: &[usize]) -> CollectiveResult<Tensor> {
        Ok(flat.to_dtype(dtype)?.reshape(dims)?)
    }

    pub(super) fn reduce_scatter(&self, t: &Tensor, op: ReduceOp) -> CollectiveResult<Tensor> {
        let (flat, dtype) = self.prepare(t, op)?;
        let device = t.device();
        let mut chunks = self.chunks(&flat, self.world_size)?;
        self.reduce_scatter_phase(&mut chunks, op, &device)?;
        self.scale_own(&mut chunks, op)?;
        let mine = chunks.swap_remove(self.rank);
        let len = mine.numel();
        self.finish(mine, dtype, &[len])
    }

    pub(super) fn all_gather(&self, t: &Tensor) -> CollectiveResult<Tensor> {
        check_reduce(ReduceOp::Sum, t.dtype())?;
        let device = t.device();
        let per = t.numel();
        let flat = t.contiguous()?.reshape(&[per])?;
        let mut chunks: Vec<Tensor> = (0..self.world_size).map(|_| flat.clone()).collect();
        chunks[self.rank] = flat;
        self.all_gather_handles(&mut chunks)?;
        let joined = match join_by_copies(&chunks, &device)? {
            Some(joined) => joined,
            None => {
                for chunk in &mut chunks {
                    *chunk = transfer(chunk, &device)?;
                }
                join(&chunks, &device)?
            }
        };
        let mut dims = t.dims().to_vec();
        match dims.first_mut() {
            Some(first) => *first *= self.world_size,
            None => dims.push(self.world_size),
        }
        Ok(joined.reshape(&dims)?)
    }

    pub(super) fn broadcast(&self, t: &Tensor, root: usize) -> CollectiveResult<Tensor> {
        check_reduce(ReduceOp::Sum, t.dtype())?;
        let device = t.device();
        if self.rank == root {
            self.send(t.clone())?;
            return Ok(t.clone());
        }
        let got = self.recv(&device)?;
        if got.dims() != t.dims() {
            return Err(CollectiveError::ShapeMismatch {
                expected: t.dims().to_vec(),
                got: got.dims().to_vec(),
            });
        }
        if got.dtype() != t.dtype() {
            return Err(CollectiveError::DTypeMismatch {
                expected: t.dtype(),
                got: got.dtype(),
            });
        }
        if (self.rank + 1) % self.world_size != root {
            self.send(got.clone())?;
        }
        Ok(got)
    }

    pub(super) fn barrier(&self) -> CollectiveResult<()> {
        let token = Tensor::zeros(&[0], DType::F32, &Device::cpu())?;
        let cpu = Device::cpu();
        if self.rank == 0 {
            self.send(token.clone())?;
            self.recv(&cpu)?;
            self.send(token)?;
            self.recv(&cpu)?;
        } else {
            for _ in 0..2 {
                self.recv(&cpu)?;
                self.send(token.clone())?;
            }
        }
        Ok(())
    }
}

impl StagedLink for LocalLink {
    fn staging(&mut self) -> &mut Staging {
        &mut self.staging
    }
}

impl RingLink for LocalLink {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn send_bytes(&mut self, _: Kind, _: DType, data: &[u8]) -> CollectiveResult<()> {
        let pieces: &mut dyn Iterator<Item = &[u8]> = if data.is_empty() {
            &mut once(data)
        } else {
            &mut data.chunks(PIECE)
        };
        for piece in pieces {
            let mut payload = self.spent_from_next.try_recv().unwrap_or_default();
            payload.clear();
            payload.extend_from_slice(piece);
            self.bytes_to_next
                .send(payload)
                .map_err(|_| CollectiveError::PeerClosed {
                    peer: (self.rank + 1) % self.world_size,
                })?;
        }
        Ok(())
    }

    fn recv_bytes(
        &mut self,
        _: Kind,
        _: DType,
        len: usize,
        f: &mut dyn FnMut(usize, &[u8]) -> CollectiveResult<()>,
    ) -> CollectiveResult<()> {
        let mut offset = 0;
        loop {
            let piece = match self.bytes_from_prev.recv_timeout(self.timeout) {
                Ok(piece) => piece,
                Err(RecvTimeoutError::Timeout) => {
                    return Err(CollectiveError::Timeout { peer: self.prev() });
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(CollectiveError::PeerClosed { peer: self.prev() });
                }
            };
            let expected = PIECE.min(len - offset);
            if piece.len() != expected {
                return Err(CollectiveError::LengthMismatch {
                    expected,
                    got: piece.len(),
                });
            }
            let done = f(offset, &piece);
            let _ = self.spent_to_prev.send(piece);
            done?;
            offset += expected;
            if offset >= len {
                return Ok(());
            }
        }
    }

    fn flush_sent(&mut self) -> CollectiveResult<()> {
        Ok(())
    }
}

fn join(chunks: &[Tensor], device: &Device) -> CollectiveResult<Tensor> {
    if chunks.iter().all(|chunk| chunk.numel() == 0) {
        let dtype = chunks.first().map_or(DType::F32, Tensor::dtype);
        return Ok(Tensor::zeros(&[0], dtype, device)?);
    }
    Ok(Tensor::cat0(chunks)?)
}
