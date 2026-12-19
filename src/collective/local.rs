use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::Duration;

use numina::DType;

use super::error::{CollectiveError, Result};
use super::reduce::{ReduceOp, check_reduce, chunk_bounds, wire_dtype};
use crate::device::Device;
use crate::tensor::Tensor;

/// One rank's ring links inside a single process. Tensors travel by handle; moving
/// one to another device uses a direct peer copy when the backend has one and is
/// otherwise staged through host memory.
pub(super) struct LocalLink {
    pub(super) rank: usize,
    pub(super) world_size: usize,
    to_next: Sender<Tensor>,
    from_prev: Receiver<Tensor>,
    timeout: Duration,
}

pub(super) fn ring(world_size: usize, timeout: Duration) -> Vec<LocalLink> {
    let (senders, receivers): (Vec<_>, Vec<_>) = (0..world_size).map(|_| channel()).unzip();
    receivers
        .into_iter()
        .enumerate()
        .map(|(rank, from_prev)| LocalLink {
            rank,
            world_size,
            to_next: senders[(rank + 1) % world_size].clone(),
            from_prev,
            timeout,
        })
        .collect()
}

fn transfer(t: &Tensor, device: &Device) -> Result<Tensor> {
    #[cfg(feature = "gpu")]
    {
        Ok(t.to_peer(device)?)
    }
    #[cfg(not(feature = "gpu"))]
    {
        Ok(t.to(device)?)
    }
}

impl LocalLink {
    fn prev(&self) -> usize {
        (self.rank + self.world_size - 1) % self.world_size
    }

    fn send(&self, t: Tensor) -> Result<()> {
        self.to_next
            .send(t)
            .map_err(|_| CollectiveError::PeerClosed {
                peer: (self.rank + 1) % self.world_size,
            })
    }

    fn recv(&self, device: &Device) -> Result<Tensor> {
        match self.from_prev.recv_timeout(self.timeout) {
            Ok(t) => transfer(&t, device),
            Err(RecvTimeoutError::Timeout) => Err(CollectiveError::Timeout { peer: self.prev() }),
            Err(RecvTimeoutError::Disconnected) => {
                Err(CollectiveError::PeerClosed { peer: self.prev() })
            }
        }
    }

    fn chunks(&self, flat: &Tensor, parts: usize) -> Result<Vec<Tensor>> {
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
    ) -> Result<()> {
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
                };
            }
        }
        Ok(())
    }

    fn all_gather_phase(&self, chunks: &mut [Tensor], device: &Device) -> Result<()> {
        let world = self.world_size;
        for step in 0..world - 1 {
            let send = (self.rank + world - step) % world;
            let recv = (self.rank + 2 * world - 1 - step) % world;
            self.send(chunks[send].clone())?;
            let incoming = self.recv(device)?;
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

    fn prepare(&self, t: &Tensor, op: ReduceOp) -> Result<(Tensor, DType)> {
        check_reduce(op, t.dtype())?;
        let work = t.to_dtype(wire_dtype(t.dtype()))?;
        Ok((work.contiguous()?.reshape(&[t.numel()])?, t.dtype()))
    }

    fn finish(&self, flat: Tensor, dtype: DType, op: ReduceOp, dims: &[usize]) -> Result<Tensor> {
        let flat = if op == ReduceOp::Mean {
            flat.div_scalar(self.world_size as f64)?
        } else {
            flat
        };
        Ok(flat.to_dtype(dtype)?.reshape(dims)?)
    }

    pub(super) fn all_reduce(&self, t: &Tensor, op: ReduceOp) -> Result<Tensor> {
        let (flat, dtype) = self.prepare(t, op)?;
        let device = t.device();
        let mut chunks = self.chunks(&flat, self.world_size)?;
        self.reduce_scatter_phase(&mut chunks, op, &device)?;
        self.all_gather_phase(&mut chunks, &device)?;
        let bounds = |i: usize| chunk_bounds(flat.numel(), self.world_size, i);
        let joined = assemble(&chunks, flat.numel(), &bounds, &device)?;
        self.finish(joined, dtype, op, t.dims())
    }

    pub(super) fn reduce_scatter(&self, t: &Tensor, op: ReduceOp) -> Result<Tensor> {
        let (flat, dtype) = self.prepare(t, op)?;
        let device = t.device();
        let mut chunks = self.chunks(&flat, self.world_size)?;
        self.reduce_scatter_phase(&mut chunks, op, &device)?;
        let mine = chunks.swap_remove(self.rank);
        let len = mine.numel();
        self.finish(mine, dtype, op, &[len])
    }

    pub(super) fn all_gather(&self, t: &Tensor) -> Result<Tensor> {
        check_reduce(ReduceOp::Sum, t.dtype())?;
        let device = t.device();
        let per = t.numel();
        let flat = t.contiguous()?.reshape(&[per])?;
        let mut chunks: Vec<Tensor> = (0..self.world_size).map(|_| flat.clone()).collect();
        chunks[self.rank] = flat;
        self.all_gather_phase(&mut chunks, &device)?;
        let bounds = |i: usize| (i * per, (i + 1) * per);
        let joined = assemble(&chunks, per * self.world_size, &bounds, &device)?;
        let mut dims = t.dims().to_vec();
        match dims.first_mut() {
            Some(first) => *first *= self.world_size,
            None => dims.push(self.world_size),
        }
        Ok(joined.reshape(&dims)?)
    }

    pub(super) fn broadcast(&self, t: &Tensor, root: usize) -> Result<Tensor> {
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

    pub(super) fn barrier(&self) -> Result<()> {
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

/// Concatenate flat `chunks` whose element ranges are `bounds` into one tensor of `total` elements.
fn assemble(
    chunks: &[Tensor],
    total: usize,
    bounds: &dyn Fn(usize) -> (usize, usize),
    device: &Device,
) -> Result<Tensor> {
    let Some(first) = chunks.first() else {
        return Ok(Tensor::zeros(&[0], DType::F32, device)?);
    };
    let dtype = first.dtype();
    if device.is_cpu() {
        let mut bytes = Vec::new();
        for chunk in chunks {
            bytes.extend_from_slice(&chunk.to_bytes()?);
        }
        return Ok(Tensor::from_bytes(dtype, &[total], &bytes, device)?);
    }
    let mut out: Option<Tensor> = None;
    for (index, chunk) in chunks.iter().enumerate() {
        let (start, end) = bounds(index);
        if start == end {
            continue;
        }
        let placed = chunk.scatter_slice(&[total], 0, start, end, 1)?;
        out = Some(match out {
            Some(acc) => acc.add(&placed)?,
            None => placed,
        });
    }
    match out {
        Some(joined) => Ok(joined),
        None => Ok(Tensor::zeros(&[0], dtype, device)?),
    }
}
