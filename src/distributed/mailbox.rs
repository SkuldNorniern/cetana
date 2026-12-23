use std::collections::HashMap;
use std::iter::once;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use super::error::{DistributedError, DistributedResult, FrameFault};
use super::wire::{Op, PIECE};

type Piece = (u8, Vec<u8>);

/// One direction between two ranks of this process on one lane, before both ends took it.
struct Slot {
    data: Sender<Piece>,
    inbound: Option<Receiver<Piece>>,
    spent: Sender<Vec<u8>>,
    reuse: Option<Receiver<Vec<u8>>>,
}

impl Slot {
    fn new() -> Slot {
        let (data, inbound) = channel();
        let (spent, reuse) = channel();
        Slot {
            data,
            inbound: Some(inbound),
            spent,
            reuse: Some(reuse),
        }
    }
}

/// In-process channels between the ranks of one process, made on first use: a queue of
/// pieces per direction and lane, and a queue that hands spent buffers back to the sender.
#[derive(Default)]
pub(super) struct Mailbox {
    slots: Mutex<HashMap<(usize, usize, u64), Slot>>,
}

impl Mailbox {
    fn with<T>(&self, key: (usize, usize, u64), f: impl FnOnce(&mut Slot) -> T) -> T {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        f(slots.entry(key).or_insert_with(Slot::new))
    }

    /// The sending end from `src` to `dst` on `lane`; each end is taken once.
    pub(super) fn outgoing(&self, src: usize, dst: usize, lane: u64) -> DistributedResult<MemOut> {
        self.with((src, dst, lane), |slot| {
            Ok(MemOut {
                data: slot.data.clone(),
                reuse: slot.reuse.take().ok_or(DistributedError::GroupClosed)?,
                peer: dst,
            })
        })
    }

    /// The receiving end from `src` to `dst` on `lane`.
    pub(super) fn incoming(&self, src: usize, dst: usize, lane: u64) -> DistributedResult<MemIn> {
        self.with((src, dst, lane), |slot| {
            Ok(MemIn {
                inbound: slot.inbound.take().ok_or(DistributedError::GroupClosed)?,
                spent: slot.spent.clone(),
                peer: src,
            })
        })
    }
}

pub(super) struct MemOut {
    data: Sender<Piece>,
    reuse: Receiver<Vec<u8>>,
    peer: usize,
}

impl MemOut {
    /// Queue `data` as pieces of at most [`PIECE`] bytes, at least one; never blocks.
    pub(super) fn send(&self, op: Op, data: &[u8]) -> DistributedResult<()> {
        let pieces: &mut dyn Iterator<Item = &[u8]> = if data.is_empty() {
            &mut once(data)
        } else {
            &mut data.chunks(PIECE)
        };
        for piece in pieces {
            let mut payload = self.reuse.try_recv().unwrap_or_default();
            payload.clear();
            payload.extend_from_slice(piece);
            self.data
                .send((op as u8, payload))
                .map_err(|_| DistributedError::PeerClosed { peer: self.peer })?;
        }
        Ok(())
    }
}

pub(super) struct MemIn {
    inbound: Receiver<Piece>,
    spent: Sender<Vec<u8>>,
    peer: usize,
}

impl MemIn {
    /// Receive `len` bytes sent by [`MemOut::send`] as one message, handing them to `f` as
    /// `(offset, piece)`.
    pub(super) fn recv(
        &self,
        op: Op,
        len: usize,
        timeout: Duration,
        f: &mut dyn FnMut(usize, &[u8]) -> DistributedResult<()>,
    ) -> DistributedResult<()> {
        let mut offset = 0;
        loop {
            let (tag, piece) = match self.inbound.recv_timeout(timeout) {
                Ok(piece) => piece,
                Err(RecvTimeoutError::Timeout) => {
                    return Err(DistributedError::Timeout { peer: self.peer });
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(DistributedError::PeerClosed { peer: self.peer });
                }
            };
            let expected = PIECE.min(len - offset);
            if tag != op as u8 || piece.len() != expected {
                return Err(DistributedError::Frame {
                    peer: self.peer,
                    fault: FrameFault::TagMismatch,
                });
            }
            let done = f(offset, &piece);
            let _ = self.spent.send(piece);
            done?;
            offset += expected;
            if offset >= len {
                return Ok(());
            }
        }
    }
}
