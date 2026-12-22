use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};

use numina::DType;

use super::error::{CollectiveError, CollectiveResult};
use super::wire::{Kind, TAG_LEN};

/// Work for the sender thread of one lane.
pub(super) enum Command {
    Frame {
        kind: Kind,
        dtype: DType,
        payload: Vec<u8>,
    },
    Flush(Sender<()>),
}

pub(super) type ErrorSlot = Arc<Mutex<Option<CollectiveError>>>;

/// Store `error` unless an earlier one is already waiting.
pub(super) fn record(slot: &ErrorSlot, error: CollectiveError) {
    slot.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert(error);
}

/// Host memory a collective stages tensors through; kept between calls so the hot path
/// allocates nothing once warm.
#[derive(Default)]
pub(super) struct Staging {
    pub(super) raw: Vec<u8>,
    pub(super) wire: Vec<u8>,
}

/// Byte range of stripe `index` when `len` bytes are split over `count` lanes. Bounds
/// fall on multiples of 8 so no element is cut.
pub(super) fn stripe(len: usize, count: usize, index: usize) -> (usize, usize) {
    let units = len / 8;
    let start = |i: usize| 8 * (i * (units / count) + i.min(units % count));
    let end = if index + 1 == count {
        len
    } else {
        start(index + 1)
    };
    (start(index), end)
}

/// Sender threads, one per lane to the next rank. A chunk travels as frames of at most
/// `piece` bytes, at least one.
pub(super) struct Writers {
    pub(super) commands: Vec<Sender<Command>>,
    pub(super) spare: Receiver<Vec<u8>>,
    pub(super) failure: ErrorSlot,
    pub(super) piece: usize,
}

impl Writers {
    pub(super) fn new(piece: usize) -> (Self, Sender<Vec<u8>>) {
        let (spare_tx, spare) = channel();
        let writers = Self {
            commands: Vec::new(),
            spare,
            failure: Arc::new(Mutex::new(None)),
            piece,
        };
        (writers, spare_tx)
    }

    fn take_failure(&self) -> CollectiveResult<()> {
        match self
            .failure
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn command(&self, lane: usize, command: Command) -> CollectiveResult<()> {
        self.take_failure()?;
        self.commands
            .get(lane)
            .ok_or(CollectiveError::GroupClosed)?
            .send(command)
            .map_err(|_| CollectiveError::GroupClosed)
    }

    pub(super) fn send_frame(
        &self,
        lane: usize,
        kind: Kind,
        dtype: DType,
        payload: Vec<u8>,
    ) -> CollectiveResult<()> {
        self.command(
            lane,
            Command::Frame {
                kind,
                dtype,
                payload,
            },
        )
    }

    fn send_stripe(
        &self,
        lane: usize,
        kind: Kind,
        dtype: DType,
        data: &[u8],
    ) -> CollectiveResult<()> {
        if data.is_empty() {
            return self.send_frame(lane, kind, dtype, Vec::new());
        }
        for piece in data.chunks(self.piece) {
            self.send_frame(lane, kind, dtype, self.frame_from(piece))?;
        }
        Ok(())
    }

    /// Queue `data` striped over the lanes; never blocks on the network.
    pub(super) fn send_chunk(&self, kind: Kind, dtype: DType, data: &[u8]) -> CollectiveResult<()> {
        let count = self.commands.len();
        for lane in 0..count {
            let (start, end) = stripe(data.len(), count, lane);
            self.send_stripe(lane, kind, dtype, &data[start..end])?;
        }
        Ok(())
    }

    /// A frame payload holding `piece`, reusing a buffer a sender finished with.
    pub(super) fn frame_from(&self, piece: &[u8]) -> Vec<u8> {
        let mut payload = self
            .spare
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(self.piece + TAG_LEN));
        payload.clear();
        payload.extend_from_slice(piece);
        payload
    }

    /// Block until every queued frame was handed over, reporting a send failure.
    pub(super) fn flush(&self) -> CollectiveResult<()> {
        let (tx, rx) = channel();
        for lane in 0..self.commands.len() {
            self.command(lane, Command::Flush(tx.clone()))?;
        }
        for _ in 0..self.commands.len() {
            rx.recv().map_err(|_| CollectiveError::GroupClosed)?;
        }
        self.take_failure()
    }
}
