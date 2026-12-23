use std::collections::HashMap;
use std::io::ErrorKind;
use std::iter::once;
use std::net::{Shutdown, TcpStream};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use super::error::{DistributedError, DistributedResult, FrameFault, IoContext};
use super::wire::{
    FrameCipher, HEADER_LEN, Op, PIECE, SEAL_LEN, decode_header, encode_header, map_io, read_exact,
    stripe, write_all,
};

/// Messages shorter than this travel on the first stream only.
const STRIPE_MIN: usize = 256 << 10;

/// One TCP stream of a connection after its handshake, with the ciphers of both directions.
pub(super) struct Stream {
    pub(super) socket: TcpStream,
    pub(super) send: Option<FrameCipher>,
    pub(super) recv: Option<FrameCipher>,
}

/// Why a reader stopped; every lane waiting on its stream sees it.
#[derive(Debug, Clone, Copy)]
enum ReadFault {
    Closed,
    Io(ErrorKind),
    Frame(FrameFault),
}

impl ReadFault {
    fn error(self, peer: usize) -> DistributedError {
        match self {
            ReadFault::Closed => DistributedError::PeerClosed { peer },
            ReadFault::Io(kind) => DistributedError::Io {
                kind,
                context: IoContext::ReadFrame,
                peer: Some(peer),
            },
            ReadFault::Frame(fault) => DistributedError::Frame { peer, fault },
        }
    }
}

type Arrival = Result<(u8, Vec<u8>), ReadFault>;

struct LaneQueue {
    tx: Sender<Arrival>,
    rx: Option<Receiver<Arrival>>,
}

/// Frames that arrived on one stream, sorted by lane, and buffers handed back for reuse.
#[derive(Default)]
struct Inbox {
    lanes: Mutex<(HashMap<u64, LaneQueue>, Option<ReadFault>)>,
    pool: Mutex<Vec<Vec<u8>>>,
}

impl Inbox {
    fn queue(lanes: &mut HashMap<u64, LaneQueue>, lane: u64) -> &mut LaneQueue {
        lanes.entry(lane).or_insert_with(|| {
            let (tx, rx) = channel();
            LaneQueue { tx, rx: Some(rx) }
        })
    }

    fn deliver(&self, lane: u64, arrival: Arrival) {
        let mut guard = self.lanes.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = Inbox::queue(&mut guard.0, lane).tx.send(arrival);
    }

    fn fail(&self, fault: ReadFault) {
        let mut guard = self.lanes.lock().unwrap_or_else(PoisonError::into_inner);
        guard.1 = Some(fault);
        for queue in guard.0.values() {
            let _ = queue.tx.send(Err(fault));
        }
    }

    fn take(&self, lane: u64) -> Option<Receiver<Arrival>> {
        let mut guard = self.lanes.lock().unwrap_or_else(PoisonError::into_inner);
        let fault = guard.1;
        let queue = Inbox::queue(&mut guard.0, lane);
        let rx = queue.rx.take()?;
        if let Some(fault) = fault {
            let _ = queue.tx.send(Err(fault));
        }
        Some(rx)
    }

    fn buffer(&self) -> Vec<u8> {
        self.pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(PIECE + SEAL_LEN))
    }

    fn give_back(&self, mut buffer: Vec<u8>) {
        buffer.clear();
        let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.len() < 16 {
            pool.push(buffer);
        }
    }
}

enum Command {
    Frame { op: Op, lane: u64, payload: Vec<u8> },
    Flush(Sender<()>),
}

/// A connection to one remote rank: striped TCP streams, each with a writer thread and a
/// reader thread that sorts frames by lane, so independent lanes share the connection.
pub(super) struct TcpChannel {
    peer: usize,
    sockets: Vec<TcpStream>,
    writers: Vec<Sender<Command>>,
    spare: Arc<Mutex<Vec<Vec<u8>>>>,
    failure: Arc<Mutex<Option<DistributedError>>>,
    inboxes: Vec<Arc<Inbox>>,
}

impl Drop for TcpChannel {
    fn drop(&mut self) {
        for socket in &self.sockets {
            let _ = socket.shutdown(Shutdown::Both);
        }
    }
}

fn run_writer(
    mut socket: TcpStream,
    cipher: Option<FrameCipher>,
    commands: Receiver<Command>,
    spare: Arc<Mutex<Vec<Vec<u8>>>>,
    failure: Arc<Mutex<Option<DistributedError>>>,
    peer: usize,
) {
    let mut seq = 0u64;
    let mut failed = false;
    for command in commands {
        let (op, lane, mut payload) = match command {
            Command::Frame { op, lane, payload } => (op, lane, payload),
            Command::Flush(done) => {
                let _ = done.send(());
                continue;
            }
        };
        if !failed {
            let header = encode_header(op, lane, seq, payload.len());
            let sealed = match &cipher {
                Some(cipher) => cipher
                    .seal(seq, &header, &mut payload)
                    .map(|tag| payload.extend_from_slice(&tag))
                    .map_err(|fault| DistributedError::Frame { peer, fault }),
                None => Ok(()),
            };
            seq += 1;
            let written = sealed
                .and_then(|()| write_all(&mut socket, &header, IoContext::WriteFrame, Some(peer)))
                .and_then(|()| write_all(&mut socket, &payload, IoContext::WriteFrame, Some(peer)));
            if let Err(error) = written {
                failed = true;
                failure
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .get_or_insert(error);
            }
        }
        payload.clear();
        let mut spare = spare.lock().unwrap_or_else(PoisonError::into_inner);
        if spare.len() < 32 {
            spare.push(payload);
        }
    }
}

fn read_fault(error: DistributedError) -> ReadFault {
    match error {
        DistributedError::Io { kind, .. } => ReadFault::Io(kind),
        DistributedError::Frame { fault, .. } => ReadFault::Frame(fault),
        _ => ReadFault::Closed,
    }
}

fn run_reader(mut socket: TcpStream, cipher: Option<FrameCipher>, inbox: Arc<Inbox>, peer: usize) {
    let mut seq = 0u64;
    let fault = loop {
        let mut raw = [0u8; HEADER_LEN];
        if let Err(error) = read_exact(&mut socket, &mut raw, IoContext::ReadFrame, Some(peer)) {
            break read_fault(error);
        }
        let header = match decode_header(&raw) {
            Ok(header) => header,
            Err(fault) => break ReadFault::Frame(fault),
        };
        let seal = if cipher.is_some() { SEAL_LEN } else { 0 };
        let mut payload = inbox.buffer();
        payload.resize(header.len + seal, 0);
        if let Err(error) = read_exact(&mut socket, &mut payload, IoContext::ReadFrame, Some(peer))
        {
            break read_fault(error);
        }
        if let Some(cipher) = &cipher {
            let (body, tag) = payload.split_at_mut(header.len);
            if !cipher.open(seq, &raw, body, tag) {
                break ReadFault::Frame(FrameFault::AuthFailed);
            }
        }
        if header.seq != seq {
            break ReadFault::Frame(FrameFault::TagMismatch);
        }
        seq += 1;
        payload.truncate(header.len);
        inbox.deliver(header.lane, Ok((header.op, payload)));
    };
    inbox.fail(fault);
}

impl TcpChannel {
    /// Start a writer and a reader thread per stream to `peer`.
    pub(super) fn new(
        me: usize,
        peer: usize,
        streams: Vec<Stream>,
    ) -> DistributedResult<TcpChannel> {
        let io = |error| map_io(error, IoContext::Configure, Some(peer));
        let spare = Arc::new(Mutex::new(Vec::new()));
        let failure = Arc::new(Mutex::new(None));
        let mut channel_out = TcpChannel {
            peer,
            sockets: Vec::with_capacity(streams.len()),
            writers: Vec::with_capacity(streams.len()),
            spare: Arc::clone(&spare),
            failure: Arc::clone(&failure),
            inboxes: Vec::with_capacity(streams.len()),
        };
        for (index, stream) in streams.into_iter().enumerate() {
            let reading = stream.socket.try_clone().map_err(io)?;
            reading.set_read_timeout(None).map_err(io)?;
            channel_out
                .sockets
                .push(stream.socket.try_clone().map_err(io)?);
            let (tx, rx) = channel();
            let (spare, failure) = (Arc::clone(&spare), Arc::clone(&failure));
            let (socket, cipher) = (stream.socket, stream.send);
            thread::Builder::new()
                .name(format!("cetana-tcp-w{me}-{peer}.{index}"))
                .spawn(move || run_writer(socket, cipher, rx, spare, failure, peer))
                .map_err(io)?;
            channel_out.writers.push(tx);
            let inbox = Arc::new(Inbox::default());
            let reader_inbox = Arc::clone(&inbox);
            let cipher = stream.recv;
            thread::Builder::new()
                .name(format!("cetana-tcp-r{me}-{peer}.{index}"))
                .spawn(move || run_reader(reading, cipher, reader_inbox, peer))
                .map_err(io)?;
            channel_out.inboxes.push(inbox);
        }
        Ok(channel_out)
    }

    fn take_failure(&self) -> DistributedResult<()> {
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

    fn command(&self, stream: usize, command: Command) -> DistributedResult<()> {
        self.take_failure()?;
        self.writers
            .get(stream)
            .ok_or(DistributedError::GroupClosed)?
            .send(command)
            .map_err(|_| DistributedError::PeerClosed { peer: self.peer })
    }

    fn streams_for(&self, len: usize) -> usize {
        if len < STRIPE_MIN {
            1
        } else {
            self.writers.len()
        }
    }

    /// Queue `data` as one message on `lane`, striped over the streams; never blocks on
    /// the network.
    pub(super) fn send(&self, lane: u64, op: Op, data: &[u8]) -> DistributedResult<()> {
        let count = self.streams_for(data.len());
        for stream in 0..count {
            let (start, end) = stripe(data.len(), count, stream);
            let part = &data[start..end];
            let pieces: &mut dyn Iterator<Item = &[u8]> = if part.is_empty() {
                &mut once(part)
            } else {
                &mut part.chunks(PIECE)
            };
            for piece in pieces {
                let mut payload = self
                    .spare
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .pop()
                    .unwrap_or_else(|| Vec::with_capacity(PIECE + SEAL_LEN));
                payload.extend_from_slice(piece);
                self.command(stream, Command::Frame { op, lane, payload })?;
            }
        }
        Ok(())
    }

    /// Block until everything queued so far was written, reporting a write failure.
    pub(super) fn flush(&self) -> DistributedResult<()> {
        let (tx, rx) = channel();
        for stream in 0..self.writers.len() {
            self.command(stream, Command::Flush(tx.clone()))?;
        }
        for _ in 0..self.writers.len() {
            rx.recv()
                .map_err(|_| DistributedError::PeerClosed { peer: self.peer })?;
        }
        self.take_failure()
    }

    /// The receiving end of `lane`; each lane is taken once.
    pub(super) fn incoming(self: &Arc<Self>, lane: u64) -> DistributedResult<TcpIn> {
        let queues = self
            .inboxes
            .iter()
            .map(|inbox| inbox.take(lane).ok_or(DistributedError::GroupClosed))
            .collect::<DistributedResult<Vec<_>>>()?;
        Ok(TcpIn {
            channel: Arc::clone(self),
            queues,
        })
    }
}

pub(super) struct TcpIn {
    channel: Arc<TcpChannel>,
    queues: Vec<Receiver<Arrival>>,
}

impl TcpIn {
    /// Receive `len` bytes sent as one message by [`TcpChannel::send`], handing them to `f`
    /// as `(offset, piece)`.
    pub(super) fn recv(
        &self,
        op: Op,
        len: usize,
        timeout: Duration,
        f: &mut dyn FnMut(usize, &[u8]) -> DistributedResult<()>,
    ) -> DistributedResult<()> {
        let peer = self.channel.peer;
        let count = self.channel.streams_for(len);
        for (stream, queue) in self.queues.iter().enumerate().take(count) {
            let (start, end) = stripe(len, count, stream);
            let mut offset = start;
            loop {
                let (tag, payload) = match queue.recv_timeout(timeout) {
                    Ok(Ok(frame)) => frame,
                    Ok(Err(fault)) => return Err(fault.error(peer)),
                    Err(RecvTimeoutError::Timeout) => {
                        return Err(DistributedError::Timeout { peer });
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err(DistributedError::PeerClosed { peer });
                    }
                };
                let expected = PIECE.min(end - offset);
                if tag != op as u8 || payload.len() != expected {
                    return Err(DistributedError::Frame {
                        peer,
                        fault: FrameFault::TagMismatch,
                    });
                }
                let done = f(offset, &payload);
                self.channel.inboxes[stream].give_back(payload);
                done?;
                offset += expected;
                if offset >= end {
                    break;
                }
            }
        }
        Ok(())
    }
}
