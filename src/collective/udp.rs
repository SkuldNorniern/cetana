use std::collections::VecDeque;
use std::env::var;
use std::net::{SocketAddr, TcpStream, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use numina::DType;

#[cfg(test)]
pub(super) use super::datagram::Chaos;
use super::datagram::{
    Arrival, Incoming, Lane, MAX_PAYLOAD, MAX_WINDOW, MESSAGE, MIN_PAYLOAD, MIN_WINDOW, Outgoing,
    PORT_AAD, Piece, Shaper, TICK,
};
use super::error::{CollectiveError, CollectiveResult, IoContext};
use super::handshake::{MAX_STREAMS, TcpConfig, UDP_ACKS, UDP_DATA, arm, env_number};
use super::lanes::{ErrorSlot, Staging, Writers, stripe};
use super::ring::{RingLink, StagedLink};
use super::tcp::{RingStream, ring_streams};
use super::wire::{FrameCipher, Kind, TAG_LEN, map_io, read_exact, write_all};

/// Settings for carrying collective data in UDP datagrams; see [`TcpConfig::udp`].
///
/// Each socket runs its own retransmitting, in-order message stream: datagrams are sealed
/// with AES-256-GCM under keys from the TCP join handshake, acknowledged cumulatively and
/// selectively, and resent on a timeout from the measured round trip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UdpConfig {
    /// UDP sockets per ring link, 1 to 16, each with a sender and a receiver thread. Every
    /// rank must use the same value.
    pub sockets: usize,
    /// Payload bytes per datagram, 512 to 8900. 1400 fits a 1500-byte MTU; raise it on a
    /// jumbo-frame network.
    pub payload: usize,
    /// Datagrams in flight per socket before waiting for acknowledgement, 8 to 1024.
    /// Keep `window * payload` within the receiving host's UDP buffer
    /// (`net.core.rmem_default`, often 208 KiB); the kernel drops what does not fit and
    /// the sender has to resend it.
    pub window: usize,
}

impl Default for UdpConfig {
    fn default() -> Self {
        Self {
            sockets: 1,
            payload: 1400,
            window: 64,
        }
    }
}

impl UdpConfig {
    /// Defaults, overridden by `CETANA_UDP_SOCKETS`, `CETANA_UDP_PAYLOAD` and `CETANA_UDP_WINDOW`.
    pub fn from_env() -> CollectiveResult<Self> {
        let mut config = Self::default();
        for (name, field) in [
            ("CETANA_UDP_SOCKETS", &mut config.sockets),
            ("CETANA_UDP_PAYLOAD", &mut config.payload),
            ("CETANA_UDP_WINDOW", &mut config.window),
        ] {
            if var(name).is_ok() {
                *field = env_number(name)?;
            }
        }
        config.validate()?;
        Ok(config)
    }

    pub(super) fn validate(&self) -> CollectiveResult<()> {
        if self.sockets == 0 || self.sockets > MAX_STREAMS {
            return Err(CollectiveError::BadStreamCount {
                streams: self.sockets,
                max: MAX_STREAMS,
            });
        }
        if !(MIN_PAYLOAD..=MAX_PAYLOAD).contains(&self.payload) {
            return Err(CollectiveError::BadUdpPayload {
                payload: self.payload,
                min: MIN_PAYLOAD,
                max: MAX_PAYLOAD,
            });
        }
        if !(MIN_WINDOW..=MAX_WINDOW).contains(&self.window) {
            return Err(CollectiveError::BadUdpWindow {
                window: self.window,
                min: MIN_WINDOW,
                max: MAX_WINDOW,
            });
        }
        Ok(())
    }
}

/// One rank's two ring links over UDP: messages go to `next` through sender threads and
/// arrive from `prev` through receiver threads, one of each per socket. A chunk is split
/// into one contiguous stripe per socket.
pub(super) struct UdpLink {
    rank: usize,
    world_size: usize,
    prev: usize,
    writers: Writers,
    returns: Vec<Sender<Vec<u8>>>,
    arrivals: Receiver<Arrival>,
    early: Vec<VecDeque<Piece>>,
    timeout: Duration,
    closing: Arc<AtomicBool>,
    receivers: Vec<JoinHandle<()>>,
    staging: Staging,
}

impl Drop for UdpLink {
    fn drop(&mut self) {
        self.closing.store(true, Ordering::Relaxed);
        self.writers.commands.clear();
        for receiver in self.receivers.drain(..) {
            let _ = receiver.join();
        }
    }
}

impl UdpLink {
    fn new(
        rank: usize,
        world_size: usize,
        to_next: Vec<Lane>,
        from_prev: Vec<Lane>,
        udp: UdpConfig,
        timeout: Duration,
    ) -> CollectiveResult<Self> {
        let prev = (rank + world_size - 1) % world_size;
        let next = (rank + 1) % world_size;
        let io = |error| map_io(error, IoContext::Configure, next);
        let closing = Arc::new(AtomicBool::new(false));

        let (mut writers, spare_tx) = Writers::new(MESSAGE);
        for (index, lane) in to_next.into_iter().enumerate() {
            lane.socket.set_read_timeout(Some(TICK)).map_err(io)?;
            let (tx, rx) = channel();
            let spare_tx = spare_tx.clone();
            let failure = ErrorSlot::clone(&writers.failure);
            let outgoing = Outgoing::new(lane, udp, next, timeout, Arc::clone(&closing));
            thread::Builder::new()
                .name(format!("cetana-udp-send-{rank}.{index}"))
                .spawn(move || outgoing.run(rx, spare_tx, failure))
                .map_err(io)?;
            writers.commands.push(tx);
        }

        let (arrivals_tx, arrivals) = channel();
        let mut returns = Vec::with_capacity(from_prev.len());
        let mut receivers = Vec::with_capacity(from_prev.len());
        for (index, lane) in from_prev.into_iter().enumerate() {
            let (return_tx, return_rx) = channel();
            let arrivals_tx = arrivals_tx.clone();
            let incoming = Incoming::new(index, lane, prev);
            let closing = Arc::clone(&closing);
            let receiver = thread::Builder::new()
                .name(format!("cetana-udp-recv-{rank}.{index}"))
                .spawn(move || incoming.run(return_rx, arrivals_tx, closing))
                .map_err(io)?;
            receivers.push(receiver);
            returns.push(return_tx);
        }
        let early = (0..returns.len()).map(|_| VecDeque::new()).collect();

        Ok(Self {
            rank,
            world_size,
            prev,
            writers,
            returns,
            arrivals,
            early,
            timeout,
            closing,
            receivers,
            staging: Staging::default(),
        })
    }

    /// Receive a chunk of `len` bytes sent by [`Writers::send_chunk`], handing every
    /// message to `f` as `(writers, lane, offset, piece)`. A message that arrives ahead of
    /// its chunk waits in `early`. On an error from `f` the remaining messages are still
    /// drained so the lanes stay in step.
    fn receive(
        &mut self,
        kind: Kind,
        dtype: DType,
        len: usize,
        mut f: impl FnMut(&Writers, usize, usize, &[u8]) -> CollectiveResult<()>,
    ) -> CollectiveResult<()> {
        let Self {
            writers,
            returns,
            arrivals,
            early,
            timeout,
            prev,
            ..
        } = self;
        let mut tally = Tally::new(kind, dtype, len, returns.len());
        for (lane, queue) in early.iter_mut().enumerate() {
            while tally.left[lane] > 0 {
                let Some(piece) = queue.pop_front() else {
                    break;
                };
                tally.accept(lane, &piece, writers, &mut f);
                let _ = returns[lane].send(piece.payload);
            }
        }
        while tally.remaining > 0 {
            match arrivals.recv_timeout(*timeout) {
                Ok(Arrival::Piece { lane, piece }) => {
                    if lane >= tally.lanes {
                        continue;
                    }
                    if tally.left[lane] == 0 {
                        early[lane].push_back(piece);
                        continue;
                    }
                    tally.accept(lane, &piece, writers, &mut f);
                    let _ = returns[lane].send(piece.payload);
                }
                Ok(Arrival::Failed(error)) => return Err(error),
                Err(RecvTimeoutError::Timeout) => {
                    return Err(CollectiveError::Timeout { peer: *prev });
                }
                Err(RecvTimeoutError::Disconnected) => return Err(CollectiveError::GroupClosed),
            }
        }
        tally.outcome
    }
}

/// Progress of one chunk being received: messages still due and bytes taken per lane.
struct Tally {
    kind: Kind,
    dtype: DType,
    len: usize,
    lanes: usize,
    left: [usize; MAX_STREAMS],
    done: [usize; MAX_STREAMS],
    remaining: usize,
    outcome: CollectiveResult<()>,
}

impl Tally {
    fn new(kind: Kind, dtype: DType, len: usize, lanes: usize) -> Self {
        let mut left = [0usize; MAX_STREAMS];
        for (lane, count) in left.iter_mut().enumerate().take(lanes) {
            let (start, end) = stripe(len, lanes, lane);
            *count = (end - start).div_ceil(MESSAGE).max(1);
        }
        Self {
            kind,
            dtype,
            len,
            lanes,
            left,
            done: [0; MAX_STREAMS],
            remaining: left.iter().sum(),
            outcome: Ok(()),
        }
    }

    fn accept(
        &mut self,
        lane: usize,
        piece: &Piece,
        writers: &Writers,
        f: &mut impl FnMut(&Writers, usize, usize, &[u8]) -> CollectiveResult<()>,
    ) {
        let (start, end) = stripe(self.len, self.lanes, lane);
        let expect = MESSAGE.min(end - start - self.done[lane]);
        if self.outcome.is_ok() {
            self.outcome = if piece.kind != self.kind {
                Err(CollectiveError::UnexpectedFrame {
                    expected_kind: self.kind as u8,
                    got_kind: piece.kind as u8,
                    expected_seq: 0,
                    got_seq: 0,
                })
            } else if piece.dtype != self.dtype {
                Err(CollectiveError::DTypeMismatch {
                    expected: self.dtype,
                    got: piece.dtype,
                })
            } else if piece.payload.len() != expect {
                Err(CollectiveError::LengthMismatch {
                    expected: expect,
                    got: piece.payload.len(),
                })
            } else {
                f(writers, lane, start + self.done[lane], &piece.payload)
            };
        }
        self.done[lane] += expect;
        self.left[lane] -= 1;
        self.remaining -= 1;
    }
}

impl RingLink for UdpLink {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn send_bytes(&mut self, kind: Kind, dtype: DType, data: &[u8]) -> CollectiveResult<()> {
        self.writers.send_chunk(kind, dtype, data)
    }

    fn recv_bytes(
        &mut self,
        kind: Kind,
        dtype: DType,
        len: usize,
        f: &mut dyn FnMut(usize, &[u8]) -> CollectiveResult<()>,
    ) -> CollectiveResult<()> {
        self.receive(kind, dtype, len, |_, _, offset, piece| f(offset, piece))
    }

    fn flush_sent(&mut self) -> CollectiveResult<()> {
        self.writers.flush()
    }

    fn relay_bytes(
        &mut self,
        kind: Kind,
        dtype: DType,
        buf: &mut [u8],
        forward: bool,
    ) -> CollectiveResult<()> {
        self.receive(kind, dtype, buf.len(), |writers, lane, offset, piece| {
            buf[offset..offset + piece.len()].copy_from_slice(piece);
            if forward {
                writers.send_frame(lane, kind, dtype, writers.frame_from(piece))?;
            }
            Ok(())
        })
    }
}

impl StagedLink for UdpLink {
    fn staging(&mut self) -> &mut Staging {
        &mut self.staging
    }
}

fn send_port(
    stream: &mut TcpStream,
    cipher: &FrameCipher,
    port: u16,
    peer: usize,
) -> CollectiveResult<()> {
    let mut message = port.to_le_bytes().to_vec();
    let tag = cipher.seal(0, PORT_AAD, &mut message)?;
    message.extend_from_slice(&tag);
    write_all(stream, &message, IoContext::Handshake, peer)
}

fn read_port(stream: &mut TcpStream, cipher: &FrameCipher, peer: usize) -> CollectiveResult<u16> {
    let mut message = [0u8; 2 + TAG_LEN];
    read_exact(stream, &mut message, IoContext::Handshake, peer)?;
    let (port, tag) = message.split_at_mut(2);
    if !cipher.open(0, PORT_AAD, port, tag) {
        return Err(CollectiveError::FrameAuthFailed { peer });
    }
    Ok(u16::from_le_bytes([port[0], port[1]]))
}

/// A UDP socket on the interface `stream` runs over.
fn bind_beside(stream: &TcpStream, peer: usize) -> CollectiveResult<UdpSocket> {
    let io = |error| map_io(error, IoContext::Bind, peer);
    let local = stream.local_addr().map_err(io)?;
    UdpSocket::bind(SocketAddr::new(local.ip(), 0)).map_err(io)
}

fn local_port(socket: &UdpSocket, peer: usize) -> CollectiveResult<u16> {
    socket
        .local_addr()
        .map(|addr| addr.port())
        .map_err(|error| map_io(error, IoContext::Bind, peer))
}

/// Swap UDP ports over each lane's authenticated TCP connection, sealed with the lane's
/// keys at sequence 0, and connect the sockets. Every rank first sends all its client
/// ports, so the ring cannot deadlock.
fn open_lanes(
    config: &TcpConfig,
    to_next: Vec<RingStream>,
    from_prev: Vec<RingStream>,
    shaper: &dyn Fn() -> Shaper,
) -> CollectiveResult<(Vec<Lane>, Vec<Lane>)> {
    let world = config.world_size;
    let next = (config.rank + 1) % world;
    let prev = (config.rank + world - 1) % world;
    let mut outs = Vec::with_capacity(to_next.len());
    for (mut stream, session) in to_next {
        arm(&stream, config.connect_timeout)?;
        let socket = bind_beside(&stream, next)?;
        let data = session.cipher(UDP_DATA);
        let acks = session.cipher(UDP_ACKS);
        send_port(&mut stream, &data, local_port(&socket, next)?, next)?;
        outs.push((stream, socket, data, acks));
    }
    let mut from = Vec::with_capacity(from_prev.len());
    for (mut stream, session) in from_prev {
        arm(&stream, config.connect_timeout)?;
        let socket = bind_beside(&stream, prev)?;
        let data = session.cipher(UDP_DATA);
        let acks = session.cipher(UDP_ACKS);
        let port = read_port(&mut stream, &data, prev)?;
        send_port(&mut stream, &acks, local_port(&socket, prev)?, prev)?;
        from.push(lane(stream, socket, data, acks, port, prev, shaper())?);
    }
    let mut to = Vec::with_capacity(outs.len());
    for (mut stream, socket, data, acks) in outs {
        let port = read_port(&mut stream, &acks, next)?;
        to.push(lane(stream, socket, data, acks, port, next, shaper())?);
    }
    Ok((to, from))
}

fn lane(
    control: TcpStream,
    socket: UdpSocket,
    data: FrameCipher,
    acks: FrameCipher,
    port: u16,
    peer: usize,
    shaper: Shaper,
) -> CollectiveResult<Lane> {
    let io = |error| map_io(error, IoContext::Connect, peer);
    let remote = control.peer_addr().map_err(io)?;
    socket
        .connect(SocketAddr::new(remote.ip(), port))
        .map_err(io)?;
    control.set_nonblocking(true).map_err(io)?;
    Ok(Lane {
        socket,
        control,
        data,
        acks,
        shaper,
    })
}

fn open(
    config: &TcpConfig,
    udp: UdpConfig,
    shaper: &dyn Fn() -> Shaper,
) -> CollectiveResult<UdpLink> {
    let (to_next, from_prev) = ring_streams(config)?;
    let (to_next, from_prev) = open_lanes(config, to_next, from_prev, shaper)?;
    UdpLink::new(
        config.rank,
        config.world_size,
        to_next,
        from_prev,
        udp,
        config.collective_timeout,
    )
}

/// Join the group described by `config` and build this rank's ring links over UDP.
pub(super) fn connect(config: &TcpConfig, udp: UdpConfig) -> CollectiveResult<UdpLink> {
    open(config, udp, &Shaper::default)
}

/// [`connect`] with every datagram this rank sends passed through `chaos`.
#[cfg(test)]
pub(super) fn connect_lossy(
    config: &TcpConfig,
    udp: UdpConfig,
    chaos: Chaos,
) -> CollectiveResult<UdpLink> {
    open(config, udp, &|| Shaper::lossy(chaos))
}
