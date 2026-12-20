use std::cell::RefCell;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use log::warn;
use numina::DType;

use super::error::{CollectiveError, IoContext, Result};
use super::handshake::{
    Intro, Purpose, TcpConfig, arm, connect_handshake, encode_table, link_id, read_table,
    serve_handshakes,
};
use super::ring::RingLink;
use super::wire::{
    FrameCipher, HEADER_LEN, Kind, PIECE, TAG_LEN, decode_header, encode_header, map_io,
    read_exact, write_all,
};

enum Command {
    Frame {
        kind: Kind,
        dtype: DType,
        payload: Vec<u8>,
    },
    Flush(Sender<()>),
}

struct Request {
    kind: Kind,
    dtype: DType,
    len: usize,
}

enum Arrival {
    Piece {
        stream: usize,
        offset: usize,
        payload: Vec<u8>,
    },
    Done,
    Failed(CollectiveError),
}

type ErrorSlot = Arc<Mutex<Option<CollectiveError>>>;

/// One end of a TCP connection after its handshake, with the cipher for its frames.
pub(super) type Authed = (TcpStream, Option<FrameCipher>);

/// Host memory a collective stages tensors through; kept between calls so the hot path
/// allocates nothing once warm.
#[derive(Default)]
pub(super) struct Staging {
    pub(super) raw: Vec<u8>,
    pub(super) wire: Vec<u8>,
}

/// Byte range of stripe `index` when `len` bytes are split over `count` streams. Bounds
/// fall on multiples of 8 so no element is cut.
fn stripe(len: usize, count: usize, index: usize) -> (usize, usize) {
    let units = len / 8;
    let start = |i: usize| 8 * (i * (units / count) + i.min(units % count));
    let end = if index + 1 == count {
        len
    } else {
        start(index + 1)
    };
    (start(index), end)
}

/// Writer threads, one per stream to the next rank.
struct Writers {
    commands: Vec<Sender<Command>>,
    spare: Receiver<Vec<u8>>,
    failure: ErrorSlot,
}

impl Writers {
    fn take_failure(&self) -> Result<()> {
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

    fn command(&self, stream: usize, command: Command) -> Result<()> {
        self.take_failure()?;
        self.commands
            .get(stream)
            .ok_or(CollectiveError::GroupClosed)?
            .send(command)
            .map_err(|_| CollectiveError::GroupClosed)
    }

    fn send_frame(&self, stream: usize, kind: Kind, dtype: DType, payload: Vec<u8>) -> Result<()> {
        self.command(
            stream,
            Command::Frame {
                kind,
                dtype,
                payload,
            },
        )
    }

    /// Queue `data` on `stream` as pieces of at most [`PIECE`] bytes, at least one frame.
    fn send_chunk(&self, stream: usize, kind: Kind, dtype: DType, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return self.send_frame(stream, kind, dtype, Vec::new());
        }
        for piece in data.chunks(PIECE) {
            self.send_frame(stream, kind, dtype, self.frame_from(piece))?;
        }
        Ok(())
    }

    /// A frame payload holding `piece`, reusing a buffer a writer finished with.
    fn frame_from(&self, piece: &[u8]) -> Vec<u8> {
        let mut payload = self
            .spare
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(PIECE + TAG_LEN));
        payload.extend_from_slice(piece);
        payload
    }

    fn flush(&self) -> Result<()> {
        let (tx, rx) = channel();
        for stream in 0..self.commands.len() {
            self.command(stream, Command::Flush(tx.clone()))?;
        }
        for _ in 0..self.commands.len() {
            rx.recv().map_err(|_| CollectiveError::GroupClosed)?;
        }
        self.take_failure()
    }
}

/// Reader threads, one per stream from the previous rank, handing decrypted pieces back
/// over one channel.
struct Readers {
    requests: Vec<Sender<Request>>,
    returns: Vec<Sender<Vec<u8>>>,
    arrivals: Receiver<Arrival>,
}

/// One rank's two ring links: frames go to `next` through writer threads and arrive from
/// `prev` through reader threads, one of each per stream. A chunk is split into one
/// contiguous stripe per stream.
pub(super) struct TcpLink {
    pub(super) rank: usize,
    pub(super) world_size: usize,
    pub(super) next: usize,
    sockets: Vec<TcpStream>,
    writers: Writers,
    readers: Readers,
    threads: Vec<JoinHandle<()>>,
    pub(super) staging: Staging,
}

impl Drop for TcpLink {
    fn drop(&mut self) {
        for socket in &self.sockets {
            let _ = socket.shutdown(Shutdown::Both);
        }
        self.writers.commands.clear();
        self.readers.requests.clear();
        self.threads.clear();
    }
}

fn run_writer(
    mut stream: TcpStream,
    commands: Receiver<Command>,
    spare: Sender<Vec<u8>>,
    failure: ErrorSlot,
    peer: usize,
    cipher: Option<FrameCipher>,
) {
    let mut seq = 0u64;
    let mut failed = false;
    for command in commands {
        match command {
            Command::Frame {
                kind,
                dtype,
                payload,
            } => {
                if failed {
                    continue;
                }
                let mut payload = payload;
                let header = encode_header(kind, dtype, seq, payload.len());
                let sealed = match &cipher {
                    Some(cipher) => cipher
                        .seal(seq, &header, &mut payload)
                        .map(|tag| payload.extend_from_slice(&tag)),
                    None => Ok(()),
                };
                seq += 1;
                let result = sealed
                    .and_then(|()| write_all(&mut stream, &header, IoContext::WriteFrame, peer))
                    .and_then(|()| write_all(&mut stream, &payload, IoContext::WriteFrame, peer));
                if let Err(error) = result {
                    failed = true;
                    let mut slot = failure.lock().unwrap_or_else(PoisonError::into_inner);
                    slot.get_or_insert(error);
                }
                payload.clear();
                let _ = spare.send(payload);
            }
            Command::Flush(done) => {
                let _ = done.send(());
            }
        }
    }
}

struct Inbound {
    stream: TcpStream,
    cipher: Option<FrameCipher>,
    seq: u64,
    peer: usize,
}

impl Inbound {
    /// Read one frame matching `kind`/`dtype` whose payload is exactly `expect_len` bytes
    /// into `payload`.
    fn read_frame(
        &mut self,
        kind: Kind,
        dtype: DType,
        expect_len: usize,
        payload: &mut Vec<u8>,
    ) -> Result<()> {
        let mut raw = [0u8; HEADER_LEN];
        read_exact(&mut self.stream, &mut raw, IoContext::ReadFrame, self.peer)?;
        let header = decode_header(&raw)?;
        if header.len != expect_len {
            return Err(CollectiveError::LengthMismatch {
                expected: expect_len,
                got: header.len,
            });
        }
        let tag_len = if self.cipher.is_some() { TAG_LEN } else { 0 };
        payload.resize(header.len + tag_len, 0);
        read_exact(&mut self.stream, payload, IoContext::ReadFrame, self.peer)?;
        if let Some(cipher) = &self.cipher {
            let (body, tag) = payload.split_at_mut(header.len);
            if !cipher.open(self.seq, &raw, body, tag) {
                return Err(CollectiveError::FrameAuthFailed { peer: self.peer });
            }
        }
        payload.truncate(header.len);
        if header.kind != kind || header.seq != self.seq {
            return Err(CollectiveError::UnexpectedFrame {
                expected_kind: kind as u8,
                got_kind: header.kind as u8,
                expected_seq: self.seq,
                got_seq: header.seq,
            });
        }
        if header.dtype != dtype {
            return Err(CollectiveError::DTypeMismatch {
                expected: dtype,
                got: header.dtype,
            });
        }
        self.seq += 1;
        Ok(())
    }

    /// Read a stripe of `request.len` bytes framed like [`Writers::send_chunk`].
    fn read_stripe(
        &mut self,
        index: usize,
        request: &Request,
        returns: &Receiver<Vec<u8>>,
        arrivals: &SyncSender<Arrival>,
    ) -> Result<()> {
        let mut offset = 0;
        loop {
            let take = PIECE.min(request.len - offset);
            let mut payload = returns
                .try_recv()
                .unwrap_or_else(|_| Vec::with_capacity(PIECE + TAG_LEN));
            self.read_frame(request.kind, request.dtype, take, &mut payload)?;
            arrivals
                .send(Arrival::Piece {
                    stream: index,
                    offset,
                    payload,
                })
                .map_err(|_| CollectiveError::GroupClosed)?;
            offset += take;
            if offset >= request.len {
                return Ok(());
            }
        }
    }
}

fn run_reader(
    mut inbound: Inbound,
    index: usize,
    requests: Receiver<Request>,
    returns: Receiver<Vec<u8>>,
    arrivals: SyncSender<Arrival>,
) {
    for request in requests {
        let last = match inbound.read_stripe(index, &request, &returns, &arrivals) {
            Ok(()) => Arrival::Done,
            Err(error) => Arrival::Failed(error),
        };
        if arrivals.send(last).is_err() {
            return;
        }
    }
}

impl TcpLink {
    fn new(
        rank: usize,
        world_size: usize,
        to_next: Vec<Authed>,
        from_prev: Vec<Authed>,
    ) -> Result<Self> {
        let prev = (rank + world_size - 1) % world_size;
        let next = (rank + 1) % world_size;
        let io = |error| map_io(error, IoContext::Configure, next);
        let mut sockets = Vec::with_capacity(to_next.len() + from_prev.len());
        let mut threads = Vec::with_capacity(to_next.len() + from_prev.len());

        let (spare_tx, spare) = channel();
        let failure: ErrorSlot = Arc::new(Mutex::new(None));
        let mut commands = Vec::with_capacity(to_next.len());
        for (index, (stream, cipher)) in to_next.into_iter().enumerate() {
            sockets.push(stream.try_clone().map_err(io)?);
            let (tx, rx) = channel();
            let spare_tx = spare_tx.clone();
            let failure = Arc::clone(&failure);
            threads.push(
                thread::Builder::new()
                    .name(format!("cetana-tcp-writer-{rank}.{index}"))
                    .spawn(move || run_writer(stream, rx, spare_tx, failure, next, cipher))
                    .map_err(io)?,
            );
            commands.push(tx);
        }

        let (arrivals_tx, arrivals) = sync_channel(4 * from_prev.len());
        let mut requests = Vec::with_capacity(from_prev.len());
        let mut returns = Vec::with_capacity(from_prev.len());
        for (index, (stream, cipher)) in from_prev.into_iter().enumerate() {
            sockets.push(stream.try_clone().map_err(io)?);
            let (request_tx, request_rx) = channel();
            let (return_tx, return_rx) = channel();
            let arrivals_tx = arrivals_tx.clone();
            let inbound = Inbound {
                stream,
                cipher,
                seq: 0,
                peer: prev,
            };
            threads.push(
                thread::Builder::new()
                    .name(format!("cetana-tcp-reader-{rank}.{index}"))
                    .spawn(move || run_reader(inbound, index, request_rx, return_rx, arrivals_tx))
                    .map_err(io)?,
            );
            requests.push(request_tx);
            returns.push(return_tx);
        }

        Ok(Self {
            rank,
            world_size,
            next,
            sockets,
            writers: Writers {
                commands,
                spare,
                failure,
            },
            readers: Readers {
                requests,
                returns,
                arrivals,
            },
            threads,
            staging: Staging::default(),
        })
    }

    /// Queue `data` striped over the streams; never blocks on the network.
    pub(super) fn send_chunk(&self, kind: Kind, dtype: DType, data: &[u8]) -> Result<()> {
        let count = self.writers.commands.len();
        for index in 0..count {
            let (start, end) = stripe(data.len(), count, index);
            self.writers
                .send_chunk(index, kind, dtype, &data[start..end])?;
        }
        Ok(())
    }

    /// Block until every queued frame was written, reporting a write failure.
    pub(super) fn flush(&self) -> Result<()> {
        self.writers.flush()
    }

    /// Receive a chunk of `len` bytes sent by [`send_chunk`](Self::send_chunk), handing
    /// every frame to `f` as `(writers, stream, offset, piece)` in arrival order. On an
    /// error the remaining frames are still drained so the streams stay in step.
    fn receive(
        &mut self,
        kind: Kind,
        dtype: DType,
        len: usize,
        mut f: impl FnMut(&Writers, usize, usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let Self {
            readers, writers, ..
        } = self;
        let count = readers.requests.len();
        for (index, requests) in readers.requests.iter().enumerate() {
            let (start, end) = stripe(len, count, index);
            requests
                .send(Request {
                    kind,
                    dtype,
                    len: end - start,
                })
                .map_err(|_| CollectiveError::GroupClosed)?;
        }
        let mut outcome = Ok(());
        let mut running = count;
        while running > 0 {
            match readers.arrivals.recv() {
                Ok(Arrival::Piece {
                    stream,
                    offset,
                    payload,
                }) => {
                    if outcome.is_ok() {
                        let (start, _) = stripe(len, count, stream);
                        outcome = f(writers, stream, start + offset, &payload);
                    }
                    if let Some(returns) = readers.returns.get(stream) {
                        let _ = returns.send(payload);
                    }
                }
                Ok(Arrival::Done) => running -= 1,
                Ok(Arrival::Failed(error)) => {
                    running -= 1;
                    if outcome.is_ok() {
                        outcome = Err(error);
                    }
                }
                Err(_) => return Err(CollectiveError::GroupClosed),
            }
        }
        outcome
    }

    /// Receive a chunk into `buf`, forwarding each frame to the next rank on the same
    /// stream when `forward` is set.
    pub(super) fn relay(
        &mut self,
        kind: Kind,
        dtype: DType,
        buf: &mut [u8],
        forward: bool,
    ) -> Result<()> {
        self.receive(kind, dtype, buf.len(), |writers, stream, offset, piece| {
            buf[offset..offset + piece.len()].copy_from_slice(piece);
            if forward {
                writers.send_frame(stream, kind, dtype, writers.frame_from(piece))?;
            }
            Ok(())
        })
    }
}

impl RingLink for TcpLink {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn send_bytes(&mut self, kind: Kind, dtype: DType, data: &[u8]) -> Result<()> {
        self.send_chunk(kind, dtype, data)
    }

    fn recv_bytes(
        &mut self,
        kind: Kind,
        dtype: DType,
        len: usize,
        f: &mut dyn FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.receive(kind, dtype, len, |_, _, offset, piece| f(offset, piece))
    }

    fn flush_sent(&mut self) -> Result<()> {
        self.flush()
    }
}

/// Join the group described by `config` and build this rank's ring links.
pub(super) fn connect(config: &TcpConfig) -> Result<TcpLink> {
    config.validate()?;
    let world = config.world_size;
    let rank = config.rank;
    let deadline = Instant::now() + config.connect_timeout;
    let prev = (rank + world - 1) % world;
    let next = (rank + 1) % world;

    let (listener, table) = if rank == 0 {
        let listener =
            TcpListener::bind(config.master).map_err(|error| map_io(error, IoContext::Bind, 0))?;
        let table = rendezvous_master(&listener, config, deadline)?;
        (listener, table)
    } else {
        let bind_ip = if config.master.is_ipv4() {
            "0.0.0.0:0"
        } else {
            "[::]:0"
        };
        let listener =
            TcpListener::bind(bind_ip).map_err(|error| map_io(error, IoContext::Bind, rank))?;
        let port = listener
            .local_addr()
            .map_err(|error| map_io(error, IoContext::Bind, rank))?
            .port();
        let (mut stream, _) =
            connect_handshake(config.master, config, 0, Intro::join(port), deadline)?;
        let table = read_table(&mut stream, world, 0)?;
        (listener, table)
    };

    let next_addr = if next == 0 {
        config.master
    } else {
        table[next]
    };
    let (to_next, from_prev) = thread::scope(|scope| -> Result<(Vec<Authed>, Vec<Authed>)> {
        let incoming = scope.spawn(|| accept_ring(&listener, config, prev, deadline));
        let outgoing = connect_ring(next_addr, config, next, deadline);
        let incoming = incoming
            .join()
            .map_err(|_| CollectiveError::WorkerPanicked)?;
        Ok((outgoing?, incoming?))
    })?;
    for (stream, _) in to_next.iter().chain(&from_prev) {
        arm(stream, config.collective_timeout)?;
    }
    TcpLink::new(rank, world, to_next, from_prev)
}

fn rendezvous_master(
    listener: &TcpListener,
    config: &TcpConfig,
    deadline: Instant,
) -> Result<Vec<SocketAddr>> {
    let world = config.world_size;
    let table = RefCell::new(vec![None::<SocketAddr>; world]);
    let mut streams: Vec<Option<TcpStream>> = (0..world).map(|_| None).collect();
    table.borrow_mut()[0] = Some(config.master);
    let mut joined = 1;
    let missing = || {
        let table = table.borrow();
        (1..world).find(|r| table[*r].is_none()).unwrap_or(world)
    };
    if joined < world {
        serve_handshakes(listener, config, deadline, &missing, &mut |peer, ip| {
            if peer.purpose != Purpose::Join || peer.rank == 0 {
                warn!("rank {} sent an unexpected join request", peer.rank);
                return false;
            }
            if table.borrow()[peer.rank].is_some() {
                warn!("rank {} tried to join twice", peer.rank);
                return false;
            }
            let Some(ip) = ip else { return false };
            table.borrow_mut()[peer.rank] = Some(SocketAddr::new(ip, peer.listen_port));
            streams[peer.rank] = Some(peer.stream);
            joined += 1;
            joined == world
        })?;
    }
    let addrs: Vec<SocketAddr> = table.into_inner().into_iter().flatten().collect();
    if addrs.len() != world {
        return Err(CollectiveError::BadPeerTable {
            peers: addrs.len(),
            world_size: world,
        });
    }
    let encoded = encode_table(&addrs);
    for (rank, stream) in streams.iter_mut().enumerate() {
        if let Some(stream) = stream {
            write_all(stream, &encoded, IoContext::Handshake, rank)?;
        }
    }
    Ok(addrs)
}

/// Open `config.streams` connections to the next rank, all under one fresh link id.
fn connect_ring(
    addr: SocketAddr,
    config: &TcpConfig,
    next: usize,
    deadline: Instant,
) -> Result<Vec<Authed>> {
    let link = link_id()?;
    (0..config.streams)
        .map(|index| {
            let intro = Intro {
                purpose: Purpose::Ring,
                listen_port: 0,
                index,
                link,
            };
            connect_handshake(addr, config, next, intro, deadline)
        })
        .collect()
}

/// Accept every stream of the previous rank's link. The first stream fixes the link id;
/// a stream naming another link or a taken index is dropped.
fn accept_ring(
    listener: &TcpListener,
    config: &TcpConfig,
    prev: usize,
    deadline: Instant,
) -> Result<Vec<Authed>> {
    let mut slots: Vec<Option<Authed>> = (0..config.streams).map(|_| None).collect();
    let mut link = None;
    let mut filled = 0;
    serve_handshakes(listener, config, deadline, &|| prev, &mut |peer, _| {
        if peer.purpose != Purpose::Ring || peer.rank != prev {
            warn!("rank {} sent an unexpected ring request", peer.rank);
            return false;
        }
        let Some(slot) = slots.get_mut(peer.index) else {
            return false;
        };
        if *link.get_or_insert(peer.link) != peer.link || slot.is_some() {
            warn!("rank {} sent a stream outside its link", peer.rank);
            return false;
        }
        *slot = Some((peer.stream, peer.cipher));
        filled += 1;
        filled == config.streams
    })?;
    slots
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or(CollectiveError::Timeout { peer: prev })
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::time::Duration;

    use super::*;
    use crate::collective::wire::{FRAME_CAP, FRAME_MAGIC};

    fn pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        (client, server)
    }

    fn recv_frame(link: &mut TcpLink, kind: Kind, dtype: DType, len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; len];
        link.recv_bytes(kind, dtype, len, &mut |offset, piece| {
            out[offset..offset + piece.len()].copy_from_slice(piece);
            Ok(())
        })?;
        Ok(out)
    }

    fn link_with_feeder() -> (TcpLink, TcpStream) {
        let (feeder, from_prev) = pair();
        let (to_next, _sink) = pair();
        from_prev
            .set_read_timeout(Some(Duration::from_millis(300)))
            .unwrap();
        (
            TcpLink::new(0, 2, vec![(to_next, None)], vec![(from_prev, None)]).unwrap(),
            feeder,
        )
    }

    fn feed(
        stream: &mut TcpStream,
        kind: Kind,
        dtype: DType,
        seq: u64,
        len: usize,
        payload: &[u8],
    ) {
        let mut raw = encode_header(kind, dtype, seq, len).to_vec();
        raw.extend_from_slice(payload);
        stream.write_all(&raw).unwrap();
    }

    fn keyed_link() -> (TcpLink, TcpStream) {
        let (feeder, from_prev) = pair();
        let (to_next, _sink) = pair();
        from_prev
            .set_read_timeout(Some(Duration::from_millis(300)))
            .unwrap();
        let cipher = FrameCipher::new([3; 32]);
        (
            TcpLink::new(0, 2, vec![(to_next, None)], vec![(from_prev, Some(cipher))]).unwrap(),
            feeder,
        )
    }

    fn sealed(key: u8, seq: u64, payload: &[u8]) -> Vec<u8> {
        let header = encode_header(Kind::AllGather, DType::F32, seq, payload.len());
        let mut body = payload.to_vec();
        let tag = FrameCipher::new([key; 32])
            .seal(seq, &header, &mut body)
            .unwrap();
        let mut raw = header.to_vec();
        raw.extend_from_slice(&body);
        raw.extend_from_slice(&tag);
        raw
    }

    fn rejected(link: &mut TcpLink) -> bool {
        matches!(
            recv_frame(link, Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::FrameAuthFailed { peer: 1 })
        )
    }

    #[test]
    fn sealed_frames_round_trip_and_reject_tampering_replay_reorder_and_wrong_key() {
        let (mut link, mut feeder) = keyed_link();
        let first = sealed(3, 0, &[1, 2, 3, 4]);
        assert_ne!(first[HEADER_LEN..HEADER_LEN + 4], [1, 2, 3, 4]);
        feeder.write_all(&first).unwrap();
        feeder.write_all(&sealed(3, 1, &[5, 6, 7, 8])).unwrap();
        assert_eq!(
            recv_frame(&mut link, Kind::AllGather, DType::F32, 4).unwrap(),
            [1, 2, 3, 4]
        );
        assert_eq!(
            recv_frame(&mut link, Kind::AllGather, DType::F32, 4).unwrap(),
            [5, 6, 7, 8]
        );
        feeder.write_all(&first).unwrap();
        assert!(rejected(&mut link));

        let (mut link, mut feeder) = keyed_link();
        feeder.write_all(&sealed(3, 1, &[5, 6, 7, 8])).unwrap();
        assert!(rejected(&mut link));

        let (mut link, mut feeder) = keyed_link();
        feeder.write_all(&sealed(4, 0, &[1, 2, 3, 4])).unwrap();
        assert!(rejected(&mut link));

        for at in [8, HEADER_LEN + 1, HEADER_LEN + 4 + 3] {
            let (mut link, mut feeder) = keyed_link();
            let mut raw = sealed(3, 0, &[1, 2, 3, 4]);
            raw[at] ^= 1;
            feeder.write_all(&raw).unwrap();
            assert!(rejected(&mut link));
        }
    }

    #[test]
    fn ring_streams_must_share_one_link() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let config = move |rank| TcpConfig {
            streams: 2,
            ..TcpConfig::new(addr, rank, 2, [6; 32])
        };
        let deadline = Instant::now() + Duration::from_secs(1);
        let server = thread::spawn(move || accept_ring(&listener, &config(0), 1, deadline));
        let mut clients = Vec::new();
        for (index, link) in [(0, [1; 16]), (1, [2; 16]), (0, [1; 16])] {
            let intro = Intro {
                purpose: Purpose::Ring,
                listen_port: 0,
                index,
                link,
            };
            clients.push(connect_handshake(addr, &config(1), 0, intro, deadline).unwrap());
        }
        assert!(matches!(
            server.join().unwrap(),
            Err(CollectiveError::Timeout { peer: 1 })
        ));
    }

    #[test]
    fn malformed_frames_are_rejected() {
        let (mut link, mut feeder) = link_with_feeder();
        feed(&mut feeder, Kind::AllGather, DType::F32, 0, 4, &[0; 4]);
        assert!(matches!(
            recv_frame(&mut link, Kind::ReduceScatter, DType::F32, 4),
            Err(CollectiveError::UnexpectedFrame { .. })
        ));

        let (mut link, mut feeder) = link_with_feeder();
        feed(&mut feeder, Kind::AllGather, DType::F32, 5, 4, &[0; 4]);
        assert!(matches!(
            recv_frame(&mut link, Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::UnexpectedFrame {
                expected_seq: 0,
                got_seq: 5,
                ..
            })
        ));

        let (mut link, mut feeder) = link_with_feeder();
        feed(&mut feeder, Kind::AllGather, DType::I32, 0, 4, &[0; 4]);
        assert!(matches!(
            recv_frame(&mut link, Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::DTypeMismatch { .. })
        ));

        let (mut link, mut feeder) = link_with_feeder();
        feed(&mut feeder, Kind::AllGather, DType::F32, 0, 8, &[0; 8]);
        assert!(matches!(
            recv_frame(&mut link, Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::LengthMismatch {
                expected: 4,
                got: 8
            })
        ));

        let (mut link, mut feeder) = link_with_feeder();
        feed(
            &mut feeder,
            Kind::AllGather,
            DType::F32,
            0,
            FRAME_CAP + 1,
            &[],
        );
        assert!(matches!(
            recv_frame(&mut link, Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::FrameTooLarge { .. })
        ));

        let (mut link, mut feeder) = link_with_feeder();
        let mut junk = [0xabu8; HEADER_LEN];
        junk[..4].copy_from_slice(b"HTTP");
        feeder.write_all(&junk).unwrap();
        assert!(matches!(
            recv_frame(&mut link, Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::BadMagic { .. })
        ));
        assert_eq!(FRAME_MAGIC, *b"CTNF");
    }

    #[test]
    fn silent_and_vanished_peers_error_out() {
        let (mut link, feeder) = link_with_feeder();
        assert!(matches!(
            recv_frame(&mut link, Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::Timeout { peer: 1 })
        ));
        drop(feeder);
        assert!(matches!(
            recv_frame(&mut link, Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::PeerClosed { peer: 1 })
        ));
    }

    #[test]
    fn truncated_frame_body_is_a_closed_peer() {
        let (mut link, mut feeder) = link_with_feeder();
        feed(&mut feeder, Kind::AllGather, DType::F32, 0, 8, &[0; 3]);
        drop(feeder);
        assert!(matches!(
            recv_frame(&mut link, Kind::AllGather, DType::F32, 8),
            Err(CollectiveError::PeerClosed { .. })
        ));
    }
}
