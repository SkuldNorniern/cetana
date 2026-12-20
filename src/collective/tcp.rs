use std::cell::RefCell;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use log::warn;
use numina::DType;

use super::error::{CollectiveError, IoContext, Result};
use super::handshake::{
    Purpose, TcpConfig, arm, connect_handshake, encode_table, read_table, serve_handshakes,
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

type ErrorSlot = Arc<Mutex<Option<CollectiveError>>>;

/// Host memory a collective stages tensors through; kept between calls so the hot path
/// allocates nothing once warm.
#[derive(Default)]
pub(super) struct Staging {
    pub(super) raw: Vec<u8>,
    pub(super) wire: Vec<u8>,
}

/// One rank's two ring links: frames go to `next` through a writer thread and arrive from `prev`.
pub(super) struct TcpLink {
    pub(super) rank: usize,
    pub(super) world_size: usize,
    pub(super) prev: usize,
    pub(super) next: usize,
    reader: TcpStream,
    shutdown: TcpStream,
    recv_cipher: Option<FrameCipher>,
    scratch: Vec<u8>,
    commands: Option<Sender<Command>>,
    failure: ErrorSlot,
    writer: Option<JoinHandle<()>>,
    recv_seq: u64,
    spare: Receiver<Vec<u8>>,
    pub(super) staging: Staging,
}

impl Drop for TcpLink {
    fn drop(&mut self) {
        let _ = self.shutdown.shutdown(Shutdown::Both);
        let _ = self.reader.shutdown(Shutdown::Both);
        self.commands.take();
        self.writer.take();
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

impl TcpLink {
    fn new(
        rank: usize,
        world_size: usize,
        to_next: TcpStream,
        from_prev: TcpStream,
        send_cipher: Option<FrameCipher>,
        recv_cipher: Option<FrameCipher>,
    ) -> Result<Self> {
        let prev = (rank + world_size - 1) % world_size;
        let next = (rank + 1) % world_size;
        let io = |error| map_io(error, IoContext::Configure, next);
        let shutdown = to_next.try_clone().map_err(io)?;
        let (tx, rx) = channel();
        let (spare_tx, spare) = channel();
        let failure: ErrorSlot = Arc::new(Mutex::new(None));
        let writer = thread::Builder::new()
            .name(format!("cetana-tcp-writer-{rank}"))
            .spawn({
                let failure = Arc::clone(&failure);
                move || run_writer(to_next, rx, spare_tx, failure, next, send_cipher)
            })
            .map_err(io)?;
        Ok(Self {
            rank,
            world_size,
            prev,
            next,
            reader: from_prev,
            shutdown,
            recv_cipher,
            scratch: Vec::new(),
            commands: Some(tx),
            failure,
            writer: Some(writer),
            recv_seq: 0,
            spare,
            staging: Staging::default(),
        })
    }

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

    fn command(&self, command: Command) -> Result<()> {
        self.take_failure()?;
        self.commands
            .as_ref()
            .ok_or(CollectiveError::GroupClosed)?
            .send(command)
            .map_err(|_| CollectiveError::GroupClosed)
    }

    /// Queue one frame; never blocks on the network.
    pub(super) fn send_frame(&self, kind: Kind, dtype: DType, payload: Vec<u8>) -> Result<()> {
        self.command(Command::Frame {
            kind,
            dtype,
            payload,
        })
    }

    /// Queue `data` as pieces of at most [`PIECE`] bytes, at least one frame.
    pub(super) fn send_chunk(&self, kind: Kind, dtype: DType, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return self.send_frame(kind, dtype, Vec::new());
        }
        for piece in data.chunks(PIECE) {
            self.send_frame(kind, dtype, self.frame_from(piece))?;
        }
        Ok(())
    }

    /// A frame payload holding `piece`, reusing a buffer the writer finished with.
    pub(super) fn frame_from(&self, piece: &[u8]) -> Vec<u8> {
        let mut payload = self
            .spare
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(PIECE + TAG_LEN));
        payload.extend_from_slice(piece);
        payload
    }

    /// Block until every queued frame was written, reporting a write failure.
    pub(super) fn flush(&self) -> Result<()> {
        let (tx, rx) = channel();
        self.command(Command::Flush(tx))?;
        rx.recv().map_err(|_| CollectiveError::GroupClosed)?;
        self.take_failure()
    }

    /// Read one frame matching `kind`/`dtype` whose payload is exactly `expect_len` bytes.
    pub(super) fn recv_frame(
        &mut self,
        kind: Kind,
        dtype: DType,
        expect_len: usize,
    ) -> Result<&[u8]> {
        let mut raw = [0u8; HEADER_LEN];
        read_exact(&mut self.reader, &mut raw, IoContext::ReadFrame, self.prev)?;
        let header = decode_header(&raw)?;
        if header.len != expect_len {
            return Err(CollectiveError::LengthMismatch {
                expected: expect_len,
                got: header.len,
            });
        }
        let tag_len = if self.recv_cipher.is_some() {
            TAG_LEN
        } else {
            0
        };
        self.scratch.resize(header.len + tag_len, 0);
        read_exact(
            &mut self.reader,
            &mut self.scratch,
            IoContext::ReadFrame,
            self.prev,
        )?;
        if let Some(cipher) = &self.recv_cipher {
            let (payload, tag) = self.scratch.split_at_mut(header.len);
            if !cipher.open(self.recv_seq, &raw, payload, tag) {
                return Err(CollectiveError::FrameAuthFailed { peer: self.prev });
            }
        }
        if header.kind != kind || header.seq != self.recv_seq {
            return Err(CollectiveError::UnexpectedFrame {
                expected_kind: kind as u8,
                got_kind: header.kind as u8,
                expected_seq: self.recv_seq,
                got_seq: header.seq,
            });
        }
        if header.dtype != dtype {
            return Err(CollectiveError::DTypeMismatch {
                expected: dtype,
                got: header.dtype,
            });
        }
        self.recv_seq += 1;
        Ok(&self.scratch[..header.len])
    }

    /// Receive a chunk of `len` bytes framed like [`send_chunk`](Self::send_chunk), handing each piece to `f`.
    pub(super) fn recv_chunk(
        &mut self,
        kind: Kind,
        dtype: DType,
        len: usize,
        mut f: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        if len == 0 {
            self.recv_frame(kind, dtype, 0)?;
            return Ok(());
        }
        let mut offset = 0;
        while offset < len {
            let take = PIECE.min(len - offset);
            let piece = self.recv_frame(kind, dtype, take)?;
            f(offset, piece)?;
            offset += take;
        }
        Ok(())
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
        self.recv_chunk(kind, dtype, len, f)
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
            connect_handshake(config.master, config, 0, Purpose::Join, port, deadline)?;
        let table = read_table(&mut stream, world, 0)?;
        (listener, table)
    };

    let next_addr = if next == 0 {
        config.master
    } else {
        table[next]
    };
    let accepted = thread::scope(|scope| -> Result<Ring> {
        let incoming = scope.spawn(|| accept_ring(&listener, config, prev, deadline));
        let outgoing = connect_handshake(next_addr, config, next, Purpose::Ring, 0, deadline);
        let incoming = incoming
            .join()
            .map_err(|_| CollectiveError::WorkerPanicked)?;
        Ok((outgoing?, incoming?))
    })?;
    let ((to_next, send_cipher), (from_prev, recv_cipher)) = accepted;
    for stream in [&to_next, &from_prev] {
        arm(stream, config.collective_timeout)?;
    }
    TcpLink::new(rank, world, to_next, from_prev, send_cipher, recv_cipher)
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

type Authed = (TcpStream, Option<FrameCipher>);
type Ring = (Authed, Authed);

fn accept_ring(
    listener: &TcpListener,
    config: &TcpConfig,
    prev: usize,
    deadline: Instant,
) -> Result<Authed> {
    let mut found = None;
    serve_handshakes(listener, config, deadline, &|| prev, &mut |peer, _| {
        if peer.purpose == Purpose::Ring && peer.rank == prev {
            found = Some((peer.stream, peer.cipher));
            return true;
        }
        warn!("rank {} sent an unexpected ring request", peer.rank);
        false
    })?;
    found.ok_or(CollectiveError::Timeout { peer: prev })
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

    fn link_with_feeder() -> (TcpLink, TcpStream) {
        let (feeder, from_prev) = pair();
        let (to_next, _sink) = pair();
        from_prev
            .set_read_timeout(Some(Duration::from_millis(300)))
            .unwrap();
        (
            TcpLink::new(0, 2, to_next, from_prev, None, None).unwrap(),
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
            TcpLink::new(0, 2, to_next, from_prev, None, Some(cipher)).unwrap(),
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
            link.recv_frame(Kind::AllGather, DType::F32, 4),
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
            link.recv_frame(Kind::AllGather, DType::F32, 4).unwrap(),
            [1, 2, 3, 4]
        );
        assert_eq!(
            link.recv_frame(Kind::AllGather, DType::F32, 4).unwrap(),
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
    fn malformed_frames_are_rejected() {
        let (mut link, mut feeder) = link_with_feeder();
        feed(&mut feeder, Kind::AllGather, DType::F32, 0, 4, &[0; 4]);
        assert!(matches!(
            link.recv_frame(Kind::ReduceScatter, DType::F32, 4),
            Err(CollectiveError::UnexpectedFrame { .. })
        ));

        let (mut link, mut feeder) = link_with_feeder();
        feed(&mut feeder, Kind::AllGather, DType::F32, 5, 4, &[0; 4]);
        assert!(matches!(
            link.recv_frame(Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::UnexpectedFrame {
                expected_seq: 0,
                got_seq: 5,
                ..
            })
        ));

        let (mut link, mut feeder) = link_with_feeder();
        feed(&mut feeder, Kind::AllGather, DType::I32, 0, 4, &[0; 4]);
        assert!(matches!(
            link.recv_frame(Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::DTypeMismatch { .. })
        ));

        let (mut link, mut feeder) = link_with_feeder();
        feed(&mut feeder, Kind::AllGather, DType::F32, 0, 8, &[0; 8]);
        assert!(matches!(
            link.recv_frame(Kind::AllGather, DType::F32, 4),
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
            link.recv_frame(Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::FrameTooLarge { .. })
        ));

        let (mut link, mut feeder) = link_with_feeder();
        let mut junk = [0xabu8; HEADER_LEN];
        junk[..4].copy_from_slice(b"HTTP");
        feeder.write_all(&junk).unwrap();
        assert!(matches!(
            link.recv_frame(Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::BadMagic { .. })
        ));
        assert_eq!(FRAME_MAGIC, *b"CTNF");
    }

    #[test]
    fn silent_and_vanished_peers_error_out() {
        let (mut link, feeder) = link_with_feeder();
        assert!(matches!(
            link.recv_frame(Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::Timeout { peer: 1 })
        ));
        drop(feeder);
        assert!(matches!(
            link.recv_frame(Kind::AllGather, DType::F32, 4),
            Err(CollectiveError::PeerClosed { peer: 1 })
        ));
    }

    #[test]
    fn truncated_frame_body_is_a_closed_peer() {
        let (mut link, mut feeder) = link_with_feeder();
        feed(&mut feeder, Kind::AllGather, DType::F32, 0, 8, &[0; 3]);
        drop(feeder);
        assert!(matches!(
            link.recv_frame(Kind::AllGather, DType::F32, 8),
            Err(CollectiveError::PeerClosed { .. })
        ));
    }
}
