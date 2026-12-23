use std::env::var;
use std::fs::read;
use std::hint::spin_loop;
use std::io::ErrorKind;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use numina::DType;

use super::error::{CollectiveError, CollectiveResult, IoContext, ShmField};
use super::handshake::{SHM_ACK, SHM_OFFER, TcpConfig, arm, env_number, link_id};
use super::lanes::Staging;
use super::ring::{RingLink, StagedLink};
use super::segment::{Layout, Segment, Word, wait, wake};
use super::sha256::{ct_eq, hmac_sha256};
use super::tcp::ring_streams;
use super::wire::{FrameCipher, Kind, TAG_LEN, dtype_from_code, map_io, read_exact, write_all};

/// Settings for carrying collective data through shared memory between processes on one
/// machine; see [`TcpConfig::shm`].
///
/// Each ring link is a ring of slots in a POSIX shared-memory segment that the sending rank
/// creates with mode 0600 under a random name and unlinks once the receiver has mapped it.
/// Data is not encrypted: it never leaves the machine and only this user can map it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShmConfig {
    /// Slots per ring link, 2 to 64.
    pub slots: usize,
    /// Bytes per slot, a whole number of 4 KiB pages up to 64 MiB.
    pub slot_bytes: usize,
}

impl Default for ShmConfig {
    fn default() -> Self {
        Self {
            slots: 4,
            slot_bytes: 1 << 20,
        }
    }
}

impl ShmConfig {
    /// Defaults, overridden by `CETANA_SHM_SLOTS` and `CETANA_SHM_SLOT_BYTES`.
    pub fn from_env() -> CollectiveResult<Self> {
        let mut config = Self::default();
        for (name, field) in [
            ("CETANA_SHM_SLOTS", &mut config.slots),
            ("CETANA_SHM_SLOT_BYTES", &mut config.slot_bytes),
        ] {
            if var(name).is_ok() {
                *field = env_number(name)?;
            }
        }
        config.validate()?;
        Ok(config)
    }

    pub(super) fn validate(&self) -> CollectiveResult<()> {
        if self.layout().valid() {
            Ok(())
        } else {
            Err(CollectiveError::BadShmLayout {
                slots: self.slots,
                slot_bytes: self.slot_bytes,
            })
        }
    }

    fn layout(&self) -> Layout {
        Layout {
            slots: self.slots,
            slot_bytes: self.slot_bytes,
        }
    }
}

const SPINS: usize = 1 << 12;
const SLICE: Duration = Duration::from_millis(10);
const NAME_PREFIX: &str = "/cetana-";
const NAME_LEN: usize = NAME_PREFIX.len() + 32;
const HOST_LEN: usize = 32;
const OFFER_LEN: usize = HOST_LEN + NAME_LEN + 8;
const SEALED_AAD: &[u8] = b"cetana shm";

fn tag(kind: Kind, dtype: DType) -> u32 {
    u32::from(kind as u8) | u32::from(dtype as u8) << 8
}

/// One end of a ring link's segment: the producer side of the link to the next rank or the
/// consumer side of the link from the previous one. `count` is this end's own counter,
/// the head for a producer and the tail for a consumer, and `index` the slot it is at.
struct Endpoint {
    segment: Segment,
    control: TcpStream,
    peer: usize,
    count: u32,
    index: usize,
}

impl Drop for Endpoint {
    fn drop(&mut self) {
        self.segment.word(Word::Closed).store(1, Ordering::SeqCst);
        wake(self.segment.word(Word::Head));
        wake(self.segment.word(Word::Tail));
    }
}

impl Endpoint {
    fn new(segment: Segment, control: TcpStream, peer: usize) -> Self {
        Self {
            segment,
            control,
            peer,
            count: 0,
            index: 0,
        }
    }

    /// Wait until `ready` holds for `word`, spinning briefly before sleeping on it. `None`
    /// means `abort` was raised by the other half of an exchange.
    fn wait(
        &self,
        word: Word,
        waiting: Word,
        ready: impl Fn(u32) -> bool,
        abort: &AtomicBool,
        timeout: Duration,
    ) -> CollectiveResult<Option<u32>> {
        let value = self.segment.word(word);
        for _ in 0..SPINS {
            let seen = value.load(Ordering::Acquire);
            if ready(seen) {
                return Ok(Some(seen));
            }
            spin_loop();
        }
        let flag = self.segment.word(waiting);
        let deadline = Instant::now() + timeout;
        loop {
            flag.store(1, Ordering::SeqCst);
            let seen = value.load(Ordering::SeqCst);
            if ready(seen) {
                return Ok(Some(seen));
            }
            if abort.load(Ordering::Relaxed) {
                return Ok(None);
            }
            if self.segment.word(Word::Closed).load(Ordering::Acquire) != 0
                || !control_open(&self.control)
            {
                return Err(CollectiveError::PeerClosed { peer: self.peer });
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(CollectiveError::Timeout { peer: self.peer });
            }
            wait(value, seen, left.min(SLICE));
        }
    }

    fn publish(&mut self, word: Word, waiting: Word) {
        let slots = self.segment.layout().slots;
        self.count = self.count.wrapping_add(1);
        self.index = (self.index + 1) % slots;
        self.segment.word(word).store(self.count, Ordering::SeqCst);
        if self.segment.word(waiting).swap(0, Ordering::SeqCst) != 0 {
            wake(self.segment.word(word));
        }
    }

    /// Copy `piece` into the next free slot and publish it; false when aborted.
    fn push(
        &mut self,
        kind: Kind,
        dtype: DType,
        piece: &[u8],
        abort: &AtomicBool,
        timeout: Duration,
    ) -> CollectiveResult<bool> {
        let slots = self.segment.layout().slots as u32;
        let head = self.count;
        let full = |tail: u32| head.wrapping_sub(tail) == slots;
        let Some(tail) = self.wait(Word::Tail, Word::TailWaiting, |t| !full(t), abort, timeout)?
        else {
            return Ok(false);
        };
        if head.wrapping_sub(tail) > slots {
            return Err(CollectiveError::ShmCorrupt {
                field: ShmField::Counter,
            });
        }
        self.segment.fill(self.index, piece)?;
        let (len, code) = self.segment.meta(self.index)?;
        len.store(piece.len() as u32, Ordering::Relaxed);
        code.store(tag(kind, dtype), Ordering::Relaxed);
        self.publish(Word::Head, Word::HeadWaiting);
        Ok(true)
    }

    /// Hand the next published slot, which must hold `expect` bytes of `kind` and `dtype`,
    /// to `f` in place and release it; false when aborted.
    fn pop(
        &mut self,
        kind: Kind,
        dtype: DType,
        expect: usize,
        abort: &AtomicBool,
        timeout: Duration,
        f: &mut dyn FnMut(&[u8]) -> CollectiveResult<()>,
    ) -> CollectiveResult<bool> {
        let slots = self.segment.layout().slots as u32;
        let tail = self.count;
        let Some(head) = self.wait(Word::Head, Word::HeadWaiting, |h| h != tail, abort, timeout)?
        else {
            return Ok(false);
        };
        if head.wrapping_sub(tail) > slots {
            return Err(CollectiveError::ShmCorrupt {
                field: ShmField::Counter,
            });
        }
        let (len, code) = self.segment.meta(self.index)?;
        let len = len.load(Ordering::Relaxed) as usize;
        let code = code.load(Ordering::Relaxed);
        let piece = self.segment.slot(self.index, len)?;
        let got = Kind::from_code(code as u8)?;
        if got != kind {
            return Err(CollectiveError::UnexpectedFrame {
                expected_kind: kind as u8,
                got_kind: got as u8,
                expected_seq: u64::from(tail),
                got_seq: u64::from(tail),
            });
        }
        let got = dtype_from_code((code >> 8) as u8)?;
        if got != dtype {
            return Err(CollectiveError::DTypeMismatch {
                expected: dtype,
                got,
            });
        }
        if len != expect {
            return Err(CollectiveError::LengthMismatch {
                expected: expect,
                got: len,
            });
        }
        f(piece)?;
        self.publish(Word::Tail, Word::TailWaiting);
        Ok(true)
    }

    /// Send `data` as slot-sized pieces, at least one.
    fn send_chunk(
        &mut self,
        kind: Kind,
        dtype: DType,
        data: &[u8],
        abort: &AtomicBool,
        timeout: Duration,
    ) -> CollectiveResult<()> {
        if data.is_empty() {
            self.push(kind, dtype, data, abort, timeout)?;
            return Ok(());
        }
        for piece in data.chunks(self.segment.layout().slot_bytes) {
            if !self.push(kind, dtype, piece, abort, timeout)? {
                break;
            }
        }
        Ok(())
    }

    /// Receive `len` bytes sent by [`send_chunk`](Self::send_chunk), handing each piece to `f`
    /// as `(offset, piece)`.
    fn recv_chunk(
        &mut self,
        kind: Kind,
        dtype: DType,
        len: usize,
        abort: &AtomicBool,
        timeout: Duration,
        f: &mut dyn FnMut(usize, &[u8]) -> CollectiveResult<()>,
    ) -> CollectiveResult<()> {
        let size = self.segment.layout().slot_bytes;
        let mut offset = 0;
        loop {
            let expect = size.min(len - offset);
            let mut at = |piece: &[u8]| f(offset, piece);
            if !self.pop(kind, dtype, expect, abort, timeout, &mut at)? {
                return Ok(());
            }
            offset += expect;
            if offset >= len {
                return Ok(());
            }
        }
    }
}

/// One rank's two ring links over shared memory: a segment it fills for the next rank and
/// one it drains from the previous rank. Each keeps the authenticated TCP connection it
/// was agreed over open, so a peer that dies is noticed when that connection closes.
pub(super) struct ShmLink {
    rank: usize,
    world_size: usize,
    out: Endpoint,
    inc: Endpoint,
    timeout: Duration,
    staging: Staging,
    #[cfg(test)]
    names: [String; 2],
}

impl RingLink for ShmLink {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn send_bytes(&mut self, kind: Kind, dtype: DType, data: &[u8]) -> CollectiveResult<()> {
        let never = AtomicBool::new(false);
        self.out.send_chunk(kind, dtype, data, &never, self.timeout)
    }

    fn recv_bytes(
        &mut self,
        kind: Kind,
        dtype: DType,
        len: usize,
        f: &mut dyn FnMut(usize, &[u8]) -> CollectiveResult<()>,
    ) -> CollectiveResult<()> {
        let never = AtomicBool::new(false);
        self.inc
            .recv_chunk(kind, dtype, len, &never, self.timeout, f)
    }

    fn flush_sent(&mut self) -> CollectiveResult<()> {
        Ok(())
    }

    /// Fill the outgoing ring on a helper thread while this one drains the incoming ring,
    /// since every rank sends a chunk larger than its ring before it receives.
    fn exchange(
        &mut self,
        kind: Kind,
        dtype: DType,
        data: &[u8],
        len: usize,
        f: &mut dyn FnMut(usize, &[u8]) -> CollectiveResult<()>,
    ) -> CollectiveResult<()> {
        let Self {
            out,
            inc,
            timeout,
            rank,
            ..
        } = self;
        let timeout = *timeout;
        let abort = AtomicBool::new(false);
        let peer = out.peer;
        thread::scope(|scope| {
            let abort = &abort;
            let producer = thread::Builder::new()
                .name(format!("cetana-shm-send-{rank}"))
                .spawn_scoped(scope, move || {
                    let sent = out.send_chunk(kind, dtype, data, abort, timeout);
                    if sent.is_err() {
                        abort.store(true, Ordering::Relaxed);
                    }
                    sent
                })
                .map_err(|error| map_io(error, IoContext::Configure, peer))?;
            let received = inc.recv_chunk(kind, dtype, len, abort, timeout, f);
            if received.is_err() {
                abort.store(true, Ordering::Relaxed);
            }
            let sent = producer
                .join()
                .unwrap_or(Err(CollectiveError::WorkerPanicked));
            received.and(sent)
        })
    }

    fn relay_bytes(
        &mut self,
        kind: Kind,
        dtype: DType,
        buf: &mut [u8],
        forward: bool,
    ) -> CollectiveResult<()> {
        let Self {
            out, inc, timeout, ..
        } = self;
        let never = AtomicBool::new(false);
        let len = buf.len();
        inc.recv_chunk(kind, dtype, len, &never, *timeout, &mut |offset, piece| {
            buf[offset..offset + piece.len()].copy_from_slice(piece);
            if forward {
                out.push(kind, dtype, piece, &never, *timeout)?;
            }
            Ok(())
        })
    }
}

impl StagedLink for ShmLink {
    fn staging(&mut self) -> &mut Staging {
        &mut self.staging
    }
}

/// Identity of the running machine and boot, the same for every process on it.
fn host_id() -> [u8; HOST_LEN] {
    let machine = read("/etc/machine-id").unwrap_or_default();
    let boot = read("/proc/sys/kernel/random/boot_id").unwrap_or_default();
    hmac_sha256(b"cetana host", &[&machine, &boot])
}

fn segment_name() -> CollectiveResult<String> {
    let mut name = String::with_capacity(NAME_LEN);
    name.push_str(NAME_PREFIX);
    for byte in link_id()? {
        for nibble in [byte >> 4, byte & 15] {
            name.push(char::from(b"0123456789abcdef"[usize::from(nibble)]));
        }
    }
    Ok(name)
}

fn encode_offer(host: &[u8; HOST_LEN], name: &str, layout: Layout) -> Vec<u8> {
    let mut out = Vec::with_capacity(OFFER_LEN + TAG_LEN);
    out.extend_from_slice(host);
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(&(layout.slots as u32).to_le_bytes());
    out.extend_from_slice(&(layout.slot_bytes as u32).to_le_bytes());
    out
}

fn decode_offer(raw: &[u8]) -> CollectiveResult<([u8; HOST_LEN], String, Layout)> {
    let bad = |field| CollectiveError::ShmCorrupt { field };
    let (host, rest) = raw.split_at_checked(HOST_LEN).ok_or(bad(ShmField::Name))?;
    let (name, rest) = rest.split_at_checked(NAME_LEN).ok_or(bad(ShmField::Name))?;
    let well_formed = name.starts_with(NAME_PREFIX.as_bytes())
        && name[NAME_PREFIX.len()..]
            .iter()
            .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'));
    let name = String::from_utf8(name.to_vec())
        .ok()
        .filter(|_| well_formed)
        .ok_or(bad(ShmField::Name))?;
    let word = |at: usize| {
        rest.get(at..at + 4)
            .and_then(|bytes| bytes.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or(bad(ShmField::Layout))
    };
    let layout = Layout {
        slots: word(0)? as usize,
        slot_bytes: word(4)? as usize,
    };
    let mut id = [0u8; HOST_LEN];
    id.copy_from_slice(host);
    Ok((id, name, layout))
}

fn send_sealed(
    stream: &mut TcpStream,
    cipher: &FrameCipher,
    mut message: Vec<u8>,
    peer: usize,
) -> CollectiveResult<()> {
    let tag = cipher.seal(0, SEALED_AAD, &mut message)?;
    message.extend_from_slice(&tag);
    write_all(stream, &message, IoContext::Handshake, peer)
}

fn read_sealed(
    stream: &mut TcpStream,
    cipher: &FrameCipher,
    len: usize,
    peer: usize,
) -> CollectiveResult<Vec<u8>> {
    let mut message = vec![0u8; len + TAG_LEN];
    read_exact(stream, &mut message, IoContext::Handshake, peer)?;
    let (body, tag) = message.split_at_mut(len);
    if !cipher.open(0, SEALED_AAD, body, tag) {
        return Err(CollectiveError::FrameAuthFailed { peer });
    }
    message.truncate(len);
    Ok(message)
}

/// Join the group described by `config` over TCP, then agree on one segment per ring link
/// with each neighbour over the authenticated connection: every rank offers the segment it
/// created to the next rank, maps the one the previous rank offers and acknowledges it,
/// and unlinks its own once acknowledged.
pub(super) fn connect(config: &TcpConfig, shm: ShmConfig) -> CollectiveResult<ShmLink> {
    shm.validate()?;
    let world = config.world_size;
    let rank = config.rank;
    let next = (rank + 1) % world;
    let prev = (rank + world - 1) % world;
    let (to_next, from_prev) = ring_streams(config)?;
    let (Some((mut out_stream, out_session)), Some((mut in_stream, in_session))) =
        (to_next.into_iter().next(), from_prev.into_iter().next())
    else {
        return Err(CollectiveError::BadStreamCount { streams: 0, max: 1 });
    };
    arm(&out_stream, config.connect_timeout)?;
    arm(&in_stream, config.connect_timeout)?;
    let host = host_id();

    let out_name = segment_name()?;
    let mut created = Segment::create(&out_name, shm.layout())?;
    let offer = encode_offer(&host, &out_name, shm.layout());
    send_sealed(&mut out_stream, &out_session.cipher(SHM_OFFER), offer, next)?;

    let raw = read_sealed(
        &mut in_stream,
        &in_session.cipher(SHM_OFFER),
        OFFER_LEN,
        prev,
    )?;
    let (their_host, in_name, layout) = decode_offer(&raw)?;
    if !ct_eq(&their_host, &host) {
        return Err(CollectiveError::NotSameHost { peer: prev });
    }
    let opened = Segment::open(&in_name, layout).map_err(|error| match error {
        CollectiveError::Io {
            kind: ErrorKind::NotFound,
            ..
        } => CollectiveError::NotSameHost { peer: prev },
        error => error,
    })?;
    send_sealed(
        &mut in_stream,
        &in_session.cipher(SHM_ACK),
        host.to_vec(),
        prev,
    )?;

    let ack = read_sealed(
        &mut out_stream,
        &out_session.cipher(SHM_ACK),
        HOST_LEN,
        next,
    )?;
    if !ct_eq(&ack, &host) {
        return Err(CollectiveError::NotSameHost { peer: next });
    }
    created.unlink()?;

    for (stream, peer) in [(&out_stream, next), (&in_stream, prev)] {
        stream
            .set_nonblocking(true)
            .map_err(|error| map_io(error, IoContext::Configure, peer))?;
    }
    Ok(ShmLink {
        rank,
        world_size: world,
        out: Endpoint::new(created, out_stream, next),
        inc: Endpoint::new(opened, in_stream, prev),
        timeout: config.collective_timeout,
        staging: Staging::default(),
        #[cfg(test)]
        names: [out_name, in_name],
    })
}

/// Whether the TCP connection kept beside a ring is still open; the peer never writes to
/// it, so end of stream or a reset means the peer process is gone.
fn control_open(control: &TcpStream) -> bool {
    match control.peek(&mut [0u8; 1]) {
        Ok(0) => false,
        Ok(_) => true,
        Err(error) => !matches!(
            error.kind(),
            ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted | ErrorKind::BrokenPipe
        ),
    }
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use std::net::{SocketAddr, TcpListener};

    use super::*;

    #[test]
    fn segments_are_unlinked_once_joined() {
        let master = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let links: Vec<ShmLink> = thread::scope(|scope| {
            let handles: Vec<_> = (0..3)
                .map(|rank| {
                    scope.spawn(move || {
                        let config = TcpConfig {
                            shm: Some(ShmConfig::default()),
                            ..TcpConfig::new(master, rank, 3, [3; 32])
                        };
                        connect(&config, ShmConfig::default()).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for link in &links {
            for name in &link.names {
                assert!(matches!(
                    Segment::open(name, ShmConfig::default().layout()),
                    Err(CollectiveError::Io {
                        kind: ErrorKind::NotFound,
                        ..
                    })
                ));
            }
        }
    }

    fn pair(layout: Layout) -> (Endpoint, Endpoint) {
        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        let a = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (b, _) = listener.accept().unwrap();
        a.set_nonblocking(true).unwrap();
        b.set_nonblocking(true).unwrap();
        let name = segment_name().unwrap();
        let mut created = Segment::create(&name, layout).unwrap();
        let opened = Segment::open(&name, layout).unwrap();
        created.unlink().unwrap();
        (Endpoint::new(created, a, 1), Endpoint::new(opened, b, 0))
    }

    #[test]
    fn bad_slot_values_are_rejected() {
        let layout = Layout {
            slots: 2,
            slot_bytes: 4096,
        };
        let timeout = Duration::from_secs(2);
        let never = AtomicBool::new(false);
        let recv = |inc: &mut Endpoint, len| {
            inc.recv_chunk(
                Kind::AllGather,
                DType::F32,
                len,
                &never,
                timeout,
                &mut |_, _| Ok(()),
            )
        };

        let (mut out, mut inc) = pair(layout);
        out.send_chunk(Kind::AllGather, DType::F32, &[1; 64], &never, timeout)
            .unwrap();
        out.segment.meta(0).unwrap().0.store(4097, Ordering::SeqCst);
        assert!(matches!(
            recv(&mut inc, 64),
            Err(CollectiveError::ShmCorrupt {
                field: ShmField::Length
            })
        ));

        let (out, mut inc) = pair(layout);
        out.segment.word(Word::Head).store(9, Ordering::SeqCst);
        assert!(matches!(
            recv(&mut inc, 64),
            Err(CollectiveError::ShmCorrupt {
                field: ShmField::Counter
            })
        ));

        let (mut out, mut inc) = pair(layout);
        out.send_chunk(Kind::Broadcast, DType::F32, &[1; 64], &never, timeout)
            .unwrap();
        assert!(matches!(
            recv(&mut inc, 64),
            Err(CollectiveError::UnexpectedFrame { .. })
        ));

        let (mut out, mut inc) = pair(layout);
        out.send_chunk(Kind::AllGather, DType::F32, &[1; 64], &never, timeout)
            .unwrap();
        assert!(recv(&mut inc, 64).is_ok());
        drop(out);
        assert!(matches!(
            recv(&mut inc, 64),
            Err(CollectiveError::PeerClosed { peer: 0 })
        ));

        let mut bad = encode_offer(&[0; HOST_LEN], &segment_name().unwrap(), layout);
        bad[HOST_LEN + 3] = b'.';
        assert!(matches!(
            decode_offer(&bad),
            Err(CollectiveError::ShmCorrupt {
                field: ShmField::Name
            })
        ));
    }
}
