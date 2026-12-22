use std::collections::VecDeque;
use std::io::{Error as IoError, ErrorKind, Result as IoResult};
use std::mem::take;
use std::net::{TcpStream, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use log::warn;
use numina::DType;

use super::error::{CollectiveError, CollectiveResult, IoContext};
use super::lanes::{Command, ErrorSlot, record};
use super::udp::UdpConfig;
use super::wire::{FrameCipher, Kind, TAG_LEN, dtype_from_code, map_io};

const MAGIC: [u8; 4] = *b"CTNU";
const DATA: u8 = 1;
const ACK: u8 = 2;
/// magic, type, kind, dtype, pad, seq, packet, message, message length, offset.
const DATA_HEADER: usize = 40;
/// magic, type, pad, seq.
const ACK_HEADER: usize = 16;
/// Packets past the cumulative ack an ack reports one by one.
const SACK_BITS: usize = 1024;
/// cumulative ack, message limit, echoed seq, selective bitmap.
const ACK_BODY: usize = 24 + SACK_BITS / 8;
const ACK_LEN: usize = ACK_HEADER + ACK_BODY + TAG_LEN;
pub(super) const PORT_AAD: &[u8] = b"CTNU port";

pub(super) const MIN_PAYLOAD: usize = 512;
pub(super) const MAX_PAYLOAD: usize = 8900;
pub(super) const MIN_WINDOW: usize = 8;
pub(super) const MAX_WINDOW: usize = SACK_BITS;
const DATAGRAM_CAP: usize = DATA_HEADER + MAX_PAYLOAD + TAG_LEN;

/// Most bytes in one message; a stripe travels as messages of this size, the last shorter.
pub(super) const MESSAGE: usize = 256 << 10;
/// Messages a receiver holds per lane, being assembled or waiting for the collective.
const SLOTS: u64 = 16;
/// Packet numbers the receiver tracks past its cumulative ack.
const SPAN: u64 = 2 * SACK_BITS as u64;
const REPLAY_BITS: u64 = 1024;
const ACK_EVERY: u32 = 8;
/// Later transmissions that must arrive before an unacked packet counts as lost.
const REORDER: u64 = 3;
const MIN_RTO: Duration = Duration::from_millis(5);
const MAX_RTO: Duration = Duration::from_millis(500);
const FIRST_RTO: Duration = Duration::from_millis(50);
pub(super) const TICK: Duration = Duration::from_millis(1);
const IDLE_TICK: Duration = Duration::from_millis(50);
/// The longest a dropped link keeps acknowledging retransmits of data it already has while
/// it waits for the peer's sender to finish and close its control connection.
const LINGER: Duration = Duration::from_secs(2);

fn le64(raw: &[u8], at: usize) -> u64 {
    let mut out = [0u8; 8];
    out.copy_from_slice(&raw[at..at + 8]);
    u64::from_le_bytes(out)
}

fn le32(raw: &[u8], at: usize) -> usize {
    let mut out = [0u8; 4];
    out.copy_from_slice(&raw[at..at + 4]);
    u32::from_le_bytes(out) as usize
}

fn transient(error: &IoError) -> bool {
    matches!(
        error.kind(),
        ErrorKind::WouldBlock
            | ErrorKind::TimedOut
            | ErrorKind::Interrupted
            | ErrorKind::ConnectionRefused
    )
}

/// Whether the TCP connection kept beside a lane is still open; the peer never writes to
/// it, so end of stream or a reset means the peer process is gone.
pub(super) fn control_open(control: &TcpStream) -> bool {
    match control.peek(&mut [0u8; 1]) {
        Ok(0) => false,
        Ok(_) => true,
        Err(error) => !matches!(
            error.kind(),
            ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted | ErrorKind::BrokenPipe
        ),
    }
}

/// Sequence numbers already accepted, as a sliding bitmap behind the highest one. Seq 0
/// is spent on the port exchange and never valid in a datagram.
struct ReplayWindow {
    top: u64,
    bits: [u64; (REPLAY_BITS / 64) as usize],
}

impl ReplayWindow {
    fn new() -> Self {
        Self {
            top: 0,
            bits: [0; (REPLAY_BITS / 64) as usize],
        }
    }

    fn bit(seq: u64) -> (usize, u64) {
        let at = seq % REPLAY_BITS;
        ((at / 64) as usize, 1 << (at % 64))
    }

    fn fresh(&self, seq: u64) -> bool {
        if seq == 0 {
            return false;
        }
        if seq > self.top {
            return true;
        }
        let (word, mask) = Self::bit(seq);
        self.top - seq < REPLAY_BITS && self.bits[word] & mask == 0
    }

    fn mark(&mut self, seq: u64) {
        if seq > self.top {
            if seq - self.top >= REPLAY_BITS {
                self.bits = [0; (REPLAY_BITS / 64) as usize];
            } else {
                for old in self.top + 1..seq {
                    let (word, mask) = Self::bit(old);
                    self.bits[word] &= !mask;
                }
            }
            self.top = seq;
        }
        let (word, mask) = Self::bit(seq);
        self.bits[word] |= mask;
    }
}

/// Packet numbers received: everything below `cum`, plus a bitmap of the next [`SPAN`].
struct Seen {
    cum: u64,
    bits: [u64; (SPAN / 64) as usize],
}

impl Seen {
    fn new() -> Self {
        Self {
            cum: 0,
            bits: [0; (SPAN / 64) as usize],
        }
    }

    fn bit(packet: u64) -> (usize, u64) {
        let at = packet % SPAN;
        ((at / 64) as usize, 1 << (at % 64))
    }

    fn has(&self, packet: u64) -> bool {
        if packet < self.cum {
            return true;
        }
        if packet - self.cum >= SPAN {
            return false;
        }
        let (word, mask) = Self::bit(packet);
        self.bits[word] & mask != 0
    }

    fn set(&mut self, packet: u64) {
        let (word, mask) = Self::bit(packet);
        self.bits[word] |= mask;
        loop {
            let (word, mask) = Self::bit(self.cum);
            if self.bits[word] & mask == 0 {
                break;
            }
            self.bits[word] &= !mask;
            self.cum += 1;
        }
    }

    /// Bits for packets `cum..cum + SACK_BITS`, little-endian.
    fn sack(&self, out: &mut [u8]) {
        let words = self.bits.len();
        for (index, chunk) in out.chunks_exact_mut(8).enumerate() {
            let at = (self.cum + 64 * index as u64) % SPAN;
            let word = (at / 64) as usize;
            let shift = at % 64;
            let mut value = self.bits[word] >> shift;
            if shift != 0 {
                value |= self.bits[(word + 1) % words] << (64 - shift);
            }
            chunk.copy_from_slice(&value.to_le_bytes());
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Chaos {
    /// Drop every n-th datagram; 0 never.
    pub(super) drop: u64,
    /// Send every n-th datagram twice.
    pub(super) duplicate: u64,
    /// Hold every n-th datagram back until after the next one.
    pub(super) hold: u64,
}

/// Puts datagrams on the wire; tests make it lossy.
#[derive(Default)]
pub(super) struct Shaper {
    #[cfg(test)]
    chaos: Option<Chaos>,
    #[cfg(test)]
    count: u64,
    #[cfg(test)]
    held: Vec<u8>,
}

impl Shaper {
    #[cfg(test)]
    pub(super) fn lossy(chaos: Chaos) -> Self {
        Self {
            chaos: Some(chaos),
            ..Self::default()
        }
    }

    fn send(&mut self, socket: &UdpSocket, bytes: &[u8]) -> IoResult<()> {
        #[cfg(test)]
        if let Some(chaos) = self.chaos {
            let count = self.count;
            self.count += 1;
            let every = |n: u64| n != 0 && count.is_multiple_of(n);
            if every(chaos.drop) {
                return Ok(());
            }
            if every(chaos.hold) && self.held.is_empty() {
                self.held.extend_from_slice(bytes);
                return Ok(());
            }
            let copies = if every(chaos.duplicate) { 2 } else { 1 };
            for _ in 0..copies {
                Self::raw_send(socket, bytes)?;
            }
            if !self.held.is_empty() {
                Self::raw_send(socket, &self.held)?;
                self.held.clear();
            }
            return Ok(());
        }
        Self::raw_send(socket, bytes)
    }

    /// Send `bytes`; a datagram the host refuses for now (full buffers, a firewall, an
    /// unreachable peer) counts as lost and is left to retransmission.
    fn raw_send(socket: &UdpSocket, bytes: &[u8]) -> IoResult<()> {
        match socket.send(bytes) {
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::NotConnected
                        | ErrorKind::InvalidInput
                        | ErrorKind::AddrNotAvailable
                        | ErrorKind::Unsupported
                ) =>
            {
                Err(error)
            }
            _ => Ok(()),
        }
    }
}

/// One direction of a lane: a connected socket, the TCP connection its keys came from,
/// and the ciphers for data (sender to receiver) and acks (back).
pub(super) struct Lane {
    pub(super) socket: UdpSocket,
    pub(super) control: TcpStream,
    pub(super) data: FrameCipher,
    pub(super) acks: FrameCipher,
    pub(super) shaper: Shaper,
}

#[derive(Clone, Copy)]
struct Sent {
    seq: u64,
    at: Instant,
    acked: bool,
}

struct Message {
    id: u64,
    kind: Kind,
    dtype: DType,
    data: Vec<u8>,
    first: u64,
    packets: u64,
}

/// Sender half of a lane. Every message is cut into numbered packets; each transmission,
/// retransmits included, takes the next sequence number, which is the GCM nonce, so no
/// nonce repeats under the data key.
pub(super) struct Outgoing {
    lane: Lane,
    replay: ReplayWindow,
    payload: usize,
    window: u64,
    peer: usize,
    timeout: Duration,
    closing: Arc<AtomicBool>,
    seq: u64,
    next_id: u64,
    /// Packets queued in total, sent once or not.
    end: u64,
    /// Lowest packet not yet acknowledged.
    una: u64,
    /// Next packet never sent.
    nxt: u64,
    /// Messages below this id fit in the receiver's buffers.
    limit: u64,
    /// Highest sequence number known to have arrived.
    delivered: u64,
    table: Vec<Sent>,
    queue: VecDeque<Message>,
    flushes: VecDeque<(u64, Sender<()>)>,
    srtt: Option<Duration>,
    rttvar: Duration,
    rto: Duration,
    armed: Instant,
    last_progress: Instant,
    datagram: Vec<u8>,
    inbox: Vec<u8>,
    rejected: u64,
}

impl Outgoing {
    pub(super) fn new(
        lane: Lane,
        udp: UdpConfig,
        peer: usize,
        timeout: Duration,
        closing: Arc<AtomicBool>,
    ) -> Self {
        let now = Instant::now();
        Self {
            lane,
            replay: ReplayWindow::new(),
            payload: udp.payload,
            window: udp.window as u64,
            peer,
            timeout,
            closing,
            seq: 1,
            next_id: 0,
            end: 0,
            una: 0,
            nxt: 0,
            limit: SLOTS,
            delivered: 0,
            table: vec![
                Sent {
                    seq: 0,
                    at: now,
                    acked: true,
                };
                udp.window
            ],
            queue: VecDeque::new(),
            flushes: VecDeque::new(),
            srtt: None,
            rttvar: Duration::ZERO,
            rto: FIRST_RTO,
            armed: now,
            last_progress: now,
            datagram: Vec::with_capacity(DATAGRAM_CAP),
            inbox: vec![0; ACK_LEN + 1],
            rejected: 0,
        }
    }

    fn slot(&self, packet: u64) -> usize {
        (packet % self.window) as usize
    }

    fn message_index(&self, packet: u64) -> usize {
        self.queue
            .partition_point(|message| message.first + message.packets <= packet)
    }

    fn take(&mut self, command: Command, failed: bool, spare: &Sender<Vec<u8>>) {
        match command {
            Command::Frame {
                kind,
                dtype,
                payload,
            } => {
                if failed {
                    let _ = spare.send(payload);
                    return;
                }
                let packets = payload.len().div_ceil(self.payload).max(1) as u64;
                self.queue.push_back(Message {
                    id: self.next_id,
                    kind,
                    dtype,
                    data: payload,
                    first: self.end,
                    packets,
                });
                self.next_id += 1;
                self.end += packets;
            }
            Command::Flush(done) => {
                if failed {
                    let _ = done.send(());
                } else {
                    self.flushes.push_back((self.end, done));
                }
            }
        }
    }

    fn transmit(&mut self, packet: u64, now: Instant) -> CollectiveResult<()> {
        let index = self.message_index(packet);
        let Some(message) = self.queue.get(index) else {
            return Ok(());
        };
        let offset = (packet - message.first) as usize * self.payload;
        let len = self.payload.min(message.data.len() - offset);
        let seq = self.seq;
        self.seq += 1;
        let mut header = [0u8; DATA_HEADER];
        header[..4].copy_from_slice(&MAGIC);
        header[4] = DATA;
        header[5] = message.kind as u8;
        header[6] = message.dtype as u8;
        header[8..16].copy_from_slice(&seq.to_le_bytes());
        header[16..24].copy_from_slice(&packet.to_le_bytes());
        header[24..32].copy_from_slice(&message.id.to_le_bytes());
        header[32..36].copy_from_slice(&(message.data.len() as u32).to_le_bytes());
        header[36..40].copy_from_slice(&(offset as u32).to_le_bytes());
        self.datagram.clear();
        self.datagram.extend_from_slice(&header);
        self.datagram
            .extend_from_slice(&message.data[offset..offset + len]);
        let tag = self
            .lane
            .data
            .seal(seq, &header, &mut self.datagram[DATA_HEADER..])?;
        self.datagram.extend_from_slice(&tag);
        let slot = self.slot(packet);
        self.table[slot] = Sent {
            seq,
            at: now,
            acked: false,
        };
        self.lane
            .shaper
            .send(&self.lane.socket, &self.datagram)
            .map_err(|error| map_io(error, IoContext::WriteFrame, self.peer))
    }

    fn send_new(&mut self, now: Instant) -> CollectiveResult<()> {
        if self.una == self.nxt {
            self.armed = now;
            self.last_progress = now;
        }
        while self.nxt < self.end && self.nxt - self.una < self.window {
            let Some(message) = self.queue.get(self.message_index(self.nxt)) else {
                break;
            };
            let id = message.id;
            let probe = id >= self.limit;
            if probe && self.nxt != self.una {
                break;
            }
            self.transmit(self.nxt, now)?;
            self.nxt += 1;
            if probe {
                break;
            }
        }
        Ok(())
    }

    fn sample(&mut self, rtt: Duration) {
        match self.srtt {
            None => {
                self.srtt = Some(rtt);
                self.rttvar = rtt / 2;
            }
            Some(srtt) => {
                self.rttvar = (self.rttvar * 3 + srtt.abs_diff(rtt)) / 4;
                self.srtt = Some((srtt * 7 + rtt) / 8);
            }
        }
    }

    fn base_rto(&self) -> Duration {
        self.srtt
            .map_or(FIRST_RTO, |srtt| srtt + 4 * self.rttvar)
            .clamp(MIN_RTO, MAX_RTO)
    }

    fn ack_packet(&mut self, packet: u64, echo: u64, now: Instant) -> bool {
        let slot = self.slot(packet);
        let sent = &mut self.table[slot];
        if sent.acked {
            return false;
        }
        sent.acked = true;
        let sent = *sent;
        self.delivered = self.delivered.max(sent.seq);
        if sent.seq == echo {
            self.sample(now.saturating_duration_since(sent.at));
        }
        true
    }

    fn on_ack(&mut self, len: usize, now: Instant) -> CollectiveResult<()> {
        let inbox = &mut self.inbox[..len];
        if len != ACK_LEN || inbox[..4] != MAGIC || inbox[4] != ACK {
            self.rejected += 1;
            return Ok(());
        }
        let seq = le64(inbox, 8);
        if !self.replay.fresh(seq) {
            self.rejected += 1;
            return Ok(());
        }
        let (header, rest) = inbox.split_at_mut(ACK_HEADER);
        let (body, tag) = rest.split_at_mut(ACK_BODY);
        if !self.lane.acks.open(seq, header, body, tag) {
            self.rejected += 1;
            return Ok(());
        }
        self.replay.mark(seq);
        let cum = le64(body, 0);
        let limit = le64(body, 8);
        let echo = le64(body, 16);
        if cum > self.nxt {
            return Ok(());
        }
        let mut sack = [0u64; SACK_BITS / 64];
        for (word, raw) in sack.iter_mut().zip(body[24..].chunks_exact(8)) {
            *word = le64(raw, 0);
        }
        self.limit = self.limit.max(limit);
        let mut progressed = false;
        for packet in self.una..cum {
            progressed |= self.ack_packet(packet, echo, now);
        }
        for (index, mut word) in sack.into_iter().enumerate() {
            while word != 0 {
                let packet = cum + 64 * index as u64 + u64::from(word.trailing_zeros());
                word &= word - 1;
                if packet >= self.nxt {
                    break;
                }
                if packet >= self.una {
                    progressed |= self.ack_packet(packet, echo, now);
                }
            }
        }
        while self.una < self.nxt && self.table[self.slot(self.una)].acked {
            self.una += 1;
        }
        if progressed {
            self.last_progress = now;
            self.rto = self.base_rto();
            self.armed = now;
        }
        for packet in self.una..self.nxt {
            let sent = self.table[self.slot(packet)];
            if !sent.acked && sent.seq + REORDER < self.delivered {
                self.transmit(packet, now)?;
            }
        }
        Ok(())
    }

    fn timers(&mut self, now: Instant) -> CollectiveResult<()> {
        if self.una < self.nxt && now >= self.armed + self.rto {
            self.transmit(self.una, now)?;
            self.rto = (self.rto * 2).min(MAX_RTO);
            self.armed = now;
        }
        if self.una < self.end && now.saturating_duration_since(self.last_progress) > self.timeout {
            return Err(CollectiveError::Timeout { peer: self.peer });
        }
        Ok(())
    }

    fn retire(&mut self, spare: &Sender<Vec<u8>>) {
        while let Some(front) = self.queue.front() {
            if front.first + front.packets > self.una {
                break;
            }
            if let Some(message) = self.queue.pop_front() {
                let _ = spare.send(message.data);
            }
        }
        while let Some((mark, _)) = self.flushes.front() {
            if *mark > self.una {
                break;
            }
            if let Some((_, done)) = self.flushes.pop_front() {
                let _ = done.send(());
            }
        }
    }

    fn step(&mut self, spare: &Sender<Vec<u8>>) -> CollectiveResult<()> {
        self.send_new(Instant::now())?;
        match self.lane.socket.recv(&mut self.inbox) {
            Ok(len) => self.on_ack(len, Instant::now())?,
            Err(error) if transient(&error) => {
                if !control_open(&self.lane.control) {
                    return Err(CollectiveError::PeerClosed { peer: self.peer });
                }
            }
            Err(error) => return Err(map_io(error, IoContext::ReadFrame, self.peer)),
        }
        self.timers(Instant::now())?;
        self.retire(spare);
        Ok(())
    }

    fn abandon(&mut self, spare: &Sender<Vec<u8>>) {
        for message in self.queue.drain(..) {
            let _ = spare.send(message.data);
        }
        for (_, done) in self.flushes.drain(..) {
            let _ = done.send(());
        }
        self.una = self.end;
        self.nxt = self.end;
    }

    pub(super) fn run(
        mut self,
        commands: Receiver<Command>,
        spare: Sender<Vec<u8>>,
        failure: ErrorSlot,
    ) {
        let mut failed = false;
        loop {
            if self.closing.load(Ordering::Relaxed) && (failed || self.una == self.end) {
                break;
            }
            if failed || self.una == self.end {
                self.retire(&spare);
                match commands.recv() {
                    Ok(command) => self.take(command, failed, &spare),
                    Err(_) => break,
                }
            }
            loop {
                match commands.try_recv() {
                    Ok(command) => self.take(command, failed, &spare),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            }
            if failed || self.una == self.end {
                continue;
            }
            if let Err(error) = self.step(&spare) {
                failed = true;
                record(&failure, error);
                self.abandon(&spare);
            }
        }
        if self.rejected > 0 {
            warn!(
                "dropped {} unauthenticated udp acks from rank {}",
                self.rejected, self.peer
            );
        }
    }
}

pub(super) struct Piece {
    pub(super) kind: Kind,
    pub(super) dtype: DType,
    pub(super) payload: Vec<u8>,
}

pub(super) enum Arrival {
    Piece { lane: usize, piece: Piece },
    Failed(CollectiveError),
}

struct Slot {
    id: u64,
    active: bool,
    kind: Kind,
    dtype: DType,
    got: usize,
    buf: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    Stored,
    Duplicate,
    Refused,
    Rejected,
}

/// Receiver half of a lane: reassembles messages into a fixed set of buffers, hands them
/// over in order, and acknowledges what it holds.
pub(super) struct Incoming {
    index: usize,
    lane: Lane,
    replay: ReplayWindow,
    seen: Seen,
    peer: usize,
    seq: u64,
    slots: Vec<Slot>,
    free: Vec<Vec<u8>>,
    next_complete: u64,
    returned: u64,
    advertised: u64,
    echo: u64,
    unacked: u32,
    inbox: Vec<u8>,
    ack: Vec<u8>,
    rejected: u64,
}

impl Incoming {
    pub(super) fn new(index: usize, lane: Lane, peer: usize) -> Self {
        Self {
            index,
            lane,
            replay: ReplayWindow::new(),
            seen: Seen::new(),
            peer,
            seq: 1,
            slots: (0..SLOTS)
                .map(|_| Slot {
                    id: 0,
                    active: false,
                    kind: Kind::Barrier,
                    dtype: DType::F32,
                    got: 0,
                    buf: Vec::new(),
                })
                .collect(),
            free: (0..SLOTS).map(|_| Vec::new()).collect(),
            next_complete: 0,
            returned: 0,
            advertised: 0,
            echo: 0,
            unacked: 0,
            inbox: vec![0; DATAGRAM_CAP + 1],
            ack: Vec::with_capacity(ACK_LEN),
            rejected: 0,
        }
    }

    fn send_ack(&mut self) -> CollectiveResult<()> {
        let limit = self.returned + SLOTS;
        let seq = self.seq;
        self.seq += 1;
        let mut header = [0u8; ACK_HEADER];
        header[..4].copy_from_slice(&MAGIC);
        header[4] = ACK;
        header[8..16].copy_from_slice(&seq.to_le_bytes());
        self.ack.clear();
        self.ack.extend_from_slice(&header);
        self.ack.extend_from_slice(&self.seen.cum.to_le_bytes());
        self.ack.extend_from_slice(&limit.to_le_bytes());
        self.ack.extend_from_slice(&self.echo.to_le_bytes());
        self.ack.resize(ACK_HEADER + ACK_BODY, 0);
        self.seen.sack(&mut self.ack[ACK_HEADER + 24..]);
        let tag = self
            .lane
            .acks
            .seal(seq, &header, &mut self.ack[ACK_HEADER..])?;
        self.ack.extend_from_slice(&tag);
        self.unacked = 0;
        self.advertised = limit;
        self.lane
            .shaper
            .send(&self.lane.socket, &self.ack)
            .map_err(|error| map_io(error, IoContext::WriteFrame, self.peer))
    }

    /// Check and store the datagram of `len` bytes in `inbox`. Anything that fails
    /// authentication is counted and dropped without a reply.
    fn on_datagram(&mut self, len: usize, arrivals: &Sender<Arrival>) -> CollectiveResult<Verdict> {
        if !(DATA_HEADER + TAG_LEN..=DATAGRAM_CAP).contains(&len)
            || self.inbox[..4] != MAGIC
            || self.inbox[4] != DATA
        {
            self.rejected += 1;
            return Ok(Verdict::Rejected);
        }
        let seq = le64(&self.inbox, 8);
        if !self.replay.fresh(seq) {
            self.rejected += 1;
            return Ok(Verdict::Rejected);
        }
        let body_len = len - DATA_HEADER - TAG_LEN;
        let (header, rest) = self.inbox[..len].split_at_mut(DATA_HEADER);
        let (body, tag) = rest.split_at_mut(body_len);
        if !self.lane.data.open(seq, header, body, tag) {
            self.rejected += 1;
            return Ok(Verdict::Rejected);
        }
        self.replay.mark(seq);
        self.echo = seq;
        let kind = Kind::from_code(header[5])?;
        let dtype = dtype_from_code(header[6])?;
        let packet = le64(header, 16);
        let id = le64(header, 24);
        let total = le32(header, 32);
        let offset = le32(header, 36);
        if total > MESSAGE {
            return Err(CollectiveError::FrameTooLarge {
                len: total,
                cap: MESSAGE,
            });
        }
        if offset + body_len > total {
            return Err(CollectiveError::LengthMismatch {
                expected: total,
                got: offset + body_len,
            });
        }
        if self.seen.has(packet) {
            self.send_ack()?;
            return Ok(Verdict::Duplicate);
        }
        if packet - self.seen.cum >= SPAN || id < self.next_complete || id >= self.returned + SLOTS
        {
            self.send_ack()?;
            return Ok(Verdict::Refused);
        }
        let slot = &mut self.slots[(id % SLOTS) as usize];
        if !slot.active {
            let Some(mut buf) = self.free.pop() else {
                self.send_ack()?;
                return Ok(Verdict::Refused);
            };
            buf.clear();
            buf.resize(total, 0);
            *slot = Slot {
                id,
                active: true,
                kind,
                dtype,
                got: 0,
                buf,
            };
        } else if slot.id != id || slot.buf.len() != total {
            return Err(CollectiveError::LengthMismatch {
                expected: slot.buf.len(),
                got: total,
            });
        }
        slot.buf[offset..offset + body_len]
            .copy_from_slice(&self.inbox[DATA_HEADER..DATA_HEADER + body_len]);
        slot.got += body_len;
        self.seen.set(packet);
        let in_order = self.seen.cum > packet;
        let mut completed = false;
        loop {
            let slot = &mut self.slots[(self.next_complete % SLOTS) as usize];
            if !slot.active || slot.id != self.next_complete || slot.got < slot.buf.len() {
                break;
            }
            slot.active = false;
            let piece = Piece {
                kind: slot.kind,
                dtype: slot.dtype,
                payload: take(&mut slot.buf),
            };
            let _ = arrivals.send(Arrival::Piece {
                lane: self.index,
                piece,
            });
            self.next_complete += 1;
            completed = true;
        }
        self.unacked += 1;
        if !in_order || completed || self.unacked >= ACK_EVERY {
            self.send_ack()?;
        }
        Ok(Verdict::Stored)
    }

    pub(super) fn run(
        mut self,
        returns: Receiver<Vec<u8>>,
        arrivals: Sender<Arrival>,
        closing: Arc<AtomicBool>,
    ) {
        let mut tick = None;
        let mut linger = None;
        let outcome = loop {
            while let Ok(buf) = returns.try_recv() {
                self.free.push(buf);
                self.returned += 1;
            }
            let now = Instant::now();
            if closing.load(Ordering::Relaxed) {
                match linger {
                    None => linger = Some(now + LINGER),
                    Some(end) if now >= end => break Ok(()),
                    Some(_) => {}
                }
            }
            if self.returned + SLOTS > self.advertised
                && let Err(error) = self.send_ack()
            {
                break Err(error);
            }
            let want = if self.unacked > 0 || self.next_complete > self.returned || linger.is_some()
            {
                TICK
            } else {
                IDLE_TICK
            };
            if tick != Some(want) {
                if let Err(error) = self.lane.socket.set_read_timeout(Some(want)) {
                    break Err(map_io(error, IoContext::Configure, self.peer));
                }
                tick = Some(want);
            }
            match self.lane.socket.recv(&mut self.inbox) {
                Ok(len) => {
                    if let Err(error) = self.on_datagram(len, &arrivals) {
                        break Err(error);
                    }
                }
                Err(error) if transient(&error) => {
                    if self.unacked > 0
                        && let Err(error) = self.send_ack()
                    {
                        break Err(error);
                    }
                    if !control_open(&self.lane.control) {
                        if linger.is_some() {
                            break Ok(());
                        }
                        break Err(CollectiveError::PeerClosed { peer: self.peer });
                    }
                }
                Err(error) => break Err(map_io(error, IoContext::ReadFrame, self.peer)),
            }
        };
        if let Err(error) = outcome {
            let _ = arrivals.send(Arrival::Failed(error));
        }
        if self.rejected > 0 {
            warn!(
                "dropped {} unauthenticated udp datagrams claiming rank {}",
                self.rejected, self.peer
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::iter::from_fn;
    use std::net::TcpListener;
    use std::sync::mpsc::channel;

    use super::*;

    fn lane_pair(key: u8) -> (Lane, UdpSocket) {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let feeder = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.connect(feeder.local_addr().unwrap()).unwrap();
        feeder.connect(socket.local_addr().unwrap()).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let control = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let lane = Lane {
            socket,
            control,
            data: FrameCipher::new([key; 32]),
            acks: FrameCipher::new([key ^ 1; 32]),
            shaper: Shaper::default(),
        };
        (lane, feeder)
    }

    fn datagram(key: u8, seq: u64, packet: u64, payload: &[u8]) -> Vec<u8> {
        let mut header = [0u8; DATA_HEADER];
        header[..4].copy_from_slice(&MAGIC);
        header[4] = DATA;
        header[5] = Kind::AllGather as u8;
        header[6] = DType::F32 as u8;
        header[8..16].copy_from_slice(&seq.to_le_bytes());
        header[16..24].copy_from_slice(&packet.to_le_bytes());
        header[32..36].copy_from_slice(&(2 * payload.len() as u32).to_le_bytes());
        header[36..40].copy_from_slice(&((packet as usize * payload.len()) as u32).to_le_bytes());
        let mut body = payload.to_vec();
        let tag = FrameCipher::new([key; 32])
            .seal(seq, &header, &mut body)
            .unwrap();
        let mut out = header.to_vec();
        out.extend_from_slice(&body);
        out.extend_from_slice(&tag);
        out
    }

    fn feed(incoming: &mut Incoming, raw: &[u8], arrivals: &Sender<Arrival>) -> Verdict {
        incoming.inbox[..raw.len()].copy_from_slice(raw);
        incoming.on_datagram(raw.len(), arrivals).unwrap()
    }

    #[test]
    fn forged_replayed_and_duplicate_datagrams_are_dropped() {
        let (lane, feeder) = lane_pair(3);
        let mut incoming = Incoming::new(0, lane, 1);
        let (tx, rx) = channel();
        let first = datagram(3, 1, 0, &[1, 2, 3, 4]);
        assert_eq!(feed(&mut incoming, &first, &tx), Verdict::Stored);
        assert_eq!(feed(&mut incoming, &first, &tx), Verdict::Rejected);
        assert_eq!(
            feed(&mut incoming, &datagram(4, 2, 1, &[9; 4]), &tx),
            Verdict::Rejected
        );
        let mut tampered = datagram(3, 3, 1, &[5, 6, 7, 8]);
        tampered[DATA_HEADER] ^= 1;
        assert_eq!(feed(&mut incoming, &tampered, &tx), Verdict::Rejected);
        assert_eq!(feed(&mut incoming, &[0x55; 64], &tx), Verdict::Rejected);
        assert_eq!(
            feed(&mut incoming, &datagram(3, 0, 1, &[0; 4]), &tx),
            Verdict::Rejected
        );
        assert_eq!(incoming.rejected, 5);
        assert!(rx.try_recv().is_err());
        let mut reply = [0u8; ACK_LEN + 1];
        feeder
            .set_read_timeout(Some(Duration::from_millis(50)))
            .unwrap();
        let acks_before = from_fn(|| feeder.recv(&mut reply).ok()).count();
        assert_eq!(acks_before, 0);

        assert_eq!(
            feed(&mut incoming, &datagram(3, 4, 0, &[1, 2, 3, 4]), &tx),
            Verdict::Duplicate
        );
        assert_eq!(
            feed(&mut incoming, &datagram(3, 6, 1, &[5, 6, 7, 8]), &tx),
            Verdict::Stored
        );
        match rx.try_recv() {
            Ok(Arrival::Piece { piece, .. }) => assert_eq!(piece.payload, [1, 2, 3, 4, 5, 6, 7, 8]),
            _ => panic!("message not delivered"),
        }
        assert_eq!(
            feed(&mut incoming, &datagram(3, 5, 1, &[0; 4]), &tx),
            Verdict::Duplicate
        );
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn replay_window_slides() {
        let mut window = ReplayWindow::new();
        for seq in [1, 3, 2, 2000] {
            assert!(window.fresh(seq));
            window.mark(seq);
            assert!(!window.fresh(seq));
        }
        assert!(!window.fresh(3));
        assert!(window.fresh(1999));
        assert!(!window.fresh(2000 - REPLAY_BITS));
    }
}
