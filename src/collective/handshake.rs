use std::env::var;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::channel;
use std::thread::{self, sleep};
use std::time::{Duration, Instant};

use log::warn;

use super::error::{CollectiveError, CollectiveResult, IoContext};
use super::sha256::{ct_eq, hmac_sha256};
use super::shm::ShmConfig;
use super::udp::UdpConfig;
use super::wire::{FrameCipher, map_io, read_exact, write_all};

pub(super) const HELLO_MAGIC: [u8; 4] = *b"CTNH";
pub(super) const PROTOCOL_VERSION: u16 = 4;
const FRAMES_SECURED: u8 = 0x80;
const DATA_OVER_UDP: u8 = 0x40;
const DATA_OVER_SHM: u8 = 0x20;
const FRAMES_CLIENT_TO_SERVER: &[u8] = b"cetana frames client to server";
pub(super) const UDP_DATA: &[u8] = b"cetana udp data client to server";
pub(super) const UDP_ACKS: &[u8] = b"cetana udp acks server to client";
pub(super) const SHM_OFFER: &[u8] = b"cetana shm offer client to server";
pub(super) const SHM_ACK: &[u8] = b"cetana shm ack server to client";
const NONCE_LEN: usize = 16;
const LINK_ID_LEN: usize = 16;
const FIELDS_LEN: usize = 4 + 1 + 4 + 2 + 1 + 1 + LINK_ID_LEN;
const JOIN_LEN: usize = 4 + 2 + FIELDS_LEN + NONCE_LEN + 32;
const REPLY_LEN: usize = 1 + 32;
const TABLE_MAGIC: [u8; 4] = *b"CTNT";
const ENTRY_LEN: usize = 1 + 16 + 2;
const MAX_WORLD: usize = 1 << 16;
/// Most TCP connections or UDP sockets per ring link.
pub(super) const MAX_STREAMS: usize = 16;

/// Settings for joining a TCP process group.
///
/// Ranks authenticate at join time; frames are then sealed with AES-256-GCM unless
/// `secure_frames` is off.
#[derive(Debug, Clone)]
pub struct TcpConfig {
    /// Address rank 0 listens on and every other rank dials.
    pub master: SocketAddr,
    pub rank: usize,
    pub world_size: usize,
    /// Shared secret every rank must hold.
    pub token: [u8; 32],
    /// Bound on joining the group, handshakes included.
    pub connect_timeout: Duration,
    /// Longest a rank waits on its neighbour inside one collective. It also absorbs
    /// compute skew between ranks, so keep it above the slowest gap between collectives.
    pub collective_timeout: Duration,
    /// Budget for one unauthenticated connection to finish its handshake; a socket that
    /// stays silent longer is dropped.
    pub handshake_timeout: Duration,
    /// Encrypt every frame with AES-256-GCM under a per-connection key, so a tampered,
    /// replayed or reordered frame is rejected and the payload stays secret. On by
    /// default; turning it off sends tensors in the clear with no integrity check and is
    /// only reasonable on a network nobody else can reach. Every rank must use the same value.
    pub secure_frames: bool,
    /// TCP connections per ring link, 1 to 16. Each chunk is split into one contiguous
    /// stripe per connection, sent and sealed on its own thread. Every rank must use the
    /// same value. Unused when `udp` is set.
    pub streams: usize,
    /// Carry collective data in UDP datagrams instead of the TCP streams; joining still
    /// runs over TCP. Datagrams are always sealed, whatever `secure_frames` says. Every
    /// rank must agree on whether this is set and on its socket count.
    pub udp: Option<UdpConfig>,
    /// Carry collective data through shared memory instead; every rank must run on this
    /// machine. Joining still runs over TCP, and the connections stay open to notice a
    /// rank that dies. Every rank must agree on whether this is set.
    pub shm: Option<ShmConfig>,
}

pub(super) const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(60);
const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
pub(super) const DEFAULT_COLLECTIVE_TIMEOUT: Duration = Duration::from_secs(30 * 60);

impl TcpConfig {
    /// A config with the default timeouts.
    pub fn new(master: SocketAddr, rank: usize, world_size: usize, token: [u8; 32]) -> Self {
        Self {
            master,
            rank,
            world_size,
            token,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            collective_timeout: DEFAULT_COLLECTIVE_TIMEOUT,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            secure_frames: true,
            streams: 1,
            udp: None,
            shm: None,
        }
    }

    /// Read `CETANA_MASTER_ADDR`, `CETANA_RANK`, `CETANA_WORLD_SIZE` and the hex `CETANA_JOIN_TOKEN`.
    /// `CETANA_CONNECT_TIMEOUT_SECS` and `CETANA_COLLECTIVE_TIMEOUT_SECS` and
    /// `CETANA_HANDSHAKE_TIMEOUT_SECS` override the timeouts;
    /// `CETANA_SECURE_FRAMES=0` (or the older `CETANA_AUTHENTICATE_FRAMES=0`) turns frame
    /// encryption off; `CETANA_TCP_STREAMS` sets [`streams`](Self::streams).
    /// `CETANA_TRANSPORT=udp` sets [`udp`](Self::udp) from [`UdpConfig::from_env`], and
    /// `CETANA_TRANSPORT=shm` sets [`shm`](Self::shm) from [`ShmConfig::from_env`].
    pub fn from_env() -> CollectiveResult<Self> {
        let master = env_value("CETANA_MASTER_ADDR")?
            .parse::<SocketAddr>()
            .or_else(|_| resolve(&env_value("CETANA_MASTER_ADDR")?))?;
        let rank = env_number("CETANA_RANK")?;
        let world_size = env_number("CETANA_WORLD_SIZE")?;
        let token =
            parse_token(&env_value("CETANA_JOIN_TOKEN")?).ok_or(CollectiveError::BadEnv {
                name: "CETANA_JOIN_TOKEN",
            })?;
        let mut config = Self::new(master, rank, world_size, token);
        if let Some(secs) = env_optional_secs("CETANA_CONNECT_TIMEOUT_SECS")? {
            config.connect_timeout = secs;
        }
        if let Some(secs) = env_optional_secs("CETANA_COLLECTIVE_TIMEOUT_SECS")? {
            config.collective_timeout = secs;
        }
        if let Some(secs) = env_optional_secs("CETANA_HANDSHAKE_TIMEOUT_SECS")? {
            config.handshake_timeout = secs;
        }
        if var("CETANA_TCP_STREAMS").is_ok() {
            config.streams = env_number("CETANA_TCP_STREAMS")?;
        }
        if let Ok(text) = var("CETANA_TRANSPORT") {
            match text.trim() {
                "tcp" => {}
                "udp" => config.udp = Some(UdpConfig::from_env()?),
                "shm" => config.shm = Some(ShmConfig::from_env()?),
                _ => {
                    return Err(CollectiveError::BadEnv {
                        name: "CETANA_TRANSPORT",
                    });
                }
            }
        }
        for name in ["CETANA_AUTHENTICATE_FRAMES", "CETANA_SECURE_FRAMES"] {
            if let Ok(text) = var(name) {
                config.secure_frames = match text.trim() {
                    "1" => true,
                    "0" => false,
                    _ => return Err(CollectiveError::BadEnv { name }),
                };
            }
        }
        Ok(config)
    }

    pub(super) fn validate(&self) -> CollectiveResult<()> {
        if self.world_size == 0 || self.world_size > MAX_WORLD {
            return Err(CollectiveError::BadWorldSize {
                world_size: self.world_size,
            });
        }
        if self.rank >= self.world_size {
            return Err(CollectiveError::RankOutOfRange {
                rank: self.rank,
                world_size: self.world_size,
            });
        }
        let lanes = self.lanes();
        if lanes == 0 || lanes > MAX_STREAMS {
            return Err(CollectiveError::BadStreamCount {
                streams: lanes,
                max: MAX_STREAMS,
            });
        }
        match (&self.udp, &self.shm) {
            (Some(_), Some(_)) => Err(CollectiveError::TransportConflict),
            (Some(udp), None) => udp.validate(),
            (None, Some(shm)) => shm.validate(),
            (None, None) => Ok(()),
        }
    }

    /// Connections, or UDP sockets, per ring link; shared memory keeps one connection.
    pub(super) fn lanes(&self) -> usize {
        match (self.udp, self.shm) {
            (Some(udp), _) => udp.sockets,
            (None, Some(_)) => 1,
            (None, None) => self.streams,
        }
    }
}

fn resolve(text: &str) -> CollectiveResult<SocketAddr> {
    use std::net::ToSocketAddrs;
    text.to_socket_addrs()
        .ok()
        .and_then(|mut addrs| addrs.next())
        .ok_or(CollectiveError::BadEnv {
            name: "CETANA_MASTER_ADDR",
        })
}

fn env_value(name: &'static str) -> CollectiveResult<String> {
    var(name).map_err(|_| CollectiveError::MissingEnv { name })
}

pub(super) fn env_number(name: &'static str) -> CollectiveResult<usize> {
    env_value(name)?
        .trim()
        .parse()
        .map_err(|_| CollectiveError::BadEnv { name })
}

fn env_optional_secs(name: &'static str) -> CollectiveResult<Option<Duration>> {
    match var(name) {
        Err(_) => Ok(None),
        Ok(text) => match text.trim().parse::<u64>() {
            Ok(secs) if secs > 0 => Ok(Some(Duration::from_secs(secs))),
            _ => Err(CollectiveError::BadEnv { name }),
        },
    }
}

pub(super) fn parse_token(text: &str) -> Option<[u8; 32]> {
    let text = text.trim().as_bytes();
    if text.len() != 64 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    let mut out = [0u8; 32];
    for (slot, pair) in out.iter_mut().zip(text.chunks_exact(2)) {
        *slot = nibble(pair[0])? << 4 | nibble(pair[1])?;
    }
    Some(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Purpose {
    Join = 1,
    Ring = 2,
}

/// What a connection is for, sent and authenticated in its handshake.
#[derive(Debug, Clone, Copy)]
pub(super) struct Intro {
    pub(super) purpose: Purpose,
    pub(super) listen_port: u16,
    /// Position of this connection among its link's streams.
    pub(super) index: usize,
    /// Random id shared by every stream of one link.
    pub(super) link: [u8; LINK_ID_LEN],
}

impl Intro {
    pub(super) fn join(listen_port: u16) -> Self {
        Self {
            purpose: Purpose::Join,
            listen_port,
            index: 0,
            link: [0; LINK_ID_LEN],
        }
    }
}

pub(super) struct Joined {
    pub(super) rank: usize,
    pub(super) purpose: Purpose,
    pub(super) listen_port: u16,
    pub(super) index: usize,
    pub(super) link: [u8; LINK_ID_LEN],
    pub(super) stream: TcpStream,
    pub(super) session: Session,
}

/// Secret both ends of one handshake share, from which per-direction keys are expanded.
pub(super) struct Session([u8; 32]);

impl Session {
    /// HKDF-SHA-256 expand of the session secret for `label`.
    pub(super) fn cipher(&self, label: &[u8]) -> FrameCipher {
        FrameCipher::new(hmac_sha256(&self.0, &[label, &[1]]))
    }

    /// The TCP frame cipher, when `config` seals frames.
    pub(super) fn frames(&self, config: &TcpConfig) -> Option<FrameCipher> {
        config
            .secure_frames
            .then(|| self.cipher(FRAMES_CLIENT_TO_SERVER))
    }
}

fn nonce() -> CollectiveResult<[u8; NONCE_LEN]> {
    let mut out = [0u8; NONCE_LEN];
    File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut out))
        .map_err(|error| CollectiveError::Io {
            kind: error.kind(),
            context: IoContext::Handshake,
        })?;
    Ok(out)
}

pub(super) fn link_id() -> CollectiveResult<[u8; LINK_ID_LEN]> {
    nonce()
}

fn client_mac(
    token: &[u8; 32],
    server_nonce: &[u8],
    client_nonce: &[u8],
    fields: &[u8],
) -> [u8; 32] {
    hmac_sha256(
        token,
        &[b"cetana-client", server_nonce, client_nonce, fields],
    )
}

fn server_mac(token: &[u8; 32], client_nonce: &[u8], server_nonce: &[u8], rank: u32) -> [u8; 32] {
    hmac_sha256(
        token,
        &[
            b"cetana-server",
            client_nonce,
            server_nonce,
            &rank.to_le_bytes(),
        ],
    )
}

/// HKDF-SHA-256 extract over the handshake transcript, keyed by the token.
fn session(
    token: &[u8; 32],
    server_nonce: &[u8],
    client_nonce: &[u8],
    fields: &[u8],
    server_rank: u32,
) -> Session {
    Session(hmac_sha256(
        token,
        &[
            b"cetana session",
            server_nonce,
            client_nonce,
            fields,
            &server_rank.to_le_bytes(),
        ],
    ))
}

fn fields(config: &TcpConfig, intro: Intro) -> [u8; FIELDS_LEN] {
    let mut out = [0u8; FIELDS_LEN];
    out[..4].copy_from_slice(&(config.rank as u32).to_le_bytes());
    out[4] = intro.purpose as u8
        | if config.secure_frames {
            FRAMES_SECURED
        } else {
            0
        }
        | if config.udp.is_some() {
            DATA_OVER_UDP
        } else {
            0
        }
        | if config.shm.is_some() {
            DATA_OVER_SHM
        } else {
            0
        };
    out[5..9].copy_from_slice(&(config.world_size as u32).to_le_bytes());
    out[9..11].copy_from_slice(&intro.listen_port.to_le_bytes());
    out[11] = config.lanes() as u8;
    out[12] = intro.index as u8;
    out[13..].copy_from_slice(&intro.link);
    out
}

pub(super) fn arm(stream: &TcpStream, timeout: Duration) -> CollectiveResult<()> {
    let io = |error| map_io(error, IoContext::Configure, 0);
    stream.set_nonblocking(false).map_err(io)?;
    stream.set_nodelay(true).map_err(io)?;
    stream.set_read_timeout(Some(timeout)).map_err(io)?;
    stream.set_write_timeout(Some(timeout)).map_err(io)?;
    Ok(())
}

/// Dial `addr` and prove knowledge of the token. `server_rank` names the peer in errors.
pub(super) fn connect_handshake(
    addr: SocketAddr,
    config: &TcpConfig,
    server_rank: usize,
    intro: Intro,
    deadline: Instant,
) -> CollectiveResult<(TcpStream, Session)> {
    let mut stream = loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(CollectiveError::Timeout { peer: server_rank });
        }
        match TcpStream::connect_timeout(&addr, left.min(Duration::from_secs(2))) {
            Ok(stream) => break stream,
            Err(error) => {
                use std::io::ErrorKind::*;
                if !matches!(
                    error.kind(),
                    ConnectionRefused | TimedOut | WouldBlock | ConnectionReset
                ) {
                    return Err(map_io(error, IoContext::Connect, server_rank));
                }
                sleep(Duration::from_millis(20));
            }
        }
    };
    let left = deadline.saturating_duration_since(Instant::now());
    arm(
        &stream,
        left.max(Duration::from_millis(1))
            .min(config.connect_timeout),
    )?;

    let mut hello = [0u8; 4 + 2 + NONCE_LEN];
    read_exact(&mut stream, &mut hello, IoContext::Handshake, server_rank)?;
    if hello[..4] != HELLO_MAGIC {
        let mut got = [0u8; 4];
        got.copy_from_slice(&hello[..4]);
        return Err(CollectiveError::BadMagic { got });
    }
    let theirs = u16::from_le_bytes([hello[4], hello[5]]);
    if theirs != PROTOCOL_VERSION {
        return Err(CollectiveError::VersionMismatch {
            ours: PROTOCOL_VERSION,
            theirs,
        });
    }
    let server_nonce = &hello[6..];
    let client_nonce = nonce()?;
    let body = fields(config, intro);
    let mac = client_mac(&config.token, server_nonce, &client_nonce, &body);

    let mut join = Vec::with_capacity(JOIN_LEN);
    join.extend_from_slice(&HELLO_MAGIC);
    join.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    join.extend_from_slice(&body);
    join.extend_from_slice(&client_nonce);
    join.extend_from_slice(&mac);
    write_all(&mut stream, &join, IoContext::Handshake, server_rank)?;

    let mut reply = [0u8; REPLY_LEN];
    match read_exact(&mut stream, &mut reply, IoContext::Handshake, server_rank) {
        Ok(()) => {}
        Err(CollectiveError::PeerClosed { .. }) => {
            return Err(CollectiveError::AuthFailed { peer: server_rank });
        }
        Err(error) => return Err(error),
    }
    let expected = server_mac(
        &config.token,
        &client_nonce,
        server_nonce,
        server_rank as u32,
    );
    if reply[0] != 1 || !ct_eq(&reply[1..], &expected) {
        return Err(CollectiveError::AuthFailed { peer: server_rank });
    }
    let session = session(
        &config.token,
        server_nonce,
        &client_nonce,
        &body,
        server_rank as u32,
    );
    Ok((stream, session))
}

/// Run the server half on an accepted connection.
pub(super) fn accept_handshake(
    mut stream: TcpStream,
    config: &TcpConfig,
    timeout: Duration,
) -> CollectiveResult<Joined> {
    arm(&stream, timeout)?;
    let server_nonce = nonce()?;
    let mut hello = Vec::with_capacity(4 + 2 + NONCE_LEN);
    hello.extend_from_slice(&HELLO_MAGIC);
    hello.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    hello.extend_from_slice(&server_nonce);
    write_all(&mut stream, &hello, IoContext::Handshake, 0)?;

    let mut join = [0u8; JOIN_LEN];
    read_exact(&mut stream, &mut join, IoContext::Handshake, 0)?;
    if join[..4] != HELLO_MAGIC {
        let mut got = [0u8; 4];
        got.copy_from_slice(&join[..4]);
        return Err(CollectiveError::BadMagic { got });
    }
    let theirs = u16::from_le_bytes([join[4], join[5]]);
    if theirs != PROTOCOL_VERSION {
        return Err(CollectiveError::VersionMismatch {
            ours: PROTOCOL_VERSION,
            theirs,
        });
    }
    let body = &join[6..6 + FIELDS_LEN];
    let client_nonce = &join[6 + FIELDS_LEN..6 + FIELDS_LEN + NONCE_LEN];
    let mac = &join[6 + FIELDS_LEN + NONCE_LEN..];
    let rank = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
    let world_size = u32::from_le_bytes([body[5], body[6], body[7], body[8]]) as usize;
    let listen_port = u16::from_le_bytes([body[9], body[10]]);
    let streams = usize::from(body[11]);
    let index = usize::from(body[12]);
    let mut link = [0u8; LINK_ID_LEN];
    link.copy_from_slice(&body[13..]);
    let expected = client_mac(&config.token, &server_nonce, client_nonce, body);
    if !ct_eq(mac, &expected) {
        return Err(CollectiveError::AuthFailed { peer: rank });
    }
    let purpose = match body[4] & !(FRAMES_SECURED | DATA_OVER_UDP | DATA_OVER_SHM) {
        1 => Purpose::Join,
        2 => Purpose::Ring,
        _ => return Err(CollectiveError::AuthFailed { peer: rank }),
    };
    if (body[4] & FRAMES_SECURED != 0) != config.secure_frames
        || (body[4] & DATA_OVER_UDP != 0) != config.udp.is_some()
        || (body[4] & DATA_OVER_SHM != 0) != config.shm.is_some()
    {
        return Err(CollectiveError::AuthFailed { peer: rank });
    }
    if world_size != config.world_size {
        return Err(CollectiveError::BadWorldSize { world_size });
    }
    if rank >= world_size {
        return Err(CollectiveError::RankOutOfRange { rank, world_size });
    }
    if streams != config.lanes() {
        return Err(CollectiveError::StreamCountMismatch {
            ours: config.lanes(),
            theirs: streams,
        });
    }
    if index >= streams {
        return Err(CollectiveError::AuthFailed { peer: rank });
    }
    let mut reply = [0u8; REPLY_LEN];
    reply[0] = 1;
    reply[1..].copy_from_slice(&server_mac(
        &config.token,
        client_nonce,
        &server_nonce,
        config.rank as u32,
    ));
    write_all(&mut stream, &reply, IoContext::Handshake, rank)?;
    let session = session(
        &config.token,
        &server_nonce,
        client_nonce,
        body,
        config.rank as u32,
    );
    Ok(Joined {
        rank,
        purpose,
        listen_port,
        index,
        link,
        stream,
        session,
    })
}

/// Most unauthenticated sockets handshaking at once; further ones are dropped.
const MAX_PENDING: usize = 64;

/// Accept connections on `listener` until `deadline`, handshaking each on its own thread
/// within `config.handshake_timeout`, and hand every authenticated peer to `on_peer` until
/// it returns true. Sockets that fail or stall are dropped without holding anyone up.
pub(super) fn serve_handshakes(
    listener: &TcpListener,
    config: &TcpConfig,
    deadline: Instant,
    waiting_for: &dyn Fn() -> usize,
    on_peer: &mut dyn FnMut(Joined, Option<IpAddr>) -> bool,
) -> CollectiveResult<()> {
    listener
        .set_nonblocking(true)
        .map_err(|error| map_io(error, IoContext::Configure, waiting_for()))?;
    let (results, arrivals) = channel();
    let mut pending = 0usize;
    loop {
        let mut idle = true;
        match listener.accept() {
            Ok((stream, _)) => {
                idle = false;
                if pending >= MAX_PENDING {
                    warn!("too many unauthenticated connections; dropping one");
                } else {
                    let ip = stream.peer_addr().map(|addr| addr.ip()).ok();
                    let budget = config.handshake_timeout.min(
                        deadline
                            .saturating_duration_since(Instant::now())
                            .max(Duration::from_millis(1)),
                    );
                    let config = config.clone();
                    let results = results.clone();
                    let spawned = thread::Builder::new()
                        .name("cetana-handshake".into())
                        .spawn(move || {
                            let _ = results.send((accept_handshake(stream, &config, budget), ip));
                        });
                    match spawned {
                        Ok(_) => pending += 1,
                        Err(error) => warn!("could not start a handshake thread: {error}"),
                    }
                }
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {}
            Err(error) => return Err(map_io(error, IoContext::Accept, waiting_for())),
        }
        while let Ok((outcome, ip)) = arrivals.try_recv() {
            idle = false;
            pending -= 1;
            match outcome {
                Ok(peer) => {
                    if on_peer(peer, ip) {
                        return Ok(());
                    }
                }
                Err(error) => warn!("rejected connection during join: {error}"),
            }
        }
        if Instant::now() >= deadline {
            return Err(CollectiveError::Timeout {
                peer: waiting_for(),
            });
        }
        if idle {
            sleep(Duration::from_millis(2));
        }
    }
}

pub(super) fn encode_table(addrs: &[SocketAddr]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + addrs.len() * ENTRY_LEN);
    out.extend_from_slice(&TABLE_MAGIC);
    out.extend_from_slice(&(addrs.len() as u32).to_le_bytes());
    for addr in addrs {
        let (family, octets) = match addr.ip() {
            IpAddr::V4(ip) => {
                let mut octets = [0u8; 16];
                octets[..4].copy_from_slice(&ip.octets());
                (4u8, octets)
            }
            IpAddr::V6(ip) => (6u8, ip.octets()),
        };
        out.push(family);
        out.extend_from_slice(&octets);
        out.extend_from_slice(&addr.port().to_le_bytes());
    }
    out
}

pub(super) fn read_table(
    stream: &mut TcpStream,
    world_size: usize,
    peer: usize,
) -> CollectiveResult<Vec<SocketAddr>> {
    let mut head = [0u8; 8];
    read_exact(stream, &mut head, IoContext::Handshake, peer)?;
    if head[..4] != TABLE_MAGIC {
        let mut got = [0u8; 4];
        got.copy_from_slice(&head[..4]);
        return Err(CollectiveError::BadMagic { got });
    }
    let peers = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
    if peers != world_size {
        return Err(CollectiveError::BadPeerTable { peers, world_size });
    }
    let mut raw = vec![0u8; peers * ENTRY_LEN];
    read_exact(stream, &mut raw, IoContext::Handshake, peer)?;
    raw.chunks_exact(ENTRY_LEN)
        .map(|entry| {
            let port = u16::from_le_bytes([entry[17], entry[18]]);
            let ip = match entry[0] {
                4 => IpAddr::from([entry[1], entry[2], entry[3], entry[4]]),
                6 => {
                    let mut octets = [0u8; 16];
                    octets.copy_from_slice(&entry[1..17]);
                    IpAddr::from(octets)
                }
                _ => return Err(CollectiveError::BadPeerTable { peers, world_size }),
            };
            Ok(SocketAddr::new(ip, port))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn config(rank: usize, token: [u8; 32]) -> TcpConfig {
        TcpConfig {
            connect_timeout: Duration::from_secs(5),
            ..TcpConfig::new(SocketAddr::from(([127, 0, 0, 1], 0)), rank, 2, token)
        }
    }

    fn serve(token: [u8; 32]) -> (SocketAddr, thread::JoinHandle<CollectiveResult<Joined>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            accept_handshake(stream, &config(0, token), Duration::from_secs(5))
        });
        (addr, handle)
    }

    #[test]
    fn matching_tokens_authenticate_both_ways() {
        let (addr, server) = serve([7; 32]);
        let deadline = Instant::now() + Duration::from_secs(5);
        connect_handshake(addr, &config(1, [7; 32]), 0, Intro::join(4242), deadline).unwrap();
        let joined = server.join().unwrap().unwrap();
        assert_eq!((joined.rank, joined.listen_port), (1, 4242));
        assert_eq!(joined.purpose, Purpose::Join);
    }

    #[test]
    fn wrong_token_is_rejected_on_both_sides() {
        let (addr, server) = serve([7; 32]);
        let deadline = Instant::now() + Duration::from_secs(5);
        let client = connect_handshake(addr, &config(1, [8; 32]), 0, Intro::join(1), deadline);
        assert!(matches!(
            client,
            Err(CollectiveError::AuthFailed { peer: 0 })
        ));
        assert!(matches!(
            server.join().unwrap(),
            Err(CollectiveError::AuthFailed { peer: 1 })
        ));
    }

    #[test]
    fn frame_security_must_match_on_both_sides() {
        let (addr, server) = serve([7; 32]);
        let mut loose = config(1, [7; 32]);
        loose.secure_frames = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        assert!(connect_handshake(addr, &loose, 0, Intro::join(1), deadline).is_err());
        assert!(matches!(
            server.join().unwrap(),
            Err(CollectiveError::AuthFailed { peer: 1 })
        ));
    }

    #[test]
    fn version_mismatch_is_reported() {
        let (addr, server) = serve([7; 32]);
        let mut raw = TcpStream::connect(addr).unwrap();
        let mut hello = [0u8; 4 + 2 + NONCE_LEN];
        raw.read_exact(&mut hello).unwrap();
        let mut join = vec![0u8; JOIN_LEN];
        join[..4].copy_from_slice(&HELLO_MAGIC);
        join[4..6].copy_from_slice(&(PROTOCOL_VERSION + 1).to_le_bytes());
        write_all(&mut raw, &join, IoContext::Handshake, 0).unwrap();
        assert!(matches!(
            server.join().unwrap(),
            Err(CollectiveError::VersionMismatch {
                ours: PROTOCOL_VERSION,
                theirs: 5
            })
        ));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let fake = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut hello = Vec::new();
            hello.extend_from_slice(&HELLO_MAGIC);
            hello.extend_from_slice(&9u16.to_le_bytes());
            hello.extend_from_slice(&[0; NONCE_LEN]);
            write_all(&mut stream, &hello, IoContext::Handshake, 0).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let client = connect_handshake(addr, &config(1, [7; 32]), 0, Intro::join(1), deadline);
        assert!(matches!(
            client,
            Err(CollectiveError::VersionMismatch {
                ours: PROTOCOL_VERSION,
                theirs: 9
            })
        ));
        fake.join().unwrap();
    }

    #[test]
    fn garbage_hello_is_bad_magic() {
        let (addr, server) = serve([7; 32]);
        let mut raw = TcpStream::connect(addr).unwrap();
        let mut hello = [0u8; 4 + 2 + NONCE_LEN];
        raw.read_exact(&mut hello).unwrap();
        write_all(&mut raw, &[0x55; JOIN_LEN], IoContext::Handshake, 0).unwrap();
        assert!(matches!(
            server.join().unwrap(),
            Err(CollectiveError::BadMagic { .. })
        ));
    }

    #[test]
    fn token_parses_hex_only() {
        let text = "00ff".repeat(16);
        assert_eq!(parse_token(&text).unwrap()[..2], [0x00, 0xff]);
        assert!(parse_token("abc").is_none());
        assert!(parse_token(&"zz".repeat(32)).is_none());
    }

    #[test]
    fn table_round_trips_and_checks_world() {
        let addrs: Vec<SocketAddr> = vec![
            "10.0.0.1:5000".parse().unwrap(),
            "[::1]:6000".parse().unwrap(),
        ];
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        write_all(&mut server, &encode_table(&addrs), IoContext::Handshake, 1).unwrap();
        assert_eq!(read_table(&mut client, 2, 0).unwrap(), addrs);
        write_all(&mut server, &encode_table(&addrs), IoContext::Handshake, 1).unwrap();
        assert!(matches!(
            read_table(&mut client, 3, 0),
            Err(CollectiveError::BadPeerTable {
                peers: 2,
                world_size: 3
            })
        ));
    }
}
