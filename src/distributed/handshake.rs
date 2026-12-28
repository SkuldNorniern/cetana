#[cfg(not(windows))]
use std::fs::File;
use std::io::{self, ErrorKind};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::channel;
use std::thread::{self, sleep};
use std::time::{Duration, Instant};

use log::warn;

use super::config::Config;
use super::error::{DistributedError, DistributedResult, HandshakeFault, IoContext};
use super::sha256::{ct_eq, hmac_sha256};
use super::wire::{FrameCipher, map_io, read_exact, write_all};

const HELLO_MAGIC: [u8; 4] = *b"CTNH";
const PROTOCOL_VERSION: u16 = 5;
const SEALED: u8 = 0x80;
const NONCE_LEN: usize = 16;
pub(super) const LINK_ID_LEN: usize = 16;
const FIELDS_LEN: usize = 1 + 4 + 1 + 1 + 4 + 4 + 2 + LINK_ID_LEN;
const HELLO_LEN: usize = 4 + 2 + NONCE_LEN;
const JOIN_LEN: usize = 4 + 2 + FIELDS_LEN + NONCE_LEN + 32;
const REPLY_LEN: usize = 1 + 32;
const TABLE_MAGIC: [u8; 4] = *b"CTNT";
const ENTRY_LEN: usize = 1 + 16 + 2 + 4;
/// Most devices one process may bring.
const MAX_DEVICES: usize = 1 << 12;
/// Budget for one unauthenticated socket to finish its handshake.
const HANDSHAKE_BUDGET: Duration = Duration::from_secs(5);
/// Most unauthenticated sockets handshaking at once; further ones are dropped.
const MAX_PENDING: usize = 64;
const CLIENT_TO_SERVER: &[u8] = b"cetana frames client to server";
const SERVER_TO_CLIENT: &[u8] = b"cetana frames server to client";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Purpose {
    /// A process joining at the master: `from` is its process rank, `to` its device count.
    Join = 1,
    /// One stream of a connection between two ranks: `from` dials `to`.
    Pair = 2,
}

/// What a connection is for, sent and authenticated in its handshake.
#[derive(Debug, Clone, Copy)]
pub(super) struct Intro {
    pub(super) purpose: Purpose,
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) listen_port: u16,
    /// Position of this stream among its connection's streams.
    pub(super) index: usize,
    /// Random id shared by every stream of one connection.
    pub(super) link: [u8; LINK_ID_LEN],
}

/// A connection the server side accepted, with what the client said about it.
pub(super) struct Joined {
    pub(super) intro: Intro,
    pub(super) stream: TcpStream,
    pub(super) session: Session,
    pub(super) ip: Option<IpAddr>,
}

/// Secret both ends of one handshake share, from which per-direction keys are expanded.
pub(super) struct Session([u8; 32]);

impl Session {
    fn cipher(&self, label: &[u8]) -> FrameCipher {
        FrameCipher::new(hmac_sha256(&self.0, &[label, &[1]]))
    }

    /// The ciphers for frames this end sends and receives, when `config` seals frames.
    pub(super) fn frames(
        &self,
        config: &Config,
        dialed: bool,
    ) -> (Option<FrameCipher>, Option<FrameCipher>) {
        if !config.seal {
            return (None, None);
        }
        let (out, inc) = match dialed {
            true => (CLIENT_TO_SERVER, SERVER_TO_CLIENT),
            false => (SERVER_TO_CLIENT, CLIENT_TO_SERVER),
        };
        (Some(self.cipher(out)), Some(self.cipher(inc)))
    }
}

fn refused(peer: Option<usize>, fault: HandshakeFault) -> DistributedError {
    DistributedError::Handshake { peer, fault }
}

#[cfg(not(windows))]
fn fill_random(out: &mut [u8]) -> io::Result<()> {
    io::Read::read_exact(&mut File::open("/dev/urandom")?, out)
}

#[cfg(windows)]
fn fill_random(out: &mut [u8]) -> io::Result<()> {
    #[link(name = "bcryptprimitives", kind = "raw-dylib")]
    unsafe extern "system" {
        fn ProcessPrng(data: *mut u8, len: usize) -> i32;
    }
    // SAFETY: `out` is writable for `out.len()` bytes.
    match unsafe { ProcessPrng(out.as_mut_ptr(), out.len()) } {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(()),
    }
}

fn random<const N: usize>() -> DistributedResult<[u8; N]> {
    let mut out = [0u8; N];
    fill_random(&mut out).map_err(|error| map_io(error, IoContext::Handshake, None))?;
    Ok(out)
}

pub(super) fn link_id() -> DistributedResult<[u8; LINK_ID_LEN]> {
    random()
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

fn server_mac(token: &[u8; 32], client_nonce: &[u8], server_nonce: &[u8]) -> [u8; 32] {
    hmac_sha256(token, &[b"cetana-server", client_nonce, server_nonce])
}

/// HKDF-SHA-256 extract over the handshake transcript, keyed by the token.
fn session(token: &[u8; 32], server_nonce: &[u8], client_nonce: &[u8], fields: &[u8]) -> Session {
    Session(hmac_sha256(
        token,
        &[b"cetana session", server_nonce, client_nonce, fields],
    ))
}

fn u32_at(raw: &[u8], at: usize) -> usize {
    u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]) as usize
}

fn encode_fields(config: &Config, intro: &Intro) -> [u8; FIELDS_LEN] {
    let mut out = [0u8; FIELDS_LEN];
    out[0] = intro.purpose as u8 | if config.seal { SEALED } else { 0 };
    out[1..5].copy_from_slice(&(config.processes as u32).to_le_bytes());
    out[5] = config.streams as u8;
    out[6] = intro.index as u8;
    out[7..11].copy_from_slice(&(intro.from as u32).to_le_bytes());
    out[11..15].copy_from_slice(&(intro.to as u32).to_le_bytes());
    out[15..17].copy_from_slice(&intro.listen_port.to_le_bytes());
    out[17..].copy_from_slice(&intro.link);
    out
}

fn decode_fields(config: &Config, raw: &[u8]) -> DistributedResult<Intro> {
    let from = u32_at(raw, 7);
    let purpose = match raw[0] & !SEALED {
        1 => Purpose::Join,
        2 => Purpose::Pair,
        _ => return Err(refused(Some(from), HandshakeFault::Mismatch)),
    };
    if (raw[0] & SEALED != 0) != config.seal
        || u32_at(raw, 1) != config.processes
        || usize::from(raw[5]) != config.streams
        || usize::from(raw[6]) >= config.streams
    {
        return Err(refused(Some(from), HandshakeFault::Mismatch));
    }
    let mut link = [0u8; LINK_ID_LEN];
    link.copy_from_slice(&raw[17..]);
    Ok(Intro {
        purpose,
        from,
        to: u32_at(raw, 11),
        listen_port: u16::from_le_bytes([raw[15], raw[16]]),
        index: usize::from(raw[6]),
        link,
    })
}

fn check_hello(raw: &[u8], peer: Option<usize>) -> DistributedResult<()> {
    if raw[..4] != HELLO_MAGIC {
        return Err(refused(peer, HandshakeFault::BadMagic));
    }
    if u16::from_le_bytes([raw[4], raw[5]]) != PROTOCOL_VERSION {
        return Err(refused(peer, HandshakeFault::Version));
    }
    Ok(())
}

pub(super) fn arm(stream: &TcpStream, timeout: Option<Duration>) -> DistributedResult<()> {
    let io = |error| map_io(error, IoContext::Configure, None);
    stream.set_nonblocking(false).map_err(io)?;
    stream.set_nodelay(true).map_err(io)?;
    stream.set_read_timeout(timeout).map_err(io)?;
    stream.set_write_timeout(timeout).map_err(io)?;
    Ok(())
}

/// Dial `addr` and prove knowledge of the token; `server` names the peer in errors.
pub(super) fn connect_handshake(
    addr: SocketAddr,
    config: &Config,
    server: usize,
    intro: Intro,
    deadline: Instant,
) -> DistributedResult<(TcpStream, Session)> {
    let peer = Some(server);
    let mut stream = loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(DistributedError::Timeout { peer: server });
        }
        match TcpStream::connect_timeout(&addr, left.min(Duration::from_secs(2))) {
            Ok(stream) => break stream,
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::ConnectionRefused
                        | ErrorKind::TimedOut
                        | ErrorKind::WouldBlock
                        | ErrorKind::ConnectionReset
                ) =>
            {
                sleep(Duration::from_millis(20));
            }
            Err(error) => return Err(map_io(error, IoContext::Connect, peer)),
        }
    };
    let left = deadline.saturating_duration_since(Instant::now());
    arm(&stream, Some(left.max(Duration::from_millis(1))))?;

    let mut hello = [0u8; HELLO_LEN];
    read_exact(&mut stream, &mut hello, IoContext::Handshake, peer)?;
    check_hello(&hello, peer)?;
    let server_nonce = &hello[6..];
    let client_nonce: [u8; NONCE_LEN] = random()?;
    let fields = encode_fields(config, &intro);
    let mut join = Vec::with_capacity(JOIN_LEN);
    join.extend_from_slice(&HELLO_MAGIC);
    join.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    join.extend_from_slice(&fields);
    join.extend_from_slice(&client_nonce);
    join.extend_from_slice(&client_mac(
        &config.token,
        server_nonce,
        &client_nonce,
        &fields,
    ));
    write_all(&mut stream, &join, IoContext::Handshake, peer)?;

    let mut reply = [0u8; REPLY_LEN];
    match read_exact(&mut stream, &mut reply, IoContext::Handshake, peer) {
        Ok(()) => {}
        Err(DistributedError::PeerClosed { .. }) => {
            return Err(refused(peer, HandshakeFault::AuthFailed));
        }
        Err(error) => return Err(error),
    }
    let expected = server_mac(&config.token, &client_nonce, server_nonce);
    if reply[0] != 1 || !ct_eq(&reply[1..], &expected) {
        return Err(refused(peer, HandshakeFault::AuthFailed));
    }
    let session = session(&config.token, server_nonce, &client_nonce, &fields);
    Ok((stream, session))
}

/// Run the server half on an accepted connection.
pub(super) fn accept_handshake(
    mut stream: TcpStream,
    config: &Config,
    budget: Duration,
) -> DistributedResult<Joined> {
    arm(&stream, Some(budget))?;
    let ip = stream.peer_addr().map(|addr| addr.ip()).ok();
    let server_nonce: [u8; NONCE_LEN] = random()?;
    let mut hello = Vec::with_capacity(HELLO_LEN);
    hello.extend_from_slice(&HELLO_MAGIC);
    hello.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    hello.extend_from_slice(&server_nonce);
    write_all(&mut stream, &hello, IoContext::Handshake, None)?;

    let mut join = [0u8; JOIN_LEN];
    read_exact(&mut stream, &mut join, IoContext::Handshake, None)?;
    check_hello(&join, None)?;
    let fields = &join[6..6 + FIELDS_LEN];
    let client_nonce = &join[6 + FIELDS_LEN..6 + FIELDS_LEN + NONCE_LEN];
    let mac = &join[6 + FIELDS_LEN + NONCE_LEN..];
    let from = u32_at(fields, 7);
    if !ct_eq(
        mac,
        &client_mac(&config.token, &server_nonce, client_nonce, fields),
    ) {
        return Err(refused(Some(from), HandshakeFault::AuthFailed));
    }
    let intro = decode_fields(config, fields)?;
    let mut reply = [0u8; REPLY_LEN];
    reply[0] = 1;
    reply[1..].copy_from_slice(&server_mac(&config.token, client_nonce, &server_nonce));
    write_all(&mut stream, &reply, IoContext::Handshake, Some(from))?;
    let session = session(&config.token, &server_nonce, client_nonce, fields);
    Ok(Joined {
        intro,
        stream,
        session,
        ip,
    })
}

/// Accept connections on `listener` until `stop` says so, handshaking each on its own thread
/// within the handshake budget, and hand every authenticated peer to `on_peer` until it
/// returns true. Sockets that fail or stall are dropped without holding anyone up. Fails
/// with a timeout naming `waiting_for()` once `deadline` passes.
pub(super) fn serve_handshakes(
    listener: &TcpListener,
    config: &Config,
    deadline: Option<Instant>,
    waiting_for: &dyn Fn() -> usize,
    stop: &dyn Fn() -> bool,
    on_peer: &mut dyn FnMut(Joined) -> bool,
) -> DistributedResult<()> {
    listener
        .set_nonblocking(true)
        .map_err(|error| map_io(error, IoContext::Configure, None))?;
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
                    let budget = match deadline {
                        Some(deadline) => HANDSHAKE_BUDGET.min(
                            deadline
                                .saturating_duration_since(Instant::now())
                                .max(Duration::from_millis(1)),
                        ),
                        None => HANDSHAKE_BUDGET,
                    };
                    let config = config.clone();
                    let results = results.clone();
                    let spawned = thread::Builder::new()
                        .name("cetana-handshake".into())
                        .spawn(move || {
                            let _ = results.send(accept_handshake(stream, &config, budget));
                        });
                    match spawned {
                        Ok(_) => pending += 1,
                        Err(error) => warn!("could not start a handshake thread: {error}"),
                    }
                }
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {}
            Err(error) => return Err(map_io(error, IoContext::Accept, None)),
        }
        while let Ok(outcome) = arrivals.try_recv() {
            idle = false;
            pending -= 1;
            match outcome {
                Ok(peer) => {
                    if on_peer(peer) {
                        return Ok(());
                    }
                }
                Err(error) => warn!("refused a connection: {error}"),
            }
        }
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Err(DistributedError::Timeout {
                peer: waiting_for(),
            });
        }
        if stop() {
            return Ok(());
        }
        if idle {
            sleep(Duration::from_millis(2));
        }
    }
}

/// Where every process listens and how many devices it brings, in process order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Table {
    pub(super) addrs: Vec<SocketAddr>,
    pub(super) devices: Vec<usize>,
}

fn encode_table(table: &Table) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + table.addrs.len() * ENTRY_LEN);
    out.extend_from_slice(&TABLE_MAGIC);
    out.extend_from_slice(&(table.addrs.len() as u32).to_le_bytes());
    for (addr, &devices) in table.addrs.iter().zip(&table.devices) {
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
        out.extend_from_slice(&(devices as u32).to_le_bytes());
    }
    out
}

fn read_table(stream: &mut TcpStream, processes: usize) -> DistributedResult<Table> {
    let peer = Some(0);
    let bad = || refused(peer, HandshakeFault::BadTable);
    let mut head = [0u8; 8];
    read_exact(stream, &mut head, IoContext::Handshake, peer)?;
    if head[..4] != TABLE_MAGIC || u32_at(&head, 4) != processes {
        return Err(bad());
    }
    let mut raw = vec![0u8; processes * ENTRY_LEN];
    read_exact(stream, &mut raw, IoContext::Handshake, peer)?;
    let mut table = Table {
        addrs: Vec::with_capacity(processes),
        devices: Vec::with_capacity(processes),
    };
    for entry in raw.chunks_exact(ENTRY_LEN) {
        let ip = match entry[0] {
            4 => IpAddr::from([entry[1], entry[2], entry[3], entry[4]]),
            6 => {
                let mut octets = [0u8; 16];
                octets.copy_from_slice(&entry[1..17]);
                IpAddr::from(octets)
            }
            _ => return Err(bad()),
        };
        let devices = u32_at(entry, 19);
        if devices == 0 || devices > MAX_DEVICES {
            return Err(bad());
        }
        table.addrs.push(SocketAddr::new(
            ip,
            u16::from_le_bytes([entry[17], entry[18]]),
        ));
        table.devices.push(devices);
    }
    Ok(table)
}

/// Join the processes of `config`, bringing `devices` devices, and return the listener
/// this process keeps for connections from other ranks with the table of every process.
pub(super) fn rendezvous(
    config: &Config,
    devices: usize,
) -> DistributedResult<(TcpListener, Table)> {
    let deadline = Instant::now() + config.timeout;
    if config.rank == 0 {
        let listener = TcpListener::bind(config.master)
            .map_err(|error| map_io(error, IoContext::Bind, None))?;
        let table = gather_table(&listener, config, devices, deadline)?;
        return Ok((listener, table));
    }
    let bind_ip = if config.master.is_ipv4() {
        "0.0.0.0:0"
    } else {
        "[::]:0"
    };
    let listener =
        TcpListener::bind(bind_ip).map_err(|error| map_io(error, IoContext::Bind, None))?;
    let port = listener
        .local_addr()
        .map_err(|error| map_io(error, IoContext::Bind, None))?
        .port();
    let intro = Intro {
        purpose: Purpose::Join,
        from: config.rank,
        to: devices,
        listen_port: port,
        index: 0,
        link: [0; LINK_ID_LEN],
    };
    let (mut stream, _) = connect_handshake(config.master, config, 0, intro, deadline)?;
    let mut table = read_table(&mut stream, config.processes)?;
    if table.devices[config.rank] != devices {
        return Err(refused(Some(0), HandshakeFault::BadTable));
    }
    table.addrs[0] = config.master;
    Ok((listener, table))
}

fn gather_table(
    listener: &TcpListener,
    config: &Config,
    devices: usize,
    deadline: Instant,
) -> DistributedResult<Table> {
    let processes = config.processes;
    let mut entries: Vec<Option<(SocketAddr, usize, TcpStream)>> =
        (0..processes).map(|_| None).collect();
    let mut joined = 1;
    if processes > 1 {
        let missing = {
            let filled: Vec<bool> = vec![false; processes];
            move || {
                filled
                    .iter()
                    .skip(1)
                    .position(|f| !f)
                    .map_or(0, |at| at + 1)
            }
        };
        serve_handshakes(
            listener,
            config,
            Some(deadline),
            &missing,
            &|| false,
            &mut |peer| {
                let Intro {
                    purpose, from, to, ..
                } = peer.intro;
                if purpose != Purpose::Join || from == 0 || from >= processes {
                    warn!("process {from} sent an unexpected join request");
                    return false;
                }
                if to == 0 || to > MAX_DEVICES {
                    warn!("process {from} brought {to} devices");
                    return false;
                }
                if entries[from].is_some() {
                    warn!("process {from} tried to join twice");
                    return false;
                }
                let Some(ip) = peer.ip else { return false };
                let addr = SocketAddr::new(ip, peer.intro.listen_port);
                entries[from] = Some((addr, to, peer.stream));
                joined += 1;
                joined == processes
            },
        )?;
    }
    let mut table = Table {
        addrs: vec![config.master],
        devices: vec![devices],
    };
    let mut streams = Vec::new();
    for entry in entries.into_iter().skip(1) {
        let (addr, count, stream) = entry.ok_or(refused(None, HandshakeFault::BadTable))?;
        table.addrs.push(addr);
        table.devices.push(count);
        streams.push(stream);
    }
    let encoded = encode_table(&table);
    for (at, stream) in streams.iter_mut().enumerate() {
        write_all(stream, &encoded, IoContext::Handshake, Some(at + 1))?;
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};

    use super::*;

    fn config(token: [u8; 32]) -> Config {
        Config::new(SocketAddr::from(([127, 0, 0, 1], 0)), 0, 2, token)
    }

    fn intro() -> Intro {
        Intro {
            purpose: Purpose::Pair,
            from: 1,
            to: 3,
            listen_port: 4242,
            index: 2,
            link: [9; LINK_ID_LEN],
        }
    }

    fn serve(config: Config) -> (SocketAddr, thread::JoinHandle<DistributedResult<Joined>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            accept_handshake(stream, &config, Duration::from_secs(5))
        });
        (addr, handle)
    }

    fn deadline() -> Instant {
        Instant::now() + Duration::from_secs(5)
    }

    #[test]
    fn matching_tokens_authenticate_both_ways() {
        let (addr, server) = serve(config([7; 32]));
        connect_handshake(addr, &config([7; 32]), 3, intro(), deadline()).unwrap();
        let joined = server.join().unwrap().unwrap();
        let got = joined.intro;
        assert_eq!(
            (got.from, got.to, got.index, got.listen_port),
            (1, 3, 2, 4242)
        );
        assert_eq!(got.purpose, Purpose::Pair);
    }

    #[test]
    fn wrong_token_or_settings_are_refused() {
        let (addr, server) = serve(config([7; 32]));
        let client = connect_handshake(addr, &config([8; 32]), 3, intro(), deadline());
        let auth = |r: &DistributedResult<_>| {
            matches!(
                r,
                Err(DistributedError::Handshake {
                    fault: HandshakeFault::AuthFailed,
                    ..
                })
            )
        };
        assert!(auth(&client.map(drop)));
        assert!(auth(&server.join().unwrap().map(drop)));

        let (addr, server) = serve(config([7; 32]));
        let mut loose = config([7; 32]);
        loose.seal = false;
        assert!(connect_handshake(addr, &loose, 3, intro(), deadline()).is_err());
        assert!(matches!(
            server.join().unwrap(),
            Err(DistributedError::Handshake {
                fault: HandshakeFault::Mismatch,
                ..
            })
        ));
    }

    #[test]
    fn garbage_is_refused() {
        let (addr, server) = serve(config([7; 32]));
        let mut raw = TcpStream::connect(addr).unwrap();
        let mut hello = [0u8; HELLO_LEN];
        raw.read_exact(&mut hello).unwrap();
        raw.write_all(&[0x55; JOIN_LEN]).unwrap();
        assert!(matches!(
            server.join().unwrap(),
            Err(DistributedError::Handshake {
                fault: HandshakeFault::BadMagic,
                ..
            })
        ));
    }

    #[test]
    fn table_round_trips_and_is_bounds_checked() {
        let table = Table {
            addrs: vec![
                "10.0.0.1:5000".parse().unwrap(),
                "[::1]:6000".parse().unwrap(),
            ],
            devices: vec![2, 3],
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let encoded = encode_table(&table);
        server.write_all(&encoded).unwrap();
        assert_eq!(read_table(&mut client, 2).unwrap(), table);
        server.write_all(&encoded).unwrap();
        assert!(read_table(&mut client, 3).is_err());
        let mut zero = encoded.clone();
        zero[8 + 19..8 + 23].copy_from_slice(&0u32.to_le_bytes());
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        server.write_all(&zero).unwrap();
        assert!(read_table(&mut client, 2).is_err());
    }
}
