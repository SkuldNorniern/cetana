use std::collections::HashMap;
use std::net::{SocketAddr, TcpListener};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::thread;
use std::time::{Duration, Instant};

use log::warn;

use super::config::Config;
use super::error::{DistributedError, DistributedResult, IoContext};
use super::handshake::{
    Intro, LINK_ID_LEN, Purpose, arm, connect_handshake, link_id, serve_handshakes,
};
use super::mailbox::Mailbox;
use super::tcp::{Stream, TcpChannel};
use super::wire::map_io;

/// Most remote ranks one rank keeps a connection to. Ring and hierarchical collectives need
/// two; point-to-point transfers and all-to-all open the rest on first use.
pub(super) const PEER_CAP: usize = 64;

/// Which global ranks live in which process: process `p` holds ranks `first[p]` up to
/// `first[p + 1]`.
pub(super) struct Topology {
    first: Vec<usize>,
}

impl Topology {
    pub(super) fn new(devices: &[usize]) -> Topology {
        let mut first = Vec::with_capacity(devices.len() + 1);
        let mut at = 0;
        first.push(0);
        for &count in devices {
            at += count;
            first.push(at);
        }
        Topology { first }
    }

    pub(super) fn world(&self) -> usize {
        self.first.last().copied().unwrap_or(0)
    }

    pub(super) fn process_of(&self, rank: usize) -> usize {
        self.first.partition_point(|&start| start <= rank) - 1
    }
}

/// Streams of a connection some rank dialed, gathered as they are accepted.
struct Arriving {
    link: [u8; LINK_ID_LEN],
    streams: Vec<Option<Stream>>,
}

type Slot = Arc<Mutex<Option<Arc<TcpChannel>>>>;

/// This process's part of a group that spans processes: where every process listens, and
/// the connections its ranks opened or accepted.
struct Net {
    config: Config,
    addrs: Vec<SocketAddr>,
    arriving: Mutex<HashMap<(usize, usize), Arriving>>,
    arrived: Condvar,
    open: Mutex<HashMap<(usize, usize), Slot>>,
}

/// Everything the ranks of one process share: the topology, in-process channels and, when
/// the group spans processes, the network side.
pub(super) struct Process {
    pub(super) topology: Topology,
    pub(super) me: usize,
    pub(super) timeout: Duration,
    pub(super) mailbox: Mailbox,
    net: Option<Arc<Net>>,
}

impl Process {
    pub(super) fn local(ranks: usize, timeout: Duration) -> Process {
        Process {
            topology: Topology::new(&[ranks]),
            me: 0,
            timeout,
            mailbox: Mailbox::default(),
            net: None,
        }
    }

    /// The process that joined with `config`, given the `table` from rendezvous, accepting
    /// connections on `listener` until it is dropped.
    pub(super) fn networked(
        config: &Config,
        listener: TcpListener,
        addrs: Vec<SocketAddr>,
        devices: &[usize],
    ) -> DistributedResult<Process> {
        let net = Arc::new(Net {
            config: config.clone(),
            addrs,
            arriving: Mutex::new(HashMap::new()),
            arrived: Condvar::new(),
            open: Mutex::new(HashMap::new()),
        });
        let topology = Topology::new(devices);
        let mine = (topology.first[config.rank], topology.first[config.rank + 1]);
        let weak = Arc::downgrade(&net);
        let accepting = config.clone();
        thread::Builder::new()
            .name("cetana-accept".into())
            .spawn(move || accept(listener, accepting, weak, mine))
            .map_err(|error| map_io(error, IoContext::Configure, None))?;
        Ok(Process {
            topology,
            me: config.rank,
            timeout: config.timeout,
            mailbox: Mailbox::default(),
            net: Some(net),
        })
    }

    pub(super) fn is_local(&self, rank: usize) -> bool {
        self.topology.process_of(rank) == self.me
    }

    /// The connection between local rank `me` and remote rank `peer`, opened on first use:
    /// the lower rank dials, the higher one waits for it.
    pub(super) fn tcp(&self, me: usize, peer: usize) -> DistributedResult<Arc<TcpChannel>> {
        let net = self.net.as_ref().ok_or(DistributedError::RankOutOfRange {
            rank: peer,
            size: self.topology.world(),
        })?;
        let slot = {
            let mut open = net.open.lock().unwrap_or_else(PoisonError::into_inner);
            if !open.contains_key(&(me, peer))
                && open.keys().filter(|(rank, _)| *rank == me).count() >= PEER_CAP
            {
                return Err(DistributedError::TooManyPeers { cap: PEER_CAP });
            }
            Arc::clone(open.entry((me, peer)).or_default())
        };
        let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(channel) = slot.as_ref() {
            return Ok(Arc::clone(channel));
        }
        let streams = if me < peer {
            net.dial(me, peer, self.topology.process_of(peer))?
        } else {
            net.wait(me, peer)?
        };
        let channel = Arc::new(TcpChannel::new(me, peer, streams)?);
        *slot = Some(Arc::clone(&channel));
        Ok(channel)
    }
}

impl Net {
    fn dial(&self, me: usize, peer: usize, process: usize) -> DistributedResult<Vec<Stream>> {
        let deadline = Instant::now() + self.config.timeout;
        let link = link_id()?;
        let addr = self.addrs[process];
        (0..self.config.streams)
            .map(|index| {
                let intro = Intro {
                    purpose: Purpose::Pair,
                    from: me,
                    to: peer,
                    listen_port: 0,
                    index,
                    link,
                };
                let (socket, session) =
                    connect_handshake(addr, &self.config, peer, intro, deadline)?;
                arm(&socket, Some(self.config.timeout))?;
                let (send, recv) = session.frames(&self.config, true);
                Ok(Stream { socket, send, recv })
            })
            .collect()
    }

    fn wait(&self, me: usize, peer: usize) -> DistributedResult<Vec<Stream>> {
        let deadline = Instant::now() + self.config.timeout;
        let mut arriving = self.arriving.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            let complete = arriving
                .get(&(me, peer))
                .is_some_and(|entry| entry.streams.iter().all(Option::is_some));
            if complete && let Some(entry) = arriving.remove(&(me, peer)) {
                return Ok(entry.streams.into_iter().flatten().collect());
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(DistributedError::Timeout { peer });
            }
            arriving = self
                .arrived
                .wait_timeout(arriving, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    fn arrive(&self, intro: Intro, stream: Stream) {
        let mut arriving = self.arriving.lock().unwrap_or_else(PoisonError::into_inner);
        let streams = self.config.streams;
        let entry = arriving
            .entry((intro.to, intro.from))
            .or_insert_with(|| Arriving {
                link: intro.link,
                streams: (0..streams).map(|_| None).collect(),
            });
        if entry.link != intro.link {
            entry.link = intro.link;
            entry.streams = (0..streams).map(|_| None).collect();
        }
        if let Some(slot) = entry.streams.get_mut(intro.index) {
            *slot = Some(stream);
        }
        self.arrived.notify_all();
    }
}

/// Serve the handshakes of ranks dialing this process's ranks until the process is gone.
fn accept(listener: TcpListener, config: Config, net: Weak<Net>, mine: (usize, usize)) {
    let gone = || net.strong_count() == 0;
    let outcome = serve_handshakes(&listener, &config, None, &|| 0, &gone, &mut |peer| {
        let Some(net) = net.upgrade() else {
            return true;
        };
        let intro = peer.intro;
        let ours = |rank: usize| (mine.0..mine.1).contains(&rank);
        if intro.purpose != Purpose::Pair
            || !ours(intro.to)
            || ours(intro.from)
            || intro.from >= intro.to
        {
            warn!("rank {} sent an unexpected connection", intro.from);
            return false;
        }
        if let Err(error) = arm(&peer.stream, Some(config.timeout)) {
            warn!(
                "could not configure a connection from rank {}: {error}",
                intro.from
            );
            return false;
        }
        let (send, recv) = peer.session.frames(&config, false);
        net.arrive(
            intro,
            Stream {
                socket: peer.stream,
                send,
                recv,
            },
        );
        false
    });
    if let Err(error) = outcome {
        warn!("stopped accepting connections: {error}");
    }
}
