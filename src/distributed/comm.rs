use std::collections::HashMap;
use std::sync::Arc;

use super::error::{DistributedError, DistributedResult};
use super::mailbox::{MemIn, MemOut};
use super::process::Process;
use super::tcp::{TcpChannel, TcpIn};
use super::wire::Op;

enum Out {
    Mem(MemOut),
    Tcp(Arc<TcpChannel>),
}

enum In {
    Mem(MemIn),
    Tcp(TcpIn),
}

/// One rank's ends of its channels on one lane, opened as the collectives first need them:
/// in-process peers through the mailbox, remote ones over TCP.
pub(super) struct Comm {
    process: Arc<Process>,
    me: usize,
    lane: u64,
    outs: HashMap<usize, Out>,
    ins: HashMap<usize, In>,
    /// Host buffer for widened partial sums, kept between collectives.
    pub(super) wide: Vec<u8>,
}

impl Comm {
    pub(super) fn new(process: Arc<Process>, me: usize, lane: u64) -> Comm {
        Comm {
            process,
            me,
            lane,
            outs: HashMap::new(),
            ins: HashMap::new(),
            wide: Vec::new(),
        }
    }

    fn out(&mut self, peer: usize) -> DistributedResult<&Out> {
        if !self.outs.contains_key(&peer) {
            let out = if self.process.is_local(peer) {
                Out::Mem(self.process.mailbox.outgoing(self.me, peer, self.lane)?)
            } else {
                Out::Tcp(self.process.tcp(self.me, peer)?)
            };
            self.outs.insert(peer, out);
        }
        self.outs.get(&peer).ok_or(DistributedError::GroupClosed)
    }

    fn inc(&mut self, peer: usize) -> DistributedResult<&In> {
        if !self.ins.contains_key(&peer) {
            let inc = if self.process.is_local(peer) {
                In::Mem(self.process.mailbox.incoming(peer, self.me, self.lane)?)
            } else {
                In::Tcp(self.process.tcp(self.me, peer)?.incoming(self.lane)?)
            };
            self.ins.insert(peer, inc);
        }
        self.ins.get(&peer).ok_or(DistributedError::GroupClosed)
    }

    /// Queue `data` for global rank `peer` as one message; returns once it is copied out.
    pub(super) fn send(&mut self, peer: usize, op: Op, data: &[u8]) -> DistributedResult<()> {
        let lane = self.lane;
        match self.out(peer)? {
            Out::Mem(out) => out.send(op, data),
            Out::Tcp(channel) => channel.send(lane, op, data),
        }
    }

    /// Receive one message of `len` bytes from global rank `peer`, piece by piece.
    pub(super) fn recv(
        &mut self,
        peer: usize,
        op: Op,
        len: usize,
        f: &mut dyn FnMut(usize, &[u8]) -> DistributedResult<()>,
    ) -> DistributedResult<()> {
        let timeout = self.process.timeout;
        match self.inc(peer)? {
            In::Mem(inc) => inc.recv(op, len, timeout, f),
            In::Tcp(inc) => inc.recv(op, len, timeout, f),
        }
    }

    /// Receive one message from `peer` into `buf`.
    pub(super) fn recv_into(
        &mut self,
        peer: usize,
        op: Op,
        buf: &mut [u8],
    ) -> DistributedResult<()> {
        self.recv(peer, op, buf.len(), &mut |at, piece| {
            buf[at..at + piece.len()].copy_from_slice(piece);
            Ok(())
        })
    }

    /// Block until every message queued for a remote peer was written.
    pub(super) fn flush(&mut self) -> DistributedResult<()> {
        for out in self.outs.values() {
            if let Out::Tcp(channel) = out {
                channel.flush()?;
            }
        }
        Ok(())
    }
}
