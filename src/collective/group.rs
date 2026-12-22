use std::io::Error as IoError;
use std::mem::take;
use std::sync::mpsc::{Sender, channel};
use std::thread;
use std::time::Duration;

use numina::DType;

use super::error::{CollectiveError, CollectiveResult, IoContext, LinkFault};
use super::handshake::TcpConfig;
use super::lanes::Staging;
use super::local::{self, LocalLink};
use super::reduce::{
    ReduceOp, check_reduce, chunk_bounds, narrow_bf16, scale_mean_f32, widen_bf16, width,
    wire_dtype,
};
use super::ring::{self, RingLink, StagedLink};
use super::shm::{self, ShmLink};
use super::tcp::{self, TcpLink};
use super::udp::{self, UdpLink};
use super::work::Work;
#[cfg(feature = "gpu")]
use crate::device::CaptureFault;
use crate::device::Device;
use crate::tensor::{PendingRead, PendingTensor, Tensor, TensorResult};

const LOCAL_TIMEOUT: Duration = Duration::from_secs(120);

/// Keep a region recorded for replay on `device` from replaying: a replay would skip the
/// collective the other ranks wait for.
fn unrecordable(device: &Device) {
    #[cfg(feature = "gpu")]
    if let Device::Gpu(gpu) = device {
        gpu.note_fault(CaptureFault::Collective);
    }
    #[cfg(not(feature = "gpu"))]
    let _ = device;
}

enum Transport {
    Solo,
    Local(LocalLink),
    Tcp(TcpLink),
    Udp(UdpLink),
    Shm(ShmLink),
}

/// A transport plus the first fault that left it out of step; once set, every collective
/// fails with [`CollectiveError::GroupBroken`] instead of reusing a half-read stream.
struct Link {
    transport: Transport,
    broken: Option<LinkFault>,
}

type Job = Box<dyn FnOnce(&mut Link) + Send>;
type Completion = Box<dyn FnOnce() + Send>;

/// One rank's handle on a group of cooperating ranks.
///
/// Collectives run in submission order on a worker thread owned by the group, so
/// every rank must issue the same collectives in the same order. The tensor
/// arguments are read when the collective runs; do not update them in place
/// before [`Work::wait`] returns.
#[derive(Clone)]
pub struct ProcessGroup {
    rank: usize,
    world_size: usize,
    jobs: Sender<Job>,
    completions: Sender<Completion>,
    staged: bool,
    peer: bool,
}

impl ProcessGroup {
    fn start(rank: usize, world_size: usize, transport: Transport) -> CollectiveResult<Self> {
        let staged = !matches!(transport, Transport::Solo);
        let peer = matches!(transport, Transport::Local(_));
        let mut link = Link {
            transport,
            broken: None,
        };
        let (jobs, queue) = channel::<Job>();
        let (completions, finishing) = channel::<Completion>();
        let configure = |error: IoError| CollectiveError::Io {
            kind: error.kind(),
            context: IoContext::Configure,
        };
        thread::Builder::new()
            .name(format!("cetana-completion-{rank}"))
            .spawn(move || {
                for done in finishing {
                    done();
                }
            })
            .map_err(configure)?;
        thread::Builder::new()
            .name(format!("cetana-collective-{rank}"))
            .spawn(move || {
                for job in queue {
                    job(&mut link);
                }
            })
            .map_err(configure)?;
        Ok(Self {
            rank,
            world_size,
            jobs,
            completions,
            staged,
            peer,
        })
    }

    /// A group of one rank; every collective is the identity.
    pub fn solo() -> CollectiveResult<Self> {
        Self::start(0, 1, Transport::Solo)
    }

    /// `world_size` ranks inside this process, one handle per rank, to be driven from separate threads.
    /// Tensors may live on different devices; moves between GPUs use a direct peer copy when
    /// available and are otherwise staged through host memory.
    pub fn local(world_size: usize) -> CollectiveResult<Vec<Self>> {
        Self::local_with_timeout(world_size, LOCAL_TIMEOUT)
    }

    /// [`local`](Self::local) with an explicit bound on waiting for a neighbour.
    pub fn local_with_timeout(world_size: usize, timeout: Duration) -> CollectiveResult<Vec<Self>> {
        if world_size == 0 {
            return Err(CollectiveError::BadWorldSize { world_size });
        }
        if world_size == 1 {
            return Ok(vec![Self::solo()?]);
        }
        local::ring(world_size, timeout)
            .into_iter()
            .map(|link| Self::start(link.rank, world_size, Transport::Local(link)))
            .collect()
    }

    /// Join a group of processes over TCP. Blocks until all ranks have joined or `config.connect_timeout` passes.
    ///
    /// Ranks prove knowledge of the shared token when they join, and every frame is sealed
    /// with AES-256-GCM under a key derived per connection from that token and the handshake
    /// nonces, so payloads stay secret and a modified, replayed, reordered or injected frame
    /// is rejected. `TcpConfig::secure_frames` turns sealing off for networks no one else
    /// can reach.
    ///
    /// With `config.udp` set, ranks still join over TCP but collective data travels in
    /// sealed UDP datagrams, retransmitted until acknowledged. With `config.shm` set, every
    /// rank must be on this machine and data moves through shared-memory rings.
    pub fn tcp(config: &TcpConfig) -> CollectiveResult<Self> {
        config.validate()?;
        if config.world_size == 1 {
            return Self::solo();
        }
        let transport = match (config.udp, config.shm) {
            (Some(settings), _) => Transport::Udp(udp::connect(config, settings)?),
            (None, Some(settings)) => Transport::Shm(shm::connect(config, settings)?),
            (None, None) => Transport::Tcp(tcp::connect(config)?),
        };
        Self::start(config.rank, config.world_size, transport)
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    fn submit<T: Send + 'static>(
        &self,
        run: impl FnOnce(&mut Link) -> CollectiveResult<T> + Send + 'static,
    ) -> Work<T> {
        let (tx, rx) = channel();
        let job: Job = Box::new(move |link| {
            let _ = tx.send(run(link));
        });
        if let Err(rejected) = self.jobs.send(job) {
            drop(rejected);
        }
        Work::new(rx)
    }

    /// Reduce `t` across ranks; every rank receives the result. A tensor on a GPU starts
    /// copying to the host now, overlapping launches recorded after this call, and the result
    /// is copied back by a second thread, so the next collective does not wait for the copy.
    pub fn all_reduce_async(&self, t: &Tensor, op: ReduceOp) -> Work<Tensor> {
        unrecordable(&t.device());
        let t = t.clone();
        let read = check_reduce(op, t.dtype())
            .ok()
            .and_then(|()| self.start_read(&t, t.dtype(), true));
        self.submit_staged(move |link| link.all_reduce(&t, read, op))
    }

    fn start_read(&self, t: &Tensor, wire: DType, host: bool) -> Option<TensorResult<PendingRead>> {
        (self.world_size > 1 && self.staged && host && width(wire).is_ok()).then(|| t.begin_read())
    }

    fn submit_staged(
        &self,
        run: impl FnOnce(&mut Link) -> CollectiveResult<(PendingTensor, DType)> + Send + 'static,
    ) -> Work<Tensor> {
        let (tx, rx) = channel();
        let completions = self.completions.clone();
        let job: Job = Box::new(move |link| {
            let pending = run(link);
            let done: Completion = Box::new(move || {
                let _ = tx.send(
                    pending.and_then(|(pending, dtype)| Ok(pending.wait()?.to_dtype(dtype)?)),
                );
            });
            let _ = completions.send(done);
        });
        if let Err(rejected) = self.jobs.send(job) {
            drop(rejected);
        }
        Work::new(rx)
    }

    /// Blocking [`all_reduce_async`](Self::all_reduce_async).
    pub fn all_reduce(&self, t: &Tensor, op: ReduceOp) -> CollectiveResult<Tensor> {
        self.all_reduce_async(t, op).wait()
    }

    /// Every rank receives `root`'s tensor; other ranks pass a tensor of the same shape and dtype.
    pub fn broadcast_async(&self, t: &Tensor, root: usize) -> Work<Tensor> {
        unrecordable(&t.device());
        let t = t.clone();
        let world_size = self.world_size;
        self.submit(move |link| {
            if root >= world_size {
                return Err(CollectiveError::RankOutOfRange {
                    rank: root,
                    world_size,
                });
            }
            link.broadcast(&t, root)
        })
    }

    pub fn broadcast(&self, t: &Tensor, root: usize) -> CollectiveResult<Tensor> {
        self.broadcast_async(t, root).wait()
    }

    /// Concatenate every rank's equally shaped tensor along dimension 0, in rank order.
    pub fn all_gather_async(&self, t: &Tensor) -> Work<Tensor> {
        unrecordable(&t.device());
        let t = t.clone();
        let read = self.start_read(&t, wire_dtype(t.dtype()), !self.peer);
        self.submit_staged(move |link| link.all_gather(&t, read))
    }

    pub fn all_gather(&self, t: &Tensor) -> CollectiveResult<Tensor> {
        self.all_gather_async(t).wait()
    }

    /// Reduce the flattened `t` across ranks and return this rank's slice as a 1-D tensor.
    /// Element `i` of `n` goes to rank `i * world_size / n`'s chunk boundaries, so uneven
    /// sizes give some ranks one element more.
    pub fn reduce_scatter_async(&self, t: &Tensor, op: ReduceOp) -> Work<Tensor> {
        unrecordable(&t.device());
        let t = t.clone();
        let read = check_reduce(op, t.dtype())
            .ok()
            .and_then(|()| self.start_read(&t, wire_dtype(t.dtype()), !self.peer));
        self.submit_staged(move |link| link.reduce_scatter(&t, read, op))
    }

    pub fn reduce_scatter(&self, t: &Tensor, op: ReduceOp) -> CollectiveResult<Tensor> {
        self.reduce_scatter_async(t, op).wait()
    }

    /// Hand `t` to rank `dst`, which must call [`recv_async`](Self::recv_async) for `self.rank()`.
    /// Transfers between one pair arrive in the order they were sent. Only in-process groups
    /// from [`local`](Self::local) support point-to-point transfers.
    pub fn send_async(&self, t: &Tensor, dst: usize) -> Work<()> {
        unrecordable(&t.device());
        let t = t.clone();
        self.submit(move |link| link.send(t, dst))
    }

    pub fn send(&self, t: &Tensor, dst: usize) -> CollectiveResult<()> {
        self.send_async(t, dst).wait()
    }

    /// The next tensor rank `src` sent to this rank, moved to `device`. Blocks the group's
    /// worker until it arrives, so collectives queued behind it wait too.
    pub fn recv_async(&self, src: usize, device: &Device) -> Work<Tensor> {
        unrecordable(device);
        let device = device.clone();
        self.submit(move |link| link.recv(src, &device))
    }

    pub fn recv(&self, src: usize, device: &Device) -> CollectiveResult<Tensor> {
        self.recv_async(src, device).wait()
    }

    /// Return once every rank has entered the barrier.
    pub fn barrier_async(&self) -> Work<()> {
        self.submit(|link| link.barrier())
    }

    pub fn barrier(&self) -> CollectiveResult<()> {
        self.barrier_async().wait()
    }
}

fn host_dims_first(dims: &[usize], world_size: usize) -> Vec<usize> {
    let mut out = dims.to_vec();
    match out.first_mut() {
        Some(first) => *first *= world_size,
        None => out.push(world_size),
    }
    out
}

fn with_staging<L: StagedLink, T>(
    link: &mut L,
    run: impl FnOnce(&mut L, &mut Staging) -> CollectiveResult<T>,
) -> CollectiveResult<T> {
    let mut staging = take(link.staging());
    let result = run(link, &mut staging);
    *link.staging() = staging;
    result
}

/// All-reduce `t`, whose bytes are arriving as `read`, over `link` and start copying the result back.
/// bf16 is summed in f32 and rounded once: between two ranks it travels as bf16 and is combined in
/// f32 on arrival, with more ranks the partial sums travel as f32.
fn reduce_staged(
    link: &mut impl RingLink,
    wire_buf: &mut Vec<u8>,
    t: &Tensor,
    read: PendingRead,
    op: ReduceOp,
) -> CollectiveResult<PendingTensor> {
    let mut bytes = read.wait()?;
    let world = link.world_size();
    let pair = t.dtype() == DType::BF16 && world == 2;
    let widened = t.dtype() == DType::BF16 && !pair;
    let wire = if pair {
        DType::BF16
    } else {
        wire_dtype(t.dtype())
    };
    let es = width(wire)?;
    if widened {
        widen_bf16(&bytes, wire_buf);
    }
    {
        let buf: &mut [u8] = if widened { wire_buf } else { &mut bytes };
        let n = buf.len() / es;
        let bounds = |i: usize| {
            let (a, b) = chunk_bounds(n, world, i);
            (a * es, b * es)
        };
        ring::reduce_scatter(link, buf, wire, op, &bounds)?;
        if op == ReduceOp::Mean && !pair {
            let (a, b) = bounds(link.rank());
            scale_mean_f32(&mut buf[a..b], world);
        }
        ring::all_gather(link, buf, wire, &bounds)?;
    }
    if widened {
        narrow_bf16(wire_buf, &mut bytes);
    }
    Ok(Tensor::begin_from_staged(
        t.dtype(),
        t.dims(),
        bytes,
        &t.device(),
    )?)
}

fn staged_all_reduce(
    link: &mut impl StagedLink,
    t: &Tensor,
    read: PendingRead,
    op: ReduceOp,
) -> CollectiveResult<PendingTensor> {
    let mut wire = take(&mut link.staging().wire);
    let result = reduce_staged(link, &mut wire, t, read, op);
    link.staging().wire = wire;
    result
}

fn staged_reduce_scatter(
    link: &mut impl StagedLink,
    t: &Tensor,
    read: PendingRead,
    op: ReduceOp,
) -> CollectiveResult<(PendingTensor, DType)> {
    with_staging(link, |link, staging| {
        let mut bytes = read.wait()?;
        let widened = t.dtype() == DType::BF16;
        let wire = if widened { DType::F32 } else { t.dtype() };
        if widened {
            widen_bf16(&bytes, &mut staging.wire);
        }
        let buf: &mut [u8] = if widened {
            &mut staging.wire
        } else {
            &mut bytes
        };
        let es = width(wire)?;
        let world = link.world_size();
        let n = buf.len() / es;
        let bounds = |i: usize| {
            let (a, b) = chunk_bounds(n, world, i);
            (a * es, b * es)
        };
        ring::reduce_scatter(link, buf, wire, op, &bounds)?;
        let (a, b) = bounds(link.rank());
        if op == ReduceOp::Mean {
            scale_mean_f32(&mut buf[a..b], world);
        }
        let device = t.device();
        let mut piece = Tensor::staged_bytes(b - a, &device)?;
        piece.copy_from_slice(&buf[a..b]);
        let pending = Tensor::begin_from_staged(wire, &[(b - a) / es], piece, &device)?;
        Ok((pending, t.dtype()))
    })
}

fn staged_all_gather(
    link: &mut impl StagedLink,
    t: &Tensor,
    read: PendingRead,
) -> CollectiveResult<(PendingTensor, DType)> {
    width(t.dtype())?;
    let per = t.dtype().byte_len(t.numel())?;
    let world = link.world_size();
    let device = t.device();
    let mut all = Tensor::staged_bytes(per * world, &device)?;
    let own = read.wait()?;
    let at = link.rank() * per;
    all[at..at + per].copy_from_slice(&own);
    drop(own);
    let bounds = |i: usize| (i * per, (i + 1) * per);
    ring::all_gather(link, &mut all, t.dtype(), &bounds)?;
    let dims = host_dims_first(t.dims(), world);
    let pending = Tensor::begin_from_staged(t.dtype(), &dims, all, &device)?;
    Ok((pending, t.dtype()))
}

fn staged_broadcast(
    link: &mut impl StagedLink,
    t: &Tensor,
    root: usize,
) -> CollectiveResult<Tensor> {
    with_staging(link, |link, staging| {
        staging.raw.resize(t.dtype().byte_len(t.numel())?, 0);
        if link.rank() == root {
            t.read_into(&mut staging.raw)?;
        }
        ring::broadcast(link, &mut staging.raw, t.dtype(), root)?;
        Ok(Tensor::from_bytes(
            t.dtype(),
            t.dims(),
            &staging.raw,
            &t.device(),
        )?)
    })
}

impl Transport {
    fn all_reduce(
        &mut self,
        t: &Tensor,
        read: Option<TensorResult<PendingRead>>,
        op: ReduceOp,
    ) -> CollectiveResult<(PendingTensor, DType)> {
        check_reduce(op, t.dtype())?;
        if matches!(self, Transport::Solo) {
            return Ok((PendingTensor::Ready(t.clone()), t.dtype()));
        }
        let read = match read {
            Some(read) => read,
            None => t.begin_read(),
        };
        let pending = match self {
            Transport::Solo => PendingTensor::Ready(t.clone()),
            Transport::Local(link) => staged_all_reduce(link, t, read?, op)?,
            Transport::Tcp(link) => staged_all_reduce(link, t, read?, op)?,
            Transport::Udp(link) => staged_all_reduce(link, t, read?, op)?,
            Transport::Shm(link) => staged_all_reduce(link, t, read?, op)?,
        };
        Ok((pending, t.dtype()))
    }

    fn reduce_scatter(
        &mut self,
        t: &Tensor,
        read: Option<TensorResult<PendingRead>>,
        op: ReduceOp,
    ) -> CollectiveResult<(PendingTensor, DType)> {
        check_reduce(op, t.dtype())?;
        let read = || read.unwrap_or_else(|| t.begin_read());
        match self {
            Transport::Solo => {
                let flat = t.contiguous()?.reshape(&[t.numel()])?;
                Ok((PendingTensor::Ready(flat), t.dtype()))
            }
            Transport::Local(link) => {
                Ok((PendingTensor::Ready(link.reduce_scatter(t, op)?), t.dtype()))
            }
            Transport::Tcp(link) => staged_reduce_scatter(link, t, read()?, op),
            Transport::Udp(link) => staged_reduce_scatter(link, t, read()?, op),
            Transport::Shm(link) => staged_reduce_scatter(link, t, read()?, op),
        }
    }

    fn all_gather(
        &mut self,
        t: &Tensor,
        read: Option<TensorResult<PendingRead>>,
    ) -> CollectiveResult<(PendingTensor, DType)> {
        width(wire_dtype(t.dtype()))?;
        let read = || read.unwrap_or_else(|| t.begin_read());
        match self {
            Transport::Solo => Ok((PendingTensor::Ready(t.clone()), t.dtype())),
            Transport::Local(link) => Ok((PendingTensor::Ready(link.all_gather(t)?), t.dtype())),
            Transport::Tcp(link) => staged_all_gather(link, t, read()?),
            Transport::Udp(link) => staged_all_gather(link, t, read()?),
            Transport::Shm(link) => staged_all_gather(link, t, read()?),
        }
    }

    fn broadcast(&mut self, t: &Tensor, root: usize) -> CollectiveResult<Tensor> {
        width(t.dtype())?;
        match self {
            Transport::Solo => Ok(t.clone()),
            Transport::Local(link) => link.broadcast(t, root),
            Transport::Tcp(link) => staged_broadcast(link, t, root),
            Transport::Udp(link) => staged_broadcast(link, t, root),
            Transport::Shm(link) => staged_broadcast(link, t, root),
        }
    }

    fn barrier(&mut self) -> CollectiveResult<()> {
        match self {
            Transport::Solo => Ok(()),
            Transport::Local(link) => link.barrier(),
            Transport::Tcp(link) => ring::barrier(link),
            Transport::Udp(link) => ring::barrier(link),
            Transport::Shm(link) => ring::barrier(link),
        }
    }
}

impl Link {
    fn run<T>(
        &mut self,
        op: impl FnOnce(&mut Transport) -> CollectiveResult<T>,
    ) -> CollectiveResult<T> {
        if let Some(cause) = self.broken {
            return Err(CollectiveError::GroupBroken { cause });
        }
        let result = op(&mut self.transport);
        if let Err(error) = &result {
            self.broken = error.link_fault();
        }
        result
    }

    fn all_reduce(
        &mut self,
        t: &Tensor,
        read: Option<TensorResult<PendingRead>>,
        op: ReduceOp,
    ) -> CollectiveResult<(PendingTensor, DType)> {
        self.run(|transport| transport.all_reduce(t, read, op))
    }

    fn reduce_scatter(
        &mut self,
        t: &Tensor,
        read: Option<TensorResult<PendingRead>>,
        op: ReduceOp,
    ) -> CollectiveResult<(PendingTensor, DType)> {
        self.run(|transport| transport.reduce_scatter(t, read, op))
    }

    fn all_gather(
        &mut self,
        t: &Tensor,
        read: Option<TensorResult<PendingRead>>,
    ) -> CollectiveResult<(PendingTensor, DType)> {
        self.run(|transport| transport.all_gather(t, read))
    }

    fn broadcast(&mut self, t: &Tensor, root: usize) -> CollectiveResult<Tensor> {
        self.run(|transport| transport.broadcast(t, root))
    }

    fn barrier(&mut self) -> CollectiveResult<()> {
        self.run(|transport| transport.barrier())
    }

    fn send(&mut self, t: Tensor, dst: usize) -> CollectiveResult<()> {
        self.run(|transport| match transport {
            Transport::Local(link) => link.send_to(dst, t),
            _ => Err(CollectiveError::PointToPointUnsupported),
        })
    }

    fn recv(&mut self, src: usize, device: &Device) -> CollectiveResult<Tensor> {
        self.run(|transport| match transport {
            Transport::Local(link) => link.recv_from(src, device),
            _ => Err(CollectiveError::PointToPointUnsupported),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::time::Instant;

    use super::*;
    use crate::collective::udp::Chaos;
    use crate::collective::{ShmConfig, UdpConfig};
    use crate::device::Device;
    #[cfg(feature = "gpu")]
    use crate::device::devices;

    const OPS: [ReduceOp; 4] = [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max, ReduceOp::Min];

    fn free_addr() -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap()
    }

    fn config(master: SocketAddr, rank: usize, world: usize) -> TcpConfig {
        TcpConfig {
            connect_timeout: Duration::from_secs(20),
            collective_timeout: Duration::from_secs(20),
            ..TcpConfig::new(master, rank, world, [9; 32])
        }
    }

    fn f32_data(rank: usize, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((rank * 7919 + i * 31) % 1000) as f32 / 8.0 - 20.0)
            .collect()
    }

    fn i64_data(rank: usize, n: usize) -> Vec<i64> {
        (0..n)
            .map(|i| ((rank * 104729 + i * 37) % 100003) as i64 - 50000)
            .collect()
    }

    fn reference<T: Copy>(
        world: usize,
        n: usize,
        data: fn(usize, usize) -> Vec<T>,
        f: fn(T, T) -> T,
    ) -> Vec<T> {
        let mut acc = data(0, n);
        for rank in 1..world {
            for (a, b) in acc.iter_mut().zip(data(rank, n)) {
                *a = f(*a, b);
            }
        }
        acc
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    fn run_tcp<T: Send>(world: usize, body: impl Fn(ProcessGroup) -> T + Sync) -> Vec<T> {
        run_tcp_streams(world, 1, body)
    }

    fn run_tcp_streams<T: Send>(
        world: usize,
        streams: usize,
        body: impl Fn(ProcessGroup) -> T + Sync,
    ) -> Vec<T> {
        let master = free_addr();
        thread::scope(|scope| {
            let handles: Vec<_> = (0..world)
                .map(|rank| {
                    let body = &body;
                    scope.spawn(move || {
                        let config = TcpConfig {
                            streams,
                            ..config(master, rank, world)
                        };
                        body(ProcessGroup::tcp(&config).unwrap())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    fn run_udp<T: Send>(
        world: usize,
        settings: UdpConfig,
        chaos: Option<Chaos>,
        body: impl Fn(ProcessGroup) -> T + Sync,
    ) -> Vec<T> {
        let master = free_addr();
        thread::scope(|scope| {
            let handles: Vec<_> = (0..world)
                .map(|rank| {
                    let body = &body;
                    scope.spawn(move || {
                        let config = TcpConfig {
                            udp: Some(settings),
                            ..config(master, rank, world)
                        };
                        let group = match chaos {
                            None => ProcessGroup::tcp(&config).unwrap(),
                            Some(chaos) => {
                                let link = udp::connect_lossy(&config, settings, chaos).unwrap();
                                ProcessGroup::start(rank, world, Transport::Udp(link)).unwrap()
                            }
                        };
                        body(group)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    fn run_shm<T: Send>(
        world: usize,
        settings: ShmConfig,
        body: impl Fn(ProcessGroup) -> T + Sync,
    ) -> Vec<T> {
        let master = free_addr();
        thread::scope(|scope| {
            let handles: Vec<_> = (0..world)
                .map(|rank| {
                    let body = &body;
                    scope.spawn(move || {
                        let config = TcpConfig {
                            shm: Some(settings),
                            ..config(master, rank, world)
                        };
                        body(ProcessGroup::tcp(&config).unwrap())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    fn run_local<T: Send>(world: usize, body: impl Fn(ProcessGroup) -> T + Sync) -> Vec<T> {
        let groups = ProcessGroup::local(world).unwrap();
        thread::scope(|scope| {
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| {
                    let body = &body;
                    scope.spawn(move || body(group))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    fn check_all_reduce(group: &ProcessGroup, n: usize) {
        let world = group.world_size();
        let cpu = Device::cpu();
        let rank = group.rank();
        let x = Tensor::from_vec(f32_data(rank, n), &[n], &cpu).unwrap();
        for op in OPS {
            let got = group.all_reduce(&x, op).unwrap().to_vec::<f32>().unwrap();
            let want = match op {
                ReduceOp::Sum => reference(world, n, f32_data, |a, b| a + b),
                ReduceOp::Mean => reference(world, n, f32_data, |a, b| a + b)
                    .into_iter()
                    .map(|v| v / world as f32)
                    .collect(),
                ReduceOp::Max => reference(world, n, f32_data, f32::max),
                ReduceOp::Min => reference(world, n, f32_data, f32::min),
                ReduceOp::Prod => unreachable!(),
            };
            close(&got, &want);
        }
        let y = Tensor::from_vec(i64_data(rank, n), &[n], &cpu).unwrap();
        let got = group
            .all_reduce(&y, ReduceOp::Sum)
            .unwrap()
            .to_vec::<i64>()
            .unwrap();
        assert_eq!(got, reference(world, n, i64_data, |a, b| a + b));
        let got = group
            .all_reduce(&y, ReduceOp::Max)
            .unwrap()
            .to_vec::<i64>()
            .unwrap();
        assert_eq!(got, reference(world, n, i64_data, i64::max));
        let z = y.to_dtype(DType::I32).unwrap();
        let got = group
            .all_reduce(&z, ReduceOp::Min)
            .unwrap()
            .to_vec::<i32>()
            .unwrap();
        let want: Vec<i32> = reference(world, n, i64_data, i64::min)
            .into_iter()
            .map(|v| v as i32)
            .collect();
        assert_eq!(got, want);
        for (t, op) in [(&z, ReduceOp::Mean), (&x, ReduceOp::Prod)] {
            assert!(matches!(
                group.all_reduce(t, op),
                Err(CollectiveError::UnsupportedReduce { .. })
            ));
        }
        let b = x.to_dtype(DType::BF16).unwrap();
        let got = group.all_reduce(&b, ReduceOp::Sum).unwrap();
        assert_eq!(got.dtype(), DType::BF16);
        let got = got.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let want: Vec<f32> = (0..world)
            .map(|r| {
                Tensor::from_vec(f32_data(r, n), &[n], &cpu)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
            })
            .fold(vec![0.0; n], |acc, v| {
                acc.iter().zip(v).map(|(a, b)| a + b).collect()
            });
        for (x, y) in got.iter().zip(&want) {
            assert!((x - y).abs() <= 0.01 * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    #[test]
    fn tcp_all_reduce_matches_reference() {
        for world in [2, 3, 4] {
            run_tcp(world, |group| {
                for n in [0, 1, 2, 5, 1001] {
                    check_all_reduce(&group, n);
                }
            });
        }
    }

    #[test]
    fn tcp_all_reduce_streams_large_chunks() {
        let n = 700_001;
        run_tcp(2, |group| {
            let x = Tensor::from_vec(f32_data(group.rank(), n), &[n], &Device::cpu()).unwrap();
            let got = group
                .all_reduce(&x, ReduceOp::Sum)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            close(&got, &reference(2, n, f32_data, |a, b| a + b));
        });
    }

    #[test]
    fn tcp_streams_match_local_transport() {
        for world in [2, 3] {
            let want = run_local(world, collectives);
            for streams in [1, 4] {
                assert!(run_tcp_streams(world, streams, collectives) == want);
            }
        }
    }

    #[test]
    fn udp_matches_local_transport_even_when_lossy() {
        let lossy = Chaos {
            drop: 7,
            duplicate: 11,
            hold: 13,
        };
        for world in [2, 3] {
            let want = run_local(world, collectives);
            for (sockets, payload, chaos) in [
                (1, 1400, None),
                (1, 1400, Some(lossy)),
                (3, 8900, Some(lossy)),
            ] {
                let settings = UdpConfig {
                    sockets,
                    payload,
                    window: 64,
                };
                assert!(run_udp(world, settings, chaos, collectives) == want);
            }
        }
    }

    #[test]
    fn shm_matches_local_transport() {
        let small = ShmConfig {
            slots: 3,
            slot_bytes: 16 << 10,
        };
        for world in [2, 3] {
            let want = run_local(world, collectives);
            for settings in [ShmConfig::default(), small] {
                assert!(run_shm(world, settings, collectives) == want);
            }
            run_shm(world, small, |group| check_other_collectives(&group));
        }
    }

    fn collectives(group: ProcessGroup) -> Vec<Vec<f32>> {
        let cpu = Device::cpu();
        let mut out = Vec::new();
        for n in [0, 1, 5, 300_007] {
            let x = Tensor::from_vec(f32_data(group.rank(), n), &[n], &cpu).unwrap();
            let sum = group.all_reduce(&x, ReduceOp::Sum).unwrap();
            out.push(sum.to_vec::<f32>().unwrap());
            let b = x.to_dtype(DType::BF16).unwrap();
            let sum = group.all_reduce(&b, ReduceOp::Sum).unwrap();
            out.push(sum.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap());
            let root = group.broadcast(&x, group.world_size() - 1).unwrap();
            out.push(root.to_vec::<f32>().unwrap());
        }
        group.barrier().unwrap();
        out
    }

    fn check_other_collectives(group: &ProcessGroup) {
        let world = group.world_size();
        let rank = group.rank();
        let cpu = Device::cpu();
        for n in [0usize, 1, 7] {
            let own = Tensor::from_vec(f32_data(rank, n), &[n], &cpu).unwrap();
            for root in 0..world {
                let got = group
                    .broadcast(&own, root)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                assert_eq!(got, f32_data(root, n));
            }
            let m = Tensor::from_vec(f32_data(rank, n * 2), &[n, 2], &cpu).unwrap();
            let gathered = group.all_gather(&m).unwrap();
            assert_eq!(gathered.dims(), [n * world, 2]);
            let want: Vec<f32> = (0..world).flat_map(|r| f32_data(r, n * 2)).collect();
            assert_eq!(gathered.to_vec::<f32>().unwrap(), want);
        }
        for n in [0usize, 3, 10, 301] {
            let own = Tensor::from_vec(f32_data(rank, n), &[n], &cpu).unwrap();
            let (a, b) = super::chunk_bounds(n, world, rank);
            for op in OPS {
                let want: Vec<f32> = match op {
                    ReduceOp::Sum => reference(world, n, f32_data, |a, b| a + b),
                    ReduceOp::Mean => reference(world, n, f32_data, |a, b| a + b)
                        .into_iter()
                        .map(|v| v / world as f32)
                        .collect(),
                    ReduceOp::Max => reference(world, n, f32_data, f32::max),
                    ReduceOp::Min => reference(world, n, f32_data, f32::min),
                    ReduceOp::Prod => unreachable!(),
                };
                let got = group
                    .reduce_scatter(&own, op)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                close(&got, &want[a..b]);
            }
            let half = own.to_dtype(DType::BF16).unwrap();
            let gathered = group.all_gather(&half).unwrap();
            let want: Vec<f32> = (0..world)
                .flat_map(|r| {
                    Tensor::from_vec(f32_data(r, n), &[n], &cpu)
                        .unwrap()
                        .to_dtype(DType::BF16)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap()
                })
                .collect();
            assert_eq!(
                gathered
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap(),
                want
            );
        }
        group.barrier().unwrap();
    }

    #[test]
    fn tcp_other_collectives() {
        for world in [2, 3] {
            run_tcp(world, |group| check_other_collectives(&group));
        }
    }

    #[test]
    fn tcp_async_collectives_complete_in_order() {
        run_tcp(3, |group| {
            let cpu = Device::cpu();
            let a = Tensor::from_vec(f32_data(group.rank(), 64), &[64], &cpu).unwrap();
            let b = Tensor::from_vec(i64_data(group.rank(), 33), &[33], &cpu).unwrap();
            let first = group.all_reduce_async(&a, ReduceOp::Sum);
            let second = group.all_reduce_async(&b, ReduceOp::Min);
            let barrier = group.barrier_async();
            close(
                &first.wait().unwrap().to_vec::<f32>().unwrap(),
                &reference(3, 64, f32_data, |x, y| x + y),
            );
            assert_eq!(
                second.wait().unwrap().to_vec::<i64>().unwrap(),
                reference(3, 33, i64_data, i64::min)
            );
            barrier.wait().unwrap();
        });
    }

    #[test]
    fn tcp_world_of_one_is_identity() {
        let group = ProcessGroup::tcp(&config(free_addr(), 0, 1)).unwrap();
        let x = Tensor::from_vec(vec![1.0f32, 2.0], &[2], &Device::cpu()).unwrap();
        assert_eq!(
            group
                .all_reduce(&x, ReduceOp::Sum)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [1.0, 2.0]
        );
    }

    #[test]
    fn tcp_wrong_token_is_rejected() {
        let master = free_addr();
        let mut good = config(master, 0, 2);
        good.connect_timeout = Duration::from_secs(2);
        let mut bad = config(master, 1, 2);
        bad.token = [1; 32];
        bad.connect_timeout = Duration::from_secs(2);
        let (host, joiner) = thread::scope(|scope| {
            let host = scope.spawn(|| ProcessGroup::tcp(&good).err());
            let joiner = scope.spawn(|| ProcessGroup::tcp(&bad).err());
            (host.join().unwrap(), joiner.join().unwrap())
        });
        assert!(matches!(
            joiner,
            Some(CollectiveError::AuthFailed { peer: 0 })
        ));
        assert!(matches!(host, Some(CollectiveError::Timeout { .. })));
    }

    #[test]
    fn tcp_join_ignores_a_silent_socket() {
        let master = free_addr();
        let started = Instant::now();
        thread::scope(|scope| {
            let host = scope.spawn(|| ProcessGroup::tcp(&config(master, 0, 2)).map(|_| ()));
            let silent = loop {
                match TcpStream::connect(master) {
                    Ok(stream) => break stream,
                    Err(_) => thread::sleep(Duration::from_millis(10)),
                }
            };
            let joiner = scope.spawn(|| ProcessGroup::tcp(&config(master, 1, 2)).map(|_| ()));
            host.join().unwrap().unwrap();
            joiner.join().unwrap().unwrap();
            drop(silent);
        });
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn tcp_peer_death_is_an_error_not_a_hang() {
        let master = free_addr();
        let started = Instant::now();
        let results = thread::scope(|scope| {
            let handles: Vec<_> = (0..3)
                .map(|rank| {
                    scope.spawn(move || {
                        let mut cfg = config(master, rank, 3);
                        cfg.connect_timeout = Duration::from_secs(3);
                        cfg.collective_timeout = Duration::from_secs(3);
                        let group = ProcessGroup::tcp(&cfg).unwrap();
                        if rank == 2 {
                            return None;
                        }
                        let x =
                            Tensor::from_vec(f32_data(rank, 1 << 16), &[1 << 16], &Device::cpu())
                                .unwrap();
                        Some(group.all_reduce(&x, ReduceOp::Sum).err())
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert!(started.elapsed() < Duration::from_secs(15));
        for result in results.into_iter().take(2) {
            assert!(matches!(
                result,
                Some(Some(
                    CollectiveError::PeerClosed { .. } | CollectiveError::Timeout { .. }
                ))
            ));
        }
    }

    #[test]
    fn local_all_reduce_matches_reference() {
        for world in [2, 3, 4] {
            run_local(world, |group| {
                for n in [0, 1, 2, 5, 1001] {
                    check_all_reduce(&group, n);
                }
            });
        }
    }

    #[test]
    fn local_other_collectives() {
        for world in [2, 3] {
            run_local(world, |group| check_other_collectives(&group));
        }
    }

    #[test]
    fn a_failed_collective_breaks_the_group_for_good() {
        let mut groups = ProcessGroup::local_with_timeout(2, Duration::from_millis(300)).unwrap();
        let survivor = groups.remove(0);
        let _idle = groups;
        let x = Tensor::from_vec(vec![1.0f32; 8], &[8], &Device::cpu()).unwrap();
        assert!(matches!(
            survivor.all_reduce(&x, ReduceOp::Sum),
            Err(CollectiveError::Timeout { .. })
        ));
        let started = Instant::now();
        for _ in 0..2 {
            assert!(matches!(
                survivor.all_reduce(&x, ReduceOp::Sum),
                Err(CollectiveError::GroupBroken {
                    cause: LinkFault::Timeout
                })
            ));
            assert!(matches!(
                survivor.barrier(),
                Err(CollectiveError::GroupBroken { .. })
            ));
        }
        assert!(started.elapsed() < Duration::from_millis(250));
    }

    #[test]
    fn local_point_to_point_keeps_order_per_pair() {
        let cpu = Device::cpu();
        run_local(3, |group| {
            let rank = group.rank();
            let make = |k: usize| {
                let v = vec![(10 * rank + k) as f32; 2 + k];
                Tensor::from_vec(v, &[2 + k], &Device::cpu()).unwrap()
            };
            let next = (rank + 1) % 3;
            let prev = (rank + 2) % 3;
            let sends: Vec<_> = (0..3).map(|k| group.send_async(&make(k), next)).collect();
            for k in 0..3 {
                let got = group.recv(prev, &cpu).unwrap();
                assert_eq!(
                    got.to_vec::<f32>().unwrap(),
                    vec![(10 * prev + k) as f32; 2 + k]
                );
            }
            for send in sends {
                send.wait().unwrap();
            }
            assert!(matches!(
                group.send(&make(0), rank),
                Err(CollectiveError::SelfTransfer { .. })
            ));
            assert!(matches!(
                group.recv(7, &cpu),
                Err(CollectiveError::RankOutOfRange { .. })
            ));
        });
        let solo = ProcessGroup::solo().unwrap();
        let t = Tensor::zeros(&[1], DType::F32, &cpu).unwrap();
        assert!(solo.send(&t, 1).is_err());
    }

    #[test]
    fn local_peer_death_is_an_error() {
        let mut groups = ProcessGroup::local_with_timeout(2, Duration::from_secs(2)).unwrap();
        let survivor = groups.remove(0);
        drop(groups);
        let x = Tensor::from_vec(vec![1.0f32; 8], &[8], &Device::cpu()).unwrap();
        assert!(survivor.all_reduce(&x, ReduceOp::Sum).is_err());
    }

    #[test]
    fn rank_outside_world_is_rejected() {
        let group = ProcessGroup::local(2).unwrap().remove(0);
        let x = Tensor::from_vec(vec![1.0f32], &[1], &Device::cpu()).unwrap();
        assert!(matches!(
            group.broadcast(&x, 2),
            Err(CollectiveError::RankOutOfRange {
                rank: 2,
                world_size: 2
            })
        ));
        let mut cfg = config(free_addr(), 3, 3);
        cfg.rank = 3;
        assert!(matches!(
            ProcessGroup::tcp(&cfg),
            Err(CollectiveError::RankOutOfRange { .. })
        ));
    }

    #[cfg(feature = "gpu")]
    fn gpu_pair() -> Option<(Device, Device)> {
        let infos = devices();
        if infos.len() < 2 {
            println!("skipping: fewer than two adapters");
            return None;
        }
        Some((
            Device::gpu(infos[0].ordinal).ok()?,
            Device::gpu(infos[1].ordinal).ok()?,
        ))
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn local_two_gpu_all_reduce_matches_cpu() {
        let Some((a, b)) = gpu_pair() else { return };
        let devices = [a, b];
        let n = 100_003;
        let results = run_local(2, |group| {
            let device = &devices[group.rank()];
            let x = Tensor::from_vec(f32_data(group.rank(), n), &[n], device).unwrap();
            let mut out = Vec::new();
            for op in OPS {
                let got = group.all_reduce(&x, op).unwrap();
                assert_eq!(got.device(), *device);
                out.push(got.to_vec::<f32>().unwrap());
            }
            out
        });
        let sum = reference(2, n, f32_data, |a, b| a + b);
        for got in &results {
            close(&got[0], &sum);
            close(&got[1], &sum.iter().map(|v| v / 2.0).collect::<Vec<_>>());
            close(&got[2], &reference(2, n, f32_data, f32::max));
            close(&got[3], &reference(2, n, f32_data, f32::min));
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn local_two_gpu_scatter_and_gather_match_cpu() {
        let Some((a, b)) = gpu_pair() else { return };
        let devices = [a, b];
        let n = 100_003;
        let results = run_local(2, |group| {
            let device = &devices[group.rank()];
            let x = Tensor::from_vec(f32_data(group.rank(), n), &[n], device).unwrap();
            let shard = group.reduce_scatter(&x, ReduceOp::Mean).unwrap();
            assert_eq!(shard.device(), *device);
            let whole = group
                .all_gather(&shard.narrow(0, 0, 50_000).unwrap())
                .unwrap();
            assert_eq!(whole.device(), *device);
            (
                shard.to_vec::<f32>().unwrap(),
                whole.to_vec::<f32>().unwrap(),
            )
        });
        let mean: Vec<f32> = reference(2, n, f32_data, |a, b| a + b)
            .into_iter()
            .map(|v| v / 2.0)
            .collect();
        let (a0, b0) = super::chunk_bounds(n, 2, 0);
        let (a1, b1) = super::chunk_bounds(n, 2, 1);
        close(&results[0].0, &mean[a0..b0]);
        close(&results[1].0, &mean[a1..b1]);
        let want: Vec<f32> = mean[a0..a0 + 50_000]
            .iter()
            .chain(&mean[a1..a1 + 50_000])
            .copied()
            .collect();
        for (_, whole) in &results {
            close(whole, &want);
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_tensor_all_reduce_over_loopback_tcp() {
        let Some(info) = devices().into_iter().next() else {
            println!("skipping: no adapter");
            return;
        };
        let Ok(device) = Device::gpu(info.ordinal) else {
            return;
        };
        let n = 50_001;
        run_tcp(2, |group| {
            let x = Tensor::from_vec(f32_data(group.rank(), n), &[n], &device).unwrap();
            let got = group.all_reduce(&x, ReduceOp::Sum).unwrap();
            assert_eq!(got.device(), device);
            close(
                &got.to_vec::<f32>().unwrap(),
                &reference(2, n, f32_data, |a, b| a + b),
            );
        });
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_tensor_scatter_and_gather_over_loopback_tcp() {
        let Some(info) = devices().into_iter().next() else {
            println!("skipping: no adapter");
            return;
        };
        let Ok(device) = Device::gpu(info.ordinal) else {
            return;
        };
        let n = 100_003;
        let results = run_tcp(2, |group| {
            let x = Tensor::from_vec(f32_data(group.rank(), n), &[n], &device).unwrap();
            let shard = group.reduce_scatter(&x, ReduceOp::Mean).unwrap();
            assert_eq!(shard.device(), device);
            let whole = group
                .all_gather(&shard.narrow(0, 0, 50_000).unwrap())
                .unwrap();
            assert_eq!(whole.device(), device);
            (
                shard.to_vec::<f32>().unwrap(),
                whole.to_vec::<f32>().unwrap(),
            )
        });
        let mean: Vec<f32> = reference(2, n, f32_data, |a, b| a + b)
            .into_iter()
            .map(|v| v / 2.0)
            .collect();
        let (a0, b0) = chunk_bounds(n, 2, 0);
        let (a1, b1) = chunk_bounds(n, 2, 1);
        close(&results[0].0, &mean[a0..b0]);
        close(&results[1].0, &mean[a1..b1]);
        let want: Vec<f32> = mean[a0..a0 + 50_000]
            .iter()
            .chain(&mean[a1..a1 + 50_000])
            .copied()
            .collect();
        for (_, whole) in &results {
            close(whole, &want);
        }
    }
}
