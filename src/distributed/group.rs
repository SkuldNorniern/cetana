use std::io::Error as IoError;
use std::mem::take;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::thread;
use std::time::Duration;

use numina::DType;

use super::algorithm::{self, Ring};
use super::comm::Comm;
use super::config::Config;
use super::error::{
    CollectiveFault, CollectiveResult, ConfigField, DistributedResult, FaultResult, FrameFault,
    IoContext, LinkFault,
};
use super::handshake::rendezvous;
use super::process::{Process, Topology};
use super::reduce::{
    ReduceOp, check_reduce, chunk_bounds, narrow_bf16, scale_mean_f32, widen_bf16, width,
    wire_dtype,
};
use super::wire::{Op, map_io};
use super::work::Work;
#[cfg(feature = "gpu")]
use crate::device::CaptureFault;
use crate::device::Device;
use crate::tensor::{PendingRead, PendingTensor, Tensor, TensorResult};

const LOCAL_TIMEOUT: Duration = Duration::from_secs(120);
const ROOT_LANE: u64 = 0;
/// Most dimensions a point-to-point transfer carries.
const POINT_DIMS: usize = 8;
const POINT_HEADER: usize = 2 + 8 * POINT_DIMS;
/// Dtypes the transfers carry, by their wire code.
const DTYPES: [DType; 4] = [DType::F32, DType::BF16, DType::I32, DType::I64];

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

/// The rings of a group whose ranks sit on several hosts with as many on each.
struct Hierarchy {
    local: Vec<usize>,
    local_at: usize,
    cross: Vec<usize>,
    cross_at: usize,
}

impl Hierarchy {
    fn of(topology: &Topology, members: &[usize], me: usize) -> Option<Hierarchy> {
        let mut hosts: Vec<(usize, Vec<usize>)> = Vec::new();
        for &rank in members {
            let process = topology.process_of(rank);
            match hosts.iter_mut().find(|(p, _)| *p == process) {
                Some((_, ranks)) => ranks.push(rank),
                None => hosts.push((process, vec![rank])),
            }
        }
        let per = hosts.first()?.1.len();
        if hosts.len() < 2 || per < 2 || hosts.iter().any(|(_, ranks)| ranks.len() != per) {
            return None;
        }
        let cross_at = hosts.iter().position(|(_, ranks)| ranks.contains(&me))?;
        let local = hosts[cross_at].1.clone();
        let local_at = local.iter().position(|&rank| rank == me)?;
        let cross = hosts.iter().map(|(_, ranks)| ranks[local_at]).collect();
        Some(Hierarchy {
            local,
            local_at,
            cross,
            cross_at,
        })
    }
}

/// What a collective needs to know about its group on the worker thread.
struct Plan {
    members: Arc<[usize]>,
    rank: usize,
    hierarchy: Option<Hierarchy>,
}

impl Plan {
    fn ring(&self) -> Ring<'_> {
        Ring {
            ranks: &self.members,
            at: self.rank,
        }
    }

    fn size(&self) -> usize {
        self.members.len()
    }

    /// Global rank of group rank `rank`, which must not be this one.
    fn peer(&self, rank: usize) -> FaultResult<usize> {
        if rank == self.rank {
            return Err(CollectiveFault::SelfTransfer { rank });
        }
        self.members
            .get(rank)
            .copied()
            .ok_or(CollectiveFault::RankOutOfRange {
                rank,
                size: self.size(),
            })
    }
}

/// A worker's channels plus the first fault that left the group out of step; once set,
/// every collective fails with [`CollectiveFault::GroupBroken`].
struct Worker {
    comm: Comm,
    plan: Arc<Plan>,
    broken: Option<LinkFault>,
}

impl Worker {
    fn run<T>(
        &mut self,
        op: impl FnOnce(&mut Comm, &Plan) -> CollectiveResult<T>,
    ) -> CollectiveResult<T> {
        if let Some(cause) = self.broken {
            return Err(CollectiveFault::GroupBroken { cause }.into());
        }
        let result = op(&mut self.comm, &self.plan);
        if let Err(error) = &result {
            self.broken = error.link_fault();
        }
        result
    }
}

type Job = Box<dyn FnOnce(&mut Worker) + Send>;
type Completion = Box<dyn FnOnce() + Send>;

struct Shared {
    plan: Arc<Plan>,
    process: Arc<Process>,
    local_rank: usize,
    lane: u64,
    device: Device,
    jobs: Sender<Job>,
    completions: Sender<Completion>,
    children: AtomicU64,
}

/// One rank's handle on a group of cooperating ranks.
///
/// A host runs one process; each of its devices is a rank driven from its own thread.
/// Ranks of one process talk through in-process channels, ranks of different processes
/// over TCP. Collectives run in submission order on a worker thread owned by the group, so
/// every rank must issue the same collectives in the same order. The tensor arguments are
/// read when the collective runs; do not update them in place before [`Work::wait`] returns.
#[derive(Clone)]
pub struct Group {
    shared: Arc<Shared>,
}

fn configure(error: IoError) -> CollectiveFault {
    map_io(error, IoContext::Configure, None)
}

/// A lane id for the `count`th group made from the one on `parent`.
fn child_lane(parent: u64, count: u64) -> u64 {
    let mut z = parent ^ count.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) | 1
}

impl Group {
    fn start(
        process: Arc<Process>,
        members: Arc<[usize]>,
        rank: usize,
        lane: u64,
        device: Device,
    ) -> DistributedResult<Group> {
        let me = members[rank];
        let hierarchy = Hierarchy::of(&process.topology, &members, me);
        let local_rank = members[..rank]
            .iter()
            .filter(|&&other| process.is_local(other))
            .count();
        let plan = Arc::new(Plan {
            members,
            rank,
            hierarchy,
        });
        let mut worker = Worker {
            comm: Comm::new(Arc::clone(&process), me, lane),
            plan: Arc::clone(&plan),
            broken: None,
        };
        let (jobs, queue) = channel::<Job>();
        let (completions, finishing) = channel::<Completion>();
        thread::Builder::new()
            .name(format!("cetana-finish-{me}"))
            .spawn(move || {
                for done in finishing {
                    done();
                }
            })
            .map_err(configure)?;
        thread::Builder::new()
            .name(format!("cetana-group-{me}"))
            .spawn(move || {
                for job in queue {
                    job(&mut worker);
                }
            })
            .map_err(configure)?;
        Ok(Group {
            shared: Arc::new(Shared {
                plan,
                process,
                local_rank,
                lane,
                device,
                jobs,
                completions,
                children: AtomicU64::new(0),
            }),
        })
    }

    /// A group of one rank on `device`; every collective is the identity.
    pub fn solo(device: &Device) -> DistributedResult<Group> {
        let process = Arc::new(Process::local(1, LOCAL_TIMEOUT));
        Group::start(process, Arc::from([0]), 0, ROOT_LANE, device.clone())
    }

    /// One rank per device inside this process, rank `i` on `devices[i]`, each to be driven
    /// from its own thread.
    pub fn local(devices: &[Device]) -> DistributedResult<Vec<Group>> {
        Group::local_with(devices, LOCAL_TIMEOUT)
    }

    fn local_with(devices: &[Device], timeout: Duration) -> DistributedResult<Vec<Group>> {
        if devices.is_empty() {
            return Err(CollectiveFault::BadConfig {
                field: ConfigField::Devices,
            }
            .into());
        }
        let process = Arc::new(Process::local(devices.len(), timeout));
        let members: Arc<[usize]> = (0..devices.len()).collect();
        devices
            .iter()
            .enumerate()
            .map(|(rank, device)| {
                Group::start(
                    Arc::clone(&process),
                    Arc::clone(&members),
                    rank,
                    ROOT_LANE,
                    device.clone(),
                )
            })
            .collect()
    }

    /// Join the processes of `config`, one per host, bringing `devices` as ranks: one group
    /// handle per device, each to be driven from its own thread. Ranks are numbered process
    /// by process. Blocks until every process joined or `config.timeout` passed.
    ///
    /// Processes prove knowledge of the shared token when they connect, and with
    /// `config.seal` every frame is sealed with AES-256-GCM under a per-connection key, so
    /// payloads stay secret and a modified, replayed, reordered or injected frame is refused.
    pub fn join(config: &Config, devices: &[Device]) -> DistributedResult<Vec<Group>> {
        config.validate()?;
        if devices.is_empty() {
            return Err(CollectiveFault::BadConfig {
                field: ConfigField::Devices,
            }
            .into());
        }
        let (listener, table) = rendezvous(config, devices.len())?;
        let first: usize = table.devices[..config.rank].iter().sum();
        let process = Arc::new(Process::networked(
            config,
            listener,
            table.addrs,
            &table.devices,
        )?);
        let members: Arc<[usize]> = (0..process.topology.world()).collect();
        devices
            .iter()
            .enumerate()
            .map(|(at, device)| {
                Group::start(
                    Arc::clone(&process),
                    Arc::clone(&members),
                    first + at,
                    ROOT_LANE,
                    device.clone(),
                )
            })
            .collect()
    }

    pub fn rank(&self) -> usize {
        self.shared.plan.rank
    }

    pub fn size(&self) -> usize {
        self.shared.plan.size()
    }

    /// Position among the ranks of this group in this process.
    pub fn local_rank(&self) -> usize {
        self.shared.local_rank
    }

    /// The device this rank's results land on.
    pub fn device(&self) -> &Device {
        &self.shared.device
    }

    fn child(&self, members: Arc<[usize]>, rank: usize) -> DistributedResult<Group> {
        let count = self.shared.children.fetch_add(1, Ordering::Relaxed);
        Group::start(
            Arc::clone(&self.shared.process),
            members,
            rank,
            child_lane(self.shared.lane, count),
            self.shared.device.clone(),
        )
    }

    /// The ranks that passed the same `color`, ordered as here, as a group of their own over
    /// the same connections. Every rank of this group must call it, in the same order as
    /// its other [`split`](Self::split) and [`lane`](Self::lane) calls.
    pub fn split(&self, color: usize) -> DistributedResult<Group> {
        let mine = Tensor::from_vec(vec![color as i64], &[1], &Device::cpu())?;
        let colors = self.all_gather(&mine).wait()?.to_vec::<i64>()?;
        let plan = &self.shared.plan;
        let picked: Vec<usize> = (0..plan.size())
            .filter(|&r| colors.get(r) == Some(&(color as i64)))
            .collect();
        let rank = picked
            .iter()
            .position(|&r| r == plan.rank)
            .ok_or(CollectiveFault::GroupClosed)?;
        let members: Arc<[usize]> = picked.iter().map(|&r| plan.members[r]).collect();
        self.child(members, rank)
    }

    /// The same ranks on an independent lane with its own worker, so its collectives do not
    /// queue behind this group's. Every rank must call it in the same order as its other
    /// [`split`](Self::split) and [`lane`](Self::lane) calls.
    pub fn lane(&self) -> DistributedResult<Group> {
        self.child(Arc::clone(&self.shared.plan.members), self.rank())
    }

    fn submit<T: Send + 'static>(
        &self,
        run: impl FnOnce(&mut Comm, &Plan) -> CollectiveResult<T> + Send + 'static,
    ) -> Work<T> {
        let (tx, rx) = channel();
        let job: Job = Box::new(move |worker| {
            let _ = tx.send(worker.run(run));
        });
        if let Err(rejected) = self.shared.jobs.send(job) {
            drop(rejected);
        }
        Work::new(rx)
    }

    /// Like [`submit`](Self::submit) for a result that is still uploading: the wait for the
    /// upload runs on a second thread, so the next collective does not wait for the copy.
    fn submit_staged(
        &self,
        run: impl FnOnce(&mut Comm, &Plan) -> CollectiveResult<(PendingTensor, DType)> + Send + 'static,
    ) -> Work<Tensor> {
        let (tx, rx) = channel();
        let completions = self.shared.completions.clone();
        let job: Job = Box::new(move |worker| {
            let pending = worker.run(run);
            let done: Completion = Box::new(move || {
                let _ = tx.send(
                    pending.and_then(|(pending, dtype)| Ok(pending.wait()?.to_dtype(dtype)?)),
                );
            });
            let _ = completions.send(done);
        });
        if let Err(rejected) = self.shared.jobs.send(job) {
            drop(rejected);
        }
        Work::new(rx)
    }

    /// Start moving `t` to the host now, so the copy overlaps launches recorded after this
    /// call.
    fn start_read(&self, t: &Tensor) -> Option<TensorResult<PendingRead>> {
        (self.size() > 1 && width(wire_dtype(t.dtype())).is_ok()).then(|| t.begin_read())
    }

    /// Reduce `t` across ranks; every rank receives the result. bf16 is summed in f32 and
    /// rounded once.
    pub fn all_reduce(&self, t: &Tensor, op: ReduceOp) -> Work<Tensor> {
        unrecordable(&t.device());
        let t = t.clone();
        let read = check_reduce(op, t.dtype())
            .ok()
            .and_then(|()| self.start_read(&t));
        self.submit_staged(move |comm, plan| {
            check_reduce(op, t.dtype())?;
            if plan.size() == 1 {
                return Ok((PendingTensor::Ready(t.clone()), t.dtype()));
            }
            let read = read.unwrap_or_else(|| t.begin_read())?;
            Ok((all_reduce(comm, plan, &t, read, op)?, t.dtype()))
        })
    }

    /// Reduce the flattened `t` across ranks and return this rank's slice as a 1-D tensor.
    /// Element `i` of `n` belongs to the rank whose chunk `[r n / size, (r + 1) n / size)`
    /// holds it, so uneven sizes give some ranks one element more.
    pub fn reduce_scatter(&self, t: &Tensor, op: ReduceOp) -> Work<Tensor> {
        unrecordable(&t.device());
        let t = t.clone();
        let read = check_reduce(op, t.dtype())
            .ok()
            .and_then(|()| self.start_read(&t));
        self.submit_staged(move |comm, plan| {
            check_reduce(op, t.dtype())?;
            if plan.size() == 1 {
                let flat = t.contiguous()?.reshape(&[t.numel()])?;
                return Ok((PendingTensor::Ready(flat), t.dtype()));
            }
            let read = read.unwrap_or_else(|| t.begin_read())?;
            reduce_scatter(comm, plan, &t, read, op)
        })
    }

    /// Concatenate every rank's equally shaped tensor along dimension 0, in rank order.
    pub fn all_gather(&self, t: &Tensor) -> Work<Tensor> {
        unrecordable(&t.device());
        let t = t.clone();
        let read = self.start_read(&t);
        self.submit_staged(move |comm, plan| {
            width(t.dtype())?;
            if plan.size() == 1 {
                return Ok((PendingTensor::Ready(t.clone()), t.dtype()));
            }
            let read = read.unwrap_or_else(|| t.begin_read())?;
            all_gather(comm, plan, &t, read)
        })
    }

    /// Concatenate every rank's tensor along dimension 0, in rank order, where the ranks may
    /// hold different numbers of rows. The other dimensions and the dtype must match.
    pub fn all_gather_v(&self, t: &Tensor) -> Work<Tensor> {
        unrecordable(&t.device());
        let t = t.clone();
        let read = self.start_read(&t);
        self.submit_staged(move |comm, plan| {
            width(t.dtype())?;
            let row = row_bytes(&t)?;
            if plan.size() == 1 {
                return Ok((PendingTensor::Ready(t.clone()), t.dtype()));
            }
            let mut counts = vec![0u8; 8 * plan.size()];
            counts[8 * plan.rank..8 * plan.rank + 8]
                .copy_from_slice(&(t.dims()[0] as u64).to_le_bytes());
            algorithm::all_gather(comm, plan.ring(), &mut counts, &|i| (8 * i, 8 * i + 8))?;
            let rows = decode_counts(plan, &counts)?;
            let starts = byte_starts(plan, &rows, row)?;
            let device = t.device();
            let mut all = Tensor::staged_bytes(starts[plan.size()], &device)?;
            let own = read.unwrap_or_else(|| t.begin_read())?.wait()?;
            all[starts[plan.rank]..starts[plan.rank + 1]].copy_from_slice(&own);
            drop(own);
            algorithm::all_gather(comm, plan.ring(), &mut all, &|i| (starts[i], starts[i + 1]))?;
            let mut dims = t.dims().to_vec();
            dims[0] = rows.iter().sum();
            Ok((
                Tensor::begin_from_staged(t.dtype(), &dims, all, &device)?,
                t.dtype(),
            ))
        })
    }

    /// Send rows of `t` to every rank: the first `send[0]` rows to rank 0, the next
    /// `send[1]` to rank 1, and so on, and return the rows every rank sent here concatenated
    /// in rank order, `recv[r]` of them from rank `r`. The ranks must agree on the counts
    /// (an [`all_to_all`](Self::all_to_all) of them first is the usual way). It talks to
    /// every rank of the group directly, opening a channel to each remote one.
    pub fn all_to_all_v(&self, t: &Tensor, send: &[usize], recv: &[usize]) -> Work<Tensor> {
        unrecordable(&t.device());
        let (t, send, recv) = (t.clone(), send.to_vec(), recv.to_vec());
        let read = self.start_read(&t);
        self.submit_staged(move |comm, plan| exchange(comm, plan, &t, read, &send, &recv))
    }

    /// [`all_to_all_v`](Self::all_to_all_v) with `t`'s rows split evenly across the ranks
    /// and as many rows received from each.
    pub fn all_to_all(&self, t: &Tensor) -> Work<Tensor> {
        unrecordable(&t.device());
        let t = t.clone();
        let read = self.start_read(&t);
        self.submit_staged(move |comm, plan| {
            let rows = t.dims().first().copied().unwrap_or(0);
            if rows % plan.size() != 0 {
                return Err(CollectiveFault::ShapeMismatch {
                    expected: vec![rows - rows % plan.size()],
                    got: t.dims().to_vec(),
                }
                .into());
            }
            let counts = vec![rows / plan.size(); plan.size()];
            exchange(comm, plan, &t, read, &counts, &counts)
        })
    }

    /// Every rank receives `root`'s tensor; the others pass one of the same shape and dtype.
    pub fn broadcast(&self, t: &Tensor, root: usize) -> Work<Tensor> {
        unrecordable(&t.device());
        let t = t.clone();
        self.submit(move |comm, plan| {
            width(t.dtype())?;
            if root >= plan.size() {
                return Err(CollectiveFault::RankOutOfRange {
                    rank: root,
                    size: plan.size(),
                }
                .into());
            }
            if plan.size() == 1 {
                return Ok(t);
            }
            let mut buf = vec![0u8; t.dtype().byte_len(t.numel())?];
            if plan.rank == root {
                t.read_into(&mut buf)?;
            }
            algorithm::broadcast(comm, plan.ring(), &mut buf, root)?;
            Ok(Tensor::from_bytes(t.dtype(), t.dims(), &buf, &t.device())?)
        })
    }

    /// Hand `t` to rank `dst`, which must [`recv`](Self::recv) from this rank. Transfers
    /// between one pair arrive in the order they were sent.
    pub fn send(&self, t: &Tensor, dst: usize) -> Work<()> {
        unrecordable(&t.device());
        let t = t.clone();
        self.submit(move |comm, plan| {
            let peer = plan.peer(dst)?;
            let code = DTYPES
                .iter()
                .position(|&d| d == t.dtype())
                .ok_or(CollectiveFault::UnsupportedDType { dtype: t.dtype() })?;
            if t.dims().len() > POINT_DIMS {
                return Err(CollectiveFault::ShapeMismatch {
                    expected: vec![0; POINT_DIMS],
                    got: t.dims().to_vec(),
                }
                .into());
            }
            let mut header = [0u8; POINT_HEADER];
            header[0] = code as u8;
            header[1] = t.dims().len() as u8;
            for (at, &dim) in t.dims().iter().enumerate() {
                header[2 + 8 * at..10 + 8 * at].copy_from_slice(&(dim as u64).to_le_bytes());
            }
            comm.send(peer, Op::Point, &header)?;
            comm.send(peer, Op::Point, &t.to_bytes()?)?;
            Ok(comm.flush()?)
        })
    }

    /// The next tensor rank `src` sent to this rank, on this rank's device. Blocks the
    /// group's worker until it arrives, so collectives queued behind it wait too.
    pub fn recv(&self, src: usize) -> Work<Tensor> {
        let device = self.shared.device.clone();
        unrecordable(&device);
        self.submit_staged(move |comm, plan| {
            let peer = plan.peer(src)?;
            let mut header = [0u8; POINT_HEADER];
            comm.recv_into(peer, Op::Point, &mut header)?;
            let malformed = CollectiveFault::Frame {
                peer,
                fault: FrameFault::Malformed,
            };
            let dtype = *DTYPES.get(usize::from(header[0])).ok_or(malformed)?;
            let rank = usize::from(header[1]);
            if rank > POINT_DIMS {
                return Err(CollectiveFault::Frame {
                    peer,
                    fault: FrameFault::Malformed,
                }
                .into());
            }
            let mut dims = Vec::with_capacity(rank);
            let mut numel = 1usize;
            for at in 0..rank {
                let mut word = [0u8; 8];
                word.copy_from_slice(&header[2 + 8 * at..10 + 8 * at]);
                let dim = usize::try_from(u64::from_le_bytes(word)).unwrap_or(usize::MAX);
                numel = numel.checked_mul(dim).ok_or(CollectiveFault::Frame {
                    peer,
                    fault: FrameFault::Malformed,
                })?;
                dims.push(dim);
            }
            let len = width(dtype)?
                .checked_mul(numel)
                .ok_or(CollectiveFault::Frame {
                    peer,
                    fault: FrameFault::TooLarge,
                })?;
            let mut bytes = Tensor::staged_bytes(len, &device)?;
            comm.recv_into(peer, Op::Point, &mut bytes)?;
            Ok((
                Tensor::begin_from_staged(dtype, &dims, bytes, &device)?,
                dtype,
            ))
        })
    }

    /// Return once every rank has entered the barrier.
    pub fn barrier(&self) -> Work<()> {
        self.submit(|comm, plan| {
            if plan.size() == 1 {
                return Ok(());
            }
            Ok(algorithm::barrier(comm, plan.ring())?)
        })
    }
}

/// All-reduce `t`, whose bytes are arriving as `read`, and start copying the result back.
/// Between two ranks bf16 travels as bf16 and is combined in f32 on arrival; with more,
/// partial sums travel as f32.
fn all_reduce(
    comm: &mut Comm,
    plan: &Plan,
    t: &Tensor,
    read: PendingRead,
    op: ReduceOp,
) -> CollectiveResult<PendingTensor> {
    let mut bytes = read.wait()?;
    let size = plan.size();
    let pair = t.dtype() == DType::BF16 && size == 2;
    let widened = t.dtype() == DType::BF16 && !pair;
    let wire = if pair {
        DType::BF16
    } else {
        wire_dtype(t.dtype())
    };
    let es = width(wire)?;
    let mut wide = take(&mut comm.wide);
    if widened {
        widen_bf16(&bytes, &mut wide);
    }
    let divisor = (op == ReduceOp::Mean && !pair).then_some(size);
    let reduced = {
        let buf: &mut [u8] = if widened { &mut wide } else { &mut bytes };
        match &plan.hierarchy {
            Some(h) => algorithm::hierarchical_all_reduce(
                comm,
                Ring {
                    ranks: &h.local,
                    at: h.local_at,
                },
                Ring {
                    ranks: &h.cross,
                    at: h.cross_at,
                },
                buf,
                wire,
                op,
                es,
                divisor,
            ),
            None => algorithm::all_reduce(comm, plan.ring(), buf, wire, op, es, divisor),
        }
    };
    if widened {
        narrow_bf16(&wide, &mut bytes);
    }
    comm.wide = wide;
    reduced?;
    Ok(Tensor::begin_from_staged(
        t.dtype(),
        t.dims(),
        bytes,
        &t.device(),
    )?)
}

fn reduce_scatter(
    comm: &mut Comm,
    plan: &Plan,
    t: &Tensor,
    read: PendingRead,
    op: ReduceOp,
) -> CollectiveResult<(PendingTensor, DType)> {
    let mut bytes = read.wait()?;
    let widened = t.dtype() == DType::BF16;
    let wire = wire_dtype(t.dtype());
    let mut wide = take(&mut comm.wide);
    if widened {
        widen_bf16(&bytes, &mut wide);
    }
    let result = (|| {
        let buf: &mut [u8] = if widened { &mut wide } else { &mut bytes };
        let es = width(wire)?;
        let size = plan.size();
        let n = buf.len() / es;
        let bounds = |i: usize| {
            let (a, b) = chunk_bounds(n, size, i);
            (a * es, b * es)
        };
        algorithm::reduce_scatter(comm, plan.ring(), buf, wire, op, &bounds)?;
        let (a, b) = bounds(plan.rank);
        if op == ReduceOp::Mean {
            scale_mean_f32(&mut buf[a..b], size);
        }
        let device = t.device();
        let mut piece = Tensor::staged_bytes(b - a, &device)?;
        piece.copy_from_slice(&buf[a..b]);
        let pending = Tensor::begin_from_staged(wire, &[(b - a) / es], piece, &device)?;
        Ok((pending, t.dtype()))
    })();
    comm.wide = wide;
    result
}

fn all_gather(
    comm: &mut Comm,
    plan: &Plan,
    t: &Tensor,
    read: PendingRead,
) -> CollectiveResult<(PendingTensor, DType)> {
    let per = t.dtype().byte_len(t.numel())?;
    let size = plan.size();
    let device = t.device();
    let mut all = Tensor::staged_bytes(per * size, &device)?;
    let own = read.wait()?;
    let at = plan.rank * per;
    all[at..at + per].copy_from_slice(&own);
    drop(own);
    let bounds = |i: usize| (i * per, (i + 1) * per);
    algorithm::all_gather(comm, plan.ring(), &mut all, &bounds)?;
    let mut dims = t.dims().to_vec();
    match dims.first_mut() {
        Some(first) => *first *= size,
        None => dims.push(size),
    }
    let pending = Tensor::begin_from_staged(t.dtype(), &dims, all, &device)?;
    Ok((pending, t.dtype()))
}

/// Bytes of one row of `t`, which must have at least one dimension.
fn row_bytes(t: &Tensor) -> CollectiveResult<usize> {
    let Some((_, rest)) = t.dims().split_first() else {
        return Err(CollectiveFault::ShapeMismatch {
            expected: vec![0],
            got: Vec::new(),
        }
        .into());
    };
    Ok(t.dtype().byte_len(rest.iter().product())?)
}

fn decode_counts(plan: &Plan, bytes: &[u8]) -> FaultResult<Vec<usize>> {
    (0..plan.size())
        .map(|i| {
            let mut word = [0u8; 8];
            word.copy_from_slice(&bytes[8 * i..8 * i + 8]);
            usize::try_from(u64::from_le_bytes(word)).map_err(|_| CollectiveFault::Frame {
                peer: plan.members[i],
                fault: FrameFault::TooLarge,
            })
        })
        .collect()
}

/// Where the rows of each rank start in a buffer of all of them, with the total last.
fn byte_starts(plan: &Plan, rows: &[usize], row: usize) -> FaultResult<Vec<usize>> {
    let mut starts = Vec::with_capacity(rows.len() + 1);
    let mut at = 0usize;
    starts.push(0);
    for (i, &n) in rows.iter().enumerate() {
        at = n
            .checked_mul(row)
            .and_then(|bytes| at.checked_add(bytes))
            .filter(|&end| end <= isize::MAX as usize)
            .ok_or(CollectiveFault::Frame {
                peer: plan.members[i],
                fault: FrameFault::TooLarge,
            })?;
        starts.push(at);
    }
    Ok(starts)
}

/// Rank `r` sends its `send[d]`-row block to `d` and receives `recv[s]` rows from `s`,
/// pairing with `r + k` and `r - k` in step `k`.
fn exchange(
    comm: &mut Comm,
    plan: &Plan,
    t: &Tensor,
    read: Option<TensorResult<PendingRead>>,
    send: &[usize],
    recv: &[usize],
) -> CollectiveResult<(PendingTensor, DType)> {
    width(t.dtype())?;
    let row = row_bytes(t)?;
    let size = plan.size();
    let total: usize = send.iter().sum();
    if send.len() != size || recv.len() != size || total != t.dims()[0] {
        return Err(CollectiveFault::ShapeMismatch {
            expected: vec![t.dims()[0]; size],
            got: send.to_vec(),
        }
        .into());
    }
    let out_starts = byte_starts(plan, send, row)?;
    let in_starts = byte_starts(plan, recv, row)?;
    let device = t.device();
    let mut dims = t.dims().to_vec();
    dims[0] = recv.iter().sum();
    let mut all = Tensor::staged_bytes(in_starts[size], &device)?;
    let own = match read {
        Some(read) => read?.wait()?,
        None => t.begin_read()?.wait()?,
    };
    let me = plan.rank;
    if recv[me] != send[me] {
        return Err(CollectiveFault::ShapeMismatch {
            expected: vec![send[me]],
            got: vec![recv[me]],
        }
        .into());
    }
    all[in_starts[me]..in_starts[me + 1]].copy_from_slice(&own[out_starts[me]..out_starts[me + 1]]);
    for step in 1..size {
        let dst = (me + step) % size;
        let src = (me + size - step) % size;
        comm.send(
            plan.peer(dst)?,
            Op::Exchange,
            &own[out_starts[dst]..out_starts[dst + 1]],
        )?;
        comm.recv_into(
            plan.peer(src)?,
            Op::Exchange,
            &mut all[in_starts[src]..in_starts[src + 1]],
        )?;
    }
    drop(own);
    comm.flush()?;
    Ok((
        Tensor::begin_from_staged(t.dtype(), &dims, all, &device)?,
        t.dtype(),
    ))
}

#[cfg(test)]
pub(super) mod tests {
    use std::net::{SocketAddr, TcpListener};
    use std::time::Instant;

    use super::*;
    #[cfg(feature = "gpu")]
    use crate::device::devices;
    use crate::distributed::DistributedError;

    const OPS: [ReduceOp; 4] = [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max, ReduceOp::Min];

    fn free_addr() -> SocketAddr {
        TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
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

    fn want_f32(op: ReduceOp, world: usize, n: usize) -> Vec<f32> {
        match op {
            ReduceOp::Sum => reference(world, n, f32_data, |a, b| a + b),
            ReduceOp::Mean => reference(world, n, f32_data, |a, b| a + b)
                .into_iter()
                .map(|v| v / world as f32)
                .collect(),
            ReduceOp::Max => reference(world, n, f32_data, f32::max),
            ReduceOp::Min => reference(world, n, f32_data, f32::min),
            ReduceOp::Prod => unreachable!(),
        }
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    pub(in crate::distributed) fn drive<T: Send>(
        groups: Vec<Group>,
        body: &(impl Fn(Group) -> T + Sync + ?Sized),
    ) -> Vec<T> {
        thread::scope(|scope| {
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| scope.spawn(move || body(group)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    fn run_local<T: Send>(world: usize, body: impl Fn(Group) -> T + Sync) -> Vec<T> {
        drive(Group::local(&vec![Device::cpu(); world]).unwrap(), &body)
    }

    /// `processes` processes of `per` ranks each, joined over loopback TCP; results in
    /// rank order.
    pub(in crate::distributed) fn run_join<T: Send>(
        processes: usize,
        per: usize,
        streams: usize,
        body: impl Fn(Group) -> T + Sync,
    ) -> Vec<T> {
        let master = free_addr();
        thread::scope(|scope| {
            let handles: Vec<_> = (0..processes)
                .map(|rank| {
                    let body = &body;
                    scope.spawn(move || {
                        let config = Config {
                            timeout: Duration::from_secs(20),
                            streams,
                            ..Config::new(master, rank, processes, [9; 32])
                        };
                        let groups = Group::join(&config, &vec![Device::cpu(); per]).unwrap();
                        drive(groups, body)
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        })
    }

    fn check_all_reduce(group: &Group, n: usize) {
        let world = group.size();
        let cpu = Device::cpu();
        let rank = group.rank();
        let x = Tensor::from_vec(f32_data(rank, n), &[n], &cpu).unwrap();
        for op in OPS {
            let got = group.all_reduce(&x, op).wait().unwrap();
            close(&got.to_vec::<f32>().unwrap(), &want_f32(op, world, n));
        }
        let y = Tensor::from_vec(i64_data(rank, n), &[n], &cpu).unwrap();
        let got = group.all_reduce(&y, ReduceOp::Sum).wait().unwrap();
        assert_eq!(
            got.to_vec::<i64>().unwrap(),
            reference(world, n, i64_data, |a, b| a + b)
        );
        let z = y.to_dtype(DType::I32).unwrap();
        let got = group.all_reduce(&z, ReduceOp::Min).wait().unwrap();
        let want: Vec<i32> = reference(world, n, i64_data, i64::min)
            .into_iter()
            .map(|v| v as i32)
            .collect();
        assert_eq!(got.to_vec::<i32>().unwrap(), want);
        for (t, op) in [(&z, ReduceOp::Mean), (&x, ReduceOp::Prod)] {
            assert!(matches!(
                group.all_reduce(t, op).wait(),
                Err(DistributedError::Collective(
                    CollectiveFault::UnsupportedReduce { .. }
                ))
            ));
        }
        let b = x.to_dtype(DType::BF16).unwrap();
        let got = group.all_reduce(&b, ReduceOp::Sum).wait().unwrap();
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

    fn check_other_collectives(group: &Group) {
        let world = group.size();
        let rank = group.rank();
        let cpu = Device::cpu();
        for n in [0usize, 1, 7, 300_007] {
            let own = Tensor::from_vec(f32_data(rank, n), &[n], &cpu).unwrap();
            for root in [0, world - 1] {
                let got = group.broadcast(&own, root).wait().unwrap();
                assert_eq!(got.to_vec::<f32>().unwrap(), f32_data(root, n));
            }
            let m = Tensor::from_vec(f32_data(rank, n * 2), &[n, 2], &cpu).unwrap();
            let gathered = group.all_gather(&m).wait().unwrap();
            assert_eq!(gathered.dims(), [n * world, 2]);
            let want: Vec<f32> = (0..world).flat_map(|r| f32_data(r, n * 2)).collect();
            assert_eq!(gathered.to_vec::<f32>().unwrap(), want);
            let (a, b) = chunk_bounds(n, world, rank);
            for op in OPS {
                let got = group.reduce_scatter(&own, op).wait().unwrap();
                close(&got.to_vec::<f32>().unwrap(), &want_f32(op, world, n)[a..b]);
            }
        }
        group.barrier().wait().unwrap();
    }

    fn check_point_to_point(group: &Group) {
        let (rank, world) = (group.rank(), group.size());
        let make = |from: usize, k: usize| {
            let v = vec![(10 * from + k) as f32; 2 * (1 + k)];
            Tensor::from_vec(v, &[2, 1 + k], &Device::cpu()).unwrap()
        };
        let (next, prev) = ((rank + 1) % world, (rank + world - 1) % world);
        let sends: Vec<_> = (0..3).map(|k| group.send(&make(rank, k), next)).collect();
        for k in 0..3 {
            let got = group.recv(prev).wait().unwrap();
            assert_eq!(got.dims(), make(prev, k).dims());
            assert_eq!(
                got.to_vec::<f32>().unwrap(),
                make(prev, k).to_vec::<f32>().unwrap()
            );
        }
        for send in sends {
            send.wait().unwrap();
        }
        assert!(matches!(
            group.send(&make(0, 0), rank).wait(),
            Err(DistributedError::Collective(
                CollectiveFault::SelfTransfer { .. }
            ))
        ));
        assert!(matches!(
            group.recv(world + 3).wait(),
            Err(DistributedError::Collective(
                CollectiveFault::RankOutOfRange { .. }
            ))
        ));
    }

    fn check_variable_rows(group: &Group) {
        let (rank, size) = (group.rank(), group.size());
        let cpu = Device::cpu();
        let rows =
            |r: usize| -> Vec<f32> { (0..(r + 1) * 3).map(|i| (1000 * r + i) as f32).collect() };
        let mine = Tensor::from_vec(rows(rank), &[rank + 1, 3], &cpu).unwrap();
        let got = group.all_gather_v(&mine).wait().unwrap();
        let want: Vec<f32> = (0..size).flat_map(rows).collect();
        assert_eq!(got.dims(), [want.len() / 3, 3]);
        assert_eq!(got.to_vec::<f32>().unwrap(), want);

        let code = |src: usize, dst: usize, k: usize| (10_000 * src + 100 * dst + k) as f32;
        let block = |src: usize, dst: usize, n: usize| -> Vec<f32> {
            (0..n)
                .flat_map(|k| [code(src, dst, k), -code(src, dst, k)])
                .collect()
        };
        let count = |src: usize, dst: usize| (src + 2 * dst) % 3;
        let send: Vec<usize> = (0..size).map(|d| count(rank, d)).collect();
        let recv: Vec<usize> = (0..size).map(|s| count(s, rank)).collect();
        let data: Vec<f32> = (0..size).flat_map(|d| block(rank, d, send[d])).collect();
        let x = Tensor::from_vec(data, &[send.iter().sum(), 2], &cpu).unwrap();
        let got = group.all_to_all_v(&x, &send, &recv).wait().unwrap();
        let want: Vec<f32> = (0..size).flat_map(|s| block(s, rank, recv[s])).collect();
        assert_eq!(got.dims(), [recv.iter().sum(), 2]);
        assert_eq!(got.to_vec::<f32>().unwrap(), want);

        let even: Vec<f32> = (0..size).flat_map(|d| block(rank, d, 2)).collect();
        let x = Tensor::from_vec(even, &[2 * size, 2], &cpu).unwrap();
        let got = group.all_to_all(&x).wait().unwrap();
        let want: Vec<f32> = (0..size).flat_map(|s| block(s, rank, 2)).collect();
        assert_eq!(got.to_vec::<f32>().unwrap(), want);
    }

    fn everything(group: Group) {
        for n in [0, 1, 2, 5, 1001, 300_007] {
            check_all_reduce(&group, n);
        }
        check_other_collectives(&group);
        check_variable_rows(&group);
        if group.size() > 1 {
            check_point_to_point(&group);
        }
    }

    #[test]
    fn local_collectives_match_reference() {
        for world in [1, 2, 3, 4] {
            run_local(world, everything);
        }
    }

    #[test]
    fn tcp_collectives_match_reference() {
        for (processes, per, streams) in [(2, 1, 1), (3, 1, 4), (2, 2, 2), (2, 3, 1)] {
            run_join(processes, per, streams, everything);
        }
    }

    #[test]
    fn split_groups_reduce_among_their_own_ranks() {
        let check = |group: Group| {
            let color = group.rank() % 2;
            let sub = group.split(color).unwrap();
            let lane = sub.lane().unwrap();
            let x = Tensor::from_vec(vec![group.rank() as f32], &[1], &Device::cpu()).unwrap();
            let pending = sub.all_reduce(&x, ReduceOp::Sum);
            let other = lane.all_reduce(&x, ReduceOp::Max);
            let got = pending.wait().unwrap().to_vec::<f32>().unwrap()[0];
            let max = other.wait().unwrap().to_vec::<f32>().unwrap()[0];
            let ranks: Vec<usize> = (0..group.size()).filter(|r| r % 2 == color).collect();
            assert_eq!(got, ranks.iter().sum::<usize>() as f32);
            assert_eq!(max, *ranks.last().unwrap() as f32);
            assert_eq!(sub.size(), ranks.len());
        };
        run_local(5, check);
        run_join(2, 2, 1, check);
    }

    #[test]
    fn wrong_token_is_refused() {
        let master = free_addr();
        let config = |rank: usize, token: [u8; 32]| Config {
            timeout: Duration::from_secs(2),
            ..Config::new(master, rank, 2, token)
        };
        let (host, joiner) = thread::scope(|scope| {
            let host = scope.spawn(|| Group::join(&config(0, [1; 32]), &[Device::cpu()]).err());
            let joiner = scope.spawn(|| Group::join(&config(1, [2; 32]), &[Device::cpu()]).err());
            (host.join().unwrap(), joiner.join().unwrap())
        });
        assert!(matches!(
            joiner,
            Some(DistributedError::Collective(
                CollectiveFault::Handshake { .. }
            ))
        ));
        assert!(matches!(
            host,
            Some(DistributedError::Collective(
                CollectiveFault::Timeout { .. }
            ))
        ));
    }

    #[test]
    fn a_failed_collective_breaks_the_group_for_good() {
        let mut groups =
            Group::local_with(&[Device::cpu(), Device::cpu()], Duration::from_millis(300)).unwrap();
        let survivor = groups.remove(0);
        let _idle = groups;
        let x = Tensor::from_vec(vec![1.0f32; 8], &[8], &Device::cpu()).unwrap();
        assert!(matches!(
            survivor.all_reduce(&x, ReduceOp::Sum).wait(),
            Err(DistributedError::Collective(
                CollectiveFault::Timeout { .. }
            ))
        ));
        let started = Instant::now();
        assert!(matches!(
            survivor.barrier().wait(),
            Err(DistributedError::Collective(CollectiveFault::GroupBroken {
                cause: LinkFault::Timeout
            }))
        ));
        assert!(started.elapsed() < Duration::from_millis(250));
    }

    #[test]
    fn tcp_peer_death_is_an_error_not_a_hang() {
        let master = free_addr();
        let timeout = Duration::from_secs(60);
        let results: Vec<_> = thread::scope(|scope| {
            let handles: Vec<_> = (0..3)
                .map(|rank| {
                    scope.spawn(move || {
                        let config = Config {
                            timeout,
                            streams: 1,
                            ..Config::new(master, rank, 3, [9; 32])
                        };
                        let group = Group::join(&config, &[Device::cpu()]).unwrap().remove(0);
                        group.barrier().wait().unwrap();
                        if rank == 2 {
                            return None;
                        }
                        let n = 1 << 16;
                        let x = Tensor::from_vec(f32_data(rank, n), &[n], &Device::cpu()).unwrap();
                        let started = Instant::now();
                        let error = group.all_reduce(&x, ReduceOp::Sum).wait().err();
                        Some((error, started.elapsed()))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for result in results.into_iter().take(2) {
            let Some((error, elapsed)) = result else {
                panic!("a surviving rank returned nothing");
            };
            assert!(
                matches!(
                    error,
                    Some(DistributedError::Collective(
                        CollectiveFault::PeerClosed { .. }
                    ))
                ),
                "{error:?}"
            );
            assert!(elapsed < timeout / 4, "{elapsed:?}");
        }
    }

    #[cfg(feature = "gpu")]
    fn gpu_pair() -> Option<[Device; 2]> {
        let infos = devices();
        if infos.len() < 2 {
            println!("skipping: fewer than two adapters");
            return None;
        }
        Some([
            Device::gpu(infos[0].ordinal).ok()?,
            Device::gpu(infos[1].ordinal).ok()?,
        ])
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn two_gpus_match_cpu() {
        let Some(devices) = gpu_pair() else { return };
        let n = 100_004;
        let groups = Group::local(&devices).unwrap();
        let results = drive(groups, &|group: Group| {
            let device = group.device().clone();
            let x = Tensor::from_vec(f32_data(group.rank(), n), &[n], &device).unwrap();
            let mut out = Vec::new();
            for op in OPS {
                let got = group.all_reduce(&x, op).wait().unwrap();
                assert_eq!(got.device(), device);
                out.push(got.to_vec::<f32>().unwrap());
            }
            let shard = group.reduce_scatter(&x, ReduceOp::Mean).wait().unwrap();
            assert_eq!(shard.device(), device);
            let whole = group.all_gather(&shard).wait().unwrap();
            out.push(whole.to_vec::<f32>().unwrap());
            out
        });
        for got in &results {
            for (k, op) in OPS.into_iter().enumerate() {
                close(&got[k], &want_f32(op, 2, n));
            }
            close(&got[4], &want_f32(ReduceOp::Mean, 2, n));
        }
    }
}
