use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::mem::take;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

use zengpu::hal::BufferHandle;

use super::Gpu;
use super::error::{DeviceError, DeviceResult};
use super::inline::FastBuild;
use super::pipeline::Queued;
use crate::profiler::count_launches;

/// Why a recorded region cannot be replayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CaptureFault {
    /// The region read device data on the host, so later work may depend on it.
    HostRead,
    /// The region drew random numbers keyed by host state that replays would repeat.
    HostRandom,
    /// The region launched work on a second device.
    OtherDevice,
    /// The region ran a collective, which other ranks must join on every call.
    Collective,
}

impl Display for CaptureFault {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            CaptureFault::HostRead => write!(f, "it reads device data on the host"),
            CaptureFault::HostRandom => write!(f, "it draws host-keyed random numbers"),
            CaptureFault::OtherDevice => write!(f, "it launches on another device"),
            CaptureFault::Collective => write!(f, "it runs a collective"),
        }
    }
}

/// The allocation of buffer `index` that launch `at` binds, when the region both made and
/// freed it and the host never wrote it, so the planner may move it.
fn planned_life(
    lives: &HashMap<u32, Vec<Life>, FastBuild>,
    index: u32,
    at: usize,
) -> Option<usize> {
    let lives = lives.get(&index)?;
    let life = lives
        .iter()
        .rposition(|life| life.start <= at && life.end.is_none_or(|end| at < end))?;
    let life_of = &lives[life];
    (life_of.end.is_some() && !life_of.host_written).then_some(life)
}

/// For each launch, the earlier ones it has to wait for, as bit sets.
#[derive(Default)]
struct Waits(Vec<Vec<u64>>);

impl Waits {
    /// Adds a launch that waits for `launches`.
    fn push(&mut self, launches: impl Iterator<Item = usize>) {
        let mut before = vec![0; self.0.len().div_ceil(64)];
        for at in launches {
            before[at / 64] |= 1 << (at % 64);
            for (mine, theirs) in before.iter_mut().zip(&self.0[at]) {
                *mine |= theirs;
            }
        }
        self.0.push(before);
    }

    fn has(&self, at: usize, earlier: usize) -> bool {
        self.0[at]
            .get(earlier / 64)
            .is_some_and(|word| word >> (earlier % 64) & 1 == 1)
    }
}

/// The launches binding one allocation, in order, and its size. The first one fills it.
struct Span {
    launches: Vec<usize>,
    bytes: usize,
}

impl Span {
    fn first(&self) -> usize {
        self.launches[0]
    }

    /// Whether `next` can take over the buffer without a launch waiting for more than it
    /// already does.
    fn clears(&self, next: &Span, waits: &Waits) -> bool {
        self.launches.iter().all(|&at| waits.has(next.first(), at))
    }
}

/// Buffer sizes for the allocations `spans`, and the buffer each takes. Largest first, each
/// goes to the smallest buffer that fits it in without new waits, so later small allocations
/// cannot split up the room a large one needs.
fn place(spans: &[Span], waits: &Waits) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by_key(|&u| (Reverse(spans[u].bytes), spans[u].first()));
    let mut sizes: Vec<usize> = Vec::new();
    // by first launch
    let mut busy: Vec<Vec<usize>> = Vec::new();
    let mut placed = vec![0; spans.len()];
    for u in order {
        let span = &spans[u];
        let slot = |taken: &[usize]| taken.partition_point(|&v| spans[v].first() < span.first());
        let free = |taken: &[usize]| {
            let at = slot(taken);
            taken[..at]
                .last()
                .is_none_or(|&v| spans[v].clears(span, waits))
                && taken.get(at).is_none_or(|&v| span.clears(&spans[v], waits))
        };
        let pick = (0..sizes.len())
            .filter(|&at| free(&busy[at]))
            .min_by_key(|&at| sizes[at]);
        let at = pick.unwrap_or_else(|| {
            sizes.push(span.bytes);
            busy.push(Vec::new());
            sizes.len() - 1
        });
        let before = slot(&busy[at]);
        busy[at].insert(before, u);
        placed[u] = at;
    }
    (sizes, placed)
}

/// Launches the recording thread has made on one device so far.
struct Capturing {
    gpu: usize,
    ops: Vec<Queued>,
    held: HashSet<u32, FastBuild>,
    allocated: HashSet<u32, FastBuild>,
    host_written: HashSet<u32, FastBuild>,
    /// Bound buffers freed inside the region, handed to its later allocations of the same
    /// size exactly as the pool would hand them out eagerly.
    free: HashMap<usize, Vec<BufferHandle>, FastBuild>,
    /// Allocations made inside the region, by buffer.
    lives: HashMap<u32, Vec<Life>, FastBuild>,
    fault: Option<CaptureFault>,
}

/// One allocation of a buffer inside a recorded region: the launches from `start` on
/// were queued while it held it, up to `end` when it was freed in the region.
#[derive(Clone, Copy)]
struct Life {
    start: usize,
    end: Option<usize>,
    bytes: usize,
    host_written: bool,
}

thread_local! {
    static CAPTURING: RefCell<Option<Capturing>> = const { RefCell::new(None) };
}

/// A buffer bound by live recordings. It stays out of the pool until the last of them is
/// dropped, even when its owner lets go of it first.
pub(super) struct Held {
    count: usize,
    orphan: Option<(BufferHandle, usize)>,
}

fn id(gpu: &Gpu) -> usize {
    gpu as *const Gpu as usize
}

fn with_capture(gpu: &Gpu, f: impl FnOnce(&mut Capturing)) {
    CAPTURING.with(|slot| {
        if let Some(capture) = slot.borrow_mut().as_mut()
            && capture.gpu == id(gpu)
        {
            f(capture);
        }
    });
}

impl Gpu {
    /// Start recording this thread's launches on this device. False when the thread is
    /// already recording.
    pub(crate) fn begin_capture(&self) -> bool {
        CAPTURING.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.is_some() {
                return false;
            }
            *slot = Some(Capturing {
                gpu: id(self),
                ops: Vec::new(),
                held: HashSet::default(),
                allocated: HashSet::default(),
                host_written: HashSet::default(),
                free: HashMap::default(),
                lives: HashMap::default(),
                fault: None,
            });
            true
        })
    }

    /// Stop recording and keep what was launched since [`Gpu::begin_capture`].
    pub(crate) fn end_capture(&self) -> DeviceResult<Recording> {
        let capture = CAPTURING
            .with(|slot| slot.borrow_mut().take())
            .filter(|capture| capture.gpu == id(self))
            .ok_or(DeviceError::NotCapturing)?;
        let mut held: Vec<u32> = capture.held.iter().copied().collect();
        if let Some(fault) = capture.fault {
            self.release(&held);
            return Err(DeviceError::Capture(fault));
        }
        let mut ops = capture.ops;
        let (retired, planned) = self.plan(&mut ops, &capture.lives)?;
        held.retain(|index| !retired.contains(index));
        held.extend(planned);
        Ok(Recording {
            gpu: self.handle()?,
            ops: Mutex::new(ops),
            held,
            allocated: capture.allocated,
            host_written: capture.host_written,
            sites: Vec::new(),
        })
    }

    /// Give the buffers allocated and freed inside a region fresh storage shared by
    /// allocations that already wait for each other, laid out by [`place`]. Releases the buffers
    /// no launch binds any more and returns them with the ones that took their place.
    fn plan(
        &self,
        ops: &mut [Queued],
        lives: &HashMap<u32, Vec<Life>, FastBuild>,
    ) -> DeviceResult<(Vec<u32>, Vec<u32>)> {
        let mut spans: Vec<Span> = Vec::new();
        let mut moved: Vec<u32> = Vec::new();
        let mut seen: HashMap<(u32, usize), usize, FastBuild> = HashMap::default();
        let mut waits = Waits::default();
        for (at, op) in ops.iter().enumerate() {
            let mut filled = Vec::new();
            for &index in op.buffers.as_slice() {
                let Some(life) = planned_life(lives, index, at) else {
                    continue;
                };
                let slot = *seen.entry((index, life)).or_insert_with(|| {
                    moved.push(index);
                    spans.push(Span {
                        launches: Vec::new(),
                        bytes: lives[&index][life].bytes,
                    });
                    spans.len() - 1
                });
                let launches = &mut spans[slot].launches;
                if launches.last() != Some(&at) {
                    launches.push(at);
                }
                filled.extend(launches.first().filter(|&&first| first < at));
            }
            waits.push(filled.into_iter());
        }
        let (fresh, placed) = place(&spans, &waits);
        let mut retired = moved;
        retired.sort_unstable();
        retired.dedup();
        retired.retain(|index| {
            !ops.iter().enumerate().any(|(at, op)| {
                op.buffers.as_slice().contains(index) && planned_life(lives, *index, at).is_none()
            })
        });
        self.release(&retired);
        let mut handles = Vec::with_capacity(fresh.len());
        for &bytes in &fresh {
            let buf = self.alloc(bytes)?;
            self.hold(buf.index());
            self.recycle(buf, bytes);
            handles.push(buf.index());
        }
        for (at, op) in ops.iter_mut().enumerate() {
            for slot in 0..op.buffers.as_slice().len() {
                let index = op.buffers.as_slice()[slot];
                let Some(life) = planned_life(lives, index, at) else {
                    continue;
                };
                if let Some(&u) = seen.get(&(index, life)) {
                    op.buffers.set(slot, handles[placed[u]]);
                }
            }
        }
        Ok((retired, handles))
    }

    /// Stop recording and drop what was recorded.
    pub(crate) fn abort_capture(&self) {
        let _ = self.end_capture();
    }

    pub(super) fn note_launch(&self, op: &Queued) {
        CAPTURING.with(|slot| {
            let mut slot = slot.borrow_mut();
            let Some(capture) = slot.as_mut() else {
                return;
            };
            if capture.fault.is_some() {
                return;
            }
            if capture.gpu != id(self) {
                capture.fault.get_or_insert(CaptureFault::OtherDevice);
                return;
            }
            for &index in op.buffers.as_slice() {
                if capture.held.insert(index) {
                    self.hold(index);
                }
            }
            capture.ops.push(*op);
        });
    }

    pub(super) fn note_alloc(&self, buf: BufferHandle, bytes: usize) {
        with_capture(self, |capture| {
            if capture.fault.is_some() {
                return;
            }
            capture.allocated.insert(buf.index());
            let start = capture.ops.len();
            let lives = capture.lives.entry(buf.index()).or_default();
            if let Some(open) = lives.last_mut().filter(|life| life.end.is_none()) {
                open.end = Some(start);
            }
            lives.push(Life {
                start,
                end: None,
                bytes,
                host_written: false,
            });
        });
    }

    pub(super) fn note_host_write(&self, buf: BufferHandle) {
        with_capture(self, |capture| {
            let index = buf.index();
            capture.host_written.insert(index);
            if let Some(open) = capture
                .lives
                .get_mut(&index)
                .and_then(|lives| lives.last_mut())
                .filter(|life| life.end.is_none())
            {
                open.host_written = true;
            }
        });
    }

    /// Mark the region this thread records on this device as not replayable, and stop
    /// keeping the buffers it binds out of the pool: nothing will replay them.
    pub(crate) fn note_fault(&self, fault: CaptureFault) {
        let mut held = HashSet::default();
        with_capture(self, |capture| {
            if capture.fault.is_some() {
                return;
            }
            capture.fault = Some(fault);
            capture.ops.clear();
            capture.free.clear();
            capture.lives.clear();
            capture.allocated.clear();
            held = take(&mut capture.held);
        });
        let held: Vec<u32> = held.into_iter().collect();
        self.release(&held);
    }

    fn hold(&self, index: u32) {
        let mut holds = self.holds.lock().unwrap_or_else(PoisonError::into_inner);
        holds
            .entry(index)
            .or_insert(Held {
                count: 0,
                orphan: None,
            })
            .count += 1;
        self.holding.store(holds.len(), Ordering::Release);
    }

    fn release(&self, indices: &[u32]) {
        let mut freed = Vec::new();
        {
            let mut holds = self.holds.lock().unwrap_or_else(PoisonError::into_inner);
            for index in indices {
                let Some(held) = holds.get_mut(index) else {
                    continue;
                };
                held.count -= 1;
                if held.count == 0 {
                    freed.extend(holds.remove(index).and_then(|held| held.orphan));
                }
            }
            self.holding.store(holds.len(), Ordering::Release);
        }
        for (buf, byte_size) in freed {
            self.pool_buffer(buf, byte_size);
        }
    }

    /// Keep `buf` aside instead of pooling it when a recording binds it. A buffer the
    /// region being recorded made and alone binds goes back to the pool: the recording
    /// gives its launches planned storage when it ends.
    pub(super) fn keep_held(&self, buf: BufferHandle, byte_size: usize) -> bool {
        if self.holding.load(Ordering::Acquire) == 0 {
            return false;
        }
        let index = buf.index();
        let mut holds = self.holds.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(held) = holds.get_mut(&index) else {
            return false;
        };
        let mut planned = false;
        with_capture(self, |capture| {
            if let Some(open) = capture
                .lives
                .get_mut(&index)
                .and_then(|lives| lives.last_mut())
                .filter(|life| life.end.is_none())
            {
                open.end = Some(capture.ops.len());
                planned = held.count == 1 && !capture.host_written.contains(&index);
            }
        });
        if planned {
            return false;
        }
        held.orphan = Some((buf, byte_size));
        drop(holds);
        with_capture(self, |capture| {
            if !capture.host_written.contains(&index) {
                capture.free.entry(byte_size).or_default().push(buf);
            }
        });
        true
    }

    /// A bound buffer of `byte_size` freed earlier in the region this thread records.
    pub(super) fn reuse_held(&self, byte_size: usize) -> Option<BufferHandle> {
        let mut reused = None;
        with_capture(self, |capture| {
            reused = capture.free.get_mut(&byte_size).and_then(Vec::pop);
        });
        let buf = reused?;
        let mut holds = self.holds.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(held) = holds.get_mut(&buf.index()) {
            held.orphan = None;
        }
        Some(buf)
    }

    fn run_recorded(&self, ops: &[Queued]) -> DeviceResult<()> {
        for op in ops {
            self.note_launch(op);
        }
        count_launches(ops.len() as u64);
        let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        self.submit_queue(&mut queue)?;
        Ok(self.submit_ops(ops)?)
    }
}

/// Launches recorded once on one device, replayed with no kernel lookup, argument
/// packing or allocation. Every buffer they bind stays reserved while the recording lives;
/// the buffers named by [`Recording::with_slots`] are swapped for others on each replay.
pub(crate) struct Recording {
    gpu: Arc<Gpu>,
    ops: Mutex<Vec<Queued>>,
    held: Vec<u32>,
    allocated: HashSet<u32, FastBuild>,
    host_written: HashSet<u32, FastBuild>,
    sites: Vec<Vec<(usize, usize)>>,
}

impl Recording {
    /// Whether a recorded launch binds the buffer.
    pub(crate) fn binds(&self, buf: BufferHandle) -> bool {
        self.held.contains(&buf.index())
    }

    /// Whether the buffer was allocated inside the region and filled only by its launches,
    /// so a replay can write a fresh buffer in its place.
    pub(crate) fn produced(&self, buf: BufferHandle) -> bool {
        let index = buf.index();
        self.allocated.contains(&index) && !self.host_written.contains(&index)
    }

    /// Name the buffers each replay rebinds, in the order [`Recording::replay`] takes them.
    pub(crate) fn with_slots(mut self, slots: &[BufferHandle]) -> Recording {
        let mut sites: HashMap<u32, Vec<(usize, usize)>, FastBuild> = HashMap::default();
        let ops = self.ops.get_mut().unwrap_or_else(PoisonError::into_inner);
        for (at, op) in ops.iter().enumerate() {
            for (slot, index) in op.buffers.as_slice().iter().enumerate() {
                sites.entry(*index).or_default().push((at, slot));
            }
        }
        self.sites = slots
            .iter()
            .map(|buf| sites.get(&buf.index()).cloned().unwrap_or_default())
            .collect();
        self
    }

    /// Run the recorded launches again with `bindings[i]` in place of slot `i`.
    pub(crate) fn replay(&self, bindings: &[BufferHandle]) -> DeviceResult<()> {
        if bindings.len() != self.sites.len() {
            return Err(DeviceError::LengthMismatch {
                op: "replay",
                expected: self.sites.len(),
                got: bindings.len(),
            });
        }
        let mut ops = self.ops.lock().unwrap_or_else(PoisonError::into_inner);
        for (sites, buf) in self.sites.iter().zip(bindings) {
            for &(at, slot) in sites {
                if let Some(op) = ops.get_mut(at) {
                    op.buffers.set(slot, buf.index());
                }
            }
        }
        self.gpu.run_recorded(&ops)
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let held = take(&mut self.held);
        self.gpu.release(&held);
    }
}

#[cfg(test)]
mod tests {
    use super::{Span, Waits, place};

    #[test]
    fn placed_allocations_share_a_buffer_only_behind_each_other() {
        let mut seed = 7u64;
        let mut draw = |below: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % below
        };
        // launch `at` fills allocation `at` from up to two earlier ones
        let mut spans: Vec<Span> = Vec::new();
        let mut waits = Waits::default();
        for at in 0..300 {
            let from: Vec<usize> = (0..at.min(2)).map(|_| at - 1 - draw(at.min(9))).collect();
            for &source in &from {
                if spans[source].launches.last() != Some(&at) {
                    spans[source].launches.push(at);
                }
            }
            waits.push(from.into_iter());
            spans.push(Span {
                launches: vec![at],
                bytes: 1 + draw(4096),
            });
        }
        let (sizes, placed) = place(&spans, &waits);
        for (u, span) in spans.iter().enumerate() {
            assert!(sizes[placed[u]] >= span.bytes);
            for (v, later) in spans.iter().enumerate().skip(u + 1) {
                assert!(placed[u] != placed[v] || span.clears(later, &waits));
            }
        }
        assert!(sizes.len() < spans.len());
    }
}
