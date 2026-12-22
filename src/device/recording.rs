use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::mem::take;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

use zengpu::BufferHandle;

use super::Gpu;
use super::error::{DeviceError, DeviceResult};
use super::inline::FastBuild;
use super::pipeline::Queued;
use crate::profiler::count_launches;

/// Why a recorded region cannot be replayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureFault {
    /// The region read device data on the host, so later work may depend on it.
    HostRead,
    /// The region drew random numbers keyed by host state that replays would repeat.
    HostRandom,
    /// The region launched work on a second device.
    OtherDevice,
}

impl Display for CaptureFault {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            CaptureFault::HostRead => write!(f, "it reads device data on the host"),
            CaptureFault::HostRandom => write!(f, "it draws host-keyed random numbers"),
            CaptureFault::OtherDevice => write!(f, "it launches on another device"),
        }
    }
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
    fault: Option<CaptureFault>,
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
        let held: Vec<u32> = capture.held.iter().copied().collect();
        if let Some(fault) = capture.fault {
            self.release(&held);
            return Err(DeviceError::Capture(fault));
        }
        Ok(Recording {
            gpu: self.handle()?,
            ops: Mutex::new(capture.ops),
            held,
            allocated: capture.allocated,
            host_written: capture.host_written,
            sites: Vec::new(),
        })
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

    pub(super) fn note_alloc(&self, buf: BufferHandle) {
        with_capture(self, |capture| {
            capture.allocated.insert(buf.index());
        });
    }

    pub(super) fn note_host_write(&self, buf: BufferHandle) {
        with_capture(self, |capture| {
            capture.host_written.insert(buf.index());
        });
    }

    /// Mark the region this thread records on this device as not replayable.
    pub(crate) fn note_fault(&self, fault: CaptureFault) {
        with_capture(self, |capture| {
            capture.fault.get_or_insert(fault);
        });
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

    /// Keep `buf` aside instead of pooling it when a recording binds it.
    pub(super) fn keep_held(&self, buf: BufferHandle, byte_size: usize) -> bool {
        if self.holding.load(Ordering::Acquire) == 0 {
            return false;
        }
        let mut holds = self.holds.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(held) = holds.get_mut(&buf.index()) else {
            return false;
        };
        held.orphan = Some((buf, byte_size));
        drop(holds);
        with_capture(self, |capture| {
            capture.free.entry(byte_size).or_default().push(buf);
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
