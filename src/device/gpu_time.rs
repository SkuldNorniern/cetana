//! Device time for the profiler: while it is on, each batch of launches is bracketed by
//! timestamps between every kernel, and the gaps are read back later without stalling.

use std::collections::{HashMap, VecDeque};
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use zengpu::{ComputeOp, DispatchOp, GpuDevice, QueryPoolHandle};

use super::Gpu;
use super::pipeline::Queued;
use crate::profiler::{host_ns, is_enabled, record_gpu_span};

struct Batch {
    pool: QueryPoolHandle,
    launches: Vec<(u32, String)>,
    submitted_ns: u64,
}

#[derive(Default)]
pub(super) struct GpuTimes {
    pending: VecDeque<Batch>,
    idle: HashMap<usize, Vec<QueryPoolHandle>>,
    /// Where the last batch ended on the trace clock.
    cursor_ns: u64,
}

static DEVICES: Mutex<Vec<Weak<Gpu>>> = Mutex::new(Vec::new());

/// Finish every batch the registered devices have timed, waiting for the devices to go idle.
pub fn collect_gpu_times() {
    let devices: Vec<Arc<Gpu>> = DEVICES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .filter_map(Weak::upgrade)
        .collect();
    for gpu in devices {
        let has_batches = !gpu
            .times
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pending
            .is_empty();
        if has_batches && gpu.synchronize().is_ok() {
            gpu.read_gpu_times();
        }
    }
}

impl GpuTimes {
    pub(super) fn into_pools(self) -> Vec<QueryPoolHandle> {
        let pending = self.pending.into_iter().map(|batch| batch.pool);
        let idle = self.idle.into_values().flatten();
        pending.chain(idle).collect()
    }
}

impl Gpu {
    pub(super) fn times_launches(&self) -> bool {
        is_enabled() && self.device.limits().timestamp_supported
    }

    /// Submits `queued` with a timestamp before each launch and one after the last.
    pub(super) fn submit_timed(
        &self,
        queued: &[Queued],
        dispatches: &[DispatchOp<'_>],
    ) -> zengpu::Result<zengpu::Submission> {
        let count = (queued.len() + 1) as u32;
        let pool = {
            let mut times = self.times.lock().unwrap_or_else(PoisonError::into_inner);
            times.idle.entry(count as usize).or_default().pop()
        };
        let pool = match pool {
            Some(pool) => pool,
            None => self.device.create_timestamp_pool(count)?,
        };
        let mut ops = Vec::with_capacity(dispatches.len() * 2 + 1);
        for (index, dispatch) in dispatches.iter().enumerate() {
            ops.push(ComputeOp::Timestamp {
                pool,
                index: index as u32,
            });
            ops.push(ComputeOp::Dispatch(*dispatch));
        }
        ops.push(ComputeOp::Timestamp {
            pool,
            index: dispatches.len() as u32,
        });
        let submission = self.device.submit_compute_ops(0, &ops)?;
        let launches = queued
            .iter()
            .map(|q| (q.trace, self.pipeline_name(q.pipeline)))
            .collect();
        let mut times = self.times.lock().unwrap_or_else(PoisonError::into_inner);
        times.pending.push_back(Batch {
            pool,
            launches,
            submitted_ns: host_ns(),
        });
        drop(times);
        let mut devices = DEVICES.lock().unwrap_or_else(PoisonError::into_inner);
        if !devices.iter().any(|d| ptr::eq(d.as_ptr(), self)) {
            devices.push(self.me.clone());
        }
        drop(devices);
        self.read_gpu_times();
        Ok(submission)
    }

    /// Takes every finished batch at the front, in submission order. Never waits.
    pub(super) fn read_gpu_times(&self) {
        let ordinal = self.ordinal;
        let period = f64::from(self.device.limits().timestamp_period_ns);
        loop {
            let mut times = self.times.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(front) = times.pending.front() else {
                return;
            };
            let ticks = match self.device.read_timestamp_pool(front.pool) {
                Ok(Some(ticks)) => ticks,
                Ok(None) => return,
                Err(error) => {
                    log::warn!("reading device timestamps: {error}");
                    if let Some(batch) = times.pending.pop_front() {
                        self.device.destroy_timestamp_pool(batch.pool);
                    }
                    continue;
                }
            };
            let Some(batch) = times.pending.pop_front() else {
                return;
            };
            let first = ticks.first().copied().unwrap_or(0);
            let anchor = batch.submitted_ns.max(times.cursor_ns);
            let at = |tick: u64| anchor + (tick.saturating_sub(first) as f64 * period) as u64;
            for (index, (tag, name)) in batch.launches.iter().enumerate() {
                if let (Some(&begin), Some(&end)) = (ticks.get(index), ticks.get(index + 1)) {
                    record_gpu_span(
                        ordinal,
                        *tag,
                        name,
                        at(begin),
                        at(end).saturating_sub(at(begin)),
                    );
                }
            }
            times.cursor_ns = ticks.last().map_or(anchor, |&last| at(last));
            times
                .idle
                .entry(batch.launches.len() + 1)
                .or_default()
                .push(batch.pool);
        }
    }
}
