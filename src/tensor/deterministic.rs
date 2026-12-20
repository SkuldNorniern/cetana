use std::sync::atomic::{AtomicBool, Ordering};

use super::error::{TensorError, TensorResult};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Force reproducible results: operations whose device kernel accumulates in an
/// unspecified order take a fixed-order path instead, and an operation with no such path
/// fails with [`TensorError::NonDeterministic`]. Off by default; process wide.
///
/// Affected operations: `scatter_add` on a device (so the backward of `gather`,
/// embeddings and indexed reads) runs on the host in index order. Random draws are
/// already a pure function of their key, and every other kernel reduces in a fixed order.
pub fn set_deterministic(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn is_deterministic() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Restores the previous setting when dropped.
#[must_use = "the previous setting returns when the guard is dropped"]
pub struct DeterministicGuard {
    previous: bool,
}

/// Turn deterministic mode on for the life of the guard.
pub fn deterministic_guard() -> DeterministicGuard {
    DeterministicGuard {
        previous: ENABLED.swap(true, Ordering::Relaxed),
    }
}

impl Drop for DeterministicGuard {
    fn drop(&mut self) {
        ENABLED.store(self.previous, Ordering::Relaxed);
    }
}

/// Fail with [`TensorError::NonDeterministic`] when deterministic mode is on. Call it from
/// an operation that has no fixed-order path.
pub fn require_deterministic(op: &'static str) -> TensorResult<()> {
    if is_deterministic() {
        Err(TensorError::NonDeterministic { op })
    } else {
        Ok(())
    }
}
