use std::cell::Cell;
use std::marker::PhantomData;

use super::error::{TensorError, TensorResult};

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
}

/// Whether deterministic mode is on for the calling thread.
pub fn is_deterministic() -> bool {
    ENABLED.with(Cell::get)
}

/// Restores the previous setting when dropped.
#[must_use = "the previous setting returns when the guard is dropped"]
pub struct DeterministicGuard {
    previous: bool,
    thread: PhantomData<*const ()>,
}

/// Force reproducible results for the life of the guard: operations whose device kernel
/// accumulates in an unspecified order take a fixed-order path instead, and an operation
/// with no such path fails with [`TensorError::NonDeterministic`]. Off by default.
///
/// The setting is per thread: it covers operations run on the thread that holds the
/// guard, and a guard on one thread never changes another's. A thread that runs its own
/// steps (one per device, say) takes its own guard. Data loader workers only build
/// batches and do not see it.
///
/// Affected operations: `scatter_add` on a device (so the backward of `gather`,
/// embeddings and indexed reads) runs on the host in index order. Random draws are
/// already a pure function of their key, and every other kernel reduces in a fixed order.
pub fn deterministic_guard() -> DeterministicGuard {
    DeterministicGuard {
        previous: ENABLED.with(|enabled| enabled.replace(true)),
        thread: PhantomData,
    }
}

impl Drop for DeterministicGuard {
    fn drop(&mut self) {
        ENABLED.with(|enabled| enabled.set(self.previous));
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
