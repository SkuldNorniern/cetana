use std::result::Result as StdResult;
use std::sync::mpsc::{Receiver, TryRecvError};

use super::error::{DistributedError, DistributedResult};

/// Handle to a collective running on its group's worker thread.
#[must_use = "a collective's result and errors are only seen through wait"]
pub struct Work<T> {
    result: Receiver<DistributedResult<T>>,
}

impl<T> Work<T> {
    pub(super) fn new(result: Receiver<DistributedResult<T>>) -> Work<T> {
        Work { result }
    }

    /// Block until the collective finished and return its result.
    pub fn wait(self) -> DistributedResult<T> {
        self.result
            .recv()
            .unwrap_or(Err(DistributedError::GroupClosed))
    }

    /// The result when already finished, otherwise the handle back.
    pub fn try_wait(self) -> StdResult<DistributedResult<T>, Work<T>> {
        match self.result.try_recv() {
            Ok(result) => Ok(result),
            Err(TryRecvError::Empty) => Err(self),
            Err(TryRecvError::Disconnected) => Ok(Err(DistributedError::GroupClosed)),
        }
    }
}
