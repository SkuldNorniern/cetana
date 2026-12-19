use std::result::Result as StdResult;
use std::sync::mpsc::{Receiver, TryRecvError};

use super::error::{CollectiveError, Result};

/// Handle to a collective running on the group's worker thread.
#[must_use = "a collective's result and errors are only seen through wait"]
pub struct Work<T> {
    result: Receiver<Result<T>>,
}

impl<T> Work<T> {
    pub(super) fn new(result: Receiver<Result<T>>) -> Self {
        Self { result }
    }

    /// Block until the collective finished and return its result.
    pub fn wait(self) -> Result<T> {
        self.result
            .recv()
            .unwrap_or(Err(CollectiveError::WorkerPanicked))
    }

    /// The result when already finished, otherwise the handle back.
    pub fn try_wait(self) -> StdResult<Result<T>, Self> {
        match self.result.try_recv() {
            Ok(result) => Ok(result),
            Err(TryRecvError::Empty) => Err(self),
            Err(TryRecvError::Disconnected) => Ok(Err(CollectiveError::WorkerPanicked)),
        }
    }
}
