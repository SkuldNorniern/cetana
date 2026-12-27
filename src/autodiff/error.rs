use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use crate::tensor::TensorError;
use crate::trace::TraceError;

/// Errors from building or differentiating a [`Var`](super::Var) graph.
#[derive(Debug)]
pub(crate) enum AutodiffError {
    Tensor(TensorError),
    Trace(TraceError),
    NonScalarRoot {
        dims: Vec<usize>,
    },
    NoGrad,
    SavedTensorModified {
        op: &'static str,
    },
    ShapeMismatch {
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    NotFloat {
        op: &'static str,
    },
}

impl Display for AutodiffError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            AutodiffError::Tensor(error) => write!(f, "tensor error: {error}"),
            AutodiffError::Trace(error) => write!(f, "transform error: {error}"),
            AutodiffError::NonScalarRoot { dims } => {
                write!(f, "backward from shape {dims:?} needs a seed gradient")
            }
            AutodiffError::NoGrad => write!(f, "backward from a value that does not require grad"),
            AutodiffError::SavedTensorModified { op } => write!(
                f,
                "a tensor saved for the backward of {op} was modified by an in-place update"
            ),
            AutodiffError::ShapeMismatch { expected, got } => {
                write!(f, "expected shape {expected:?}, got {got:?}")
            }
            AutodiffError::NotFloat { op } => write!(f, "{op} is only differentiable on floats"),
        }
    }
}

impl Error for AutodiffError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            AutodiffError::Tensor(error) => Some(error),
            AutodiffError::Trace(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for AutodiffError {
    fn from(error: TensorError) -> Self {
        AutodiffError::Tensor(error)
    }
}

impl From<TraceError> for AutodiffError {
    fn from(error: TraceError) -> Self {
        match error {
            TraceError::Tensor(error) => AutodiffError::Tensor(error),
            error => AutodiffError::Trace(error),
        }
    }
}

impl From<numina::NuminaError> for AutodiffError {
    fn from(error: numina::NuminaError) -> Self {
        AutodiffError::Tensor(error.into())
    }
}

/// Result alias for [`AutodiffError`].
pub type AutodiffResult<T> = Result<T, AutodiffError>;
