use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use crate::tensor::TensorError;
use crate::trace::TraceError;

/// Where an anomaly was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnomalyPhase {
    Forward,
    Backward,
}

/// What a non-finite value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NonFinite {
    Nan,
    Inf,
}

/// Errors from building or differentiating a [`Var`](super::Var) graph.
#[derive(Debug)]
#[non_exhaustive]
pub enum AutodiffError {
    Tensor(TensorError),
    Trace(TraceError),
    NonScalarRoot {
        dims: Vec<usize>,
    },
    NoGrad,
    NonFiniteValue {
        op: &'static str,
        phase: AnomalyPhase,
        kind: NonFinite,
    },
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
    InvalidProbability {
        p: f64,
    },
    InvalidBeta {
        beta: f64,
    },
    InvalidLabelSmoothing {
        epsilon: f64,
    },
    TargetOutOfRange {
        at: usize,
        target: i32,
        classes: usize,
    },
    /// A [`Var::custom`](super::Var::custom) rule failed; the caller holds the cause.
    CustomBackward,
    /// A leaf received a dense gradient and a row-list gradient in the same pass.
    MixedGrad,
}

impl Display for AutodiffError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            AutodiffError::Tensor(error) => write!(f, "tensor error: {error}"),
            AutodiffError::Trace(error) => write!(f, "transform error: {error}"),
            AutodiffError::NonScalarRoot { dims } => {
                write!(f, "backward from shape {dims:?} needs a seed gradient")
            }
            AutodiffError::NonFiniteValue { op, phase, kind } => {
                let phase = match phase {
                    AnomalyPhase::Forward => "forward",
                    AnomalyPhase::Backward => "backward",
                };
                let kind = match kind {
                    NonFinite::Nan => "NaN",
                    NonFinite::Inf => "infinity",
                };
                write!(f, "{phase} of {op} produced {kind}")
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
            AutodiffError::InvalidProbability { p } => {
                write!(f, "probability {p} is outside [0, 1)")
            }
            AutodiffError::TargetOutOfRange {
                at,
                target,
                classes,
            } => write!(f, "target {target} at {at} is outside {classes} classes"),
            AutodiffError::CustomBackward => write!(f, "a custom gradient rule failed"),
            AutodiffError::MixedGrad => {
                write!(
                    f,
                    "a leaf cannot hold a dense and a row-list gradient at once"
                )
            }
            AutodiffError::InvalidLabelSmoothing { epsilon } => {
                write!(f, "label smoothing {epsilon} is outside [0, 1]")
            }
            AutodiffError::InvalidBeta { beta } => {
                write!(f, "smooth l1 beta {beta} is negative or not a number")
            }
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
