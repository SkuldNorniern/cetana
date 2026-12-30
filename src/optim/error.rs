use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

#[cfg(feature = "gpu")]
use crate::device::DeviceError;
use crate::tensor::TensorError;
use crate::trace::TraceError;
use crate::tree::TreeError;

/// Errors from building or stepping an optimizer.
#[derive(Debug)]
#[non_exhaustive]
pub enum OptimError {
    Tensor(TensorError),
    Tree(TreeError),
    Trace(TraceError),
    InvalidHyperparameter {
        name: &'static str,
        value: f64,
    },
    /// The learning rate, step count or overflow flag is not one element.
    NotScalar {
        name: &'static str,
        dims: Vec<usize>,
    },
    /// The optimizer state has no tensor for `slot` of a parameter that keeps one.
    SlotMissing {
        slot: &'static str,
    },
    /// A row-list gradient whose `values` do not hold one row per entry of `rows`, or
    /// two lists of different widths.
    RowGradShape {
        rows: Vec<usize>,
        values: Vec<usize>,
    },
    /// The rule has no row-list step for parameter `param`.
    RowGradUnsupported {
        param: usize,
    },
    /// Stochastic rounding needs the step count in host memory outside a trace.
    StepNotOnHost {
        optimizer: &'static str,
    },
    /// Parameter `param` could update in place but its storage, or with `state` that of one
    /// of its optimizer state tensors, is held by a live clone, and the optimizer was told
    /// not to copy.
    SharedStorage {
        param: usize,
        state: bool,
    },
    /// The optimizer only steps parameters of `rank` dimensions.
    ParamRank {
        optimizer: &'static str,
        rank: usize,
        dims: Vec<usize>,
    },
}

impl Display for OptimError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            OptimError::Tensor(error) => write!(f, "tensor error: {error}"),
            OptimError::Tree(error) => write!(f, "tree error: {error}"),
            OptimError::Trace(error) => write!(f, "trace error: {error}"),
            OptimError::InvalidHyperparameter { name, value } => {
                write!(f, "invalid {name}: {value}")
            }
            OptimError::NotScalar { name, dims } => {
                write!(f, "{name} must have one element, got shape {dims:?}")
            }
            OptimError::SlotMissing { slot } => write!(f, "optimizer state is missing {slot}"),
            OptimError::RowGradShape { rows, values } => write!(
                f,
                "row-list gradient values {values:?} do not match rows {rows:?}"
            ),
            OptimError::RowGradUnsupported { param } => write!(
                f,
                "parameter {param} has a row-list gradient this optimizer cannot apply"
            ),
            OptimError::StepNotOnHost { optimizer } => write!(
                f,
                "{optimizer} rounds stochastically and needs the step count on the host"
            ),
            OptimError::SharedStorage { param, state } => write!(
                f,
                "parameter {param} cannot update in place: its {} storage is shared",
                if *state { "optimizer state" } else { "weight" }
            ),
            OptimError::ParamRank {
                optimizer,
                rank,
                dims,
            } => write!(
                f,
                "{optimizer} steps {rank}-d parameters, got shape {dims:?}"
            ),
        }
    }
}

impl Error for OptimError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            OptimError::Tensor(error) => Some(error),
            OptimError::Tree(error) => Some(error),
            OptimError::Trace(error) => Some(error),
            _ => None,
        }
    }
}

impl From<numina::NuminaError> for OptimError {
    fn from(error: numina::NuminaError) -> Self {
        OptimError::Tensor(error.into())
    }
}

impl From<TensorError> for OptimError {
    fn from(error: TensorError) -> Self {
        OptimError::Tensor(error)
    }
}

#[cfg(feature = "gpu")]
impl From<DeviceError> for OptimError {
    fn from(error: DeviceError) -> Self {
        OptimError::Tensor(error.into())
    }
}

impl From<TreeError> for OptimError {
    fn from(error: TreeError) -> Self {
        OptimError::Tree(error)
    }
}

impl From<TraceError> for OptimError {
    fn from(error: TraceError) -> Self {
        match error {
            TraceError::Tensor(error) => OptimError::Tensor(error),
            TraceError::Tree(error) => OptimError::Tree(error),
            error => OptimError::Trace(error),
        }
    }
}

/// Result alias for [`OptimError`].
pub type OptimResult<T> = Result<T, OptimError>;

pub(super) fn require(ok: bool, name: &'static str, value: f64) -> OptimResult<()> {
    if ok {
        Ok(())
    } else {
        Err(OptimError::InvalidHyperparameter { name, value })
    }
}
