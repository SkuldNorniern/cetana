use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use numina::DType;

use crate::autodiff::{AutodiffError, Var};
use crate::tensor::TensorError;

/// Errors from building or stepping an optimizer.
#[derive(Debug)]
pub enum OptimError {
    Autodiff(AutodiffError),
    Tensor(TensorError),
    InvalidHyperparameter {
        name: &'static str,
        value: f64,
    },
    StateNameCount {
        expected: usize,
        got: usize,
    },
    StateMissing {
        key: String,
    },
    StateUnexpected {
        key: String,
    },
    StateShape {
        key: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    StateDType {
        key: String,
        expected: DType,
        got: DType,
    },
    StateStep {
        key: String,
    },
    EmaApplied,
    EmaNotApplied,
    /// Parameter `param` has a row-list gradient and the update rule has no step for one.
    RowGradUnsupported {
        param: usize,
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
            OptimError::Autodiff(error) => write!(f, "autodiff error: {error}"),
            OptimError::Tensor(error) => write!(f, "tensor error: {error}"),
            OptimError::InvalidHyperparameter { name, value } => {
                write!(f, "invalid {name}: {value}")
            }
            OptimError::StateNameCount { expected, got } => {
                write!(f, "optimizer has {expected} parameters, got {got} names")
            }
            OptimError::StateMissing { key } => write!(f, "optimizer state is missing {key}"),
            OptimError::StateUnexpected { key } => write!(f, "optimizer state has stray {key}"),
            OptimError::StateShape { key, expected, got } => {
                write!(f, "{key}: expected shape {expected:?}, got {got:?}")
            }
            OptimError::StateDType { key, expected, got } => {
                write!(f, "{key}: expected {expected:?}, got {got:?}")
            }
            OptimError::EmaApplied => write!(f, "averaged weights are already applied"),
            OptimError::EmaNotApplied => write!(f, "averaged weights are not applied"),
            OptimError::StateStep { key } => write!(f, "{key}: step must be a non-negative i32"),
            OptimError::RowGradUnsupported { param } => write!(
                f,
                "parameter {param} has a row-list gradient this optimizer cannot apply"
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
            OptimError::Autodiff(error) => Some(error),
            OptimError::Tensor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<AutodiffError> for OptimError {
    fn from(error: AutodiffError) -> Self {
        OptimError::Autodiff(error)
    }
}

impl From<TensorError> for OptimError {
    fn from(error: TensorError) -> Self {
        OptimError::Tensor(error)
    }
}

/// Result alias for [`OptimError`].
pub type OptimResult<T> = Result<T, OptimError>;

/// Fail with [`OptimError::RowGradUnsupported`] at the first of `params` holding a row-list
/// gradient, for optimizers that only step dense gradients.
pub(crate) fn reject_row_grads(params: &[Var]) -> OptimResult<()> {
    match params.iter().position(|param| param.row_grad().is_some()) {
        Some(param) => Err(OptimError::RowGradUnsupported { param }),
        None => Ok(()),
    }
}

pub(super) fn require(ok: bool, name: &'static str, value: f64) -> OptimResult<()> {
    if ok {
        Ok(())
    } else {
        Err(OptimError::InvalidHyperparameter { name, value })
    }
}
