use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use crate::autodiff::AutodiffError;
use crate::tensor::TensorError;

/// Errors from building or stepping an optimizer.
#[derive(Debug)]
pub enum OptimError {
    Autodiff(AutodiffError),
    Tensor(TensorError),
    InvalidHyperparameter { name: &'static str, value: f64 },
}

impl Display for OptimError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            OptimError::Autodiff(error) => write!(f, "autodiff error: {error}"),
            OptimError::Tensor(error) => write!(f, "tensor error: {error}"),
            OptimError::InvalidHyperparameter { name, value } => {
                write!(f, "invalid {name}: {value}")
            }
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

pub(super) fn require(ok: bool, name: &'static str, value: f64) -> OptimResult<()> {
    if ok {
        Ok(())
    } else {
        Err(OptimError::InvalidHyperparameter { name, value })
    }
}
