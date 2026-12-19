use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

pub mod autodiff;
pub mod autograd;
pub mod backend;
pub mod device;
pub mod host;
#[cfg(feature = "gpu")]
pub mod kernels;
pub mod log;
pub mod nn;
pub mod optim;
pub mod prelude;
pub mod serialize;
pub mod storage;
pub mod tensor;

pub use numina::{BFloat16, DType, DTypeInfo, Float16};

use backend::BackendError;
use host::loss::LossError;
use host::optimizer::OptimError;
use tensor::HostTensorError;
#[derive(Debug)]
pub enum MlError {
    HostTensorError(HostTensorError),
    LossError(LossError),
    StringError(String),
    BackendError(BackendError),
    OptimError(OptimError),
}

impl Display for MlError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            MlError::HostTensorError(e) => write!(f, "Tensor error: {}", e),
            MlError::LossError(e) => write!(f, "Loss error: {}", e),
            MlError::StringError(s) => write!(f, "{}", s),
            MlError::BackendError(e) => write!(f, "Backend error: {}", e),
            MlError::OptimError(e) => write!(f, "Optimizer error: {}", e),
        }
    }
}

impl Error for MlError {}

impl From<HostTensorError> for MlError {
    fn from(error: HostTensorError) -> Self {
        MlError::HostTensorError(error)
    }
}

impl From<LossError> for MlError {
    fn from(error: LossError) -> Self {
        MlError::LossError(error)
    }
}

impl From<MlError> for HostTensorError {
    fn from(val: MlError) -> Self {
        match val {
            MlError::HostTensorError(e) => e,
            _ => unreachable!(),
        }
    }
}

impl From<MlError> for LossError {
    fn from(val: MlError) -> Self {
        match val {
            MlError::LossError(e) => e,
            _ => unreachable!(),
        }
    }
}

impl From<BackendError> for MlError {
    fn from(error: BackendError) -> Self {
        MlError::BackendError(error)
    }
}

impl From<String> for MlError {
    fn from(error: String) -> Self {
        MlError::StringError(error)
    }
}

impl From<&str> for MlError {
    fn from(error: &str) -> Self {
        MlError::StringError(error.to_string())
    }
}

impl From<OptimError> for MlError {
    fn from(error: OptimError) -> Self {
        MlError::OptimError(error)
    }
}

pub type MlResult<T> = Result<T, MlError>;
