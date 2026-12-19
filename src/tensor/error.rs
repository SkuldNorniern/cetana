use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use numina::{DType, Location, NuminaError};

#[cfg(feature = "gpu")]
use crate::device::DeviceError;
use crate::storage::StorageError;

/// Errors from [`Tensor`](super::Tensor) operations.
#[derive(Debug)]
pub enum TensorError {
    Numina(NuminaError),
    Storage(StorageError),
    #[cfg(feature = "gpu")]
    Device(DeviceError),
    DeviceMismatch {
        left: Location,
        right: Location,
    },
    DTypeMismatch {
        op: &'static str,
        left: DType,
        right: DType,
    },
    UnsupportedOnDevice {
        op: &'static str,
        dtype: DType,
    },
    IndexDType {
        op: &'static str,
        dtype: DType,
    },
    NotHostAccessible,
    NotDeviceResident,
    ByteLength {
        expected: usize,
        got: usize,
    },
    ConcatShape {
        first: Vec<usize>,
        other: Vec<usize>,
    },
    EmptyConcat,
    ItemNotScalar {
        numel: usize,
    },
    InvalidRange {
        start: f64,
        end: f64,
        step: f64,
    },
    MatmulShape {
        left: Vec<usize>,
        right: Vec<usize>,
    },
    InvalidWindow {
        op: &'static str,
        input: Vec<usize>,
        kernel: Vec<usize>,
    },
    NotTraceable {
        op: &'static str,
    },
    NotDifferentiable {
        op: &'static str,
    },
}

impl Display for TensorError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            TensorError::Numina(error) => write!(f, "array error: {error}"),
            TensorError::Storage(error) => write!(f, "storage error: {error}"),
            #[cfg(feature = "gpu")]
            TensorError::Device(error) => write!(f, "device error: {error}"),
            TensorError::DeviceMismatch { left, right } => {
                write!(
                    f,
                    "operands live on different devices: {left:?} and {right:?}"
                )
            }
            TensorError::DTypeMismatch { op, left, right } => {
                write!(f, "{op} needs equal dtypes, got {left:?} and {right:?}")
            }
            TensorError::UnsupportedOnDevice { op, dtype } => {
                write!(f, "{op} on {dtype:?} has no kernel for this device")
            }
            TensorError::IndexDType { op, dtype } => {
                write!(f, "{op} cannot index with {dtype:?}")
            }
            TensorError::NotHostAccessible => write!(f, "tensor data is not host accessible"),
            TensorError::NotDeviceResident => write!(f, "tensor data is not device resident"),
            TensorError::ByteLength { expected, got } => {
                write!(f, "expected {expected} bytes, got {got}")
            }
            TensorError::ConcatShape { first, other } => {
                write!(f, "cannot concatenate {other:?} after {first:?}")
            }
            TensorError::EmptyConcat => write!(f, "nothing to concatenate"),
            TensorError::ItemNotScalar { numel } => {
                write!(f, "item needs one element, tensor has {numel}")
            }
            TensorError::InvalidRange { start, end, step } => {
                write!(f, "invalid range {start}..{end} step {step}")
            }
            TensorError::MatmulShape { left, right } => {
                write!(f, "cannot multiply shapes {left:?} and {right:?}")
            }
            TensorError::InvalidWindow { op, input, kernel } => {
                write!(f, "{op} cannot slide window {kernel:?} over {input:?}")
            }
            TensorError::NotTraceable { op } => {
                write!(f, "{op} reads or writes data outside the traced graph")
            }
            TensorError::NotDifferentiable { op } => write!(f, "{op} has no gradient rule"),
        }
    }
}

impl Error for TensorError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            TensorError::Numina(error) => Some(error),
            TensorError::Storage(error) => Some(error),
            #[cfg(feature = "gpu")]
            TensorError::Device(error) => Some(error),
            _ => None,
        }
    }
}

impl From<NuminaError> for TensorError {
    fn from(error: NuminaError) -> Self {
        TensorError::Numina(error)
    }
}

impl From<StorageError> for TensorError {
    fn from(error: StorageError) -> Self {
        TensorError::Storage(error)
    }
}

#[cfg(feature = "gpu")]
impl From<DeviceError> for TensorError {
    fn from(error: DeviceError) -> Self {
        TensorError::Device(error)
    }
}

/// Result alias for [`TensorError`].
pub type TensorResult<T> = Result<T, TensorError>;
