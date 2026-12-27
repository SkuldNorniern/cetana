use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::result;

use numina::DType;
use zengpu::{BackendPreference, GpuError};

use super::recording::CaptureFault;

#[derive(Debug)]
#[non_exhaustive]
pub enum DeviceError {
    NoAdapter,
    AdapterOutOfRange {
        index: usize,
        found: usize,
    },
    Gpu(GpuError),
    UnsupportedDType {
        dtype: DType,
    },
    UnsupportedCast {
        from: DType,
        to: DType,
    },
    DTypeMismatch {
        op: &'static str,
        expected: DType,
        got: DType,
    },
    LengthMismatch {
        op: &'static str,
        expected: usize,
        got: usize,
    },
    InvalidShape {
        op: &'static str,
    },
    SizeOverflow {
        op: &'static str,
    },
    UnsupportedBackend {
        backend: BackendPreference,
    },
    CopyWorkerPanicked,
    Released,
    NoKernelForOp {
        op: &'static str,
    },
    Capture(CaptureFault),
    NotCapturing,
}

impl Display for DeviceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            DeviceError::NoAdapter => write!(f, "no GPU adapters found"),
            DeviceError::AdapterOutOfRange { index, found } => {
                write!(f, "adapter {index} out of range ({found} found)")
            }
            DeviceError::Gpu(error) => write!(f, "gpu error: {error}"),
            DeviceError::UnsupportedDType { dtype } => {
                write!(f, "unsupported resident device dtype {dtype:?}")
            }
            DeviceError::UnsupportedCast { from, to } => {
                write!(f, "unsupported device cast {from:?} -> {to:?}")
            }
            DeviceError::DTypeMismatch { op, expected, got } => {
                write!(f, "{op} expected dtype {expected:?}, got {got:?}")
            }
            DeviceError::LengthMismatch { op, expected, got } => {
                write!(f, "{op} expected length {expected}, got {got}")
            }
            DeviceError::InvalidShape { op } => write!(f, "{op} received an invalid shape"),
            DeviceError::SizeOverflow { op } => write!(f, "{op} size overflow"),
            DeviceError::NoKernelForOp { op } => {
                write!(f, "no gpu kernel for this {op} variant")
            }
            DeviceError::UnsupportedBackend { backend } => {
                write!(f, "backend {backend:?} has no device api mapping")
            }
            DeviceError::CopyWorkerPanicked => write!(f, "peer copy worker panicked"),
            DeviceError::Released => write!(f, "gpu handle is being released"),
            DeviceError::Capture(fault) => write!(f, "region cannot be replayed: {fault}"),
            DeviceError::NotCapturing => write!(f, "this thread is not recording on the device"),
        }
    }
}

impl Error for DeviceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            DeviceError::Gpu(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GpuError> for DeviceError {
    fn from(error: GpuError) -> Self {
        DeviceError::Gpu(error)
    }
}

pub type DeviceResult<T> = result::Result<T, DeviceError>;

pub(crate) fn expect_len(op: &'static str, got: usize, expected: usize) -> DeviceResult<()> {
    if got == expected {
        Ok(())
    } else {
        Err(DeviceError::LengthMismatch { op, expected, got })
    }
}

pub(crate) fn expect_dtype(op: &'static str, got: DType, expected: DType) -> DeviceResult<()> {
    if got == expected {
        Ok(())
    } else {
        Err(DeviceError::DTypeMismatch { op, expected, got })
    }
}
