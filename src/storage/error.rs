use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::result::Result as StdResult;

use numina::NuminaError;

#[cfg(feature = "gpu")]
use crate::device::DeviceError;

#[derive(Debug)]
pub enum StorageError {
    Numina(NuminaError),
    #[cfg(feature = "gpu")]
    Device(DeviceError),
}

impl Display for StorageError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            StorageError::Numina(error) => write!(f, "array error: {error}"),
            #[cfg(feature = "gpu")]
            StorageError::Device(error) => write!(f, "device error: {error}"),
        }
    }
}

impl Error for StorageError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            StorageError::Numina(error) => Some(error),
            #[cfg(feature = "gpu")]
            StorageError::Device(error) => Some(error),
        }
    }
}

impl From<NuminaError> for StorageError {
    fn from(error: NuminaError) -> Self {
        StorageError::Numina(error)
    }
}

#[cfg(feature = "gpu")]
impl From<DeviceError> for StorageError {
    fn from(error: DeviceError) -> Self {
        StorageError::Device(error)
    }
}

pub type Result<T> = StdResult<T, StorageError>;
