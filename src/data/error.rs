use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::io;
use std::path::PathBuf;
use std::result::Result as StdResult;

use numina::{DType, NuminaError};

#[cfg(feature = "gpu")]
use crate::device::DeviceError;
use crate::tensor::TensorError;

#[derive(Debug)]
#[non_exhaustive]
pub enum DataError {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    Numina(NuminaError),
    Tensor(TensorError),
    #[cfg(feature = "gpu")]
    Device(DeviceError),
    IndexOutOfRange {
        index: usize,
        len: usize,
    },
    EmptyDataset,
    ZeroBatchSize,
    ZeroBlock,
    BadShard {
        rank: usize,
        world: usize,
    },
    FileSize {
        path: PathBuf,
        len: usize,
        width: usize,
    },
    TokenOutOfRange {
        index: usize,
        value: u64,
        limit: u64,
    },
    TooFewTokens {
        tokens: usize,
        needed: usize,
    },
    SplitOutOfRange {
        at: usize,
        len: usize,
    },
    FieldBytes {
        dtype: DType,
        shape: Vec<usize>,
        got: usize,
    },
    FieldMismatch {
        field: usize,
        dtype: DType,
        shape: Vec<usize>,
        other_dtype: DType,
        other_shape: Vec<usize>,
    },
    FieldCount {
        expected: usize,
        got: usize,
    },
    ScalarField {
        field: usize,
    },
    LeadingDim {
        field: usize,
        rows: usize,
        expected: usize,
    },
    WorkerPanicked,
}

impl Display for DataError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Numina(e) => write!(f, "{e}"),
            Self::Tensor(e) => write!(f, "{e}"),
            #[cfg(feature = "gpu")]
            Self::Device(e) => write!(f, "{e}"),
            Self::IndexOutOfRange { index, len } => {
                write!(f, "sample {index} out of range for dataset of {len}")
            }
            Self::EmptyDataset => write!(f, "dataset has no samples"),
            Self::ZeroBatchSize => write!(f, "batch size must be at least 1"),
            Self::ZeroBlock => write!(f, "block size must be at least 1"),
            Self::BadShard { rank, world } => {
                write!(f, "rank {rank} is not a valid shard of world size {world}")
            }
            Self::FileSize { path, len, width } => write!(
                f,
                "{}: {len} bytes is not a multiple of the {width}-byte token width",
                path.display()
            ),
            Self::TokenOutOfRange {
                index,
                value,
                limit,
            } => write!(f, "token {index} is {value}, at or above the limit {limit}"),
            Self::TooFewTokens { tokens, needed } => {
                write!(f, "{tokens} tokens, at least {needed} needed")
            }
            Self::SplitOutOfRange { at, len } => {
                write!(f, "split at {at} outside a buffer of {len} tokens")
            }
            Self::FieldBytes { dtype, shape, got } => {
                write!(
                    f,
                    "{got} bytes do not fill a {dtype:?} field of shape {shape:?}"
                )
            }
            Self::FieldMismatch {
                field,
                dtype,
                shape,
                other_dtype,
                other_shape,
            } => write!(
                f,
                "field {field} is {dtype:?} {shape:?} in one sample and {other_dtype:?} {other_shape:?} in another"
            ),
            Self::FieldCount { expected, got } => {
                write!(f, "expected {expected} fields, got {got}")
            }
            Self::ScalarField { field } => write!(f, "field {field} is a scalar and has no rows"),
            Self::LeadingDim {
                field,
                rows,
                expected,
            } => write!(
                f,
                "field {field} has {rows} rows, the first field has {expected}"
            ),
            Self::WorkerPanicked => write!(f, "a data loader worker panicked"),
        }
    }
}

impl Error for DataError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Numina(e) => Some(e),
            Self::Tensor(e) => Some(e),
            #[cfg(feature = "gpu")]
            Self::Device(e) => Some(e),
            _ => None,
        }
    }
}

impl From<NuminaError> for DataError {
    fn from(error: NuminaError) -> Self {
        Self::Numina(error)
    }
}

#[cfg(feature = "gpu")]
impl From<DeviceError> for DataError {
    fn from(error: DeviceError) -> Self {
        Self::Device(error)
    }
}

impl From<TensorError> for DataError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

pub type DataResult<T> = StdResult<T, DataError>;
