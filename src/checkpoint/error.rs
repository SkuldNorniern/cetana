use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::io;
use std::path::PathBuf;

use numina::DType;

use super::json::JsonParseError;
#[cfg(feature = "gpu")]
use crate::device::DeviceError;
use crate::nn::NnError;
use crate::optim::OptimError;
use crate::tensor::TensorError;
use crate::trace::TraceError;
use crate::tree::TreeError;

/// Which part of a tensor entry has the wrong JSON shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Field {
    Header,
    Metadata,
    Entry,
    DType,
    Shape,
    DataOffsets,
}

/// Errors from reading or writing a checkpoint.
#[derive(Debug)]
#[non_exhaustive]
pub enum CheckpointError {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    Tensor(TensorError),
    Trace(TraceError),
    Module(NnError),
    Optim(OptimError),
    Tree(TreeError),
    MissingMetadata {
        key: &'static str,
    },
    BadMetadata {
        key: &'static str,
    },
    FileTooShort {
        len: usize,
    },
    HeaderTooLarge {
        header_len: u64,
        limit: u64,
    },
    HeaderTruncated {
        header_len: u64,
        file_len: usize,
    },
    HeaderNotUtf8,
    Json(JsonParseError),
    BadField {
        name: Option<String>,
        field: Field,
    },
    DuplicateKey {
        name: String,
    },
    UnknownDType {
        name: String,
        dtype: String,
    },
    UnsupportedDType {
        name: String,
        dtype: DType,
    },
    ReservedName,
    ShapeOverflow {
        name: String,
    },
    SizeMismatch {
        name: String,
        expected: usize,
        got: usize,
    },
    OffsetsReversed {
        name: String,
        begin: usize,
        end: usize,
    },
    OutOfRange {
        name: String,
        end: usize,
        data_len: usize,
    },
    Overlap {
        name: String,
    },
    Hole {
        at: usize,
        next: usize,
    },
    MissingTensor {
        name: String,
    },
    UnexpectedTensor {
        name: String,
    },
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    DTypeMismatch {
        name: String,
        expected: DType,
        got: DType,
    },
}

impl Display for CheckpointError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            CheckpointError::Io { path, source } => write!(f, "{}: {source}", path.display()),
            CheckpointError::Tensor(error) => write!(f, "tensor error: {error}"),
            CheckpointError::Module(error) => write!(f, "module error: {error}"),
            CheckpointError::Tree(error) => write!(f, "tree error: {error}"),
            CheckpointError::Trace(error) => write!(f, "trace error: {error}"),
            CheckpointError::Optim(error) => write!(f, "optimizer error: {error}"),
            CheckpointError::MissingMetadata { key } => write!(f, "missing metadata {key}"),
            CheckpointError::BadMetadata { key } => write!(f, "metadata {key} is not valid"),
            CheckpointError::FileTooShort { len } => {
                write!(f, "file of {len} bytes has no header length")
            }
            CheckpointError::HeaderTooLarge { header_len, limit } => {
                write!(f, "header of {header_len} bytes exceeds limit {limit}")
            }
            CheckpointError::HeaderTruncated {
                header_len,
                file_len,
            } => write!(
                f,
                "header of {header_len} bytes does not fit in file of {file_len} bytes"
            ),
            CheckpointError::HeaderNotUtf8 => write!(f, "header is not valid UTF-8"),
            CheckpointError::Json(error) => write!(f, "header {error}"),
            CheckpointError::BadField { name, field } => match name {
                Some(name) => write!(f, "{name}: bad {field:?}"),
                None => write!(f, "bad {field:?}"),
            },
            CheckpointError::DuplicateKey { name } => write!(f, "duplicate key {name}"),
            CheckpointError::UnknownDType { name, dtype } => {
                write!(f, "{name}: unknown dtype {dtype}")
            }
            CheckpointError::UnsupportedDType { name, dtype } => {
                write!(f, "{name}: dtype {dtype:?} has no checkpoint encoding")
            }
            CheckpointError::ReservedName => write!(f, "__metadata__ is not a tensor name"),
            CheckpointError::ShapeOverflow { name } => write!(f, "{name}: shape overflows"),
            CheckpointError::SizeMismatch {
                name,
                expected,
                got,
            } => write!(f, "{name}: shape needs {expected} bytes, entry has {got}"),
            CheckpointError::OffsetsReversed { name, begin, end } => {
                write!(f, "{name}: offsets {begin}..{end} run backwards")
            }
            CheckpointError::OutOfRange {
                name,
                end,
                data_len,
            } => write!(f, "{name}: offset {end} past data of {data_len} bytes"),
            CheckpointError::Overlap { name } => write!(f, "{name}: overlaps another tensor"),
            CheckpointError::Hole { at, next } => {
                write!(f, "bytes {at}..{next} belong to no tensor")
            }
            CheckpointError::MissingTensor { name } => write!(f, "missing tensor {name}"),
            CheckpointError::UnexpectedTensor { name } => write!(f, "unexpected tensor {name}"),
            CheckpointError::ShapeMismatch {
                name,
                expected,
                got,
            } => write!(f, "{name}: expected shape {expected:?}, got {got:?}"),
            CheckpointError::DTypeMismatch {
                name,
                expected,
                got,
            } => write!(f, "{name}: expected {expected:?}, got {got:?}"),
        }
    }
}

impl Error for CheckpointError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            CheckpointError::Io { source, .. } => Some(source),
            CheckpointError::Tensor(error) => Some(error),
            CheckpointError::Module(error) => Some(error),
            CheckpointError::Tree(error) => Some(error),
            CheckpointError::Optim(error) => Some(error),
            CheckpointError::Trace(error) => Some(error),
            CheckpointError::Json(error) => Some(error),
            _ => None,
        }
    }
}

impl From<numina::NuminaError> for CheckpointError {
    fn from(error: numina::NuminaError) -> Self {
        CheckpointError::Tensor(error.into())
    }
}

impl From<TensorError> for CheckpointError {
    fn from(error: TensorError) -> Self {
        CheckpointError::Tensor(error)
    }
}

#[cfg(feature = "gpu")]
impl From<DeviceError> for CheckpointError {
    fn from(error: DeviceError) -> Self {
        CheckpointError::Tensor(error.into())
    }
}

impl From<TraceError> for CheckpointError {
    fn from(error: TraceError) -> Self {
        match error {
            TraceError::Tensor(error) => CheckpointError::Tensor(error),
            TraceError::Tree(error) => CheckpointError::Tree(error),
            error => CheckpointError::Trace(error),
        }
    }
}

impl From<OptimError> for CheckpointError {
    fn from(error: OptimError) -> Self {
        CheckpointError::Optim(error)
    }
}

impl From<TreeError> for CheckpointError {
    fn from(error: TreeError) -> Self {
        CheckpointError::Tree(error)
    }
}

impl From<NnError> for CheckpointError {
    fn from(error: NnError) -> Self {
        CheckpointError::Module(error)
    }
}

/// Result alias for [`CheckpointError`].
pub type CheckpointResult<T> = Result<T, CheckpointError>;
