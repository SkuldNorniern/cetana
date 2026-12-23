use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::io;
use std::path::PathBuf;

use cetana::checkpoint::CheckpointError;
use cetana::json::JsonParseError;
use cetana::nn::NnError;
use cetana::tensor::TensorError;
use cetana::trace::TraceError;

/// Errors from reading or running a Llama-family model.
#[derive(Debug)]
pub enum LlamaError {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    Json {
        path: PathBuf,
        source: JsonParseError,
    },
    Checkpoint(CheckpointError),
    Nn(NnError),
    Tensor(TensorError),
    Trace(TraceError),
    MissingField {
        field: &'static str,
    },
    BadField {
        field: &'static str,
    },
    UnsupportedModel {
        model_type: String,
    },
    UnsupportedActivation {
        name: String,
    },
    UnsupportedRopeScaling {
        kind: String,
    },
    MissingWeight {
        name: String,
    },
    UnexpectedWeight {
        name: String,
    },
    WeightShape {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    AdapterCount {
        expected: usize,
        got: usize,
    },
    EmptyPrompt,
}

impl Display for LlamaError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            LlamaError::Io { path, source } => write!(f, "{}: {source}", path.display()),
            LlamaError::Json { path, source } => write!(f, "{}: {source}", path.display()),
            LlamaError::Checkpoint(error) => write!(f, "checkpoint error: {error}"),
            LlamaError::Nn(error) => write!(f, "module error: {error}"),
            LlamaError::Tensor(error) => write!(f, "tensor error: {error}"),
            LlamaError::Trace(error) => write!(f, "trace error: {error}"),
            LlamaError::MissingField { field } => write!(f, "config has no {field}"),
            LlamaError::BadField { field } => write!(f, "config field {field} has a bad value"),
            LlamaError::UnsupportedModel { model_type } => {
                write!(f, "model type {model_type} is not a Llama-family decoder")
            }
            LlamaError::UnsupportedActivation { name } => {
                write!(f, "activation {name} is not supported")
            }
            LlamaError::UnsupportedRopeScaling { kind } => {
                write!(f, "rope scaling {kind} is not supported")
            }
            LlamaError::MissingWeight { name } => write!(f, "weights have no {name}"),
            LlamaError::UnexpectedWeight { name } => write!(f, "weight {name} is not used"),
            LlamaError::WeightShape {
                name,
                expected,
                got,
            } => write!(f, "weight {name} has shape {got:?}, expected {expected:?}"),
            LlamaError::AdapterCount { expected, got } => {
                write!(f, "{got} adapters given for a model with {expected}")
            }
            LlamaError::EmptyPrompt => write!(f, "prompt is empty"),
        }
    }
}

impl Error for LlamaError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            LlamaError::Io { source, .. } => Some(source),
            LlamaError::Json { source, .. } => Some(source),
            LlamaError::Checkpoint(error) => Some(error),
            LlamaError::Nn(error) => Some(error),
            LlamaError::Tensor(error) => Some(error),
            LlamaError::Trace(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CheckpointError> for LlamaError {
    fn from(error: CheckpointError) -> Self {
        LlamaError::Checkpoint(error)
    }
}

impl From<NnError> for LlamaError {
    fn from(error: NnError) -> Self {
        LlamaError::Nn(error)
    }
}

impl From<TensorError> for LlamaError {
    fn from(error: TensorError) -> Self {
        LlamaError::Tensor(error)
    }
}

impl From<TraceError> for LlamaError {
    fn from(error: TraceError) -> Self {
        LlamaError::Trace(error)
    }
}

/// Result alias for [`LlamaError`].
pub type LlamaResult<T> = Result<T, LlamaError>;
