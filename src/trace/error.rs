use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use numina::DType;

use crate::autodiff::AutodiffError;
use crate::tensor::TensorError;

/// Errors from tracing, transforming or running a [`Graph`](super::Graph).
#[derive(Debug)]
pub enum TraceError {
    Tensor(TensorError),
    Autodiff(AutodiffError),
    Arity {
        expected: usize,
        got: usize,
    },
    InputMismatch {
        index: usize,
        expected_dims: Vec<usize>,
        expected_dtype: DType,
        got_dims: Vec<usize>,
        got_dtype: DType,
    },
    NestedTrace,
    ArgNumOutOfRange {
        argnum: usize,
        inputs: usize,
    },
    NotScalar {
        dims: Vec<usize>,
    },
    NotFloat {
        argnum: usize,
        dtype: DType,
    },
    AxisOutOfRange {
        axis: usize,
        rank: usize,
    },
    NoBatchedInput,
    BatchSize {
        expected: usize,
        got: usize,
    },
    OutputAxes {
        expected: usize,
        got: usize,
    },
}

impl Display for TraceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            TraceError::Tensor(error) => write!(f, "tensor error: {error}"),
            TraceError::Autodiff(error) => write!(f, "autodiff error: {error}"),
            TraceError::Arity { expected, got } => {
                write!(f, "expected {expected} inputs, got {got}")
            }
            TraceError::InputMismatch {
                index,
                expected_dims,
                expected_dtype,
                got_dims,
                got_dtype,
            } => write!(
                f,
                "input {index} was traced as {expected_dtype:?}{expected_dims:?}, got {got_dtype:?}{got_dims:?}"
            ),
            TraceError::NestedTrace => write!(f, "trace started inside another trace"),
            TraceError::ArgNumOutOfRange { argnum, inputs } => {
                write!(f, "argnum {argnum} is outside {inputs} inputs")
            }
            TraceError::NotScalar { dims } => {
                write!(f, "gradient needs a one-element output, got shape {dims:?}")
            }
            TraceError::NotFloat { argnum, dtype } => {
                write!(f, "input {argnum} is {dtype:?}, which has no gradient")
            }
            TraceError::AxisOutOfRange { axis, rank } => {
                write!(f, "axis {axis} is outside rank {rank}")
            }
            TraceError::NoBatchedInput => write!(f, "vmap needs at least one batched input"),
            TraceError::BatchSize { expected, got } => {
                write!(f, "batch size {got} differs from {expected}")
            }
            TraceError::OutputAxes { expected, got } => {
                write!(f, "expected {expected} output axes, got {got}")
            }
        }
    }
}

impl Error for TraceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            TraceError::Tensor(error) => Some(error),
            TraceError::Autodiff(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for TraceError {
    fn from(error: TensorError) -> Self {
        TraceError::Tensor(error)
    }
}

impl From<AutodiffError> for TraceError {
    fn from(error: AutodiffError) -> Self {
        TraceError::Autodiff(error)
    }
}

impl From<numina::NuminaError> for TraceError {
    fn from(error: numina::NuminaError) -> Self {
        TraceError::Tensor(error.into())
    }
}

/// Result alias for [`TraceError`].
pub type TraceResult<T> = Result<T, TraceError>;
