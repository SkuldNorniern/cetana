use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use numina::{DType, Location, NuminaError};

#[cfg(feature = "gpu")]
use crate::device::DeviceError;

/// Errors from [`Tensor`](super::Tensor) operations.
#[derive(Debug)]
#[non_exhaustive]
pub enum TensorError {
    Numina(NuminaError),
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
    NonDeterministic {
        op: &'static str,
    },
    InvalidPad {
        axis: usize,
        extent: usize,
        before: usize,
        after: usize,
    },
    Einsum(EinsumError),
    /// A linear-algebra operand whose last two dimensions are not one square matrix.
    NotSquare {
        op: &'static str,
        dims: Vec<usize>,
    },
    /// A matrix side above what the device kernel of `op` holds.
    MatrixTooLarge {
        op: &'static str,
        n: usize,
        max: usize,
    },
    /// Sequence offsets that do not run from zero, never decreasing, to the token count.
    SeqLens {
        index: usize,
        value: i64,
        tokens: usize,
    },
}

/// What is wrong with an einsum equation or its operands.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EinsumError {
    /// The equation is not `labels,labels->labels` over ASCII letters.
    Syntax,
    OperandCount {
        expected: usize,
        got: usize,
    },
    RankMismatch {
        operand: usize,
        labels: usize,
        rank: usize,
    },
    /// A label repeats inside one operand or in the output.
    RepeatedLabel(char),
    /// An output label that no operand carries.
    UnknownLabel(char),
    ExtentMismatch {
        label: char,
        first: usize,
        other: usize,
    },
}

impl Display for EinsumError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            EinsumError::Syntax => write!(f, "equation is not letters, commas and one arrow"),
            EinsumError::OperandCount { expected, got } => {
                write!(f, "equation names {expected} operands, got {got}")
            }
            EinsumError::RankMismatch {
                operand,
                labels,
                rank,
            } => write!(f, "operand {operand} has rank {rank} but {labels} labels"),
            EinsumError::RepeatedLabel(label) => write!(f, "label {label} repeats"),
            EinsumError::UnknownLabel(label) => {
                write!(f, "output label {label} is on no operand")
            }
            EinsumError::ExtentMismatch {
                label,
                first,
                other,
            } => write!(f, "label {label} spans {first} and {other}"),
        }
    }
}

impl Display for TensorError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            TensorError::Numina(error) => write!(f, "array error: {error}"),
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
            TensorError::NonDeterministic { op } => {
                write!(f, "{op} has no deterministic path")
            }
            TensorError::InvalidPad {
                axis,
                extent,
                before,
                after,
            } => write!(
                f,
                "cannot pad axis {axis} of extent {extent} by {before} and {after}"
            ),
            TensorError::Einsum(error) => write!(f, "einsum: {error}"),
            TensorError::NotSquare { op, dims } => {
                write!(
                    f,
                    "{op} needs square matrices in the last two axes, got {dims:?}"
                )
            }
            TensorError::MatrixTooLarge { op, n, max } => {
                write!(
                    f,
                    "{op} on a device takes matrices up to {max} wide, got {n}"
                )
            }
            TensorError::SeqLens {
                index,
                value,
                tokens,
            } => write!(
                f,
                "cu_seqlens[{index}] = {value} does not run from 0 up to {tokens} tokens"
            ),
        }
    }
}

impl Error for TensorError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            TensorError::Numina(error) => Some(error),
            #[cfg(feature = "gpu")]
            TensorError::Device(error) => Some(error),
            _ => None,
        }
    }
}

impl From<EinsumError> for TensorError {
    fn from(error: EinsumError) -> Self {
        TensorError::Einsum(error)
    }
}

impl From<NuminaError> for TensorError {
    fn from(error: NuminaError) -> Self {
        TensorError::Numina(error)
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
