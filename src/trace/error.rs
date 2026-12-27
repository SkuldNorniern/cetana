use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::io::ErrorKind;

use numina::DType;

use super::ReduceOp;
#[cfg(feature = "gpu")]
use crate::device::DeviceError;
use crate::distributed::{
    ConfigField, DistributedError, EnvFault, FrameFault, HandshakeFault, IoContext, LinkFault,
};
use crate::tensor::TensorError;
use crate::tree::TreeError;

/// Where an anomaly was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnomalyPhase {
    Forward,
    Backward,
}

/// What a non-finite value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NonFinite {
    Nan,
    Inf,
}

/// Why a collective run as a step of a trace failed: the cases of [`DistributedError`]
/// that are not another module's error, which a `TraceError` converts back into.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CollectiveFault {
    Io {
        kind: ErrorKind,
        context: IoContext,
        peer: Option<usize>,
    },
    Timeout {
        peer: usize,
    },
    PeerClosed {
        peer: usize,
    },
    Handshake {
        peer: Option<usize>,
        fault: HandshakeFault,
    },
    Frame {
        peer: usize,
        fault: FrameFault,
    },
    GroupBroken {
        cause: LinkFault,
    },
    GroupClosed,
    UnsupportedDType {
        dtype: DType,
    },
    UnsupportedReduce {
        op: ReduceOp,
        dtype: DType,
    },
    ShapeMismatch {
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    RankOutOfRange {
        rank: usize,
        size: usize,
    },
    SelfTransfer {
        rank: usize,
    },
    TooManyPeers {
        cap: usize,
    },
    BadConfig {
        field: ConfigField,
    },
    Env {
        name: &'static str,
        fault: EnvFault,
    },
    NoMicrobatches,
    LossNotScalar {
        dims: Vec<usize>,
    },
    /// The step around the collective failed with a module or optimizer error, which a
    /// trace cannot carry. Cetana's own collectives never raise it.
    Caller,
}

impl Display for CollectiveFault {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match DistributedError::from_fault(self.clone()) {
            Some(error) => error.fmt(f),
            None => write!(f, "the surrounding step failed"),
        }
    }
}

/// Errors from tracing, transforming or running a [`Graph`](super::Graph).
#[derive(Debug)]
#[non_exhaustive]
pub enum TraceError {
    Tensor(TensorError),
    Tree(TreeError),
    /// The collective `op` recorded in the trace failed.
    Collective {
        op: &'static str,
        fault: CollectiveFault,
    },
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
    /// A loop body changed the shape or dtype of carry value `index`.
    CarryMismatch {
        index: usize,
        expected_dims: Vec<usize>,
        expected_dtype: DType,
        got_dims: Vec<usize>,
        got_dtype: DType,
    },
    /// Output `index` of the two branches of a conditional differ in shape or dtype.
    BranchMismatch {
        index: usize,
        on_true: Vec<usize>,
        on_false: Vec<usize>,
    },
    NothingToScan,
    ScanLength {
        expected: usize,
        got: usize,
    },
    /// A predicate must be one bool element.
    NotPredicate {
        dims: Vec<usize>,
        dtype: DType,
    },
    /// Gradient `index` from a custom rule does not match its input.
    RuleGradient {
        index: usize,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    /// Found by [`detect_anomaly_guard`](super::detect_anomaly_guard).
    NonFiniteValue {
        op: &'static str,
        phase: AnomalyPhase,
        kind: NonFinite,
    },
}

impl Display for TraceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            TraceError::Tensor(error) => write!(f, "tensor error: {error}"),
            TraceError::Tree(error) => write!(f, "tree error: {error}"),
            TraceError::Collective { op, fault } => write!(f, "{op} failed: {fault}"),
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
            TraceError::CarryMismatch {
                index,
                expected_dims,
                expected_dtype,
                got_dims,
                got_dtype,
            } => write!(
                f,
                "loop carry {index} entered as {expected_dtype:?}{expected_dims:?} and left as {got_dtype:?}{got_dims:?}"
            ),
            TraceError::BranchMismatch {
                index,
                on_true,
                on_false,
            } => write!(
                f,
                "branch output {index} is {on_true:?} when true and {on_false:?} when false"
            ),
            TraceError::NothingToScan => write!(f, "scan needs at least one scanned input"),
            TraceError::ScanLength { expected, got } => {
                write!(f, "scanned input of length {got} differs from {expected}")
            }
            TraceError::NotPredicate { dims, dtype } => {
                write!(f, "predicate must be one bool, got {dtype:?}{dims:?}")
            }
            TraceError::RuleGradient {
                index,
                expected,
                got,
            } => write!(
                f,
                "custom rule gradient {index} has shape {got:?}, its input {expected:?}"
            ),
            TraceError::NonFiniteValue { op, phase, kind } => {
                let phase = match phase {
                    AnomalyPhase::Forward => "forward",
                    AnomalyPhase::Backward => "backward",
                };
                let kind = match kind {
                    NonFinite::Nan => "NaN",
                    NonFinite::Inf => "infinity",
                };
                write!(f, "{phase} of {op} produced {kind}")
            }
        }
    }
}

impl Error for TraceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            TraceError::Tensor(error) => Some(error),
            TraceError::Tree(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for TraceError {
    fn from(error: TensorError) -> Self {
        TraceError::Tensor(error)
    }
}

#[cfg(feature = "gpu")]
impl From<DeviceError> for TraceError {
    fn from(error: DeviceError) -> Self {
        TraceError::Tensor(error.into())
    }
}

impl From<TreeError> for TraceError {
    fn from(error: TreeError) -> Self {
        TraceError::Tree(error)
    }
}

impl From<numina::NuminaError> for TraceError {
    fn from(error: numina::NuminaError) -> Self {
        TraceError::Tensor(error.into())
    }
}

/// Result alias for [`TraceError`].
pub type TraceResult<T> = Result<T, TraceError>;
