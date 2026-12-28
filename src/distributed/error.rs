use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::io::ErrorKind;
use std::result::Result as StdResult;

use numina::DType;

use crate::checkpoint::CheckpointError;
#[cfg(feature = "gpu")]
use crate::device::DeviceError;
use crate::nn::NnError;
use crate::optim::OptimError;
use crate::tensor::TensorError;
use crate::trace::{ReduceOp, TraceError};
use crate::tree::TreeError;

/// Step of a transport that an I/O failure happened in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum IoContext {
    Bind,
    Accept,
    Connect,
    Handshake,
    ReadFrame,
    WriteFrame,
    Configure,
}

/// Why a connection was refused while joining.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HandshakeFault {
    BadMagic,
    Version,
    AuthFailed,
    /// The peer's settings differ from ours: process count, streams or sealing.
    Mismatch,
    BadTable,
    DuplicateRank,
}

/// Why a frame was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FrameFault {
    AuthFailed,
    TooLarge,
    /// The frame belongs to another collective, lane or position in the stream: the ranks
    /// are out of step.
    TagMismatch,
    Malformed,
}

/// Why a group stopped being usable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LinkFault {
    Timeout,
    PeerClosed,
    Frame(FrameFault),
    Io,
}

/// A [`Config`](super::Config) field, or group argument, outside what is allowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigField {
    Processes,
    Rank,
    Streams,
    Devices,
    Mesh,
    Counts,
    Experts,
}

/// What is wrong with a launcher environment variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnvFault {
    Missing,
    Malformed,
}

/// Why a transfer, a collective or the setup of a group failed.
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
    /// An earlier collective failed mid-flight and left the ranks out of step; the group
    /// must be rebuilt.
    GroupBroken {
        cause: LinkFault,
    },
    /// The group's worker is gone.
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
    /// A point-to-point transfer named the calling rank as its peer.
    SelfTransfer {
        rank: usize,
    },
    /// A rank needed a connection to more remote peers than it may hold.
    TooManyPeers {
        cap: usize,
    },
    BadConfig {
        field: ConfigField,
    },
}

impl CollectiveFault {
    /// The fault this leaves a group in, when it interrupted a transfer.
    pub(super) fn link_fault(&self) -> Option<LinkFault> {
        match self {
            Self::Timeout { .. } => Some(LinkFault::Timeout),
            Self::PeerClosed { .. } => Some(LinkFault::PeerClosed),
            Self::Frame { fault, .. } => Some(LinkFault::Frame(*fault)),
            Self::Io { .. } => Some(LinkFault::Io),
            _ => None,
        }
    }
}

impl Display for CollectiveFault {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Io {
                kind,
                context,
                peer: Some(peer),
            } => write!(f, "i/o error {kind} during {context:?} with rank {peer}"),
            Self::Io { kind, context, .. } => write!(f, "i/o error {kind} during {context:?}"),
            Self::Timeout { peer } => write!(f, "timed out waiting for rank {peer}"),
            Self::PeerClosed { peer } => write!(f, "rank {peer} closed the connection"),
            Self::Handshake {
                peer: Some(peer),
                fault,
            } => write!(f, "handshake with rank {peer} failed: {fault:?}"),
            Self::Handshake { fault, .. } => write!(f, "handshake failed: {fault:?}"),
            Self::Frame { peer, fault } => write!(f, "frame from rank {peer} refused: {fault:?}"),
            Self::GroupBroken { cause } => {
                write!(f, "group is broken by an earlier {cause:?} fault")
            }
            Self::GroupClosed => write!(f, "group worker is gone"),
            Self::UnsupportedDType { dtype } => write!(f, "collectives do not carry {dtype}"),
            Self::UnsupportedReduce { op, dtype } => {
                write!(f, "{op:?} reduction is not defined for {dtype}")
            }
            Self::ShapeMismatch { expected, got } => {
                write!(f, "expected shape {expected:?}, got {got:?}")
            }
            Self::RankOutOfRange { rank, size } => {
                write!(f, "rank {rank} is outside a group of {size}")
            }
            Self::SelfTransfer { rank } => write!(f, "rank {rank} cannot transfer to itself"),
            Self::TooManyPeers { cap } => {
                write!(
                    f,
                    "a rank may hold connections to at most {cap} remote peers"
                )
            }
            Self::BadConfig { field } => write!(f, "invalid {field:?}"),
        }
    }
}

impl Error for CollectiveFault {}

pub(super) type FaultResult<T> = StdResult<T, CollectiveFault>;

/// What a collective run on a group's worker fails with: a fault of the transfer, or of the
/// tensors moved to and from the host around it.
#[derive(Debug)]
pub(crate) enum CollectiveError {
    Tensor(TensorError),
    Fault(CollectiveFault),
}

impl CollectiveError {
    pub(super) fn link_fault(&self) -> Option<LinkFault> {
        match self {
            Self::Fault(fault) => fault.link_fault(),
            Self::Tensor(_) => None,
        }
    }

    /// This error as raised by the collective step `op` of a trace.
    pub(crate) fn in_trace(self, op: &'static str) -> TraceError {
        match self {
            Self::Tensor(error) => TraceError::Tensor(error),
            Self::Fault(fault) => TraceError::Collective { op, fault },
        }
    }
}

impl From<TensorError> for CollectiveError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

#[cfg(feature = "gpu")]
impl From<DeviceError> for CollectiveError {
    fn from(error: DeviceError) -> Self {
        Self::Tensor(error.into())
    }
}

impl From<numina::NuminaError> for CollectiveError {
    fn from(error: numina::NuminaError) -> Self {
        Self::Tensor(error.into())
    }
}

impl From<CollectiveFault> for CollectiveError {
    fn from(fault: CollectiveFault) -> Self {
        Self::Fault(fault)
    }
}

pub(super) type CollectiveResult<T> = StdResult<T, CollectiveError>;

/// Errors from groups, collectives and the parallel strategies built on them.
#[derive(Debug)]
#[non_exhaustive]
pub enum DistributedError {
    Tensor(TensorError),
    Trace(TraceError),
    Tree(TreeError),
    Optim(OptimError),
    Nn(NnError),
    Checkpoint(CheckpointError),
    Collective(CollectiveFault),
    Env {
        name: &'static str,
        fault: EnvFault,
    },
    NoMicrobatches,
    /// The last pipeline stage returned something other than one value.
    LossNotScalar {
        dims: Vec<usize>,
    },
}

impl Display for DistributedError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
            Self::Trace(error) => write!(f, "trace error: {error}"),
            Self::Tree(error) => write!(f, "tree error: {error}"),
            Self::Optim(error) => write!(f, "optimizer error: {error}"),
            Self::Nn(error) => write!(f, "module error: {error}"),
            Self::Checkpoint(error) => write!(f, "checkpoint error: {error}"),
            Self::Collective(fault) => fault.fmt(f),
            Self::Env { name, fault } => write!(f, "environment variable {name}: {fault:?}"),
            Self::NoMicrobatches => write!(f, "a pipeline step needs at least one microbatch"),
            Self::LossNotScalar { dims } => {
                write!(
                    f,
                    "the last stage returned shape {dims:?}, not a scalar loss"
                )
            }
        }
    }
}

impl Error for DistributedError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Tensor(error) => Some(error),
            Self::Trace(error) => Some(error),
            Self::Tree(error) => Some(error),
            Self::Optim(error) => Some(error),
            Self::Nn(error) => Some(error),
            Self::Checkpoint(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CollectiveFault> for DistributedError {
    fn from(fault: CollectiveFault) -> Self {
        Self::Collective(fault)
    }
}

impl From<CollectiveError> for DistributedError {
    fn from(error: CollectiveError) -> Self {
        match error {
            CollectiveError::Tensor(error) => Self::Tensor(error),
            CollectiveError::Fault(fault) => Self::Collective(fault),
        }
    }
}

impl From<TensorError> for DistributedError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

#[cfg(feature = "gpu")]
impl From<DeviceError> for DistributedError {
    fn from(error: DeviceError) -> Self {
        Self::Tensor(error.into())
    }
}

impl From<numina::NuminaError> for DistributedError {
    fn from(error: numina::NuminaError) -> Self {
        Self::Tensor(error.into())
    }
}

impl From<TraceError> for DistributedError {
    fn from(error: TraceError) -> Self {
        match error {
            TraceError::Tensor(error) => Self::Tensor(error),
            TraceError::Tree(error) => Self::Tree(error),
            TraceError::Collective { fault, .. } => Self::Collective(fault),
            error => Self::Trace(error),
        }
    }
}

impl From<TreeError> for DistributedError {
    fn from(error: TreeError) -> Self {
        Self::Tree(error)
    }
}

impl From<OptimError> for DistributedError {
    fn from(error: OptimError) -> Self {
        match error {
            OptimError::Trace(error) => error.into(),
            error => Self::Optim(error),
        }
    }
}

impl From<NnError> for DistributedError {
    fn from(error: NnError) -> Self {
        match error {
            NnError::Trace(error) => error.into(),
            error => Self::Nn(error),
        }
    }
}

impl From<CheckpointError> for DistributedError {
    fn from(error: CheckpointError) -> Self {
        Self::Checkpoint(error)
    }
}

/// Result alias for [`DistributedError`].
pub type DistributedResult<T> = StdResult<T, DistributedError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collective_fault_survives_trace() {
        let traced = CollectiveError::Fault(CollectiveFault::Frame {
            peer: 2,
            fault: FrameFault::TagMismatch,
        })
        .in_trace("all_reduce");
        assert!(matches!(
            traced,
            TraceError::Collective {
                op: "all_reduce",
                fault: CollectiveFault::Frame { peer: 2, .. }
            }
        ));
        assert!(matches!(
            DistributedError::from(traced),
            DistributedError::Collective(CollectiveFault::Frame {
                peer: 2,
                fault: FrameFault::TagMismatch
            })
        ));
    }
}
