use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::io::ErrorKind;
use std::result::Result as StdResult;

use numina::DType;

use crate::tensor::TensorError;

/// Step of a transport that an I/O failure happened in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoContext {
    Bind,
    Accept,
    Connect,
    Handshake,
    ReadFrame,
    WriteFrame,
    Configure,
    SharedMemory,
}

/// Part of a shared-memory segment that held a value no well-behaved peer writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShmField {
    Name,
    Magic,
    Layout,
    Size,
    Owner,
    Counter,
    Length,
}

/// Why a link stopped being usable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkFault {
    Timeout,
    PeerClosed,
    UnexpectedFrame,
    LengthMismatch,
    DTypeMismatch,
    ShapeMismatch,
    Malformed,
    Unauthenticated,
    Io,
}

/// Errors from collective operations.
#[derive(Debug)]
pub enum CollectiveError {
    Tensor(TensorError),
    Io {
        kind: ErrorKind,
        context: IoContext,
    },
    Timeout {
        peer: usize,
    },
    PeerClosed {
        peer: usize,
    },
    BadMagic {
        got: [u8; 4],
    },
    VersionMismatch {
        ours: u16,
        theirs: u16,
    },
    AuthFailed {
        peer: usize,
    },
    FrameAuthFailed {
        peer: usize,
    },
    FrameTooLarge {
        len: usize,
        cap: usize,
    },
    LengthMismatch {
        expected: usize,
        got: usize,
    },
    UnexpectedFrame {
        expected_kind: u8,
        got_kind: u8,
        expected_seq: u64,
        got_seq: u64,
    },
    UnknownFrameKind {
        kind: u8,
    },
    DTypeMismatch {
        expected: DType,
        got: DType,
    },
    UnsupportedDType {
        dtype: DType,
    },
    UnsupportedReduce {
        op: super::ReduceOp,
        dtype: DType,
    },
    ShapeMismatch {
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    RankOutOfRange {
        rank: usize,
        world_size: usize,
    },
    BadWorldSize {
        world_size: usize,
    },
    /// A point-to-point transfer named the calling rank as its peer.
    SelfTransfer {
        rank: usize,
    },
    /// The transport only carries ring collectives.
    PointToPointUnsupported,
    BadStreamCount {
        streams: usize,
        max: usize,
    },
    BadUdpPayload {
        payload: usize,
        min: usize,
        max: usize,
    },
    BadUdpWindow {
        window: usize,
        min: usize,
        max: usize,
    },
    BadShmLayout {
        slots: usize,
        slot_bytes: usize,
    },
    /// More than one data transport was asked for.
    TransportConflict,
    /// The peer runs on another machine, so shared memory cannot reach it.
    NotSameHost {
        peer: usize,
    },
    /// Shared memory is not available on this platform.
    ShmUnsupported,
    ShmCorrupt {
        field: ShmField,
    },
    StreamCountMismatch {
        ours: usize,
        theirs: usize,
    },
    BadPeerTable {
        peers: usize,
        world_size: usize,
    },
    DuplicateRank {
        rank: usize,
    },
    MissingEnv {
        name: &'static str,
    },
    BadEnv {
        name: &'static str,
    },
    GroupClosed,
    /// An earlier collective failed mid-flight, leaving the ring out of step; the group
    /// must be rebuilt.
    GroupBroken {
        cause: LinkFault,
    },
    WorkerPanicked,
}

impl CollectiveError {
    /// The fault this error leaves a link in, when it interrupted the transfer.
    pub(super) fn link_fault(&self) -> Option<LinkFault> {
        match self {
            Self::Timeout { .. } => Some(LinkFault::Timeout),
            Self::PeerClosed { .. } => Some(LinkFault::PeerClosed),
            Self::UnexpectedFrame { .. } => Some(LinkFault::UnexpectedFrame),
            Self::LengthMismatch { .. } => Some(LinkFault::LengthMismatch),
            Self::DTypeMismatch { .. } => Some(LinkFault::DTypeMismatch),
            Self::ShapeMismatch { .. } => Some(LinkFault::ShapeMismatch),
            Self::BadMagic { .. }
            | Self::FrameTooLarge { .. }
            | Self::UnknownFrameKind { .. }
            | Self::ShmCorrupt { .. } => Some(LinkFault::Malformed),
            Self::FrameAuthFailed { .. } => Some(LinkFault::Unauthenticated),
            Self::Io { .. } => Some(LinkFault::Io),
            _ => None,
        }
    }
}

impl Display for CollectiveError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Tensor(error) => write!(f, "tensor error: {error}"),
            Self::Io { kind, context } => write!(f, "i/o error {kind} during {context:?}"),
            Self::Timeout { peer } => write!(f, "timed out talking to rank {peer}"),
            Self::PeerClosed { peer } => write!(f, "rank {peer} closed the connection"),
            Self::BadMagic { got } => write!(f, "bad protocol magic {got:02x?}"),
            Self::VersionMismatch { ours, theirs } => {
                write!(f, "protocol version {ours} here, {theirs} on the peer")
            }
            Self::AuthFailed { peer } => write!(f, "join token rejected by rank {peer}"),
            Self::FrameAuthFailed { peer } => {
                write!(f, "frame from rank {peer} failed authentication")
            }
            Self::FrameTooLarge { len, cap } => {
                write!(f, "frame of {len} bytes exceeds the {cap} byte cap")
            }
            Self::LengthMismatch { expected, got } => {
                write!(f, "expected {expected} bytes, frame carries {got}")
            }
            Self::UnexpectedFrame {
                expected_kind,
                got_kind,
                expected_seq,
                got_seq,
            } => write!(
                f,
                "expected frame kind {expected_kind} seq {expected_seq}, got kind {got_kind} seq {got_seq}"
            ),
            Self::UnknownFrameKind { kind } => write!(f, "unknown frame kind {kind}"),
            Self::DTypeMismatch { expected, got } => {
                write!(f, "expected dtype {expected}, peer sent {got}")
            }
            Self::UnsupportedDType { dtype } => write!(f, "collectives do not carry {dtype}"),
            Self::UnsupportedReduce { op, dtype } => {
                write!(f, "{op:?} reduction is not defined for {dtype}")
            }
            Self::ShapeMismatch { expected, got } => {
                write!(f, "expected shape {expected:?}, got {got:?}")
            }
            Self::RankOutOfRange { rank, world_size } => {
                write!(f, "rank {rank} is outside world of {world_size}")
            }
            Self::BadWorldSize { world_size } => write!(f, "invalid world size {world_size}"),
            Self::SelfTransfer { rank } => write!(f, "rank {rank} cannot transfer to itself"),
            Self::PointToPointUnsupported => {
                write!(f, "this transport has no point-to-point transfers")
            }
            Self::BadStreamCount { streams, max } => {
                write!(
                    f,
                    "{streams} streams per link requested, 1 to {max} allowed"
                )
            }
            Self::BadUdpPayload { payload, min, max } => {
                write!(f, "udp payload of {payload} bytes, {min} to {max} allowed")
            }
            Self::BadUdpWindow { window, min, max } => {
                write!(
                    f,
                    "udp window of {window} datagrams, {min} to {max} allowed"
                )
            }
            Self::BadShmLayout { slots, slot_bytes } => write!(
                f,
                "shared memory ring of {slots} slots of {slot_bytes} bytes; 2 to 64 slots of 4 KiB to 64 MiB in whole pages allowed"
            ),
            Self::TransportConflict => write!(f, "udp and shared memory both requested"),
            Self::NotSameHost { peer } => {
                write!(
                    f,
                    "rank {peer} is on another host; shared memory needs one machine"
                )
            }
            Self::ShmUnsupported => write!(f, "shared memory is not supported on this platform"),
            Self::ShmCorrupt { field } => {
                write!(f, "shared memory segment holds a bad {field:?}")
            }
            Self::StreamCountMismatch { ours, theirs } => {
                write!(f, "{ours} streams per link here, {theirs} on the peer")
            }
            Self::BadPeerTable { peers, world_size } => {
                write!(
                    f,
                    "peer table has {peers} entries for world of {world_size}"
                )
            }
            Self::DuplicateRank { rank } => write!(f, "rank {rank} joined twice"),
            Self::MissingEnv { name } => write!(f, "environment variable {name} is not set"),
            Self::BadEnv { name } => write!(f, "environment variable {name} is malformed"),
            Self::GroupClosed => write!(f, "process group worker is gone"),
            Self::GroupBroken { cause } => {
                write!(f, "process group is broken by an earlier {cause:?} fault")
            }
            Self::WorkerPanicked => write!(f, "collective worker panicked"),
        }
    }
}

impl Error for CollectiveError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Tensor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for CollectiveError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<numina::NuminaError> for CollectiveError {
    fn from(error: numina::NuminaError) -> Self {
        Self::Tensor(error.into())
    }
}

/// Result alias for [`CollectiveError`].
pub type CollectiveResult<T> = StdResult<T, CollectiveError>;
