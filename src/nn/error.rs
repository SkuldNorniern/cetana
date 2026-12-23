use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use numina::DType;

use crate::autodiff::AutodiffError;
use crate::collective::CollectiveError;
use crate::distributed::DistributedError;
use crate::tensor::TensorError;
use crate::trace::TraceError;
use crate::tree::TreeError;

/// Errors from building or running a [`Module`](super::Module).
#[derive(Debug)]
pub enum NnError {
    Autodiff(AutodiffError),
    Tensor(TensorError),
    Trace(TraceError),
    Collective(CollectiveError),
    Distributed(Box<DistributedError>),
    MissingParameter {
        name: String,
    },
    UnexpectedParameter {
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
    HeadsDoNotDivide {
        embd: usize,
        heads: usize,
    },
    SequenceTooLong {
        len: usize,
        max: usize,
    },
    CacheFull {
        len: usize,
        adding: usize,
        max: usize,
    },
    CacheLayer {
        layer: usize,
        layers: usize,
    },
    CacheShape {
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    /// The cache was not prepared with [`KvCache::fix_positions`](super::KvCache::fix_positions).
    CacheNotFixed,
    OddRotaryDim {
        dim: usize,
    },
    KvHeadsDoNotDivide {
        heads: usize,
        kv_heads: usize,
    },
    PaddingRows {
        rows: usize,
        batch: usize,
    },
    PaddingTooLong {
        pad: usize,
        len: usize,
    },
    GroupsDoNotDivide {
        channels: usize,
        groups: usize,
    },
    InvalidInput {
        module: &'static str,
        dims: Vec<usize>,
    },
    InvalidConfig {
        module: &'static str,
        field: &'static str,
    },
    /// A tensor-parallel layer's `size` along `field` does not split into `parts` equal shards.
    ShardsDoNotDivide {
        module: &'static str,
        field: &'static str,
        size: usize,
        parts: usize,
    },
    InvalidProbability {
        p: f64,
    },
    InvalidBeta {
        beta: f64,
    },
    InvalidLabelSmoothing {
        epsilon: f64,
    },
    TargetOutOfRange {
        at: usize,
        target: i32,
        classes: usize,
    },
    Tree(TreeError),
}

impl Display for NnError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            NnError::Autodiff(error) => write!(f, "autodiff error: {error}"),
            NnError::Tensor(error) => write!(f, "tensor error: {error}"),
            NnError::Trace(error) => write!(f, "trace error: {error}"),
            NnError::Collective(error) => write!(f, "collective error: {error}"),
            NnError::Distributed(error) => write!(f, "distributed error: {error}"),
            NnError::MissingParameter { name } => write!(f, "state is missing parameter {name}"),
            NnError::UnexpectedParameter { name } => {
                write!(f, "state has no parameter named {name}")
            }
            NnError::ShapeMismatch {
                name,
                expected,
                got,
            } => write!(f, "{name} has shape {got:?}, expected {expected:?}"),
            NnError::DTypeMismatch {
                name,
                expected,
                got,
            } => write!(f, "{name} has dtype {got:?}, expected {expected:?}"),
            NnError::HeadsDoNotDivide { embd, heads } => {
                write!(f, "{heads} heads do not divide the embedding width {embd}")
            }
            NnError::SequenceTooLong { len, max } => {
                write!(f, "sequence of {len} exceeds the attention window of {max}")
            }
            NnError::CacheFull { len, adding, max } => {
                write!(
                    f,
                    "cache holding {len} positions cannot take {adding} more of {max}"
                )
            }
            NnError::CacheLayer { layer, layers } => {
                write!(f, "cache has {layers} layers, none at {layer}")
            }
            NnError::CacheShape { expected, got } => {
                write!(f, "cached tensor has shape {got:?}, expected {expected:?}")
            }
            NnError::CacheNotFixed => write!(f, "cache positions are not fixed on the device"),
            NnError::OddRotaryDim { dim } => {
                write!(f, "rotary embedding needs an even head width, got {dim}")
            }
            NnError::KvHeadsDoNotDivide { heads, kv_heads } => {
                write!(f, "{kv_heads} key heads do not divide {heads} query heads")
            }
            NnError::PaddingRows { rows, batch } => {
                write!(f, "padding given for {rows} rows of a batch of {batch}")
            }
            NnError::GroupsDoNotDivide { channels, groups } => {
                write!(f, "{groups} groups do not divide {channels} channels")
            }
            NnError::InvalidInput { module, dims } => {
                write!(f, "{module} cannot take an input of shape {dims:?}")
            }
            NnError::InvalidProbability { p } => {
                write!(f, "probability {p} is outside [0, 1)")
            }
            NnError::InvalidBeta { beta } => {
                write!(f, "smooth l1 beta {beta} is negative or not a number")
            }
            NnError::InvalidLabelSmoothing { epsilon } => {
                write!(f, "label smoothing {epsilon} is outside [0, 1]")
            }
            NnError::TargetOutOfRange {
                at,
                target,
                classes,
            } => write!(f, "target {target} at {at} is outside {classes} classes"),
            NnError::Tree(error) => write!(f, "tree error: {error}"),
            NnError::InvalidConfig { module, field } => {
                write!(f, "{module} has an invalid {field}")
            }
            NnError::ShardsDoNotDivide {
                module,
                field,
                size,
                parts,
            } => write!(
                f,
                "{module} {field} of {size} does not split into {parts} shards"
            ),
            NnError::PaddingTooLong { pad, len } => {
                write!(f, "padding of {pad} positions leaves nothing of {len}")
            }
        }
    }
}

impl Error for NnError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            NnError::Autodiff(error) => Some(error),
            NnError::Tensor(error) => Some(error),
            NnError::Trace(error) => Some(error),
            NnError::Collective(error) => Some(error),
            NnError::Distributed(error) => Some(error.as_ref()),
            NnError::Tree(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TraceError> for NnError {
    fn from(error: TraceError) -> Self {
        match error {
            TraceError::Tensor(error) => NnError::Tensor(error),
            error => NnError::Trace(error),
        }
    }
}

impl From<TreeError> for NnError {
    fn from(error: TreeError) -> Self {
        NnError::Tree(error)
    }
}

impl From<AutodiffError> for NnError {
    fn from(error: AutodiffError) -> Self {
        NnError::Autodiff(error)
    }
}

impl From<CollectiveError> for NnError {
    fn from(error: CollectiveError) -> Self {
        NnError::Collective(error)
    }
}

impl From<TensorError> for NnError {
    fn from(error: TensorError) -> Self {
        NnError::Tensor(error)
    }
}

/// Result alias for [`NnError`].
pub type NnResult<T> = Result<T, NnError>;
