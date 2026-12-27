use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use cetana::checkpoint::CheckpointError;
use cetana::data::DataError;
#[cfg(feature = "gpu")]
use cetana::device::DeviceError;
use cetana::distributed::DistributedError;
use cetana::nn::NnError;
use cetana::optim::OptimError;
use cetana::profiler::ProfilerError;
use cetana::tensor::TensorError;
use cetana::trace::TraceError;
use cetana::tree::TreeError;

/// Errors from training or sampling the example model.
#[derive(Debug)]
pub enum Gpt2Error {
    Distributed(DistributedError),
    Data(DataError),
    Profiler(ProfilerError),
    Flag { name: &'static str, value: String },
    VocabTooSmall { vocab: usize },
    HeadsDoNotDivide { embd: usize, heads: usize },
    TpDoesNotDivide { tp: usize },
    TooFewLayers { layers: usize, pp: usize },
    MicrobatchesDoNotDivide { microbatches: usize, batch: usize },
    RematWithTp,
    ParallelConflict,
    ShardWithoutRanks,
    DataRanOut,
    EmptyPrompt,
    RankPanicked,
}

impl Display for Gpt2Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Distributed(error) => error.fmt(f),
            Self::Data(error) => error.fmt(f),
            Self::Profiler(error) => error.fmt(f),
            Self::Flag { name, value } => write!(f, "bad value for {name}: {value}"),
            Self::VocabTooSmall { vocab } => {
                write!(f, "--vocab {vocab} does not cover the 256 byte values")
            }
            Self::HeadsDoNotDivide { embd, heads } => {
                write!(f, "--heads {heads} does not divide --embd {embd}")
            }
            Self::TpDoesNotDivide { tp } => {
                write!(f, "--tp {tp} must divide --heads, 4 * --embd and --vocab")
            }
            Self::TooFewLayers { layers, pp } => {
                write!(f, "--layers {layers} cannot fill --pp {pp} stages")
            }
            Self::MicrobatchesDoNotDivide {
                microbatches,
                batch,
            } => write!(
                f,
                "--microbatches {microbatches} does not divide --batch {batch}"
            ),
            Self::RematWithTp => write!(f, "--remat does not combine with --tp"),
            Self::ParallelConflict => write!(
                f,
                "--tp and --pp do not combine with --shard, --jit, --grad-scaler, --master-weights, --load, --save or --generate"
            ),
            Self::ShardWithoutRanks => write!(f, "--shard needs --ddp with more than one rank"),
            Self::DataRanOut => write!(f, "training data ran out"),
            Self::EmptyPrompt => write!(f, "--prompt is empty"),
            Self::RankPanicked => write!(f, "a rank panicked"),
        }
    }
}

impl Error for Gpt2Error {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Distributed(error) => Some(error),
            Self::Data(error) => Some(error),
            Self::Profiler(error) => Some(error),
            _ => None,
        }
    }
}

impl From<DistributedError> for Gpt2Error {
    fn from(error: DistributedError) -> Self {
        Self::Distributed(error)
    }
}

impl From<CheckpointError> for Gpt2Error {
    fn from(error: CheckpointError) -> Self {
        Self::Distributed(error.into())
    }
}

impl From<NnError> for Gpt2Error {
    fn from(error: NnError) -> Self {
        Self::Distributed(error.into())
    }
}

impl From<OptimError> for Gpt2Error {
    fn from(error: OptimError) -> Self {
        Self::Distributed(error.into())
    }
}

impl From<TraceError> for Gpt2Error {
    fn from(error: TraceError) -> Self {
        Self::Distributed(error.into())
    }
}

impl From<TreeError> for Gpt2Error {
    fn from(error: TreeError) -> Self {
        Self::Distributed(error.into())
    }
}

impl From<TensorError> for Gpt2Error {
    fn from(error: TensorError) -> Self {
        Self::Distributed(error.into())
    }
}

#[cfg(feature = "gpu")]
impl From<DeviceError> for Gpt2Error {
    fn from(error: DeviceError) -> Self {
        Self::Distributed(error.into())
    }
}

impl From<DataError> for Gpt2Error {
    fn from(error: DataError) -> Self {
        Self::Data(error)
    }
}

impl From<ProfilerError> for Gpt2Error {
    fn from(error: ProfilerError) -> Self {
        Self::Profiler(error)
    }
}
