//! Groups of ranks and the collectives, point-to-point transfers and parallel training
//! strategies built on them.
//!
//! One process runs per host and each of its devices is a rank driven from its own thread
//! ([`Group::local`] for one host, [`Group::join`] for several). Ranks of one process talk
//! through in-process channels; ranks of different processes over TCP, opened only when an
//! algorithm needs them, never as a full mesh. With `W` ranks over `P` processes and `s`
//! streams per connection ([`Config::streams`]), a rank holds at most:
//!
//! - 2 connections for every collective (`2 s` sockets): its ring neighbours when the group
//!   is one flat ring, or its neighbours in the ring among the ranks of the same local index
//!   on the other hosts when every host brings as many ranks. That does not grow with `W`.
//! - one more per remote peer it sends to or receives from directly ([`Group::send`],
//!   [`Group::all_to_all_v`], [`ExpertParallel`]), opened on first use, up to 64 remote
//!   peers in all. A full mesh would need `W - 1`.
//!
//! So a rank's sockets number `s (2 + k)` with `k <= 62` the direct peers it used, against
//! `s (W - 1)` for a mesh; with one process (`P = 1`) it holds none.

mod algorithm;
mod bucket;
mod comm;
mod config;
mod data_parallel;
mod error;
mod expert_parallel;
mod group;
mod handshake;
mod mailbox;
mod mesh;
mod pipeline;
mod process;
mod reduce;
mod sha256;
mod shard_file;
mod tcp;
mod tensor_parallel;
mod unit;
mod wire;
mod work;

pub use config::Config;
pub use data_parallel::{DEFAULT_BUCKET_BYTES, DEFAULT_PREFETCH, DataParallel, DpState, Shard};
pub use error::{
    CollectiveFault, ConfigField, DistributedError, DistributedResult, EnvFault, FrameFault,
    HandshakeFault, IoContext, LinkFault,
};
pub use expert_parallel::{ExpertParallel, ExpertRoute};
pub use group::Group;
pub use mesh::Mesh;
pub use pipeline::{Pipeline, Schedule};
pub use reduce::ReduceOp;
pub use tensor_parallel::{
    ColumnParallelLinear, RowParallelLinear, TensorParallel, VocabParallelEmbedding,
    vocab_parallel_cross_entropy,
};
pub use unit::Unit;
pub use work::Work;
