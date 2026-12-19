//! Recording of tensor programs as graphs.
//!
//! [`trace`] runs a function once on example inputs while every eager primitive records
//! itself; the resulting [`Graph`] replays on any device with [`Graph::run`].

mod apply;
#[cfg(test)]
mod check;
mod error;
mod graph;
mod interpret;
mod record;

pub use error::{TraceError, TraceResult};
pub use graph::{Graph, Node, Op, ReduceOp, ValueId, ValueInfo};
pub use interpret::trace;

pub(crate) use record::{Tag, forbid_read, pair, record, record_many, triple};
#[cfg(feature = "gpu")]
pub(crate) use record::{forbid, recording};
