//! Recording of tensor programs as graphs.
//!
//! [`trace`] runs a function once on example inputs while every eager primitive records
//! itself; the resulting [`Graph`] replays on any device with [`Graph::run`].

mod anomaly;
mod apply;
mod capture;
#[cfg(test)]
pub(crate) mod check;
mod control;
mod custom;
mod decompose;
mod error;
mod flatten;
mod forward;
mod fuse;
mod grad;
mod graph;
mod interpret;
mod jacobian;
mod jit;
mod jvp;
mod optimize;
mod record;
mod remat;
mod vjp;
mod vmap;

pub use anomaly::{AnomalyGuard, detect_anomaly, detect_anomaly_guard};
pub use capture::{Capture, capture};
pub use control::{cond, scan, while_loop};
pub use custom::{custom_jvp, custom_vjp};
pub use error::{AnomalyPhase, CollectiveFault, NonFinite, TraceError, TraceResult};
#[cfg(test)]
pub(crate) use forward::flat_jvp;
pub use forward::{Linearized, jvp, linearize};
pub(crate) use fuse::Fused;
#[cfg(feature = "gpu")]
pub(crate) use fuse::Step;
#[cfg(test)]
pub(crate) use grad::{flat_grad, flat_value_and_grad};
pub use grad::{grad, value_and_grad, value_and_grad_aux, vjp};
pub(crate) use graph::Op;
pub use graph::{Graph, Node, ReduceOp, ValueId, ValueInfo};
pub use interpret::trace;
pub use jacobian::{jacfwd, jacrev};
#[cfg(test)]
pub(crate) use jit::flat_jit;
pub use jit::{Jit, jit};
pub use remat::remat;
#[cfg(test)]
pub(crate) use vmap::flat_vmap;
pub use vmap::vmap;

pub(crate) use custom::host_op;
pub(crate) use record::forbid;
#[cfg(any(test, feature = "gpu"))]
pub(crate) use record::unrecorded;
pub(crate) use record::{Tag, forbid_read, pair, record, record_many, recording, triple};
#[cfg(test)]
pub(crate) use vjp::{scalar_like, sum_to_dims, vjp_rule};
