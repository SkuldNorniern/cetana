pub(crate) mod check;
mod error;
mod graph;
pub(crate) mod rules;
mod var;

pub(crate) use error::{AutodiffError, AutodiffResult};
pub(crate) use var::Var;
