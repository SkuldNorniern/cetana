use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

/// Errors from rebuilding a [`Tree`](super::Tree).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TreeError {
    /// The leaves ran out before the tree was rebuilt.
    TooFewLeaves,
    /// A tree of `expected` leaves was given `got`.
    LeafCount { expected: usize, got: usize },
}

impl Display for TreeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            TreeError::TooFewLeaves => write!(f, "too few leaves to rebuild the tree"),
            TreeError::LeafCount { expected, got } => {
                write!(f, "tree has {expected} leaves, got {got}")
            }
        }
    }
}

impl Error for TreeError {}

/// Result alias for [`TreeError`].
pub type TreeResult<T> = Result<T, TreeError>;
