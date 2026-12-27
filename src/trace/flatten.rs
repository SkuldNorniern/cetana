use std::cell::RefCell;

use super::error::{TraceError, TraceResult};
use crate::tensor::Tensor;
use crate::tree::{self, Tree, from_leaves};

/// `like` rebuilt from a copy of `leaves`.
pub(crate) fn rebuild<T: Tree>(like: &T, leaves: &[Tensor]) -> TraceResult<T> {
    Ok(from_leaves(like, leaves.to_vec())?)
}

/// The last tree a function returned, kept to rebuild its results from leaves.
pub(crate) struct Shape<T>(RefCell<Option<T>>);

impl<T: Tree> Shape<T> {
    pub(crate) fn new() -> Shape<T> {
        Shape(RefCell::new(None))
    }

    /// The leaves of `value`, after keeping it.
    pub(crate) fn keep(&self, value: T) -> Vec<Tensor> {
        let leaves = tree::leaves(&value);
        *self.0.borrow_mut() = Some(value);
        leaves
    }

    /// The kept tree.
    pub(crate) fn take(self) -> TraceResult<T> {
        self.0.into_inner().ok_or(TraceError::Arity {
            expected: 1,
            got: 0,
        })
    }

    /// The kept tree rebuilt from `leaves`.
    pub(crate) fn rebuild(&self, leaves: Vec<Tensor>) -> TraceResult<T> {
        let kept = self.0.borrow();
        let like = kept.as_ref().ok_or(TraceError::Arity {
            expected: leaves.len(),
            got: 0,
        })?;
        Ok(from_leaves(like, leaves)?)
    }
}

/// `f` over the leaves of trees shaped like `like`, keeping its result in `shape`.
pub(crate) fn flat<'a, A: Tree, O: Tree, E: From<TraceError>>(
    like: &'a A,
    shape: &'a Shape<O>,
    f: impl FnOnce(&A) -> Result<O, E> + 'a,
) -> impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>, E> + 'a {
    move |leaves| Ok(shape.keep(f(&rebuild(like, leaves)?)?))
}
