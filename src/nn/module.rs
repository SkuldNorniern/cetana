use std::any::TypeId;
use std::hash::{Hash, Hasher};
use std::slice::from_ref;

use super::error::NnResult;
use crate::tensor::Tensor;
use crate::trace::checkpoint;
use crate::tree::{Tree, TreeResult};

/// A layer: a [`Tree`] of parameters with a function of one tensor.
///
/// Layers that need more than one input, a random key or a training flag have inherent
/// methods instead; this trait is what [`Sequential`](super::Sequential) and boxed layers
/// need.
pub trait Module: Tree + ModuleBox + Send + Sync {
    /// Apply the module to `x`.
    fn forward(&self, x: &Tensor) -> NnResult<Tensor>;
}

/// Rebuilding of a boxed [`Module`], implemented for every module.
pub trait ModuleBox {
    /// [`Tree::rebuild`] into a box.
    fn rebuild_boxed(
        &self,
        leaves: &mut dyn Iterator<Item = Tensor>,
    ) -> TreeResult<Box<dyn Module>>;

    /// The concrete type behind the box.
    fn type_id_boxed(&self) -> TypeId;
}

impl<M: Module + 'static> ModuleBox for M {
    fn rebuild_boxed(
        &self,
        leaves: &mut dyn Iterator<Item = Tensor>,
    ) -> TreeResult<Box<dyn Module>> {
        Ok(Box::new(self.rebuild(leaves)?))
    }

    fn type_id_boxed(&self) -> TypeId {
        TypeId::of::<M>()
    }
}

impl Tree for Box<dyn Module> {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        (**self).leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Box<dyn Module>> {
        (**self).rebuild_boxed(leaves)
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        (**self).names(prefix, out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        (**self).type_id_boxed().hash(&mut state);
        (**self).statics(state);
    }
}

impl Module for Box<dyn Module> {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        (**self).forward(x)
    }
}

/// [`Module::forward`] of `module` with its intermediates recomputed during the backward
/// pass instead of kept, trading one more forward for activation memory; see
/// [`checkpoint`]. Outside a gradient it is plain `forward`.
pub fn forward_checkpointed(module: &dyn Module, x: &Tensor) -> NnResult<Tensor> {
    let run =
        checkpoint(|xs: &[Tensor]| -> NnResult<Vec<Tensor>> { Ok(vec![module.forward(&xs[0])?]) });
    let mut outs = run(from_ref(x))?;
    Ok(outs.remove(0))
}
