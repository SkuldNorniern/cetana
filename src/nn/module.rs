use std::any::TypeId;
use std::hash::{Hash, Hasher};
use std::slice::from_ref;

use super::error::NnResult;
use crate::tensor::Tensor;
use crate::trace::remat;
use crate::tree::{Mapper, Tree, TreeResult};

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
    /// [`Tree::map`] into a box.
    fn map_boxed(&self, m: &mut Mapper<'_>) -> TreeResult<Box<dyn Module>>;

    /// The concrete type behind the box.
    fn type_id_boxed(&self) -> TypeId;
}

impl<M: Module + 'static> ModuleBox for M {
    fn map_boxed(&self, m: &mut Mapper<'_>) -> TreeResult<Box<dyn Module>> {
        let mapped = self.map(m)?;
        if m.collecting() {
            return Ok(Box::new(Hollow));
        }
        Ok(Box::new(mapped))
    }

    fn type_id_boxed(&self) -> TypeId {
        TypeId::of::<M>()
    }
}

/// What a boxed module comes back as while a mapper only collects, boxed without
/// allocating.
struct Hollow;

impl Tree for Hollow {
    fn map(&self, _: &mut Mapper<'_>) -> TreeResult<Hollow> {
        Ok(Hollow)
    }
}

impl Module for Hollow {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        Ok(x.clone())
    }
}

impl Tree for Box<dyn Module> {
    fn map(&self, m: &mut Mapper<'_>) -> TreeResult<Box<dyn Module>> {
        (**self).map_boxed(m)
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
/// [`remat`]. Outside a gradient it is plain `forward`.
pub fn forward_remat(module: &dyn Module, x: &Tensor) -> NnResult<Tensor> {
    let run = remat(|xs: &[Tensor]| -> NnResult<Vec<Tensor>> { Ok(vec![module.forward(&xs[0])?]) });
    let mut outs = run(from_ref(x))?;
    Ok(outs.remove(0))
}
