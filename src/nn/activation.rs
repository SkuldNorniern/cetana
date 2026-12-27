use super::error::NnResult;
use super::module::Module;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeResult};
use std::hash::{Hash, Hasher};

/// Parameter-free elementwise or softmax layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Activation {
    Relu,
    Gelu,
    Silu,
    Sigmoid,
    Tanh,
    /// Softmax over the given axis.
    Softmax(usize),
}

impl Tree for Activation {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Activation> {
        Ok(*self)
    }

    fn names(&self, _: &str, _: &mut Vec<String>) {}

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.hash(&mut state);
    }
}

impl Module for Activation {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        Ok(match *self {
            Activation::Relu => x.relu()?,
            Activation::Gelu => x.gelu()?,
            Activation::Silu => x.silu()?,
            Activation::Sigmoid => x.sigmoid()?,
            Activation::Tanh => x.tanh()?,
            Activation::Softmax(axis) => x.softmax(axis)?,
        })
    }
}
