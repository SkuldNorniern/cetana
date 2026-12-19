use super::error::NnResult;
use super::module::Module;
use crate::autodiff::Var;
use crate::device::Device;

/// Parameter-free elementwise or softmax layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Relu,
    Gelu,
    Silu,
    Sigmoid,
    Tanh,
    /// Softmax over the given axis.
    Softmax(usize),
}

impl Module for Activation {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        Ok(match *self {
            Activation::Relu => x.relu()?,
            Activation::Gelu => x.gelu()?,
            Activation::Silu => x.silu()?,
            Activation::Sigmoid => x.sigmoid()?,
            Activation::Tanh => x.tanh()?,
            Activation::Softmax(axis) => x.softmax(axis)?,
        })
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        Vec::new()
    }

    fn to(&mut self, _device: &Device) -> NnResult<()> {
        Ok(())
    }
}
