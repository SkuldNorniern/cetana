use super::error::NnResult;
use super::module::Module;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeResult};
use std::hash::Hasher;

/// Layers applied one after another; leaves are named by position, as `0.weight`.
#[derive(Default)]
pub struct Sequential {
    pub layers: Vec<Box<dyn Module>>,
}

impl Sequential {
    pub fn new() -> Sequential {
        Sequential { layers: Vec::new() }
    }

    pub fn push(mut self, layer: impl Module + 'static) -> Sequential {
        self.layers.push(Box::new(layer));
        self
    }
}

impl Tree for Sequential {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.layers.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Sequential> {
        Ok(Sequential {
            layers: self.layers.rebuild(leaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.layers.names(prefix, out);
    }

    fn statics(&self, state: &mut dyn Hasher) {
        self.layers.statics(state);
    }
}

impl Module for Sequential {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        self.layers.forward(x)
    }
}

impl<M: Module + 'static> Module for Vec<M> {
    /// The items applied one after another.
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        let mut current = x.clone();
        for item in self {
            current = item.forward(&current)?;
        }
        Ok(current)
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::nn::{Activation, LayerNorm, Linear};
    use crate::tree::{from_leaves, leaves, names};

    fn mlp(seed: u64) -> Sequential {
        let cpu = Device::cpu();
        Sequential::new()
            .push(Linear::new(4, 8, true, seed, DType::F32, &cpu).unwrap())
            .push(Activation::Relu)
            .push(LayerNorm::new(8, 1e-5, DType::F32, &cpu).unwrap())
            .push(Linear::new(8, 2, false, seed + 1, DType::F32, &cpu).unwrap())
    }

    #[test]
    fn names_and_rebuild_follow_the_layers() {
        let source = mlp(1);
        let target = mlp(2);
        assert_eq!(
            names(&source),
            ["0.weight", "0.bias", "2.weight", "2.bias", "3.weight"]
        );
        let x = Tensor::ones(&[3, 4], DType::F32, &Device::cpu()).unwrap();
        let want = source.forward(&x).unwrap().to_vec::<f32>().unwrap();
        let before = target.forward(&x).unwrap().to_vec::<f32>().unwrap();
        let copied = from_leaves(&target, leaves(&source)).unwrap();
        let got = copied.forward(&x).unwrap().to_vec::<f32>().unwrap();
        assert_ne!(before, want);
        assert_eq!(got, want);
    }
}
