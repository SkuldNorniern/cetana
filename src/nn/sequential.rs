use super::error::NnResult;
use super::module::{Module, prefixed};
use crate::autodiff::Var;
use crate::device::Device;

/// Modules applied in order; parameters are named by position, such as `0.weight`.
#[derive(Default)]
pub struct Sequential {
    layers: Vec<Box<dyn Module>>,
    training: bool,
}

impl Sequential {
    /// Empty chain in training mode.
    pub fn new() -> Sequential {
        Sequential {
            layers: Vec::new(),
            training: true,
        }
    }

    /// Append a layer.
    pub fn push(mut self, layer: impl Module + 'static) -> Sequential {
        self.layers.push(Box::new(layer));
        self
    }

    /// Number of layers.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// True when there are no layers.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Module for Sequential {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let mut current = x.clone();
        for layer in &self.layers {
            current = layer.forward(&current)?;
        }
        Ok(current)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        self.layers
            .iter()
            .enumerate()
            .flat_map(|(index, layer)| prefixed(&index.to_string(), layer.parameters()))
            .collect()
    }

    fn train(&mut self, training: bool) {
        self.training = training;
        for layer in &mut self.layers {
            layer.train(training);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        for layer in &mut self.layers {
            layer.to(device)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::nn::{Activation, Dropout, Embedding, LayerNorm, Linear};
    use crate::tensor::Tensor;

    fn mlp(seed: u64) -> Sequential {
        let cpu = Device::cpu();
        Sequential::new()
            .push(Linear::new(4, 8, true, seed, DType::F32, &cpu).unwrap())
            .push(Activation::Relu)
            .push(Dropout::new(0.5, seed).unwrap())
            .push(LayerNorm::new(8, 1e-5, DType::F32, &cpu).unwrap())
            .push(Linear::new(8, 2, false, seed + 1, DType::F32, &cpu).unwrap())
    }

    #[test]
    fn parameter_names_and_modes() {
        let mut net = mlp(1);
        let names: Vec<String> = net.parameters().into_iter().map(|(n, _)| n).collect();
        assert_eq!(
            names,
            ["0.weight", "0.bias", "3.weight", "3.bias", "4.weight"]
        );
        let x = Var::new(Tensor::ones(&[3, 4], DType::F32, &Device::cpu()).unwrap());
        net.train(false);
        assert!(!net.is_training());
        let a = net.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        let b = net.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        assert_eq!(a, b);
        net.train(true);
        let c = net.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        assert_ne!(a, c);
    }

    #[test]
    fn state_dict_round_trips_and_rejects_bad_names() {
        let mut source = mlp(1);
        let mut target = mlp(2);
        source.train(false);
        target.train(false);
        let x = Var::new(Tensor::ones(&[3, 4], DType::F32, &Device::cpu()).unwrap());
        let before = target.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        let state = source.state_dict();
        target.load_state_dict(&state).unwrap();
        let want = source.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        let got = target.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        assert_ne!(before, want);
        assert_eq!(got, want);

        let mut missing = state.clone();
        missing.remove("4.weight");
        assert!(matches!(
            target.load_state_dict(&missing),
            Err(crate::nn::NnError::MissingParameter { .. })
        ));
        let mut extra = state;
        extra.insert(
            "9.weight".to_string(),
            Tensor::ones(&[1], DType::F32, &Device::cpu()).unwrap(),
        );
        assert!(matches!(
            target.load_state_dict(&extra),
            Err(crate::nn::NnError::UnexpectedParameter { .. })
        ));
    }

    #[test]
    fn embedding_looks_up_rows() {
        let cpu = Device::cpu();
        let table =
            Tensor::from_vec(vec![0.0f32, 1.0, 10.0, 11.0, 20.0, 21.0], &[3, 2], &cpu).unwrap();
        let layer = Embedding::from_weight(Var::parameter(table));
        let ids = Var::new(Tensor::from_vec(vec![2i32, 0], &[2], &cpu).unwrap());
        let out = layer
            .forward(&ids)
            .unwrap()
            .value()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(out, vec![20.0, 21.0, 0.0, 1.0]);
    }
}
