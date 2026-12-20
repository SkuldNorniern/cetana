use super::error::NnResult;
use super::module::Module;
use crate::autodiff::Var;

/// Modules applied in order; parameters are named by position, such as `0.weight`.
pub struct Sequential {
    layers: Vec<Box<dyn Module>>,
    training: bool,
}

impl Default for Sequential {
    fn default() -> Sequential {
        Sequential::new()
    }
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

    fn children(&self) -> Vec<(String, &dyn Module)> {
        self.layers
            .iter()
            .enumerate()
            .map(|(index, layer)| (index.to_string(), layer.as_ref()))
            .collect()
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        self.layers
            .iter_mut()
            .enumerate()
            .map(|(index, layer)| {
                let layer: &mut dyn Module = &mut **layer;
                (index.to_string(), layer)
            })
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
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::nn::{Activation, BatchNorm2d, Dropout, Embedding, LayerNorm, Linear, NnError};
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
        assert!(Sequential::default().is_training());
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
            Err(NnError::MissingParameter { .. })
        ));
        let mut extra = state;
        extra.insert(
            "9.weight".to_string(),
            Tensor::ones(&[1], DType::F32, &Device::cpu()).unwrap(),
        );
        assert!(matches!(
            target.load_state_dict(&extra),
            Err(NnError::UnexpectedParameter { .. })
        ));
    }

    #[test]
    fn buffer_names_are_prefixed() {
        let cpu = Device::cpu();
        let net = Sequential::new()
            .push(Linear::new(2, 2, true, 1, DType::F32, &cpu).unwrap())
            .push(BatchNorm2d::new(2, 1e-5, 0.1, DType::F32, &cpu).unwrap());
        let names: Vec<String> = net.buffers().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["1.running_mean", "1.running_var"]);
        assert_eq!(net.state_dict().len(), 6);
        assert_eq!(net.parameters().len(), 4);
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
