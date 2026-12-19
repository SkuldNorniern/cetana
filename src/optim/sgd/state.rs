use std::collections::BTreeMap;

use super::Sgd;
use crate::optim::error::OptimResult;
use crate::optim::state::{check_names, reject_unknown, take_buffer};
use crate::tensor::Tensor;

const BUFFER: &str = "momentum_buffer";

impl Sgd {
    /// Momentum buffers as `momentum_buffer.<name>` for every parameter that has one.
    /// `names` pairs with the parameters the optimizer was built from, for example from
    /// `Module::parameters`. Hyperparameters and the learning rate are not stored.
    pub fn state_dict(&self, names: &[String]) -> OptimResult<BTreeMap<String, Tensor>> {
        check_names(&self.params, names)?;
        let mut out = BTreeMap::new();
        for (name, buffer) in names.iter().zip(&self.buffers) {
            if let Some(buffer) = buffer {
                out.insert(format!("{BUFFER}.{name}"), buffer.copy()?);
            }
        }
        Ok(out)
    }

    /// Replace the momentum buffers from a [`state_dict`](Self::state_dict). Shapes must
    /// match and no other keys may be present. The optimizer is untouched on error.
    pub fn load_state_dict(
        &mut self,
        names: &[String],
        state: &BTreeMap<String, Tensor>,
    ) -> OptimResult<()> {
        check_names(&self.params, names)?;
        let mut known = Vec::new();
        let mut next = Vec::with_capacity(names.len());
        for (name, param) in names.iter().zip(&self.params) {
            let key = format!("{BUFFER}.{name}");
            next.push(match state.contains_key(&key) {
                true => Some(take_buffer(state, &key, param)?),
                false => None,
            });
            known.push(key);
        }
        reject_unknown(state, &known)?;
        self.buffers = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::Var;
    use crate::device::Device;
    use crate::optim::{Optimizer, SgdConfig};

    fn param() -> Var {
        let w = Tensor::from_slice(&[1.0f32, 2.0], &[2], &Device::cpu()).unwrap();
        Var::parameter(w)
    }

    fn feed(var: &Var, round: usize) {
        let g = [0.5 - round as f32 * 0.25, -1.0];
        var.set_grad(Some(Tensor::from_slice(&g, &[2], &Device::cpu()).unwrap()));
    }

    #[test]
    fn resumed_momentum_continues_identically() {
        let config = SgdConfig {
            lr: 0.1,
            momentum: 0.9,
            nesterov: true,
            weight_decay: 0.01,
        };
        let names = vec!["w".to_owned()];
        let a_param = param();
        let mut a = Sgd::new(vec![a_param.clone()], config).unwrap();
        assert!(a.state_dict(&names).unwrap().is_empty());
        for round in 0..2 {
            feed(&a_param, round);
            a.step().unwrap();
        }
        let state = a.state_dict(&names).unwrap();
        assert!(state.contains_key("momentum_buffer.w"));

        let b_param = Var::parameter(a_param.value().copy().unwrap());
        let mut b = Sgd::new(vec![b_param.clone()], config).unwrap();
        b.load_state_dict(&names, &state).unwrap();
        feed(&a_param, 2);
        feed(&b_param, 2);
        a.step().unwrap();
        b.step().unwrap();
        assert_eq!(
            a_param.value().to_vec::<f32>().unwrap(),
            b_param.value().to_vec::<f32>().unwrap()
        );

        let mut stray = state.clone();
        stray.insert(
            "momentum_buffer.x".to_owned(),
            state["momentum_buffer.w"].clone(),
        );
        assert!(b.load_state_dict(&names, &stray).is_err());
        assert!(b.load_state_dict(&[], &state).is_err());
    }
}
