use std::collections::BTreeMap;

use super::error::{NnError, NnResult};
use crate::autodiff::Var;
use crate::device::Device;
use crate::tensor::Tensor;

/// A differentiable function with named parameters.
pub trait Module {
    /// Apply the module to `x`.
    fn forward(&self, x: &Var) -> NnResult<Var>;

    /// Parameters with dotted names such as `0.weight`.
    fn parameters(&self) -> Vec<(String, Var)>;

    /// Switch between training and evaluation behaviour; a no-op for stateless layers.
    fn train(&mut self, _training: bool) {}

    /// True while in training mode; layers without a mode report true.
    fn is_training(&self) -> bool {
        true
    }

    /// Move parameters to `device`. This replaces the parameter nodes, so call it before
    /// building an optimizer.
    fn to(&mut self, device: &Device) -> NnResult<()>;

    /// Parameter nodes without names, in the order of [`parameters`](Module::parameters).
    fn parameter_vars(&self) -> Vec<Var> {
        self.parameters().into_iter().map(|(_, var)| var).collect()
    }

    /// Snapshot of parameter values by name. Values are shared with the parameters, and
    /// optimizer steps replace values rather than mutating them, so the snapshot stays.
    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        self.parameters()
            .into_iter()
            .map(|(name, var)| (name, var.value()))
            .collect()
    }

    /// Set every parameter from `state`, moving values to the parameter's device. Names
    /// must match exactly; shape and dtype must match the parameter.
    fn load_state_dict(&self, state: &BTreeMap<String, Tensor>) -> NnResult<()> {
        let parameters = self.parameters();
        for (name, var) in &parameters {
            let value = state
                .get(name)
                .ok_or_else(|| NnError::MissingParameter { name: name.clone() })?;
            var.set_value(value.to(&var.device())?)?;
        }
        if let Some(name) = state
            .keys()
            .find(|name| !parameters.iter().any(|(own, _)| own == *name))
        {
            return Err(NnError::UnexpectedParameter { name: name.clone() });
        }
        Ok(())
    }
}

pub(super) fn prefixed(prefix: &str, parameters: Vec<(String, Var)>) -> Vec<(String, Var)> {
    parameters
        .into_iter()
        .map(|(name, var)| (format!("{prefix}.{name}"), var))
        .collect()
}

pub(super) fn moved(var: &Var, device: &Device) -> NnResult<Var> {
    Ok(Var::leaf(var.value().to(device)?, var.requires_grad()))
}
