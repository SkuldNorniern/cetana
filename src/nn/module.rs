use std::collections::BTreeMap;

use numina::DType;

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

    /// Non-trainable state with dotted names, such as running statistics. Optimizers never
    /// see these; they are saved and loaded with the parameters.
    fn buffers(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    /// Replace the buffer `name`. Shape, dtype and device were checked by the caller.
    fn set_buffer(&self, name: &str, _value: Tensor) -> NnResult<()> {
        Err(NnError::UnexpectedParameter {
            name: name.to_string(),
        })
    }

    /// Snapshot of parameter and buffer values by name. Values are shared with the module,
    /// and updates replace values rather than mutating them, so the snapshot stays.
    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        let mut state: BTreeMap<String, Tensor> = self
            .parameters()
            .into_iter()
            .map(|(name, var)| (name, var.value()))
            .collect();
        state.extend(self.buffers());
        state
    }

    /// Set every parameter and buffer from `state`, moving values to the target's device.
    /// Names must match exactly; shape and dtype must match. Nothing changes on error.
    fn load_state_dict(&self, state: &BTreeMap<String, Tensor>) -> NnResult<()> {
        let parameters = self.parameters();
        let buffers = self.buffers();
        let mut staged_parameters = Vec::with_capacity(parameters.len());
        for (name, var) in &parameters {
            let value = checked(state, name, &var.dims(), var.dtype())?;
            staged_parameters.push(value.to(&var.device())?);
        }
        let mut staged_buffers = Vec::with_capacity(buffers.len());
        for (name, buffer) in &buffers {
            let value = checked(state, name, buffer.dims(), buffer.dtype())?;
            staged_buffers.push(value.to(&buffer.device())?);
        }
        if let Some(name) = state.keys().find(|name| {
            !parameters.iter().any(|(own, _)| own == *name)
                && !buffers.iter().any(|(own, _)| own == *name)
        }) {
            return Err(NnError::UnexpectedParameter { name: name.clone() });
        }
        for ((_, var), value) in parameters.iter().zip(staged_parameters) {
            var.set_value(value)?;
        }
        for ((name, _), value) in buffers.iter().zip(staged_buffers) {
            self.set_buffer(name, value)?;
        }
        Ok(())
    }
}

fn checked<'a>(
    state: &'a BTreeMap<String, Tensor>,
    name: &str,
    dims: &[usize],
    dtype: DType,
) -> NnResult<&'a Tensor> {
    let value = state.get(name).ok_or_else(|| NnError::MissingParameter {
        name: name.to_string(),
    })?;
    if value.dims() != dims {
        return Err(NnError::ShapeMismatch {
            name: name.to_string(),
            expected: dims.to_vec(),
            got: value.dims().to_vec(),
        });
    }
    if value.dtype() != dtype {
        return Err(NnError::DTypeMismatch {
            name: name.to_string(),
            expected: dtype,
            got: value.dtype(),
        });
    }
    Ok(value)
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

pub(super) fn prefixed_buffers(
    prefix: &str,
    buffers: Vec<(String, Tensor)>,
) -> Vec<(String, Tensor)> {
    buffers
        .into_iter()
        .map(|(name, tensor)| (format!("{prefix}.{name}"), tensor))
        .collect()
}
