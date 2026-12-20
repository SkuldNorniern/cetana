use std::collections::BTreeMap;

use numina::DType;

use super::error::{NnError, NnResult};
use crate::autodiff::Var;
use crate::autodiff::functional::checkpoint;
use crate::device::Device;
use crate::tensor::Tensor;

/// A differentiable function with named parameters.
pub trait Module: Send + Sync {
    /// Apply the module to `x`.
    fn forward(&self, x: &Var) -> NnResult<Var>;

    /// Named submodules. A module made of other modules lists them here and gets
    /// [`parameters`](Module::parameters), [`buffers`](Module::buffers),
    /// [`train`](Module::train), [`to`](Module::to) and the state dict from the defaults;
    /// a layer that owns parameters directly overrides those instead. Names must not
    /// contain a dot.
    fn children(&self) -> Vec<(String, &dyn Module)> {
        Vec::new()
    }

    /// The submodules of [`children`](Module::children), mutably and in the same order.
    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        Vec::new()
    }

    /// Parameters with dotted names such as `0.weight`; by default those of the children
    /// prefixed with the child's name.
    fn parameters(&self) -> Vec<(String, Var)> {
        self.children()
            .into_iter()
            .flat_map(|(name, child)| prefixed(&name, child.parameters()))
            .collect()
    }

    /// Switch between training and evaluation behaviour, by default in every child.
    fn train(&mut self, training: bool) {
        for (_, child) in self.children_mut() {
            child.train(training);
        }
    }

    /// True while in training mode; by default true when every child is, so layers
    /// without a mode report true.
    fn is_training(&self) -> bool {
        self.children().iter().all(|(_, child)| child.is_training())
    }

    /// Move parameters to `device`, by default in every child. This replaces the parameter
    /// nodes, so call it before building an optimizer.
    fn to(&mut self, device: &Device) -> NnResult<()> {
        for (_, child) in self.children_mut() {
            child.to(device)?;
        }
        Ok(())
    }

    /// Parameter nodes without names, in the order of [`parameters`](Module::parameters).
    fn parameter_vars(&self) -> Vec<Var> {
        self.parameters().into_iter().map(|(_, var)| var).collect()
    }

    /// Non-trainable state with dotted names, such as running statistics. Optimizers never
    /// see these; they are saved and loaded with the parameters.
    fn buffers(&self) -> Vec<(String, Tensor)> {
        self.children()
            .into_iter()
            .flat_map(|(name, child)| prefixed_buffers(&name, child.buffers()))
            .collect()
    }

    /// Replace the buffer `name`. Shape, dtype and device were checked by the caller.
    fn set_buffer(&self, name: &str, value: Tensor) -> NnResult<()> {
        let child = name.split_once('.').and_then(|(head, rest)| {
            self.children()
                .into_iter()
                .find(|(own, _)| own == head)
                .map(|(_, child)| (child, rest))
        });
        match child {
            Some((child, rest)) => child.set_buffer(rest, value),
            None => Err(NnError::UnexpectedParameter {
                name: name.to_string(),
            }),
        }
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

/// [`Module::forward`] of `module` with its intermediates recomputed during the backward
/// pass instead of kept, trading one more forward for activation memory; see
/// [`checkpoint`](crate::autodiff::functional::checkpoint). The module's parameters get
/// their gradients as usual.
pub fn forward_checkpointed(module: &dyn Module, x: &Var) -> NnResult<Var> {
    let params = module.parameter_vars();
    let mut inputs = vec![x.clone()];
    inputs.extend(params.iter().cloned());
    let run = |vs: &[Var]| -> NnResult<Var> {
        let saved: Vec<Tensor> = params.iter().map(Var::value).collect();
        for (param, v) in params.iter().zip(&vs[1..]) {
            param.set_value(v.value())?;
        }
        let out = module.forward(&vs[0]);
        for (param, value) in params.iter().zip(saved) {
            param.set_value(value)?;
        }
        out
    };
    checkpoint(run, &inputs)
}
