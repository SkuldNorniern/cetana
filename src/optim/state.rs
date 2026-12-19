use std::collections::BTreeMap;

use numina::DType;

use super::error::{OptimError, OptimResult};
use crate::autodiff::Var;
use crate::device::Device;
use crate::tensor::Tensor;

pub(super) fn check_names(params: &[Var], names: &[String]) -> OptimResult<()> {
    if params.len() == names.len() {
        Ok(())
    } else {
        Err(OptimError::StateNameCount {
            expected: params.len(),
            got: names.len(),
        })
    }
}

/// Fetch `key` as an f32 tensor shaped like `param`, moved to the parameter's device.
pub(super) fn take_buffer(
    state: &BTreeMap<String, Tensor>,
    key: &str,
    param: &Var,
) -> OptimResult<Tensor> {
    let tensor = state.get(key).ok_or_else(|| OptimError::StateMissing {
        key: key.to_owned(),
    })?;
    if tensor.dims() != param.dims().as_slice() {
        return Err(OptimError::StateShape {
            key: key.to_owned(),
            expected: param.dims(),
            got: tensor.dims().to_vec(),
        });
    }
    if tensor.dtype() != DType::F32 {
        return Err(OptimError::StateDType {
            key: key.to_owned(),
            expected: DType::F32,
            got: tensor.dtype(),
        });
    }
    Ok(tensor.to(&param.device())?.copy()?)
}

pub(super) fn step_tensor(steps: i32) -> OptimResult<Tensor> {
    Ok(Tensor::from_vec(vec![steps], &[], &Device::cpu())?)
}

pub(super) fn take_step(state: &BTreeMap<String, Tensor>, key: &str) -> OptimResult<i32> {
    let tensor = state.get(key).ok_or_else(|| OptimError::StateMissing {
        key: key.to_owned(),
    })?;
    let stray = || OptimError::StateStep {
        key: key.to_owned(),
    };
    if tensor.dtype() != DType::I32 || tensor.numel() != 1 {
        return Err(stray());
    }
    let steps = tensor.item::<i32>()?;
    if steps < 0 {
        return Err(stray());
    }
    Ok(steps)
}

/// Fail on any key of `state` that is not in `known`.
pub(super) fn reject_unknown(
    state: &BTreeMap<String, Tensor>,
    known: &[String],
) -> OptimResult<()> {
    match state.keys().find(|key| !known.contains(key)) {
        Some(key) => Err(OptimError::StateUnexpected { key: key.clone() }),
        None => Ok(()),
    }
}
