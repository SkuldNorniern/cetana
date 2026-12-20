use numina::DType;

use super::error::{NnError, NnResult};
use super::init::Init;
use super::module::{Module, moved};
use crate::autodiff::Var;
use crate::device::Device;

/// Normalisation of `[n, c, ..]` over each of `groups` channel groups and the spatial
/// axes, with a learned per-channel scale and shift.
#[derive(Debug)]
pub struct GroupNorm {
    gamma: Var,
    beta: Var,
    groups: usize,
    eps: f64,
}

impl GroupNorm {
    /// Scale one, shift zero. `groups` must divide `channels`.
    pub fn new(
        groups: usize,
        channels: usize,
        eps: f64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<GroupNorm> {
        if groups == 0 || channels % groups != 0 {
            return Err(NnError::GroupsDoNotDivide { channels, groups });
        }
        let gamma = Init::Ones.tensor(&[channels], dtype, 0, device)?;
        let beta = Init::Zeros.tensor(&[channels], dtype, 0, device)?;
        Ok(GroupNorm::from_parts(
            Var::parameter(gamma),
            Var::parameter(beta),
            groups,
            eps,
        ))
    }

    /// Build from existing `[channels]` scale and shift.
    pub fn from_parts(gamma: Var, beta: Var, groups: usize, eps: f64) -> GroupNorm {
        GroupNorm {
            gamma,
            beta,
            groups,
            eps,
        }
    }
}

impl Module for GroupNorm {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let dims = x.dims();
        let channels = self.gamma.dims()[0];
        if dims.len() < 2 || dims[1] != channels || channels % self.groups != 0 {
            return Err(NnError::InvalidInput {
                module: "GroupNorm",
                dims,
            });
        }
        let per_group = dims[1..].iter().product::<usize>() / self.groups;
        let grouped = x.reshape(&[dims[0], self.groups, per_group])?;
        let mean = grouped.mean(&[2], true)?;
        let centered = grouped.sub(&mean)?;
        let var = centered.mul(&centered)?.mean(&[2], true)?;
        let normalised = centered.mul(&var.add_scalar(self.eps)?.rsqrt()?)?;
        let mut view = vec![1; dims.len()];
        view[1] = channels;
        let scaled = normalised
            .reshape(&dims)?
            .mul(&self.gamma.reshape(&view)?)?;
        Ok(scaled.add(&self.beta.reshape(&view)?)?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("weight".to_string(), self.gamma.clone()),
            ("bias".to_string(), self.beta.clone()),
        ]
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.gamma = moved(&self.gamma, device)?;
        self.beta = moved(&self.beta, device)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::{check_device, check_numeric, input};
    use crate::nn::autodiff_result;

    #[test]
    fn gradients_match_finite_differences_and_groups_are_validated() {
        let op = |v: &[Var]| {
            let layer = GroupNorm::from_parts(v[1].clone(), v[2].clone(), 2, 1e-5);
            autodiff_result(layer.forward(&v[0]))
        };
        let inputs = [
            input(&[2, 4, 3, 2], 1, -1.0, 1.0),
            input(&[4], 2, 0.5, 1.5),
            input(&[4], 3, -0.5, 0.5),
        ];
        check_numeric(&op, &inputs, 1e-5);
        check_device(&op, &inputs, DType::F32, 2e-3);
        assert!(matches!(
            GroupNorm::new(3, 4, 1e-5, DType::F32, &Device::cpu()),
            Err(NnError::GroupsDoNotDivide { .. })
        ));
    }
}
