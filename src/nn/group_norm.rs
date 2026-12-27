use numina::DType;
use std::hash::{Hash, Hasher};

use super::error::{NnError, NnResult};
use super::functional::group_norm;
use super::init::Init;
use super::module::Module;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeResult, join};

/// Normalisation of `[n, c, ..]` over each of `groups` channel groups and the spatial
/// axes, with a learned per-channel scale and shift.
#[derive(Debug, Clone)]
pub struct GroupNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub groups: usize,
    pub eps: f64,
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
        Ok(GroupNorm {
            weight: Init::Ones.tensor(&[channels], dtype, 0, device)?,
            bias: Init::Zeros.tensor(&[channels], dtype, 0, device)?,
            groups,
            eps,
        })
    }
}

impl Tree for GroupNorm {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
        out.push(self.bias.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<GroupNorm> {
        Ok(GroupNorm {
            weight: self.weight.rebuild(leaves)?,
            bias: self.bias.rebuild(leaves)?,
            groups: self.groups,
            eps: self.eps,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(join(prefix, "weight"));
        out.push(join(prefix, "bias"));
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.groups.hash(&mut state);
        self.eps.to_bits().hash(&mut state);
    }
}

impl Module for GroupNorm {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        group_norm(x, self.groups, &self.weight, &self.bias, self.eps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::check::{check_device, check_numeric, input};
    use crate::tree::names;

    #[test]
    fn gradients_match_finite_differences_and_groups_are_validated() {
        let op = |v: &[Tensor]| {
            let layer = GroupNorm {
                weight: v[1].clone(),
                bias: v[2].clone(),
                groups: 2,
                eps: 1e-5,
            };
            layer.forward(&v[0])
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
        let layer = GroupNorm::new(2, 4, 1e-5, DType::F32, &Device::cpu()).unwrap();
        assert_eq!(names(&layer), ["weight", "bias"]);
    }
}
