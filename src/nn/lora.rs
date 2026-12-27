use numina::DType;
use std::hash::{Hash, Hasher};

use super::error::NnResult;
use super::functional;
use super::init::{Init, fold_seed};
use super::linear::Linear;
use super::module::Module;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeResult, join};

/// Low-rank adapter around a [`Linear`]: `base(x) + scale * B(A(x))` with `a` shaped
/// `[rank, in]` and `b` `[out, rank]`. `b` starts at zero, so a new adapter leaves the
/// layer unchanged. To train only the adapters, differentiate with respect to `a` and `b`
/// and pass the layer as a non-differentiated argument. Mixed precision: the adapters
/// are `f32` whatever the base dtype, and their branch runs in `f32` before being cast to
/// the dtype of `x`.
#[derive(Debug, Clone)]
pub struct Lora {
    pub base: Linear,
    pub a: Tensor,
    pub b: Tensor,
    pub scale: f64,
}

impl Lora {
    /// Adapter of `rank` with scale `alpha / rank` around `base`. `a` is drawn uniform in
    /// `±1/sqrt(in)` from `seed`.
    pub fn new(base: Linear, rank: usize, alpha: f64, seed: u64) -> NnResult<Lora> {
        let device = base.weight.device();
        let (out, inp) = (base.weight.dims()[0], base.weight.dims()[1]);
        let bound = 1.0 / (inp.max(1) as f64).sqrt();
        let init = Init::Uniform {
            low: -bound,
            high: bound,
        };
        let a = init.tensor(&[rank, inp], DType::F32, fold_seed(seed, 0), &device)?;
        let b = Init::Zeros.tensor(&[out, rank], DType::F32, 0, &device)?;
        Ok(Lora {
            base,
            a,
            b,
            scale: alpha / rank.max(1) as f64,
        })
    }

    /// A plain layer with `scale * B A` folded into the weight, in the base dtype.
    pub fn merged(&self) -> NnResult<Linear> {
        let weight = &self.base.weight;
        let delta = self.b.matmul(&self.a)?.mul_scalar(self.scale)?;
        let merged = weight
            .to_dtype(DType::F32)?
            .add(&delta)?
            .to_dtype(weight.dtype())?;
        Ok(Linear {
            weight: merged,
            bias: self.base.bias.clone(),
        })
    }
}

impl Tree for Lora {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.base.leaves(out);
        out.push(self.a.clone());
        out.push(self.b.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Lora> {
        Ok(Lora {
            base: self.base.rebuild(leaves)?,
            a: self.a.rebuild(leaves)?,
            b: self.b.rebuild(leaves)?,
            scale: self.scale,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.base.names(prefix, out);
        out.push(join(prefix, "lora_A.weight"));
        out.push(join(prefix, "lora_B.weight"));
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.base.statics(state);
        self.scale.to_bits().hash(&mut state);
    }
}

impl Module for Lora {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        let base = self.base.forward(x)?;
        let wide = x.to_dtype(DType::F32)?;
        let low = functional::linear(&wide, &self.a, None)?;
        let branch = functional::linear(&low, &self.b, None)?.mul_scalar(self.scale)?;
        Ok(base.add(&branch.to_dtype(x.dtype())?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::nn::NnError;
    use crate::trace::value_and_grad;
    use crate::tree::names;

    #[test]
    fn adapters_train_and_merge() {
        let cpu = Device::cpu();
        let base = Linear::new(6, 4, true, 1, DType::F32, &cpu).unwrap();
        let plain = base.weight.to_vec::<f32>().unwrap();
        let mut lora = Lora::new(base, 2, 4.0, 3).unwrap();
        assert_eq!(
            names(&lora),
            ["weight", "bias", "lora_A.weight", "lora_B.weight"]
        );
        let data: Vec<f32> = (0..18).map(|i| (i as f32 * 0.3).cos()).collect();
        let x = Tensor::from_vec(data, &[3, 6], &cpu).unwrap();
        let loss = |ab: &(Tensor, Tensor), (layer, x): &(Lora, Tensor)| -> NnResult<Tensor> {
            let adapted = Lora {
                a: ab.0.clone(),
                b: ab.1.clone(),
                ..layer.clone()
            };
            let out = adapted.forward(x)?;
            Ok(out.mul(&out)?.sum_all()?)
        };
        let ab = (lora.a.clone(), lora.b.clone());
        let (_, (ga, gb)) =
            value_and_grad::<_, _, NnError>(loss)(&ab, &(lora.clone(), x.clone())).unwrap();
        assert_eq!((ga.dims(), gb.dims()), (lora.a.dims(), lora.b.dims()));
        assert!(gb.to_vec::<f32>().unwrap().iter().any(|&g| g != 0.0));
        lora.b = Tensor::from_vec(vec![0.5f32; 8], &[4, 2], &cpu).unwrap();
        let want = lora.forward(&x).unwrap().to_vec::<f32>().unwrap();
        let merged = lora.merged().unwrap();
        assert_ne!(merged.weight.to_vec::<f32>().unwrap(), plain);
        let got = merged.forward(&x).unwrap().to_vec::<f32>().unwrap();
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-5));
    }
}
