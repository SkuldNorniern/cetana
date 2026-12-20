use numina::DType;

use super::error::NnResult;
use super::init::Init;
use super::linear::Linear;
use super::module::{Module, moved};
use crate::autodiff::{Var, functional};
use crate::device::Device;

/// Low-rank adapter around a frozen [`Linear`]: `base(x) + scale * B(A(x))` with `A`
/// `[rank, in]` and `B` `[out, rank]`. `B` starts at zero, so a new adapter leaves the
/// layer unchanged. Mixed precision: the adapters are `f32` whatever the base dtype, and
/// their branch runs in `f32` before being cast to the dtype of `x`.
#[derive(Debug)]
pub struct Lora {
    base: Linear,
    a: Var,
    b: Var,
    scale: f64,
}

impl Lora {
    /// Adapter of `rank` with scale `alpha / rank` around `base`, whose weight is detached
    /// from training. `A` is drawn uniform in `±1/sqrt(in)` from `seed`.
    pub fn new(base: Linear, rank: usize, alpha: f64, seed: u64) -> NnResult<Lora> {
        let weight = base.weight().value();
        let device = weight.device();
        let (out, inp) = (weight.dims()[0], weight.dims()[1]);
        let bound = 1.0 / (inp.max(1) as f64).sqrt();
        let init = Init::Uniform {
            low: -bound,
            high: bound,
        };
        let a = init.tensor(&[rank, inp], DType::F32, seed, &device)?;
        let b = Init::Zeros.tensor(&[out, rank], DType::F32, 0, &device)?;
        let base = Linear::from_parts(
            Var::new(weight),
            base.bias().map(|bias| Var::new(bias.value())),
        );
        Ok(Lora {
            base,
            a: Var::parameter(a),
            b: Var::parameter(b),
            scale: alpha / rank.max(1) as f64,
        })
    }

    /// The trainable `A` and `B`.
    pub fn adapters(&self) -> Vec<Var> {
        vec![self.a.clone(), self.b.clone()]
    }

    /// A plain layer with `scale * B A` folded into the weight, in the base dtype.
    pub fn merged(&self) -> NnResult<Linear> {
        let weight = self.base.weight().value();
        let delta = self
            .b
            .value()
            .matmul(&self.a.value())?
            .mul_scalar(self.scale)?;
        let merged = weight
            .to_dtype(DType::F32)?
            .add(&delta)?
            .to_dtype(weight.dtype())?;
        Ok(Linear::from_parts(
            Var::new(merged),
            self.base.bias().map(|bias| Var::new(bias.value())),
        ))
    }
}

impl Module for Lora {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let base = self.base.forward(x)?;
        let wide = x.to_dtype(DType::F32)?;
        let low = functional::linear(&wide, &self.a, None)?;
        let branch = functional::linear(&low, &self.b, None)?.mul_scalar(self.scale)?;
        Ok(base.add(&branch.to_dtype(x.dtype())?)?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        let mut params = self.base.parameters();
        params.push(("lora_A.weight".to_string(), self.a.clone()));
        params.push(("lora_B.weight".to_string(), self.b.clone()));
        params
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.base.to(device)?;
        self.a = moved(&self.a, device)?;
        self.b = moved(&self.b, device)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    #[test]
    fn adapter_trains_only_itself_and_merges() {
        let cpu = Device::cpu();
        let base = Linear::new(6, 4, true, 1, DType::F32, &cpu).unwrap();
        let plain = base.weight().value().to_vec::<f32>().unwrap();
        let lora = Lora::new(base, 2, 4.0, 3).unwrap();
        let data: Vec<f32> = (0..18).map(|i| (i as f32 * 0.3).cos()).collect();
        let x = Var::new(Tensor::from_vec(data, &[3, 6], &cpu).unwrap());
        let out = lora.forward(&x).unwrap();
        out.mul(&out)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        let params = lora.parameters();
        assert_eq!(params.len(), 4);
        assert!(params[0].1.grad().is_none() && params[1].1.grad().is_none());
        assert!(lora.adapters().iter().all(|p| p.grad().is_some()));
        let b = Tensor::from_vec(vec![0.5f32; 8], &[4, 2], &cpu).unwrap();
        lora.b.set_value(b).unwrap();
        let want = lora.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        let merged = lora.merged().unwrap();
        assert_ne!(merged.weight().value().to_vec::<f32>().unwrap(), plain);
        let got = merged.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-5));
    }
}
