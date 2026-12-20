use numina::DType;

use super::error::{NnError, NnResult};
use super::linear::Linear;
use super::module::Module;
use crate::autodiff::{Var, functional};
use crate::device::Device;
use crate::tensor::Tensor;

const MASKED: f64 = -1e9;

/// Masks for [`MultiheadAttention`]. A bool mask hides the positions that are true; a
/// float mask is added to the scores.
#[derive(Debug, Clone, Default)]
pub struct AttentionMasks {
    /// `[tq, tk]`, shared by every batch row.
    pub attn: Option<Tensor>,
    /// `[batch, tk]`, one row per sequence of keys.
    pub key_padding: Option<Tensor>,
}

fn additive(mask: &Tensor, dtype: DType) -> NnResult<Tensor> {
    if mask.dtype() == DType::Bool {
        let zeros = Tensor::zeros(mask.dims(), dtype, &mask.device())?;
        return Ok(mask.masked_fill(&zeros, MASKED)?);
    }
    Ok(mask.to_dtype(dtype)?)
}

/// Multi-head scaled dot-product attention over `[batch, time, embd]` with separate
/// query, key, value and output projections, without a causal restriction.
/// [`forward`](Module::forward) attends `x` to itself; [`attend`](Self::attend) takes
/// distinct queries and keys and masks.
#[derive(Debug)]
pub struct MultiheadAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    heads: usize,
}

impl MultiheadAttention {
    /// Attention of `heads` heads over `embd` features; `embd` must be a multiple of
    /// `heads`. Seeds `seed` to `seed + 6` initialise the projections.
    pub fn new(
        embd: usize,
        heads: usize,
        bias: bool,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<MultiheadAttention> {
        if heads == 0 || embd % heads != 0 {
            return Err(NnError::HeadsDoNotDivide { embd, heads });
        }
        let linear = |offset: u64| Linear::new(embd, embd, bias, seed + offset, dtype, device);
        Ok(MultiheadAttention {
            q_proj: linear(0)?,
            k_proj: linear(2)?,
            v_proj: linear(4)?,
            out_proj: linear(6)?,
            heads,
        })
    }

    fn split(&self, x: &Var) -> NnResult<Var> {
        let dims = x.dims();
        let (b, t, c) = (dims[0], dims[1], dims[2]);
        Ok(x.reshape(&[b, t, self.heads, c / self.heads])?
            .permute(&[0, 2, 1, 3])?)
    }

    /// Attention of `q`, shaped `[batch, tq, embd]`, over `k` and `v`, shaped
    /// `[batch, tk, embd]`.
    pub fn attend(&self, q: &Var, k: &Var, v: &Var, masks: &AttentionMasks) -> NnResult<Var> {
        let (qd, kd) = (q.dims(), k.dims());
        if qd.len() != 3 || kd.len() != 3 || qd[0] != kd[0] || v.dims() != kd {
            return Err(NnError::InvalidInput {
                module: "MultiheadAttention",
                dims: kd,
            });
        }
        let (b, tq, tk) = (qd[0], qd[1], kd[1]);
        let attn_shape_ok = masks.attn.as_ref().is_none_or(|m| m.dims() == [tq, tk]);
        let padding_shape_ok = masks
            .key_padding
            .as_ref()
            .is_none_or(|m| m.dims() == [b, tk]);
        if !attn_shape_ok || !padding_shape_ok {
            return Err(NnError::InvalidInput {
                module: "MultiheadAttention mask",
                dims: kd,
            });
        }
        let q = self.split(&self.q_proj.forward(q)?)?;
        let k = self.split(&self.k_proj.forward(k)?)?;
        let v = self.split(&self.v_proj.forward(v)?)?;
        let scale = 1.0 / (q.dims()[3] as f64).sqrt();
        let dtype = q.dtype();
        let attn = masks
            .attn
            .as_ref()
            .map(|m| additive(m, dtype))
            .transpose()?;
        let attended = if masks.key_padding.is_none() && functional::attention_is_fused(&q, &k) {
            functional::attention(&q, &k, &v, attn.as_ref(), false, scale)?
        } else {
            let mut scores = q.matmul(&k.transpose(2, 3)?)?.mul_scalar(scale)?;
            if let Some(attn) = attn {
                scores = scores.add(&Var::new(attn))?;
            }
            if let Some(padding) = &masks.key_padding {
                let padding = additive(padding, dtype)?.reshape(&[b, 1, 1, tk])?;
                scores = scores.add(&Var::new(padding))?;
            }
            scores.softmax(3)?.matmul(&v)?
        };
        let merged = attended.permute(&[0, 2, 1, 3])?.contiguous()?.reshape(&[
            b,
            tq,
            self.heads * attended.dims()[3],
        ])?;
        self.out_proj.forward(&merged)
    }
}

impl Module for MultiheadAttention {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        self.attend(x, x, x, &AttentionMasks::default())
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("q_proj".to_string(), &self.q_proj as &dyn Module),
            ("k_proj".to_string(), &self.k_proj),
            ("v_proj".to_string(), &self.v_proj),
            ("out_proj".to_string(), &self.out_proj),
        ]
    }

    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![
            ("q_proj".to_string(), &mut self.q_proj as &mut dyn Module),
            ("k_proj".to_string(), &mut self.k_proj),
            ("v_proj".to_string(), &mut self.v_proj),
            ("out_proj".to_string(), &mut self.out_proj),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::{check_device, check_numeric, input, tensor};
    use crate::nn::autodiff_result;

    #[test]
    fn gradients_match_finite_differences_with_masks() {
        let cpu = Device::cpu();
        let padding =
            Tensor::from_vec(vec![false, false, true, false, false, false], &[2, 3], &cpu).unwrap();
        let attn = tensor(&input(&[2, 3], 9, -1.0, 1.0), DType::F32, &cpu);
        for use_padding in [true, false] {
            let op = |v: &[Var]| {
                let layer =
                    MultiheadAttention::new(4, 2, true, 1, v[0].dtype(), &v[0].device()).unwrap();
                let device = v[0].device();
                let masks = AttentionMasks {
                    attn: Some(attn.to_dtype(v[0].dtype()).unwrap().to(&device).unwrap()),
                    key_padding: use_padding.then(|| padding.to(&device).unwrap()),
                };
                autodiff_result(layer.attend(&v[0], &v[1], &v[2], &masks))
            };
            let inputs = [
                input(&[2, 2, 4], 1, -1.0, 1.0),
                input(&[2, 3, 4], 2, -1.0, 1.0),
                input(&[2, 3, 4], 3, -1.0, 1.0),
            ];
            check_numeric(&op, &inputs, 1e-5);
            check_device(&op, &inputs, DType::F32, 5e-3);
        }
    }

    #[test]
    fn padded_keys_do_not_influence_the_output() {
        let cpu = Device::cpu();
        let layer = MultiheadAttention::new(4, 2, true, 3, DType::F32, &cpu).unwrap();
        let make = |last: f32| {
            let mut data: Vec<f32> = (0..12).map(|i| (i as f32 * 0.3).sin()).collect();
            data[11] = last;
            data[10] = last;
            Var::new(Tensor::from_vec(data, &[1, 3, 4], &cpu).unwrap())
        };
        let masks = AttentionMasks {
            attn: None,
            key_padding: Some(Tensor::from_vec(vec![false, false, true], &[1, 3], &cpu).unwrap()),
        };
        let (a, b) = (make(0.0), make(5.0));
        let out = |x: &Var| {
            let q = Var::new(Tensor::ones(&[1, 1, 4], DType::F32, &cpu).unwrap());
            layer
                .attend(&q, x, x, &masks)
                .unwrap()
                .value()
                .to_vec::<f32>()
                .unwrap()
        };
        assert_eq!(out(&a), out(&b));
        let open = layer
            .attend(&a, &a, &a, &AttentionMasks::default())
            .unwrap();
        assert_eq!(open.dims(), [1, 3, 4]);
        let wrong = AttentionMasks {
            attn: Some(Tensor::zeros(&[2, 2], DType::F32, &cpu).unwrap()),
            key_padding: None,
        };
        assert!(matches!(
            layer.attend(&a, &a, &a, &wrong),
            Err(NnError::InvalidInput { .. })
        ));
        assert!(matches!(
            MultiheadAttention::new(4, 3, true, 1, DType::F32, &cpu),
            Err(NnError::HeadsDoNotDivide { .. })
        ));
    }
}
