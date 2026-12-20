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
    /// Query `i` sees keys up to `i + tk - tq`, the last query seeing every key.
    pub causal: bool,
}

fn additive(mask: &Tensor, dtype: DType) -> NnResult<Tensor> {
    if mask.dtype() == DType::Bool {
        let zeros = Tensor::zeros(mask.dims(), dtype, &mask.device())?;
        return Ok(mask.masked_fill(&zeros, MASKED)?);
    }
    Ok(mask.to_dtype(dtype)?)
}

/// Multi-head scaled dot-product attention over `[batch, time, embd]` with separate
/// query, key, value and output projections. Keys and values may have their own feature
/// widths. [`forward`](Module::forward) attends `x` to itself; [`attend`](Self::attend)
/// takes distinct queries and keys and masks, and [`attend_weights`](Self::attend_weights)
/// also returns the attention weights.
#[derive(Debug)]
pub struct MultiheadAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    heads: usize,
    embd: usize,
    kdim: usize,
    vdim: usize,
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
        MultiheadAttention::with_kv_dims(embd, embd, embd, heads, bias, seed, dtype, device)
    }

    /// Like [`new`](Self::new) for keys of `kdim` features and values of `vdim`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_kv_dims(
        embd: usize,
        kdim: usize,
        vdim: usize,
        heads: usize,
        bias: bool,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<MultiheadAttention> {
        if heads == 0 || embd % heads != 0 {
            return Err(NnError::HeadsDoNotDivide { embd, heads });
        }
        let linear = |inputs: usize, offset: u64, outputs: usize| {
            Linear::new(inputs, outputs, bias, seed + offset, dtype, device)
        };
        Ok(MultiheadAttention {
            q_proj: linear(embd, 0, embd)?,
            k_proj: linear(kdim, 2, embd)?,
            v_proj: linear(vdim, 4, embd)?,
            out_proj: linear(embd, 6, embd)?,
            heads,
            embd,
            kdim,
            vdim,
        })
    }

    fn split(&self, x: &Var) -> NnResult<Var> {
        let dims = x.dims();
        let (b, t, c) = (dims[0], dims[1], dims[2]);
        Ok(x.reshape(&[b, t, self.heads, c / self.heads])?
            .permute(&[0, 2, 1, 3])?)
    }

    /// Attention of `q`, shaped `[batch, tq, embd]`, over `k`, shaped `[batch, tk, kdim]`,
    /// and `v`, shaped `[batch, tk, vdim]`.
    pub fn attend(&self, q: &Var, k: &Var, v: &Var, masks: &AttentionMasks) -> NnResult<Var> {
        Ok(self.run(q, k, v, masks, None)?.0)
    }

    /// [`attend`](Self::attend) with the softmax weights, shaped `[batch, heads, tq, tk]`,
    /// or `[batch, tq, tk]` averaged over the heads when `average_heads`.
    pub fn attend_weights(
        &self,
        q: &Var,
        k: &Var,
        v: &Var,
        masks: &AttentionMasks,
        average_heads: bool,
    ) -> NnResult<(Var, Var)> {
        let (out, weights) = self.run(q, k, v, masks, Some(average_heads))?;
        let weights = weights.ok_or(NnError::InvalidConfig {
            module: "MultiheadAttention",
            field: "weights",
        })?;
        Ok((out, weights))
    }

    fn run(
        &self,
        q: &Var,
        k: &Var,
        v: &Var,
        masks: &AttentionMasks,
        weights: Option<bool>,
    ) -> NnResult<(Var, Option<Var>)> {
        let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
        if qd.len() != 3
            || kd.len() != 3
            || vd.len() != 3
            || qd[0] != kd[0]
            || vd[..2] != kd[..2]
            || qd[2] != self.embd
            || kd[2] != self.kdim
            || vd[2] != self.vdim
        {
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
        let fused = masks.key_padding.is_none()
            && weights.is_none()
            && (!masks.causal || tk >= tq)
            && functional::attention_is_fused(&q, &k);
        let (attended, weights) = if fused {
            let out = functional::attention(&q, &k, &v, attn.as_ref(), masks.causal, scale)?;
            (out, None)
        } else {
            let mut scores = q.matmul(&k.transpose(2, 3)?)?.mul_scalar(scale)?;
            if let Some(attn) = attn {
                scores = scores.add(&Var::new(attn))?;
            }
            if masks.causal {
                let hidden = Tensor::triangle_mask(
                    tq,
                    tk,
                    (tk + 1) as isize - tq as isize,
                    false,
                    &scores.device(),
                )?;
                scores = scores.add(&Var::new(additive(&hidden, dtype)?))?;
            }
            if let Some(padding) = &masks.key_padding {
                let padding = additive(padding, dtype)?.reshape(&[b, 1, 1, tk])?;
                scores = scores.add(&Var::new(padding))?;
            }
            let probs = scores.softmax(3)?;
            let out = probs.matmul(&v)?;
            let shown = match weights {
                Some(true) => Some(probs.mean(&[1], false)?),
                Some(false) => Some(probs),
                None => None,
            };
            (out, shown)
        };
        let merged = attended.permute(&[0, 2, 1, 3])?.contiguous()?.reshape(&[
            b,
            tq,
            self.heads * attended.dims()[3],
        ])?;
        Ok((self.out_proj.forward(&merged)?, weights))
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
                    causal: !use_padding,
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
            causal: false,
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
            causal: false,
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

    #[test]
    fn causal_flag_hides_later_keys_and_weights_sum_to_one() {
        let cpu = Device::cpu();
        let layer =
            MultiheadAttention::with_kv_dims(4, 3, 5, 2, true, 7, DType::F32, &cpu).unwrap();
        let data = |n: usize, w: usize, seed: f32| {
            let values: Vec<f32> = (0..n * w).map(|i| (i as f32 * seed).sin()).collect();
            Var::new(Tensor::from_vec(values, &[1, n, w], &cpu).unwrap())
        };
        let (q, k, v) = (data(3, 4, 0.3), data(3, 3, 0.5), data(3, 5, 0.7));
        let masks = AttentionMasks {
            causal: true,
            ..AttentionMasks::default()
        };
        let (out, weights) = layer.attend_weights(&q, &k, &v, &masks, false).unwrap();
        assert_eq!(out.dims(), [1, 3, 4]);
        assert_eq!(weights.dims(), [1, 2, 3, 3]);
        let w = weights.value().to_vec::<f32>().unwrap();
        for row in 0..3 {
            let slice = &w[row * 3..row * 3 + 3];
            assert!((slice.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(slice[row + 1..].iter().all(|&p| p == 0.0));
        }
        let averaged = layer.attend_weights(&q, &k, &v, &masks, true).unwrap().1;
        assert_eq!(averaged.dims(), [1, 3, 3]);
        let bad_value = data(3, 4, 0.7);
        assert!(layer.attend(&q, &k, &bad_value, &masks).is_err());
    }
}
