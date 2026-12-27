use numina::DType;
use std::hash::{Hash, Hasher};

use super::error::{NnError, NnResult};
use super::functional;
use super::init::fold_seed;
use super::linear::Linear;
use super::module::Module;
use crate::device::Device;
use crate::tensor::{AttentionConfig, AttentionPath, Tensor};
use crate::tree::{Mapper, Tree, TreeResult};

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
        return Ok(zeros.masked_fill(mask, MASKED)?);
    }
    Ok(mask.to_dtype(dtype)?)
}

/// Multi-head scaled dot-product attention over `[batch, time, embd]` with separate
/// query, key, value and output projections. Keys and values may have their own feature
/// widths, read from the projection weights. [`forward`](Module::forward) attends `x` to
/// itself; [`attend`](Self::attend) takes distinct queries and keys and masks, and
/// [`attend_weights`](Self::attend_weights) also returns the attention weights. `path`
/// picks how [`functional::attention`] computes the scores.
#[derive(Debug, Clone)]
pub struct MultiheadAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
    pub heads: usize,
    pub path: AttentionPath,
}

/// Options of a [`MultiheadAttention`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiheadAttentionConfig {
    /// Projections with a bias.
    pub bias: bool,
    /// Features of the keys; `embd` when `None`.
    pub kdim: Option<usize>,
    /// Features of the values; `embd` when `None`.
    pub vdim: Option<usize>,
}

impl Default for MultiheadAttentionConfig {
    fn default() -> Self {
        MultiheadAttentionConfig {
            bias: true,
            kdim: None,
            vdim: None,
        }
    }
}

impl MultiheadAttention {
    /// Attention of `heads` heads over `embd` features; `embd` must be a multiple of
    /// `heads`. Each projection is seeded with its own [`fold_seed`] of `seed`.
    pub fn new(
        embd: usize,
        heads: usize,
        config: MultiheadAttentionConfig,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<MultiheadAttention> {
        let MultiheadAttentionConfig { bias, kdim, vdim } = config;
        if heads == 0 || embd % heads != 0 {
            return Err(NnError::HeadsDoNotDivide { embd, heads });
        }
        let linear = |inputs: usize, field: u32, outputs: usize| {
            Linear::new(inputs, outputs, bias, fold_seed(seed, field), dtype, device)
        };
        Ok(MultiheadAttention {
            q_proj: linear(embd, 0, embd)?,
            k_proj: linear(kdim.unwrap_or(embd), 1, embd)?,
            v_proj: linear(vdim.unwrap_or(embd), 2, embd)?,
            out_proj: linear(embd, 3, embd)?,
            heads,
            path: AttentionPath::default(),
        })
    }

    fn split(&self, x: &Tensor) -> NnResult<Tensor> {
        let dims = x.dims();
        let (b, t, c) = (dims[0], dims[1], dims[2]);
        Ok(x.reshape(&[b, t, self.heads, c / self.heads])?
            .permute(&[0, 2, 1, 3])?)
    }

    /// Attention of `q`, shaped `[batch, tq, embd]`, over `k`, shaped `[batch, tk, kdim]`,
    /// and `v`, shaped `[batch, tk, vdim]`.
    pub fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        masks: &AttentionMasks,
    ) -> NnResult<Tensor> {
        Ok(self.run(q, k, v, masks, None)?.0)
    }

    /// [`attend`](Self::attend) with the softmax weights, shaped `[batch, heads, tq, tk]`,
    /// or `[batch, tq, tk]` averaged over the heads when `average_heads`. The weights
    /// need the whole score matrix, so this always runs composed, whatever `path` says.
    pub fn attend_weights(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        masks: &AttentionMasks,
        average_heads: bool,
    ) -> NnResult<(Tensor, Tensor)> {
        let (out, weights) = self.run(q, k, v, masks, Some(average_heads))?;
        let weights = weights.ok_or(NnError::InvalidConfig {
            module: "MultiheadAttention",
            field: "weights",
        })?;
        Ok((out, weights))
    }

    fn run(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        masks: &AttentionMasks,
        weights: Option<bool>,
    ) -> NnResult<(Tensor, Option<Tensor>)> {
        let width = |layer: &Linear| layer.weight.dims().get(1).copied().unwrap_or(0);
        let (embd, kdim, vdim) = (
            width(&self.q_proj),
            width(&self.k_proj),
            width(&self.v_proj),
        );
        if self.heads == 0 || embd % self.heads != 0 {
            return Err(NnError::HeadsDoNotDivide {
                embd,
                heads: self.heads,
            });
        }
        let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
        if qd.len() != 3
            || kd.len() != 3
            || vd.len() != 3
            || qd[0] != kd[0]
            || vd[..2] != kd[..2]
            || qd[2] != embd
            || kd[2] != kdim
            || vd[2] != vdim
        {
            return Err(NnError::InvalidInput {
                module: "MultiheadAttention",
                dims: kd.to_vec(),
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
                dims: kd.to_vec(),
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
        let hidden = |device| -> NnResult<Tensor> {
            let future =
                Tensor::triangle_mask(tq, tk, (tk + 1) as isize - tq as isize, false, device)?;
            additive(&future, dtype)
        };
        let padding = masks
            .key_padding
            .as_ref()
            .map(|m| -> NnResult<Tensor> { Ok(additive(m, dtype)?.reshape(&[b, 1, tk])?) })
            .transpose()?;
        let (attended, weights) = match weights {
            None => {
                let mut mask = attn;
                let causal = masks.causal && tk >= tq;
                if masks.causal && !causal {
                    let future = hidden(&q.device())?;
                    mask = Some(match mask {
                        Some(m) => m.add(&future)?,
                        None => future,
                    });
                }
                if let Some(padding) = padding {
                    let base = match mask {
                        Some(m) => m,
                        None => Tensor::zeros(&[tq, tk], dtype, &q.device())?,
                    };
                    mask = Some(padding.add(&base)?);
                }
                let config = AttentionConfig {
                    causal,
                    scale: Some(scale),
                    mask: mask.as_ref(),
                    path: self.path,
                    ..AttentionConfig::default()
                };
                (functional::attention(&q, &k, &v, &config)?, None)
            }
            Some(average) => {
                let mut scores = q.matmul(&k.transpose(2, 3)?)?.mul_scalar(scale)?;
                if let Some(attn) = attn {
                    scores = scores.add(&attn)?;
                }
                if masks.causal {
                    scores = scores.add(&hidden(&scores.device())?)?;
                }
                if let Some(padding) = padding {
                    scores = scores.add(&padding.unsqueeze(1)?)?;
                }
                let probs = scores.softmax(3)?;
                let out = probs.matmul(&v)?;
                let shown = if average {
                    probs.mean(&[1], false)?
                } else {
                    probs
                };
                (out, Some(shown))
            }
        };
        let merged = attended.permute(&[0, 2, 1, 3])?.contiguous()?.reshape(&[
            b,
            tq,
            self.heads * attended.dims()[3],
        ])?;
        Ok((self.out_proj.forward(&merged)?, weights))
    }
}

impl Tree for MultiheadAttention {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<MultiheadAttention> {
        Ok(MultiheadAttention {
            q_proj: m.field("q_proj", &self.q_proj)?,
            k_proj: m.field("k_proj", &self.k_proj)?,
            v_proj: m.field("v_proj", &self.v_proj)?,
            out_proj: m.field("out_proj", &self.out_proj)?,
            heads: self.heads,
            path: self.path,
        })
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.q_proj.statics(state);
        self.k_proj.statics(state);
        self.v_proj.statics(state);
        self.out_proj.statics(state);
        self.heads.hash(&mut state);
        self.path.hash(&mut state);
    }
}

impl Module for MultiheadAttention {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        self.attend(x, x, x, &AttentionMasks::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::check::{check_device, check_numeric, input, tensor};
    use crate::tree::names;

    #[test]
    fn gradients_match_finite_differences_with_masks() {
        let cpu = Device::cpu();
        let padding =
            Tensor::from_vec(vec![false, false, true, false, false, false], &[2, 3], &cpu).unwrap();
        let attn = tensor(&input(&[2, 3], 9, -1.0, 1.0), DType::F32, &cpu);
        for use_padding in [true, false] {
            let op = |v: &[Tensor]| {
                let layer = MultiheadAttention::new(
                    4,
                    2,
                    MultiheadAttentionConfig::default(),
                    1,
                    v[0].dtype(),
                    &v[0].device(),
                )
                .unwrap();
                let device = v[0].device();
                let masks = AttentionMasks {
                    attn: Some(attn.to_dtype(v[0].dtype()).unwrap().to(&device).unwrap()),
                    key_padding: use_padding.then(|| padding.to(&device).unwrap()),
                    causal: !use_padding,
                };
                layer.attend(&v[0], &v[1], &v[2], &masks)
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
        let layer = MultiheadAttention::new(
            4,
            2,
            MultiheadAttentionConfig::default(),
            3,
            DType::F32,
            &cpu,
        )
        .unwrap();
        let make = |last: f32| {
            let mut data: Vec<f32> = (0..12).map(|i| (i as f32 * 0.3).sin()).collect();
            data[11] = last;
            data[10] = last;
            Tensor::from_vec(data, &[1, 3, 4], &cpu).unwrap()
        };
        let masks = AttentionMasks {
            attn: None,
            key_padding: Some(Tensor::from_vec(vec![false, false, true], &[1, 3], &cpu).unwrap()),
            causal: false,
        };
        let (a, b) = (make(0.0), make(5.0));
        let out = |x: &Tensor| {
            let q = Tensor::ones(&[1, 1, 4], DType::F32, &cpu).unwrap();
            let y = layer.attend(&q, x, x, &masks).unwrap();
            y.to_vec::<f32>().unwrap()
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
            MultiheadAttention::new(
                4,
                3,
                MultiheadAttentionConfig::default(),
                1,
                DType::F32,
                &cpu
            ),
            Err(NnError::HeadsDoNotDivide { .. })
        ));
        let names = names(&layer);
        assert_eq!(names.len(), 8);
        assert_eq!(names[..2], ["q_proj.weight", "q_proj.bias"]);
        assert_eq!(names[7], "out_proj.bias");
    }

    #[test]
    fn causal_flag_hides_later_keys_and_weights_sum_to_one() {
        let cpu = Device::cpu();
        let layer = MultiheadAttention::new(
            4,
            2,
            MultiheadAttentionConfig {
                kdim: Some(3),
                vdim: Some(5),
                ..MultiheadAttentionConfig::default()
            },
            7,
            DType::F32,
            &cpu,
        )
        .unwrap();
        let data = |n: usize, w: usize, seed: f32| {
            let values: Vec<f32> = (0..n * w).map(|i| (i as f32 * seed).sin()).collect();
            Tensor::from_vec(values, &[1, n, w], &cpu).unwrap()
        };
        let (q, k, v) = (data(3, 4, 0.3), data(3, 3, 0.5), data(3, 5, 0.7));
        let masks = AttentionMasks {
            causal: true,
            ..AttentionMasks::default()
        };
        let (out, weights) = layer.attend_weights(&q, &k, &v, &masks, false).unwrap();
        assert_eq!(out.dims(), [1, 3, 4]);
        assert_eq!(weights.dims(), [1, 2, 3, 3]);
        let w = weights.to_vec::<f32>().unwrap();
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
