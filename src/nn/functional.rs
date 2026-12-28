//! Layers as plain functions of tensors, differentiable under
//! [`value_and_grad`](crate::trace::value_and_grad).

use numina::DType;

pub use super::conv_transpose::conv_transpose2d;
use super::error::{NnError, NnResult};
pub use super::kda::kda;
pub use super::moe::{
    Dispatch, RouterConfig, RouterScore, Routing, dispatch, drop_over_capacity, permute, route,
    unpermute,
};
use crate::device::Device;
pub use crate::tensor::attention_variant::{AttentionConfig, AttentionPath};
use crate::tensor::{Conv2dSpec, RandomKind, Tensor};

/// `x @ w^T + bias` with `w` shaped `[out, in]` and `x` shaped `[.., in]`.
pub fn linear(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> NnResult<Tensor> {
    let wt = w.transpose(0, 1)?;
    Ok(match bias {
        Some(bias) => x.matmul_bias(&wt, bias)?,
        None => x.matmul(&wt)?,
    })
}

/// Cross-correlation of `x` with `w`, plus `bias` per output channel when given.
pub fn conv2d(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    spec: &Conv2dSpec,
) -> NnResult<Tensor> {
    let y = x.conv2d(w, spec)?;
    Ok(match bias {
        Some(bias) => y.add(&bias.reshape(&[1, bias.numel(), 1, 1])?)?,
        None => y,
    })
}

/// `silu(gate) * up`, the gate of SwiGLU feed-forward blocks.
pub fn swiglu(gate: &Tensor, up: &Tensor) -> NnResult<Tensor> {
    Ok(gate.silu()?.mul(up)?)
}

/// `gelu(gate) * up` with the tanh form of GELU, the gate of GeGLU feed-forward blocks.
pub fn geglu(gate: &Tensor, up: &Tensor) -> NnResult<Tensor> {
    Ok(gate.gelu()?.mul(up)?)
}

/// Normalise `x`, shaped `[n, c, ..]`, over each of `groups` channel groups and the
/// axes after the channels, then scale by `weight` and shift by `bias`, both `[c]`.
pub fn group_norm(
    x: &Tensor,
    groups: usize,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> NnResult<Tensor> {
    let dims = x.dims().to_vec();
    let channels = weight.numel();
    if dims.len() < 2 || dims[1] != channels || groups == 0 || channels % groups != 0 {
        return Err(NnError::InvalidInput {
            module: "group_norm",
            dims,
        });
    }
    let normalised = standardise_groups(x, groups, eps)?;
    let scaled = normalised.mul(&channel_view(weight, dims.len())?)?;
    Ok(scaled.add(&channel_view(bias, dims.len())?)?)
}

/// Each of `groups` channel groups of each row, with its trailing axes, to zero mean and
/// unit biased variance.
fn standardise_groups(x: &Tensor, groups: usize, eps: f64) -> NnResult<Tensor> {
    let dims = x.dims().to_vec();
    let per_group = dims[1..].iter().product::<usize>() / groups;
    let grouped = x.reshape(&[dims[0], groups, per_group])?;
    let mean = grouped.mean(&[2], true)?;
    let centered = grouped.sub(&mean)?;
    let var = centered.mul(&centered)?.mean(&[2], true)?;
    let normalised = centered.mul(&var.add_scalar(eps)?.rsqrt()?)?;
    Ok(normalised.reshape(&dims)?)
}

/// Normalise each channel of each row of `x`, shaped `[n, c, ..]` with at least one axis
/// after the channels, over those axes, then scale by `weight` and shift by `bias`, both
/// `[c]`, when given.
pub fn instance_norm(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> NnResult<Tensor> {
    let dims = x.dims();
    let fits = |t: Option<&Tensor>| t.is_none_or(|t| Some(&t.numel()) == dims.get(1));
    if dims.len() < 3 || dims[1] == 0 || !fits(weight) || !fits(bias) {
        return Err(NnError::InvalidInput {
            module: "instance_norm",
            dims: dims.to_vec(),
        });
    }
    let rank = dims.len();
    let mut y = standardise_groups(x, dims[1], eps)?;
    if let Some(weight) = weight {
        y = y.mul(&channel_view(weight, rank)?)?;
    }
    if let Some(bias) = bias {
        y = y.add(&channel_view(bias, rank)?)?;
    }
    Ok(y)
}

/// Normalise over the last axis, then scale by `gamma` and shift by `beta`.
pub fn layer_norm(x: &Tensor, gamma: &Tensor, beta: &Tensor, eps: f64) -> NnResult<Tensor> {
    Ok(x.layer_norm(gamma, beta, eps)?.0)
}

/// Scaled dot-product attention of `q` over `k` and `v`, all shaped
/// `[batch, heads, time, dim]`, under the masks, score changes and path of `config`.
/// Keys and values may have fewer heads than the queries, a divisor of them.
pub fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    config: &AttentionConfig<'_>,
) -> NnResult<Tensor> {
    let out = match config.path {
        AttentionPath::Composed => q.attention_composed(k, v, config)?,
        AttentionPath::Fused if config.is_plain() => {
            let scale = config
                .scale
                .unwrap_or(1.0 / (q.dims().last().copied().unwrap_or(1) as f64).sqrt());
            q.attention(k, v, config.mask, config.causal, scale)?.0
        }
        AttentionPath::Fused => q.attention_with(k, v, config)?.0,
    };
    Ok(out)
}

/// One step of a depthwise causal convolution of `x`, `[batch, time, channels]`, by
/// `weight`, `[channels, width]`, continuing from `ring`, `[batch, width - 1, channels]`,
/// the inputs before `x`. A set element of `reset`, `Bool [batch, time]`, starts a new
/// document there, hiding earlier inputs. Gives the output and the next ring; one kernel
/// on a device.
pub fn short_conv(
    x: &Tensor,
    weight: &Tensor,
    ring: &Tensor,
    reset: &Tensor,
) -> NnResult<(Tensor, Tensor)> {
    Ok(x.short_conv(weight, ring, reset)?)
}

/// Result of [`batch_norm_train`]: the normalised value and the statistics it used.
#[derive(Debug)]
pub struct BatchNorm {
    pub output: Tensor,
    /// Per-channel mean over the batch.
    pub mean: Tensor,
    /// Per-channel variance over the batch with the `n / (n - 1)` correction, as running
    /// statistics are updated with.
    pub var: Tensor,
}

fn channel_view(v: &Tensor, rank: usize) -> NnResult<Tensor> {
    let mut dims = vec![1; rank];
    dims[1] = v.numel();
    Ok(v.reshape(&dims)?)
}

fn channel_axes(rank: usize) -> Vec<usize> {
    (0..rank).filter(|&axis| axis != 1).collect()
}

fn channels_first(module: &'static str, x: &Tensor) -> NnResult<()> {
    if x.rank() < 2 {
        return Err(NnError::InvalidInput {
            module,
            dims: x.dims().to_vec(),
        });
    }
    Ok(())
}

/// Normalise `x`, shaped `[n, c, ..]`, with the mean and biased variance of each channel
/// over every other axis, then scale by `gamma` and shift by `beta`, both shaped `[c]`.
pub fn batch_norm_train(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f64,
) -> NnResult<BatchNorm> {
    channels_first("batch_norm", x)?;
    let dims = x.dims().to_vec();
    let rank = dims.len();
    let axes = channel_axes(rank);
    let mean = x.mean(&axes, true)?;
    let centered = x.sub(&mean)?;
    let var = centered.mul(&centered)?.mean(&axes, true)?;
    let normalised = centered.div(&var.add_scalar(eps)?.sqrt()?)?;
    let output = normalised
        .mul(&channel_view(gamma, rank)?)?
        .add(&channel_view(beta, rank)?)?;
    let count = dims.iter().product::<usize>() / dims[1].max(1);
    let correction = count as f64 / count.saturating_sub(1).max(1) as f64;
    Ok(BatchNorm {
        output,
        mean: mean.reshape(&[dims[1]])?,
        var: var.mul_scalar(correction)?.reshape(&[dims[1]])?,
    })
}

/// Normalise `x`, shaped `[n, c, ..]`, with fixed per-channel `mean` and `var` of shape
/// `[c]`, then scale by `gamma` and shift by `beta`.
pub fn batch_norm_eval(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    mean: &Tensor,
    var: &Tensor,
    eps: f64,
) -> NnResult<Tensor> {
    channels_first("batch_norm", x)?;
    let rank = x.rank();
    let mut shape = vec![1; rank];
    shape[1] = mean.numel();
    let mean = mean.reshape(&shape)?;
    let std = var.reshape(&shape)?.add_scalar(eps)?.sqrt()?;
    Ok(x.sub(&mean)?
        .div(&std)?
        .mul(&channel_view(gamma, rank)?)?
        .add(&channel_view(beta, rank)?)?)
}

/// Rows of `weight` selected by `ids`, shaped `ids.dims() + [dim]`.
///
/// `ids` is an `I32` tensor. A table on the device of `ids` is gathered there, so the
/// gradient reaches the table; a table in host memory serving ids on a device reads the
/// ids back, uploads only the selected rows and gives the table no gradient. To train a
/// large table sparsely, look its rows up outside the differentiated function and
/// differentiate with respect to the rows instead; see
/// [`RowGrad`](crate::optim::RowGrad).
pub fn embedding(weight: &Tensor, ids: &Tensor) -> NnResult<Tensor> {
    let &[_, dim] = weight.dims() else {
        return Err(NnError::InvalidInput {
            module: "embedding",
            dims: weight.dims().to_vec(),
        });
    };
    let mut shape = ids.dims().to_vec();
    shape.push(dim);
    let n = ids.numel();
    if weight.device() == Device::cpu() && ids.device() != Device::cpu() {
        if ids.dtype() != DType::I32 {
            return Err(NnError::InvalidInput {
                module: "embedding",
                dims: ids.dims().to_vec(),
            });
        }
        let host = ids.to_vec::<i32>()?;
        return Ok(weight.host_rows(&host, &ids.device())?.reshape(&shape)?);
    }
    let flat = ids.to(&weight.device())?.reshape(&[n, 1])?;
    let index = flat.broadcast_to(&[n, dim])?;
    Ok(weight.gather(&index, 0)?.reshape(&shape)?)
}

/// Zero each element with probability `p` and scale the rest by `1 / (1 - p)`, using a
/// mask from the stream named by `key`, an `I32` tensor from [`Tensor::random_key`] on the
/// device of `x`. A traced function that takes `key` as an argument draws a new mask for
/// each key.
pub fn dropout(x: &Tensor, p: f64, key: &Tensor) -> NnResult<Tensor> {
    if !(0.0..1.0).contains(&p) {
        return Err(NnError::InvalidProbability { p });
    }
    if p == 0.0 {
        return Ok(x.clone());
    }
    let mask = Tensor::random(RandomKind::Mask { p: p as f32 }, x.dims(), x.dtype(), key)?;
    Ok(x.mul(&mask)?)
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::nn::check::{
        Input, check_device, check_numeric, check_numeric_device, gpu, input, tensor, values,
    };
    use crate::nn::loss::{NllConfig, Reduction, cross_entropy, mse};
    use crate::trace::value_and_grad;

    fn ids(data: &[i32], dims: &[usize], device: &Device) -> Tensor {
        Tensor::from_slice(data, dims, device).unwrap()
    }

    #[test]
    fn composites_match_finite_differences() {
        let x = input(&[3, 5], 61, -1.0, 1.0);
        let gamma = input(&[5], 62, 0.5, 1.5);
        let beta = input(&[5], 63, -0.5, 0.5);
        check_numeric(
            &|v| layer_norm(&v[0], &v[1], &v[2], 1e-5),
            &[x, gamma, beta],
            1e-5,
        );
        let w = input(&[4, 5], 64, -1.0, 1.0);
        let b = input(&[4], 65, -1.0, 1.0);
        let x = input(&[2, 3, 5], 66, -1.0, 1.0);
        check_numeric(&|v| linear(&v[0], &v[1], Some(&v[2])), &[x, w, b], 1e-6);
        let table = input(&[6, 3], 67, -1.0, 1.0);
        let cpu = Device::cpu();
        let tokens = ids(&[5, 0, 5, 2], &[2, 2], &cpu);
        check_numeric(&|v| embedding(&v[0], &tokens), &[table], 1e-6);
        let logits = input(&[2, 3, 4], 68, -2.0, 2.0);
        let targets = ids(&[1, 0, 3, 3, 2, 1], &[2, 3], &cpu);
        check_numeric(
            &|v| cross_entropy(&v[0], &targets, &NllConfig::default()),
            &[logits],
            1e-6,
        );
        let (p, t) = (input(&[3, 2], 69, -1.0, 1.0), input(&[3, 2], 70, -1.0, 1.0));
        check_numeric(&|v| mse(&v[0], &v[1], Reduction::Mean), &[p, t], 1e-6);
    }

    #[test]
    fn attention_matches_finite_differences_and_the_device() {
        let dims = [2, 2, 5, 8];
        let all = [
            input(&dims, 150, -1.0, 1.0),
            input(&dims, 151, -1.0, 1.0),
            input(&dims, 152, -1.0, 1.0),
        ];
        let cpu = Device::cpu();
        let bias = Tensor::from_vec(values(25, 153, -1.0, 1.0), &[5, 5], &cpu).unwrap();
        for path in [AttentionPath::Fused, AttentionPath::Composed] {
            let masked = |v: &[Tensor]| {
                let bias = bias.to_dtype(v[0].dtype())?.to(&v[0].device())?;
                let config = AttentionConfig {
                    scale: Some(0.35),
                    mask: Some(&bias),
                    path,
                    ..Default::default()
                };
                attention(&v[0], &v[1], &v[2], &config)
            };
            let causal = |v: &[Tensor]| {
                let config = AttentionConfig {
                    causal: true,
                    scale: Some(0.35),
                    path,
                    ..Default::default()
                };
                attention(&v[0], &v[1], &v[2], &config)
            };
            check_numeric(&causal, &all, 1e-5);
            check_numeric(&masked, &all, 1e-5);
            check_device(&causal, &all, DType::F32, 1e-3);
            check_device(&masked, &all, DType::F32, 1e-3);
            check_device(&causal, &all, DType::BF16, 1e-1);
        }
    }

    #[test]
    fn composed_attention_matches_the_fused_path() {
        let cpu = Device::cpu();
        let t = |dims: &[usize], seed| {
            let n = dims.iter().product();
            Tensor::from_vec(values(n, seed, -1.0, 1.0), dims, &cpu)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
        };
        let (q, k, v) = (
            t(&[2, 4, 3, 8], 160),
            t(&[2, 2, 5, 8], 161),
            t(&[2, 2, 5, 8], 162),
        );
        let mask = t(&[2, 3, 5], 163);
        for (mask, causal) in [(None, true), (Some(&mask), false), (Some(&mask), true)] {
            let config = |path| AttentionConfig {
                causal,
                scale: Some(0.4),
                mask,
                path,
                ..Default::default()
            };
            let want = attention(&q, &k, &v, &config(AttentionPath::Fused)).unwrap();
            let got = attention(&q, &k, &v, &config(AttentionPath::Composed)).unwrap();
            let (got, want) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5));
        }
    }

    #[test]
    fn batch_norm_matches_finite_differences() {
        let x = input(&[3, 2, 3, 2], 140, -1.0, 1.0);
        let gamma = input(&[2], 141, 0.5, 1.5);
        let beta = input(&[2], 142, -0.5, 0.5);
        let all = [x, gamma, beta];
        check_numeric(
            &|v| Ok(batch_norm_train(&v[0], &v[1], &v[2], 1e-5)?.output),
            &all,
            1e-5,
        );
        let stats = |v: &Tensor| {
            let cpu = Device::cpu();
            let make = |data: &[f64]| {
                Tensor::from_vec(data.to_vec(), &[2], &cpu)
                    .unwrap()
                    .to_dtype(v.dtype())
                    .unwrap()
            };
            (make(&[0.3, -0.2]), make(&[0.8, 1.7]))
        };
        check_numeric(
            &|v| {
                let (mean, var) = stats(&v[0]);
                batch_norm_eval(&v[0], &v[1], &v[2], &mean, &var, 1e-5)
            },
            &all,
            1e-6,
        );
        let flat = input(&[4, 3], 143, -1.0, 1.0);
        let (g, b) = (input(&[3], 144, 0.5, 1.5), input(&[3], 145, -0.5, 0.5));
        check_numeric(
            &|v| Ok(batch_norm_train(&v[0], &v[1], &v[2], 1e-5)?.output),
            &[flat, g, b],
            1e-5,
        );
    }

    #[test]
    fn batch_norm_agrees_on_device_and_reports_statistics() {
        let all = [
            input(&[4, 3, 5, 4], 146, -1.0, 1.0),
            input(&[3], 147, 0.5, 1.5),
            input(&[3], 148, -0.5, 0.5),
        ];
        let op = |v: &[Tensor]| Ok(batch_norm_train(&v[0], &v[1], &v[2], 1e-5)?.output);
        check_device(&op, &all, DType::F32, 1e-3);
        check_device(&op, &all, DType::BF16, 1e-1);
        let x = Tensor::from_vec(vec![1.0f32, 3.0, 10.0, 14.0], &[2, 2], &Device::cpu()).unwrap();
        let ones = Tensor::ones(&[2], DType::F32, &Device::cpu()).unwrap();
        let zeros = Tensor::zeros(&[2], DType::F32, &Device::cpu()).unwrap();
        let out = batch_norm_train(&x, &ones, &zeros, 0.0).unwrap();
        assert_eq!(out.mean.to_vec::<f32>().unwrap(), [5.5, 8.5]);
        assert_eq!(out.var.to_vec::<f32>().unwrap(), [40.5, 60.5]);
    }

    #[test]
    fn composites_agree_on_device() {
        let x = input(&[2, 3, 5], 71, -1.0, 1.0);
        let gamma = input(&[5], 72, 0.5, 1.5);
        let beta = input(&[5], 73, -0.5, 0.5);
        check_device(
            &|v| layer_norm(&v[0], &v[1], &v[2], 1e-5),
            &[x, gamma, beta],
            DType::F32,
            1e-3,
        );
        let norm = [
            input(&[3, 4], 34, -1.5, 1.5),
            input(&[4], 35, 0.5, 1.5),
            input(&[4], 36, -0.5, 0.5),
        ];
        check_numeric_device(&|v| layer_norm(&v[0], &v[1], &v[2], 1e-5), &norm, 1e-6);
        let table = input(&[7, 4], 74, -1.0, 1.0);
        let lookup = |v: &[Tensor]| {
            let tokens = ids(&[6, 1, 1, 0, 3, 6], &[2, 3], &v[0].device());
            Ok(embedding(&v[0], &tokens)?.gelu()?)
        };
        check_device(&lookup, &[table], DType::F32, 1e-4);
        let logits = input(&[4, 6], 75, -2.0, 2.0);
        let loss = |v: &[Tensor]| {
            let targets = ids(&[5, 0, 2, 2], &[4], &v[0].device());
            cross_entropy(&v[0], &targets, &NllConfig::default())
        };
        check_device(&loss, &[input(&[4, 6], 75, -2.0, 2.0)], DType::F32, 1e-4);
        check_device(&loss, &[logits], DType::BF16, 5e-2);
    }

    fn variant(
        v: &[Tensor],
        window: Option<usize>,
        cap: Option<f64>,
        causal: bool,
    ) -> NnResult<Tensor> {
        let device = v[0].device();
        let (tq, tk) = (v[0].dims()[2], v[1].dims()[2]);
        let mask =
            (!causal).then(|| tensor(&input(&[tq, tk], 153, -1.0, 0.0), v[0].dtype(), &device));
        let heads = v[0].dims()[1];
        let slopes: Vec<f32> = (0..heads).map(|h| 0.5f32.powi(h as i32 + 1)).collect();
        let slopes = Tensor::from_slice(&slopes, &[heads], &device)?;
        let config = AttentionConfig {
            causal,
            scale: Some(0.4),
            window,
            softcap: cap,
            alibi: Some(&slopes),
            mask: mask.as_ref(),
            ..Default::default()
        };
        attention(&v[0], &v[1], &v[2], &config)
    }

    fn packed(v: &[Tensor], window: Option<usize>, cuts: &[i32]) -> NnResult<Tensor> {
        let cu = ids(cuts, &[cuts.len()], &v[0].device());
        let config = AttentionConfig {
            causal: true,
            scale: Some(0.3),
            window,
            softcap: Some(1.5),
            cu_seqlens: Some(&cu),
            ..Default::default()
        };
        attention(&v[0], &v[1], &v[2], &config)
    }

    #[test]
    fn attention_variants_match_differences_and_device() {
        let grouped = [
            input(&[2, 4, 5, 8], 150, -1.0, 1.0),
            input(&[2, 2, 7, 8], 151, -1.0, 1.0),
            input(&[2, 2, 7, 8], 152, -1.0, 1.0),
        ];
        let local = |v: &[Tensor]| variant(v, Some(3), Some(2.0), true);
        check_numeric(&local, &grouped, 1e-5);
        check_device(&local, &grouped, DType::F32, 2e-3);
        let wide = |v: &[Tensor]| variant(v, Some(2), None, false);
        check_numeric(&wide, &grouped, 1e-5);
        check_device(&wide, &grouped, DType::F32, 2e-3);
        let pack = [
            input(&[1, 4, 7, 8], 154, -1.0, 1.0),
            input(&[1, 1, 7, 8], 155, -1.0, 1.0),
            input(&[1, 1, 7, 8], 156, -1.0, 1.0),
        ];
        let docs = |v: &[Tensor]| packed(v, None, &[0, 3, 4, 7]);
        check_numeric(&docs, &pack, 1e-5);
        check_device(&docs, &pack, DType::F32, 2e-3);
        let long = [
            input(&[1, 4, 150, 64], 157, -1.0, 1.0),
            input(&[1, 2, 150, 64], 158, -1.0, 1.0),
            input(&[1, 2, 150, 64], 159, -1.0, 1.0),
        ];
        let cuts = [0, 40, 41, 117, 150];
        let both = |v: &[Tensor]| packed(v, Some(19), &cuts);
        check_device(&both, &long, DType::F32, 2e-3);
        check_device(&both, &long, DType::BF16, 6e-2);
        let slid = |v: &[Tensor]| variant(v, Some(37), Some(5.0), true);
        check_device(&slid, &long, DType::F32, 2e-3);
        let Some(device) = gpu() else { return };
        for op in [&both as &dyn Fn(&[Tensor]) -> NnResult<Tensor>, &slid] {
            let run = |device: &Device| {
                let ts: Vec<Tensor> = long.iter().map(|i| tensor(i, DType::F32, device)).collect();
                op(&ts)
                    .unwrap()
                    .to(&Device::cpu())
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
            };
            let (want, got) = (run(&Device::cpu()), run(&device));
            for (a, b) in want.iter().zip(&got) {
                assert!((a - b).abs() < 1e-4, "{a} {b}");
            }
        }
    }

    fn decode(v: &[Tensor], window: Option<usize>, lengths: &[i32]) -> NnResult<Tensor> {
        let device = v[0].device();
        let (batch, heads, tq) = (v[0].dims()[0], v[0].dims()[1], v[0].dims()[2]);
        let tk = v[1].dims()[2];
        let lengths = ids(lengths, &[lengths.len()], &device);
        let slopes: Vec<f32> = (0..heads).map(|h| 0.25f32.powi(h as i32 + 1)).collect();
        let slopes = Tensor::from_slice(&slopes, &[heads], &device)?;
        let mask = tensor(
            &input(&[batch, tq, tk], 164, -1.0, 0.0),
            v[0].dtype(),
            &device,
        );
        let config = AttentionConfig {
            causal: true,
            scale: Some(0.3),
            window,
            softcap: window.map(|_| 4.0),
            alibi: window.map(|_| &slopes),
            mask: window.map(|_| &mask),
            lengths: Some(&lengths),
            ..Default::default()
        };
        attention(&v[0], &v[1], &v[2], &config)
    }

    #[test]
    fn decode_attention_over_device_lengths_matches_host() {
        let short = [
            input(&[2, 4, 3, 8], 165, -1.0, 1.0),
            input(&[2, 2, 9, 8], 166, -1.0, 1.0),
            input(&[2, 2, 9, 8], 167, -1.0, 1.0),
        ];
        let cut = |v: &[Tensor]| decode(v, Some(4), &[6, 9]);
        check_numeric(&cut, &short, 1e-5);
        let Some(device) = gpu() else { return };
        let long = [
            input(&[2, 8, 1, 64], 168, -1.0, 1.0),
            input(&[2, 2, 300, 64], 169, -1.0, 1.0),
            input(&[2, 2, 300, 64], 170, -1.0, 1.0),
        ];
        type Case<'a> = (&'a dyn Fn(&[Tensor]) -> NnResult<Tensor>, &'a [Input]);
        let plain = |v: &[Tensor]| decode(v, None, &[300, 129]);
        let slid = |v: &[Tensor]| decode(v, Some(140), &[257, 3]);
        let shared = |v: &[Tensor]| decode(v, Some(37), &[200]);
        let full = |v: &[Tensor]| {
            let config = AttentionConfig {
                causal: true,
                scale: Some(0.3),
                ..Default::default()
            };
            attention(&v[0], &v[1], &v[2], &config)
        };
        let cases: [Case<'_>; 5] = [
            (&cut, &short[..]),
            (&plain, &long[..]),
            (&slid, &long[..]),
            (&shared, &long[..]),
            (&full, &long[..]),
        ];
        for (op, inputs) in cases {
            outputs_agree(op, inputs, &device);
        }
    }

    fn outputs_agree(
        op: &dyn Fn(&[Tensor]) -> NnResult<Tensor>,
        inputs: &[Input],
        device: &Device,
    ) {
        for (dtype, tol) in [(DType::F32, 1e-4), (DType::BF16, 3e-2)] {
            let run = |device: &Device| {
                let ts: Vec<Tensor> = inputs.iter().map(|i| tensor(i, dtype, device)).collect();
                let out = op(&ts).unwrap().to(&Device::cpu()).unwrap();
                out.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
            };
            let (want, got) = (run(&Device::cpu()), run(device));
            for (a, b) in want.iter().zip(&got) {
                assert!((a - b).abs() < tol, "{dtype:?}: {a} {b}");
            }
        }
    }

    fn paged(
        v: &[Tensor],
        table: &[i32],
        heads: usize,
        size: usize,
        lengths: Option<&[i32]>,
    ) -> NnResult<Tensor> {
        let device = v[0].device();
        let (batch, tq) = (v[0].dims()[0], v[0].dims()[2]);
        let n = table.len() / (batch * heads * tq);
        let pages = ids(table, &[batch, heads, tq, n], &device);
        let lengths = lengths.map(|l| ids(l, &[l.len()], &device));
        let config = AttentionConfig {
            causal: lengths.is_some(),
            scale: Some(0.3),
            softcap: lengths.as_ref().map(|_| 4.0),
            lengths: lengths.as_ref(),
            pages: Some((&pages, size)),
            ..Default::default()
        };
        attention(&v[0], &v[1], &v[2], &config)
    }

    #[test]
    fn paged_attention_matches_gathered_pages_and_device() {
        let cpu = Device::cpu();
        let small = [
            input(&[2, 4, 2, 8], 171, -1.0, 1.0),
            input(&[2, 2, 12, 8], 172, -1.0, 1.0),
            input(&[2, 2, 12, 8], 173, -1.0, 1.0),
        ];
        let table = [3, 0, 3, 0, 1, -1, 1, -1];
        let pick = |v: &[Tensor]| paged(v, &table, 1, 3, None);
        check_numeric(&pick, &small, 1e-5);
        let ts: Vec<Tensor> = small.iter().map(|i| tensor(i, DType::F32, &cpu)).collect();
        let got = pick(&ts).unwrap();
        let row = |t: &Tensor, b: usize| t.narrow(b, 1, 0).unwrap();
        let keys = |t: &Tensor, b: usize, at: &[usize]| {
            let parts: Vec<Tensor> = at
                .iter()
                .map(|&s| row(t, b).narrow(s, 3, 2).unwrap())
                .collect();
            Tensor::cat(&parts, 2).unwrap()
        };
        for (b, at) in [(0, &[9, 0][..]), (1, &[3][..])] {
            let config = AttentionConfig {
                scale: Some(0.3),
                ..Default::default()
            };
            let want = attention(
                &row(&ts[0], b),
                &keys(&ts[1], b, at),
                &keys(&ts[2], b, at),
                &config,
            )
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
            let got = row(&got, b).to_vec::<f32>().unwrap();
            assert!(want.iter().zip(&got).all(|(a, b)| (a - b).abs() < 1e-6));
        }
        let Some(device) = gpu() else { return };
        let long = [
            input(&[2, 8, 1, 64], 174, -1.0, 1.0),
            input(&[2, 2, 300, 64], 175, -1.0, 1.0),
            input(&[2, 2, 300, 64], 176, -1.0, 1.0),
        ];
        let per_head = [
            18, 0, 7, -1, 3, 2, 40, 11, 5, -1, 6, 1, 7, -1, -1, 0, 4, 8, 2, 3,
        ];
        let shared = [17, 9, 2, 0, -1, 12, 3, 30];
        let heads = |v: &[Tensor]| paged(v, &per_head, 2, 16, Some(&[300, 129]));
        let rows = |v: &[Tensor]| paged(v, &shared, 1, 16, None);
        let odd = |v: &[Tensor]| paged(v, &shared, 1, 37, Some(&[250]));
        outputs_agree(&heads, &long, &device);
        outputs_agree(&rows, &long, &device);
        outputs_agree(&odd, &long, &device);
        let every = |v: &[Tensor]| {
            let device = v[0].device();
            let pages = ids(&per_head, &[2, 2, 1, 5], &device);
            let lengths = ids(&[290, 260], &[2], &device);
            let starts = ids(&[20, 100], &[2], &device);
            let slopes = Tensor::from_slice(&[0.1f32; 8], &[8], &device)?;
            let bias = tensor(
                &input(&[2, 8, 1, 300], 204, -1.0, 0.0),
                v[0].dtype(),
                &device,
            );
            let config = AttentionConfig {
                causal: true,
                scale: Some(0.3),
                mask: Some(&bias),
                window: Some(200),
                softcap: Some(4.0),
                alibi: Some(&slopes),
                lengths: Some(&lengths),
                starts: Some(&starts),
                pages: Some((&pages, 16)),
                ..Default::default()
            };
            attention(&v[0], &v[1], &v[2], &config)
        };
        outputs_agree(&every, &long, &device);
    }

    fn conv_step(v: &[Tensor], starts: &[bool]) -> NnResult<Tensor> {
        let reset = Tensor::from_slice(starts, &[2, starts.len() / 2], &v[0].device())?;
        let (y, next) = short_conv(&v[0], &v[1], &v[2], &reset)?;
        let n = y.numel() + next.numel();
        Ok(Tensor::cat(
            &[y.reshape(&[y.numel()])?, next.reshape(&[next.numel()])?],
            0,
        )?
        .reshape(&[n])?)
    }

    fn packed_rows(
        v: &[Tensor],
        lengths: &[i32],
        starts: &[i32],
        extras: bool,
    ) -> NnResult<Tensor> {
        let device = v[0].device();
        let (batch, heads, tq) = (v[0].dims()[0], v[0].dims()[1], v[0].dims()[2]);
        let tk = v[1].dims()[2];
        let lengths = ids(lengths, &[lengths.len()], &device);
        let starts = ids(starts, &[starts.len()], &device);
        let slopes: Vec<f32> = (0..heads).map(|h| 0.25f32.powi(h as i32 + 1)).collect();
        let slopes = Tensor::from_slice(&slopes, &[heads], &device)?;
        let mask = tensor(
            &input(&[batch, tq, tk], 190, -1.0, 0.0),
            v[0].dtype(),
            &device,
        );
        let config = AttentionConfig {
            causal: true,
            scale: Some(0.3),
            window: extras.then_some(100),
            softcap: extras.then_some(4.0),
            alibi: extras.then_some(&slopes),
            mask: extras.then_some(&mask),
            lengths: Some(&lengths),
            starts: Some(&starts),
            ..Default::default()
        };
        attention(&v[0], &v[1], &v[2], &config)
    }

    #[test]
    fn row_starts_hide_earlier_documents() {
        let short = [
            input(&[2, 4, 1, 8], 186, -1.0, 1.0),
            input(&[2, 2, 10, 8], 187, -1.0, 1.0),
            input(&[2, 2, 10, 8], 188, -1.0, 1.0),
        ];
        let op = |v: &[Tensor]| packed_rows(v, &[9, 7], &[3, 0], false);
        check_numeric(&op, &short, 1e-5);
        let cpu = Device::cpu();
        let ts: Vec<Tensor> = short.iter().map(|i| tensor(i, DType::F32, &cpu)).collect();
        let got = op(&ts).unwrap();
        for (b, from, to) in [(0, 3, 9), (1, 0, 7)] {
            let keys = |t: &Tensor| {
                t.narrow(b, 1, 0)
                    .unwrap()
                    .narrow(from, to - from, 2)
                    .unwrap()
            };
            let config = AttentionConfig {
                scale: Some(0.3),
                ..Default::default()
            };
            let q = ts[0].narrow(b, 1, 0).unwrap();
            let want = attention(&q, &keys(&ts[1]), &keys(&ts[2]), &config).unwrap();
            let (want, got) = (
                want.to_vec::<f32>().unwrap(),
                got.narrow(b, 1, 0).unwrap().to_vec::<f32>().unwrap(),
            );
            assert!(want.iter().zip(&got).all(|(a, b)| (a - b).abs() < 1e-6));
        }
        let Some(device) = gpu() else { return };
        let long = [
            input(&[2, 8, 1, 64], 191, -1.0, 1.0),
            input(&[2, 2, 300, 64], 192, -1.0, 1.0),
            input(&[2, 2, 300, 64], 193, -1.0, 1.0),
        ];
        let plain = |v: &[Tensor]| packed_rows(v, &[300, 200], &[130, 5], false);
        let all = |v: &[Tensor]| packed_rows(v, &[290, 260], &[230, 129], true);
        let shared = |v: &[Tensor]| packed_rows(v, &[250], &[70], true);
        outputs_agree(&plain, &long, &device);
        outputs_agree(&all, &long, &device);
        outputs_agree(&shared, &long, &device);
    }

    fn head_biased(
        v: &[Tensor],
        window: Option<usize>,
        lengths: Option<&[i32]>,
    ) -> NnResult<Tensor> {
        let device = v[0].device();
        let (batch, heads, tq) = (v[0].dims()[0], v[0].dims()[1], v[0].dims()[2]);
        let tk = v[1].dims()[2];
        let bias = tensor(
            &input(&[batch, heads, tq, tk], 194, -2.0, 1.0),
            v[0].dtype(),
            &device,
        );
        let lengths = lengths.map(|l| ids(l, &[l.len()], &device));
        let config = AttentionConfig {
            causal: true,
            scale: Some(0.3),
            mask: Some(&bias),
            window,
            lengths: lengths.as_ref(),
            ..Default::default()
        };
        attention(&v[0], &v[1], &v[2], &config)
    }

    #[test]
    fn per_head_bias_matches_each_head_and_device() {
        let small = [
            input(&[2, 4, 5, 8], 195, -1.0, 1.0),
            input(&[2, 2, 6, 8], 196, -1.0, 1.0),
            input(&[2, 2, 6, 8], 197, -1.0, 1.0),
        ];
        let plain = |v: &[Tensor]| head_biased(v, None, None);
        let slid = |v: &[Tensor]| head_biased(v, Some(3), None);
        check_numeric(&plain, &small, 1e-5);
        check_numeric(&slid, &small, 1e-5);
        let cpu = Device::cpu();
        let ts: Vec<Tensor> = small.iter().map(|i| tensor(i, DType::F32, &cpu)).collect();
        let got = plain(&ts).unwrap();
        let bias = tensor(&input(&[2, 4, 5, 6], 194, -2.0, 1.0), DType::F32, &cpu);
        for h in 0..4 {
            let kv = |t: &Tensor| t.narrow(h / 2, 1, 1).unwrap();
            let mask = bias.narrow(h, 1, 1).unwrap().squeeze(1).unwrap();
            let config = AttentionConfig {
                causal: true,
                scale: Some(0.3),
                mask: Some(&mask),
                ..Default::default()
            };
            let q = ts[0].narrow(h, 1, 1).unwrap();
            let want = attention(&q, &kv(&ts[1]), &kv(&ts[2]), &config).unwrap();
            let (want, got) = (
                want.to_vec::<f32>().unwrap(),
                got.narrow(h, 1, 1).unwrap().to_vec::<f32>().unwrap(),
            );
            assert!(want.iter().zip(&got).all(|(a, b)| (a - b).abs() < 1e-6));
        }
        let wide = [
            input(&[2, 4, 70, 64], 198, -1.0, 1.0),
            input(&[2, 2, 70, 64], 199, -1.0, 1.0),
            input(&[2, 2, 70, 64], 200, -1.0, 1.0),
        ];
        let slid = |v: &[Tensor]| head_biased(v, Some(30), None);
        for (dtype, tol) in [(DType::F32, 2e-3), (DType::BF16, 6e-2)] {
            check_device(&plain, &wide, dtype, tol);
            check_device(&slid, &wide, dtype, tol);
        }
        let Some(device) = gpu() else { return };
        let long = [
            input(&[2, 8, 1, 64], 201, -1.0, 1.0),
            input(&[2, 2, 300, 64], 202, -1.0, 1.0),
            input(&[2, 2, 300, 64], 203, -1.0, 1.0),
        ];
        let step = |v: &[Tensor]| head_biased(v, None, Some(&[300, 140]));
        outputs_agree(&step, &long, &device);
        outputs_agree(&plain, &wide, &device);
    }

    #[test]
    fn short_conv_matches_loop_steps_and_device() {
        let (b, t, c, w) = (2, 5, 3, 4);
        let all = [
            input(&[b, t, c], 180, -1.0, 1.0),
            input(&[c, w], 181, -1.0, 1.0),
            input(&[b, w - 1, c], 182, -1.0, 1.0),
        ];
        let starts = [
            false, false, true, false, false, true, false, false, false, true,
        ];
        let op = |v: &[Tensor]| conv_step(v, &starts);
        check_numeric(&op, &all, 1e-6);
        let cpu = Device::cpu();
        let ts: Vec<Tensor> = all.iter().map(|i| tensor(i, DType::F32, &cpu)).collect();
        let got = op(&ts).unwrap().to_vec::<f32>().unwrap();
        let [x, wt, ring] = [0, 1, 2].map(|i| ts[i].to_vec::<f32>().unwrap());
        let mut want = vec![0.0f32; got.len()];
        for bb in 0..b {
            let mut hist: Vec<Vec<f32>> = (0..w - 1)
                .map(|j| ring[(bb * (w - 1) + j) * c..][..c].to_vec())
                .collect();
            for tt in 0..t {
                if starts[bb * t + tt] {
                    hist.iter_mut().for_each(|h| h.fill(0.0));
                }
                hist.push(x[(bb * t + tt) * c..][..c].to_vec());
                for ch in 0..c {
                    want[(bb * t + tt) * c + ch] = (0..w)
                        .map(|j| hist[hist.len() - w + j][ch] * wt[ch * w + j])
                        .sum();
                }
                hist.remove(0);
            }
            for (j, h) in hist.iter().enumerate() {
                want[b * t * c + (bb * (w - 1) + j) * c..][..c].copy_from_slice(h);
            }
        }
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6));
        check_device(&op, &all, DType::F32, 1e-4);
        check_device(&op, &all, DType::BF16, 5e-2);
        let Some(device) = gpu() else { return };
        let long = [
            input(&[3, 1, 96], 183, -1.0, 1.0),
            input(&[96, 4], 184, -1.0, 1.0),
            input(&[3, 3, 96], 185, -1.0, 1.0),
        ];
        let step = |v: &[Tensor]| {
            let reset = Tensor::from_slice(&[false, true, false], &[3, 1], &v[0].device())?;
            let (y, next) = short_conv(&v[0], &v[1], &v[2], &reset)?;
            Ok(Tensor::cat(
                &[y.reshape(&[288])?, next.reshape(&[864])?],
                0,
            )?)
        };
        outputs_agree(&step, &long, &device);
        outputs_agree(&op, &all, &device);
    }

    #[test]
    fn gates_match_differences_and_device() {
        let pair = [
            input(&[3, 5], 160, -2.0, 2.0),
            input(&[3, 5], 161, -2.0, 2.0),
        ];
        for op in [swiglu, geglu] {
            let f = |v: &[Tensor]| op(&v[0], &v[1]);
            check_numeric(&f, &pair, 1e-6);
            check_device(&f, &pair, DType::F32, 1e-4);
        }
    }

    #[test]
    fn index_add_matches_differences_and_device() {
        let add = |v: &[Tensor]| {
            let at = ids(&[2, 0, 2], &[3], &v[0].device());
            Ok(v[0].index_add(&at, &v[1], 1)?.tanh()?)
        };
        let parts = [
            input(&[2, 4], 162, -1.0, 1.0),
            input(&[2, 3], 163, -1.0, 1.0),
        ];
        check_numeric(&add, &parts, 1e-6);
        check_device(&add, &parts, DType::F32, 1e-4);
        let cpu = Device::cpu();
        let x = Tensor::zeros(&[2, 4], DType::F32, &cpu).unwrap();
        let src = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &cpu).unwrap();
        let got = x.index_add(&ids(&[2, 0, 2], &[3], &cpu), &src, 1).unwrap();
        assert_eq!(
            got.to_vec::<f32>().unwrap(),
            [2.0, 0.0, 4.0, 0.0, 5.0, 0.0, 10.0, 0.0]
        );
    }

    #[test]
    fn multinomial_follows_the_weights() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu());
        for device in devices {
            let p = Tensor::from_slice(&[1.0f32, 2.0, 7.0, 0.0], &[4], &device).unwrap();
            let key = Tensor::random_key(5, 0, &device).unwrap();
            let n = 20000;
            let draws = p.multinomial(n, true, &key).unwrap();
            let draws = draws.to(&Device::cpu()).unwrap().to_vec::<i32>().unwrap();
            let rows = Tensor::stack(&vec![p.clone(); 4000], 0).unwrap();
            let picks = rows.multinomial(3, false, &key).unwrap();
            let picks = picks.to(&Device::cpu()).unwrap().to_vec::<i32>().unwrap();
            assert!(
                picks
                    .chunks(3)
                    .all(|r| r[0] != r[1] && r[1] != r[2] && r[0] != r[2])
            );
            assert!(rows.multinomial(5, false, &key).is_err());
            for (class, want) in [0.1, 0.2, 0.7, 0.0].into_iter().enumerate() {
                let share = |v: &[i32], step| {
                    let hits = v
                        .iter()
                        .step_by(step)
                        .filter(|&&c| c == class as i32)
                        .count();
                    hits as f64 / (v.len() / step) as f64
                };
                assert!((share(&draws, 1) - want).abs() < 0.02);
                assert!((share(&picks, 3) - want).abs() < 0.03);
            }
        }
    }

    #[test]
    fn dropout_follows_key_and_scales() {
        let cpu = Device::cpu();
        let x = Tensor::ones(&[1000], DType::F32, &cpu).unwrap();
        let key = |seed| Tensor::random_key(seed, 0, &cpu).unwrap();
        let a = dropout(&x, 0.25, &key(7)).unwrap();
        let b = dropout(&x, 0.25, &key(7)).unwrap();
        let c = dropout(&x, 0.25, &key(8)).unwrap();
        let (va, vb, vc) = (
            a.to_vec::<f32>().unwrap(),
            b.to_vec::<f32>().unwrap(),
            c.to_vec::<f32>().unwrap(),
        );
        assert_eq!(va, vb);
        assert_ne!(va, vc);
        assert!(va.iter().all(|&v| v == 0.0 || (v - 4.0 / 3.0).abs() < 1e-6));
        let kept = va.iter().filter(|&&v| v != 0.0).count();
        assert!((650..850).contains(&kept));
        let (_, grad) = value_and_grad(|x: &Tensor, key: &Tensor| {
            Ok::<_, NnError>(dropout(x, 0.25, key)?.sum_all()?)
        })(&x, &key(7))
        .unwrap();
        assert_eq!(grad.to_vec::<f32>().unwrap(), va);
        assert!(dropout(&x, 1.0, &key(1)).is_err());
    }

    fn mlp(device: &Device) -> Vec<Tensor> {
        let shapes: [&[usize]; 4] = [&[16, 6], &[16], &[3, 16], &[3]];
        shapes
            .iter()
            .enumerate()
            .map(|(i, dims)| {
                let scale = if dims.len() == 2 { 0.4 } else { 0.0 };
                let n = dims.iter().product();
                let data: Vec<f64> = values(n, 80 + i as u64, -scale, scale);
                let t = Tensor::from_vec(data, dims, &Device::cpu()).unwrap();
                t.to_dtype(DType::F32).unwrap().to(device).unwrap()
            })
            .collect()
    }

    #[allow(clippy::ptr_arg)]
    fn mlp_loss(p: &Vec<Tensor>, (x, targets): &(Tensor, Tensor)) -> NnResult<Tensor> {
        let hidden = linear(x, &p[0], Some(&p[1]))?.gelu()?;
        let logits = linear(&hidden, &p[2], Some(&p[3]))?;
        cross_entropy(&logits, targets, &NllConfig::default())
    }

    fn train(device: &Device) -> Vec<f32> {
        let rows = 48;
        let features = values(rows * 6, 90, -1.0, 1.0);
        let classes: Vec<i32> = features
            .chunks(6)
            .map(|r| {
                if r[0] + r[1] > 0.4 {
                    0
                } else if r[2] - r[3] > 0.0 {
                    1
                } else {
                    2
                }
            })
            .collect();
        let x = Tensor::from_vec(features, &[rows, 6], &Device::cpu()).unwrap();
        let x = x.to_dtype(DType::F32).unwrap().to(device).unwrap();
        let batch = (x, ids(&classes, &[rows], device));
        let mut net = mlp(device);
        let step = value_and_grad(mlp_loss);
        let mut losses = Vec::new();
        for _ in 0..40 {
            let (loss, grads) = step(&net, &batch).unwrap();
            losses.push(loss.item::<f32>().unwrap());
            net = net
                .iter()
                .zip(&grads)
                .map(|(p, g)| p.sub(&g.mul_scalar(0.5).unwrap()).unwrap())
                .collect();
        }
        losses
    }

    #[test]
    fn mlp_loss_decreases_on_host_and_device() {
        let host = train(&Device::cpu());
        println!("mlp cpu loss {} -> {}", host[0], host[host.len() - 1]);
        assert!(host[host.len() - 1] < 0.5 * host[0]);
        assert!(host.windows(2).filter(|w| w[1] > w[0]).count() < 4);
        let Some(device) = gpu() else { return };
        let dev = train(&device);
        println!("mlp gpu loss {} -> {}", dev[0], dev[dev.len() - 1]);
        assert!(dev[dev.len() - 1] < 0.5 * dev[0]);
        assert!((dev[0] - host[0]).abs() < 1e-4);
        assert!((dev[dev.len() - 1] - host[host.len() - 1]).abs() < 5e-2);
    }
}
