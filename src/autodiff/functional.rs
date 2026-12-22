use std::sync::{Arc, Mutex, PoisonError};

use numina::DType;

use super::anomaly::check;
use super::error::{AnomalyPhase, AutodiffError, AutodiffResult};
pub use super::loss::{
    NllConfig, Reduction, bce, bce_with_logits, check_targets, cross_entropy, huber, kl_div, l1,
    mse, nll, smooth_l1,
};
use super::row_grad::RowGrad;
use super::var::{Var, with_no_grad};
use crate::device::Device;
use crate::tensor::{Conv2dSpec, RandomKind, Tensor, TensorError, kda as tensor_kda, kda_backward};
use crate::trace::{Op, TraceError, record_node, recording, trace_closed};

const MASKED: f64 = -1e30;

/// `f(inputs)` with its intermediates recomputed during backward instead of kept, for
/// eager [`Var::backward`] and traced gradients alike.
///
/// Only `inputs` receive gradients: every value `f` should differentiate must be one of
/// them, not a [`Var`] it captures. `f` runs once, traced, and the trace is replayed in
/// the backward pass, so it must not branch on tensor data.
pub fn checkpoint<E: From<TraceError>>(
    f: impl Fn(&[Var]) -> Result<Var, E>,
    inputs: &[Var],
) -> Result<Var, E> {
    let values: Vec<Tensor> = inputs.iter().map(Var::value).collect();
    let run = |vs: &[Tensor]| -> Result<Vec<Tensor>, E> {
        let vars: Vec<Var> = vs.iter().cloned().map(Var::new).collect();
        with_no_grad(|| f(&vars)).map(|out| vec![out.value()])
    };
    let (body, outs, captures) = trace_closed(run, &values)?;
    let lifted = !captures.is_empty();
    let mut args = values;
    args.extend(captures);
    let outs = if recording() {
        record_node(Op::Remat(body.clone()), &args, outs)?
    } else {
        outs
    };
    let value = outs.first().cloned().ok_or(TraceError::Arity {
        expected: 1,
        got: 0,
    })?;
    if lifted {
        return Ok(Var::new(value));
    }
    let refs: Vec<&Var> = inputs.iter().collect();
    Ok(Var::recorded_unchecked(
        Op::Remat(body),
        &refs,
        args,
        outs,
        None,
    ))
}

/// `x @ w^T + bias` with `w` shaped `[out, in]` and `x` shaped `[.., in]`.
pub fn linear(x: &Var, w: &Var, bias: Option<&Var>) -> AutodiffResult<Var> {
    let wt = w.transpose(0, 1)?;
    match bias {
        Some(bias) => x.matmul_bias(&wt, bias),
        None => x.matmul(&wt),
    }
}

/// Cross-correlation of `x` with `w`, plus `bias` per output channel when given.
pub fn conv2d(x: &Var, w: &Var, bias: Option<&Var>, spec: &Conv2dSpec) -> AutodiffResult<Var> {
    let y = x.conv2d(w, spec)?;
    match bias {
        Some(bias) => y.add(&bias.reshape(&[1, bias.value().numel(), 1, 1])?),
        None => Ok(y),
    }
}

/// Normalise over the last axis, then scale by `gamma` and shift by `beta`.
pub fn layer_norm(x: &Var, gamma: &Var, beta: &Var, eps: f64) -> AutodiffResult<Var> {
    let (input, scale, shift) = (x.value(), gamma.value(), beta.value());
    let (value, mean, rstd) = input.layer_norm(&scale, &shift, eps)?;
    Var::recorded(
        Op::LayerNorm { eps },
        &[x, gamma, beta],
        vec![input, scale, shift],
        vec![value, mean, rstd],
        None,
    )
}

/// Scaled dot-product attention of `q` over `k` and `v`, all shaped
/// `[batch, heads, time, dim]`. With `causal` query `i` sees keys up to `i + tk - tq`;
/// `mask`, shaped `[tq, tk]` or `[batch, tq, tk]`, is a constant added to the scores.
/// Where fused device kernels pay off they run without storing the score matrix;
/// elsewhere the result is composed of matrix products and a softmax.
pub fn attention(
    q: &Var,
    k: &Var,
    v: &Var,
    mask: Option<&Tensor>,
    causal: bool,
    scale: f64,
) -> AutodiffResult<Var> {
    let (qv, kv, vv) = (q.value(), k.value(), v.value());
    if !qv.attention_is_fused(&kv)
        && let Some(out) = composed_attention(q, k, v, mask, causal, scale)?
    {
        return Ok(out);
    }
    let (out, lse) = qv.attention(&kv, &vv, mask, causal, scale)?;
    let mut saved = vec![qv, kv, vv];
    saved.extend(mask.cloned());
    Var::recorded(
        Op::Attention { causal, scale },
        &[q, k, v],
        saved,
        vec![out, lse],
        None,
    )
}

/// [`attention`] as matrix products and a softmax, or `None` for operands the fused op
/// rejects with its own error.
fn composed_attention(
    q: &Var,
    k: &Var,
    v: &Var,
    mask: Option<&Tensor>,
    causal: bool,
    scale: f64,
) -> AutodiffResult<Option<Var>> {
    let (qd, kd) = (q.dims(), k.dims());
    let valid = qd.len() == 4
        && kd.len() == 4
        && v.dims() == kd
        && qd[0] == kd[0]
        && qd[3] == kd[3]
        && kd[1] != 0
        && qd[1] % kd[1] == 0
        && !(causal && kd[2] < qd[2])
        && q.dtype() == k.dtype()
        && q.dtype() == v.dtype()
        && mask.is_none_or(|m| {
            (m.dims() == [qd[2], kd[2]] || m.dims() == [qd[0], qd[2], kd[2]])
                && m.dtype() == q.dtype()
                && m.device() == q.device()
        });
    if !valid {
        return Ok(None);
    }
    let (tq, tk, group) = (qd[2], kd[2], qd[1] / kd[1]);
    let (k, v) = if group > 1 {
        (
            k.repeat_interleave(group, 1)?,
            v.repeat_interleave(group, 1)?,
        )
    } else {
        (k.clone(), v.clone())
    };
    let mut scores = q.matmul(&k.transpose(2, 3)?)?.mul_scalar(scale)?;
    if let Some(mask) = mask {
        let mask = match mask.dims().len() {
            3 => mask.unsqueeze(1)?,
            _ => mask.clone(),
        };
        scores = scores.add(&Var::new(mask))?;
    }
    if causal {
        let device = q.device();
        let future = Tensor::triangle_mask(tq, tk, (tk - tq) as isize + 1, false, &device)?;
        let zeros = Tensor::zeros(&[tq, tk], q.dtype(), &device)?;
        scores = scores.add(&Var::new(future.masked_fill(&zeros, MASKED)?))?;
    }
    Ok(Some(scores.softmax(3)?.matmul(&v)?))
}

/// Kimi delta attention: the gated delta rule with a decay per key channel, as fla's
/// `chunk_kda`. Gives the output `o` and the final state.
///
/// `q` and `k` are `[batch, time, heads, K]`, `v` is `[batch, time, heads, V]`, `g` is the
/// log decay `[batch, time, heads, K]` (`g <= 0`) and `beta` is `[batch, time, heads]`, in
/// `(0, 2)`. For each sequence and head the `[K, V]` state `S` starts at `initial_state`,
/// or zero, and each token `t` does, in this order,
///
/// ```text
/// S   = diag(exp(g_t)) S
/// S   = S + beta_t k_t (v_t - S^T k_t)^T
/// o_t = scale S^T q_t
/// ```
///
/// with `scale` defaulting to `1 / sqrt(K)`. `q` and `k` are used as given; normalize them
/// first for fla's `use_qk_l2norm_in_kernel`.
///
/// With `cu_seqlens`, an `I32` tensor `[N + 1]` of token offsets running from 0 up to
/// `time`, `batch` must be 1 and the tokens hold `N` packed sequences, each starting from its
/// own state; otherwise there are `N = batch` sequences. It is read on the host, so keep it
/// there. `initial_state` and the final state are `[N, heads, K, V]` in `f32` (`f64` for
/// `f64` inputs), and the state and every sum are kept in that precision; `o` has the input
/// dtype.
///
/// The backward pass recomputes the states, keeping one per 64 tokens plus the 64 of the
/// chunk in hand. Eager only: tracing it fails with
/// [`NotTraceable`](TensorError::NotTraceable).
#[allow(clippy::too_many_arguments)]
pub fn kda(
    q: &Var,
    k: &Var,
    v: &Var,
    g: &Var,
    beta: &Var,
    initial_state: Option<&Var>,
    cu_seqlens: Option<&Tensor>,
    scale: Option<f64>,
) -> AutodiffResult<(Var, Var)> {
    let x = [q, k, v, g, beta].map(Var::value);
    let h0 = initial_state.map(Var::value);
    let [qv, kv, vv, gv, bv] = &x;
    let refs = [qv, kv, vv, gv, bv];
    let (o, ht) = tensor_kda(refs, h0.as_ref(), cu_seqlens, scale)?;
    let mut inputs = vec![q, k, v, g, beta];
    inputs.extend(initial_state);
    let state_grad: Arc<Mutex<Option<Tensor>>> = Arc::default();
    let pending = state_grad.clone();
    let cu = cu_seqlens.cloned();
    let rule = Arc::new(
        move |grad: &Tensor| -> AutodiffResult<Vec<Option<Tensor>>> {
            let dht = pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            let [qv, kv, vv, gv, bv] = &x;
            let (grads, dh0) = kda_backward(
                [qv, kv, vv, gv, bv],
                h0.as_ref(),
                cu.as_ref(),
                scale,
                (grad, dht.as_ref()),
            )?;
            let mut grads: Vec<Option<Tensor>> = grads.into_iter().map(Some).collect();
            grads.extend(dh0.map(Some));
            Ok(grads)
        },
    );
    let (dims, dtype, device) = (o.dims().to_vec(), o.dtype(), o.device());
    let out = Var::custom(&inputs, o, rule);
    let to_out = Arc::new(
        move |grad: &Tensor| -> AutodiffResult<Vec<Option<Tensor>>> {
            *state_grad.lock().unwrap_or_else(PoisonError::into_inner) = Some(grad.clone());
            Ok(vec![Some(Tensor::zeros(&dims, dtype, &device)?)])
        },
    );
    // The output's node always runs after this one, so it takes the state's gradient too.
    let state = Var::custom(&[&out], ht, to_out);
    Ok((out, state))
}

/// Result of [`batch_norm_train`]: the normalised value and the statistics it used.
#[derive(Debug)]
pub struct BatchNorm {
    pub output: Var,
    /// Per-channel mean over the batch.
    pub mean: Tensor,
    /// Per-channel variance over the batch with the `n / (n - 1)` correction, as running
    /// statistics are updated with.
    pub var: Tensor,
}

fn channel_view(v: &Var, rank: usize) -> AutodiffResult<Var> {
    let mut dims = vec![1; rank];
    dims[1] = v.value().numel();
    v.reshape(&dims)
}

fn channel_axes(rank: usize) -> Vec<usize> {
    (0..rank).filter(|&axis| axis != 1).collect()
}

/// Normalise `x`, shaped `[n, c, ..]`, with the mean and biased variance of each channel
/// over every other axis, then scale by `gamma` and shift by `beta`, both shaped `[c]`.
pub fn batch_norm_train(x: &Var, gamma: &Var, beta: &Var, eps: f64) -> AutodiffResult<BatchNorm> {
    let dims = x.dims();
    let rank = dims.len();
    if rank < 2 {
        return Err(AutodiffError::ShapeMismatch {
            expected: vec![0, 0],
            got: dims,
        });
    }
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
        mean: mean.value().reshape(&[dims[1]])?,
        var: var.value().mul_scalar(correction)?.reshape(&[dims[1]])?,
    })
}

/// Normalise `x`, shaped `[n, c, ..]`, with fixed per-channel `mean` and `var` of shape
/// `[c]`, then scale by `gamma` and shift by `beta`.
pub fn batch_norm_eval(
    x: &Var,
    gamma: &Var,
    beta: &Var,
    mean: &Tensor,
    var: &Tensor,
    eps: f64,
) -> AutodiffResult<Var> {
    let rank = x.dims().len();
    if rank < 2 {
        return Err(AutodiffError::ShapeMismatch {
            expected: vec![0, 0],
            got: x.dims(),
        });
    }
    let mut shape = vec![1; rank];
    shape[1] = mean.numel();
    let mean = Var::new(mean.reshape(&shape)?);
    let std = Var::new(var.reshape(&shape)?.add_scalar(eps)?.sqrt()?);
    x.sub(&mean)?
        .div(&std)?
        .mul(&channel_view(gamma, rank)?)?
        .add(&channel_view(beta, rank)?)
}

/// Rows of `weight` selected by `ids`, shaped `ids.dims() + [dim]`.
///
/// `ids` is an `I32` tensor on the device of `weight`.
pub fn embedding(weight: &Var, ids: &Tensor) -> AutodiffResult<Var> {
    let dims = weight.dims();
    let dim = dims.last().copied().unwrap_or(1);
    let flat = ids.reshape(&[ids.numel(), 1])?;
    let index = flat.broadcast_to(&[ids.numel(), dim])?;
    let mut shape = ids.dims().to_vec();
    shape.push(dim);
    weight.gather(0, &index)?.reshape(&shape)
}

/// [`embedding`] whose backward leaves the weight a [`RowGrad`] of the looked-up rows
/// instead of a dense `[num_rows, dim]` gradient, like `torch.nn.Embedding(sparse=True)`.
/// The result is on the device of `ids`. A table in host memory serves ids on a device:
/// the ids are read back to the host, only the selected rows are uploaded, and the row
/// gradient comes back to the host. Eager only; grad-ready hooks do not fire for the row
/// gradient.
pub fn embedding_sparse(weight: &Var, ids: &Tensor) -> AutodiffResult<Var> {
    embedding_rows(weight, ids, None)
}

/// [`embedding_sparse`] where entries equal to `skip` give their row no gradient.
pub(crate) fn embedding_rows(weight: &Var, ids: &Tensor, skip: Option<i32>) -> AutodiffResult<Var> {
    if ids.dtype() != DType::I32 {
        return Err(TensorError::IndexDType {
            op: "embedding_sparse",
            dtype: ids.dtype(),
        }
        .into());
    }
    let table = weight.value();
    let &[_, dim] = table.dims() else {
        return Err(AutodiffError::ShapeMismatch {
            expected: vec![0, 0],
            got: table.dims().to_vec(),
        });
    };
    let n = ids.numel();
    let out_device = ids.device();
    let mut shape = ids.dims().to_vec();
    shape.push(dim);
    let (rows, value) = if table.device() == Device::cpu() {
        let mut host = ids.to_vec::<i32>()?;
        let value = table.host_rows(&host, &out_device)?;
        if let Some(skip) = skip {
            host.iter_mut()
                .filter(|id| **id == skip)
                .for_each(|id| *id = -1);
        }
        (Tensor::from_vec(host, &[n], &Device::cpu())?, value)
    } else {
        let flat = ids.to(&table.device())?.reshape(&[n])?;
        let value = table.index_select(0, &flat)?.to(&out_device)?;
        let rows = match skip {
            Some(skip) => {
                let pad = Tensor::full(&[1], f64::from(skip), DType::I32, &flat.device())?;
                let none = Tensor::full(&[n], -1.0, DType::I32, &flat.device())?;
                flat.ne(&pad)?.where_(&flat, &none)?
            }
            None => flat,
        };
        (rows, value)
    };
    let value = value.reshape(&shape)?;
    let target = weight.clone();
    let rule = Arc::new(
        move |grad: &Tensor| -> AutodiffResult<Vec<Option<Tensor>>> {
            let values = grad
                .reshape(&[n, dim])?
                .to_dtype(DType::F32)?
                .to(&target.device())?;
            check("embedding_sparse", AnomalyPhase::Backward, &values)?;
            target.accumulate_row_grad(RowGrad::new(rows.clone(), values)?)?;
            Ok(vec![None])
        },
    );
    Ok(Var::custom(&[weight], value, rule))
}

/// Zero each element with probability `p` and scale the rest by `1 / (1 - p)`, using a
/// mask from the stream named by `key`, an `I32` tensor from [`Tensor::random_key`] on the
/// device of `x`. Returns `x` unchanged when not `training`. A traced function that takes
/// `key` as an argument draws a new mask for each key.
pub fn dropout(x: &Var, p: f64, key: &Tensor, training: bool) -> AutodiffResult<Var> {
    if !(0.0..1.0).contains(&p) {
        return Err(AutodiffError::InvalidProbability { p });
    }
    if !training || p == 0.0 {
        return Ok(x.clone());
    }
    let mask = Tensor::random(RandomKind::Mask { p: p as f32 }, &x.dims(), x.dtype(), key)?;
    x.mul(&Var::new(mask))
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::autodiff::check::{check_device, check_numeric, gpu, input, values};
    use crate::autodiff::with_no_grad;
    use crate::device::Device;

    fn ids(data: &[i32], dims: &[usize], device: &Device) -> Tensor {
        Tensor::from_slice(data, dims, device).unwrap()
    }

    #[test]
    fn sparse_embedding_rows_sum_to_the_dense_gradient() {
        let cpu = Device::cpu();
        let table = Tensor::from_vec(values(15, 80, -1.0, 1.0), &[5, 3], &cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let tokens = [1, 3, 1, 0, 3, 1];
        let coef = Tensor::from_vec(values(18, 81, -1.0, 1.0), &[2, 3, 3], &cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let dense = Var::parameter(table.clone());
        embedding(&dense, &ids(&tokens, &[2, 3], &cpu))
            .unwrap()
            .mul(&Var::new(coef.clone()))
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        let want = dense.grad().unwrap().to_vec::<f32>().unwrap();
        let mut pairs = vec![(cpu.clone(), cpu.clone())];
        if let Some(gpu) = gpu() {
            pairs.extend([(cpu.clone(), gpu.clone()), (gpu.clone(), gpu)]);
        }
        for (home, device) in pairs {
            let sparse = Var::parameter(table.to(&home).unwrap());
            let out = embedding_sparse(&sparse, &ids(&tokens, &[2, 3], &device)).unwrap();
            assert_eq!(out.device(), device);
            let coef = Var::new(coef.to(&device).unwrap());
            out.mul(&coef)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            assert!(sparse.grad().is_none());
            let grad = sparse.row_grad().unwrap();
            assert_eq!(grad.values().device(), home);
            assert_eq!(grad.rows().to_vec::<i32>().unwrap(), tokens);
            let rows = grad.values().to_vec::<f32>().unwrap();
            let mut got = vec![0.0f32; 15];
            for (i, &r) in tokens.iter().enumerate() {
                for c in 0..3 {
                    got[r as usize * 3 + c] += rows[i * 3 + c];
                }
            }
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-6, "{got:?} vs {want:?}");
            }
            let wrong = Tensor::from_slice(&[1.0f32], &[1], &device).unwrap();
            assert!(embedding_sparse(&sparse, &wrong).is_err());
        }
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
        let masked = |v: &[Var]| {
            let bias = bias.to_dtype(v[0].dtype())?.to(&v[0].device())?;
            attention(&v[0], &v[1], &v[2], Some(&bias), false, 0.35)
        };
        let causal = |v: &[Var]| attention(&v[0], &v[1], &v[2], None, true, 0.35);
        check_numeric(&causal, &all, 1e-5);
        check_numeric(&masked, &all, 1e-5);
        check_device(&causal, &all, DType::F32, 1e-3);
        check_device(&masked, &all, DType::F32, 1e-3);
        check_device(&causal, &all, DType::BF16, 1e-1);
    }

    #[test]
    fn composed_attention_matches_the_tensor_op() {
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
            let want = q.attention(&k, &v, mask, causal, 0.4).unwrap().0;
            let vars = [&q, &k, &v].map(|x| Var::new(x.clone()));
            let got = composed_attention(&vars[0], &vars[1], &vars[2], mask, causal, 0.4)
                .unwrap()
                .unwrap()
                .value();
            let (got, want) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5));
        }
    }

    #[test]
    fn kda_matches_finite_differences() {
        let cpu = Device::cpu();
        let weight = |dims: &[usize], seed, like: &Var| {
            let n = dims.iter().product();
            let t = Tensor::from_vec(values(n, seed, 0.5, 1.5), dims, &cpu).unwrap();
            Var::new(
                t.to_dtype(like.dtype())
                    .unwrap()
                    .to(&like.device())
                    .unwrap(),
            )
        };
        let packed = [1, 70, 1, 3, 2];
        let inputs = |[b, t, h, k, v]: [usize; 5], n, seed| {
            vec![
                input(&[b, t, h, k], seed, -1.0, 1.0),
                input(&[b, t, h, k], seed + 1, -0.5, 0.5),
                input(&[b, t, h, v], seed + 2, -1.0, 1.0),
                input(&[b, t, h, k], seed + 3, -0.3, -0.01),
                input(&[b, t, h], seed + 4, 0.2, 1.8),
                input(&[n, h, k, v], seed + 5, -1.0, 1.0),
            ]
        };
        let cu = ids(&[0, 5, 70], &[3], &cpu);
        let both = |x: &[Var]| {
            let state = x.get(5);
            let (o, s) = kda(&x[0], &x[1], &x[2], &x[3], &x[4], state, Some(&cu), None)?;
            let wo = weight(&o.dims(), 160, &o);
            let ws = weight(&s.dims(), 161, &s);
            o.mul(&wo)?.sum_all()?.add(&s.mul(&ws)?.sum_all()?)
        };
        check_numeric(&both, &inputs(packed, 2, 162), 1e-5);
        check_device(&both, &inputs(packed, 2, 162), DType::F32, 1e-4);
        let batched = |x: &[Var]| {
            let (o, _) = kda(&x[0], &x[1], &x[2], &x[3], &x[4], None, None, Some(0.7))?;
            Ok(o)
        };
        let mut plain = inputs([2, 4, 2, 3, 2], 2, 170);
        plain.pop();
        check_numeric(&batched, &plain, 1e-5);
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
        let stats = |v: &Var| {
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
        let op = |v: &[Var]| Ok(batch_norm_train(&v[0], &v[1], &v[2], 1e-5)?.output);
        check_device(&op, &all, DType::F32, 1e-3);
        check_device(&op, &all, DType::BF16, 1e-1);
        let x = Var::new(
            Tensor::from_vec(vec![1.0f32, 3.0, 10.0, 14.0], &[2, 2], &Device::cpu()).unwrap(),
        );
        let ones = Var::new(Tensor::ones(&[2], DType::F32, &Device::cpu()).unwrap());
        let zeros = Var::new(Tensor::zeros(&[2], DType::F32, &Device::cpu()).unwrap());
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
        let table = input(&[7, 4], 74, -1.0, 1.0);
        let lookup = |v: &[Var]| {
            let tokens = ids(&[6, 1, 1, 0, 3, 6], &[2, 3], &v[0].device());
            embedding(&v[0], &tokens)?.gelu()
        };
        check_device(&lookup, &[table], DType::F32, 1e-4);
        let logits = input(&[4, 6], 75, -2.0, 2.0);
        let loss = |v: &[Var]| {
            let targets = ids(&[5, 0, 2, 2], &[4], &v[0].device());
            cross_entropy(&v[0], &targets, &NllConfig::default())
        };
        check_device(&loss, &[input(&[4, 6], 75, -2.0, 2.0)], DType::F32, 1e-4);
        check_device(&loss, &[logits], DType::BF16, 5e-2);
    }

    #[test]
    fn dropout_follows_key_and_scales() {
        let cpu = Device::cpu();
        let x = Var::parameter(Tensor::ones(&[1000], DType::F32, &cpu).unwrap());
        let key = |seed| Tensor::random_key(seed, 0, &cpu).unwrap();
        let a = dropout(&x, 0.25, &key(7), true).unwrap();
        let b = dropout(&x, 0.25, &key(7), true).unwrap();
        let c = dropout(&x, 0.25, &key(8), true).unwrap();
        let (va, vb, vc) = (
            a.value().to_vec::<f32>().unwrap(),
            b.value().to_vec::<f32>().unwrap(),
            c.value().to_vec::<f32>().unwrap(),
        );
        assert_eq!(va, vb);
        assert_ne!(va, vc);
        assert!(va.iter().all(|&v| v == 0.0 || (v - 4.0 / 3.0).abs() < 1e-6));
        let kept = va.iter().filter(|&&v| v != 0.0).count();
        assert!((650..850).contains(&kept));
        a.sum_all().unwrap().backward().unwrap();
        assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), va);
        assert!(dropout(&x, 0.5, &key(1), false).unwrap().ptr_eq(&x));
        assert!(dropout(&x, 1.0, &key(1), true).is_err());
    }

    struct Mlp {
        params: Vec<Var>,
    }

    impl Mlp {
        fn new(device: &Device) -> Mlp {
            let shapes: [&[usize]; 4] = [&[16, 6], &[16], &[3, 16], &[3]];
            let params = shapes
                .iter()
                .enumerate()
                .map(|(i, dims)| {
                    let scale = if dims.len() == 2 { 0.4 } else { 0.0 };
                    let n = dims.iter().product();
                    let data: Vec<f64> = values(n, 80 + i as u64, -scale, scale);
                    let t = Tensor::from_vec(data, dims, &Device::cpu()).unwrap();
                    Var::parameter(t.to_dtype(DType::F32).unwrap().to(device).unwrap())
                })
                .collect();
            Mlp { params }
        }

        fn loss(&self, x: &Var, targets: &Tensor) -> Var {
            let p = &self.params;
            let hidden = linear(x, &p[0], Some(&p[1])).unwrap().gelu().unwrap();
            let logits = linear(&hidden, &p[2], Some(&p[3])).unwrap();
            cross_entropy(&logits, targets, &NllConfig::default()).unwrap()
        }

        fn sgd(&self, lr: f64) {
            for param in &self.params {
                let grad = param.grad().unwrap();
                let next = with_no_grad(|| param.value().sub(&grad.mul_scalar(lr).unwrap()));
                param.set_value(next.unwrap()).unwrap();
                param.zero_grad();
            }
        }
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
        let x = Var::new(x.to_dtype(DType::F32).unwrap().to(device).unwrap());
        let targets = ids(&classes, &[rows], device);
        let net = Mlp::new(device);
        let mut losses = Vec::new();
        for _ in 0..40 {
            let loss = net.loss(&x, &targets);
            losses.push(loss.value().item::<f32>().unwrap());
            loss.backward().unwrap();
            net.sgd(0.5);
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
