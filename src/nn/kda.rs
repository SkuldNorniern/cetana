//! Kimi delta attention.

use super::error::NnResult;
use crate::tensor::{Tensor, TensorError, kda as forward, kda_backward};
use crate::trace::{TraceResult, host_op};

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
/// A call with a sequence of at least 64 tokens runs in chunks of 64 as fla's chunked form
/// does, the decay inside a chunk taken as differences of its running sums so nothing
/// overflows; shorter calls, decode among them, run the token-by-token recurrence. Both keep
/// every sum in the state's precision, and the backward pass recomputes what it needs from
/// the inputs. Traced as one host node: [`jit`](crate::trace::jit) replays it, and only
/// reverse mode differentiates it.
#[allow(clippy::too_many_arguments)]
pub fn kda(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    initial_state: Option<&Tensor>,
    cu_seqlens: Option<&Tensor>,
    scale: Option<f64>,
) -> NnResult<(Tensor, Tensor)> {
    let mut inputs = vec![q.clone(), k.clone(), v.clone(), g.clone(), beta.clone()];
    inputs.extend(initial_state.cloned());
    let cu = cu_seqlens.cloned();
    let back = cu.clone();
    let outs = host_op(
        "kda",
        &inputs,
        move |x| {
            let (o, state) = forward(
                [&x[0], &x[1], &x[2], &x[3], &x[4]],
                x.get(5),
                cu.as_ref(),
                scale,
            )?;
            Ok(vec![o, state])
        },
        move |ins, outs, gs| gradient(ins, outs, gs, back.clone(), scale),
    )?;
    let mut outs = outs.into_iter();
    match (outs.next(), outs.next()) {
        (Some(o), Some(state)) => Ok((o, state)),
        _ => Err(missing().into()),
    }
}

fn missing() -> TensorError {
    TensorError::NotDifferentiable { op: "kda" }
}

fn gradient(
    ins: &[Tensor],
    outs: &[Tensor],
    gs: &[Option<Tensor>],
    cu: Option<Tensor>,
    scale: Option<f64>,
) -> TraceResult<Vec<Option<Tensor>>> {
    let dout = match &gs[0] {
        Some(g) => g.clone(),
        None => Tensor::zeros(outs[0].dims(), outs[0].dtype(), &outs[0].device())?,
    };
    let has_state = ins.len() == 6;
    let has_dstate = gs[1].is_some();
    let mut args = ins.to_vec();
    args.push(dout);
    args.extend(gs[1].clone());
    let grads = host_op(
        "kda_backward",
        &args,
        move |x| {
            let state = has_state.then(|| &x[5]);
            let at = if has_state { 6 } else { 5 };
            let dstate = has_dstate.then(|| &x[at + 1]);
            let (grads, dstate) = kda_backward(
                [&x[0], &x[1], &x[2], &x[3], &x[4]],
                state,
                cu.as_ref(),
                scale,
                (&x[at], dstate),
            )?;
            let mut out = grads.to_vec();
            out.extend(dstate);
            Ok(out)
        },
        |_, _, _| Err(missing().into()),
    )?;
    let mut grads: Vec<Option<Tensor>> = grads.into_iter().map(Some).collect();
    grads.resize(ins.len(), None);
    Ok(grads)
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::nn::check::{check_device, check_numeric, input, values};

    #[test]
    fn kda_matches_finite_differences() {
        let cpu = Device::cpu();
        let weight = |like: &Tensor, seed| {
            let t =
                Tensor::from_vec(values(like.numel(), seed, 0.5, 1.5), like.dims(), &cpu).unwrap();
            t.to_dtype(like.dtype())
                .unwrap()
                .to(&like.device())
                .unwrap()
        };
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
        let cu = Tensor::from_slice(&[0i32, 5, 70], &[3], &cpu).unwrap();
        let both = |x: &[Tensor]| {
            let (o, s) = kda(&x[0], &x[1], &x[2], &x[3], &x[4], x.get(5), Some(&cu), None)?;
            let axes = |t: &Tensor| (0..t.rank()).collect::<Vec<_>>();
            let lo = o.mul(&weight(&o, 160))?.sum(&axes(&o), false)?;
            let ls = s.mul(&weight(&s, 161))?.sum(&axes(&s), false)?;
            Ok(lo.add(&ls)?)
        };
        let packed = inputs([1, 70, 1, 3, 2], 2, 162);
        check_numeric(&both, &packed, 1e-5);
        check_device(&both, &packed, DType::F32, 1e-4);
        let batched =
            |x: &[Tensor]| Ok(kda(&x[0], &x[1], &x[2], &x[3], &x[4], None, None, Some(0.7))?.0);
        let mut plain = inputs([2, 4, 2, 3, 2], 2, 170);
        plain.pop();
        check_numeric(&batched, &plain, 1e-5);
    }
}
