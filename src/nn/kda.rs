//! Kimi delta attention.

use super::error::NnResult;
use crate::tensor::{KdaSpec, Tensor, kda_recorded};
use crate::trace::forbid_read;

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
/// the inputs. Traced as one node: a [`jit`](crate::trace::jit) step replays its kernels
/// with the rest of the step, and only reverse mode differentiates it.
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
    if let Some(cu) = cu_seqlens {
        forbid_read("kda", cu)?;
    }
    let spec = KdaSpec {
        scale,
        state: initial_state.is_some(),
        cu_seqlens: cu_seqlens.cloned(),
    };
    let mut inputs = vec![q, k, v, g, beta];
    inputs.extend(initial_state);
    Ok(kda_recorded(&inputs, &spec)?)
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::nn::check::{check_device, check_numeric, gpu, input, values};
    use crate::trace::jit;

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

    #[test]
    fn jitted_decode_step_replays_kda_on_device() {
        let Some(device) = gpu() else {
            return;
        };
        let make = |dims: &[usize], seed, lo, hi| {
            let n = dims.iter().product();
            Tensor::from_vec(values(n, seed, lo, hi), dims, &Device::cpu())
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
        };
        let step = |x: &Vec<Tensor>| -> NnResult<Vec<Tensor>> {
            let (o, s) = kda(&x[0], &x[1], &x[2], &x[3], &x[4], Some(&x[5]), None, None)?;
            Ok(vec![o.mul_scalar(2.0)?, s])
        };
        let compiled = jit(step);
        let mut state = make(&[2, 2, 4, 3], 300, -1.0, 1.0);
        let mut host_state = state.clone();
        for seed in 0..6u64 {
            let at = 310 + 10 * seed;
            let t = if seed < 3 { 1 } else { 70 };
            let host = vec![
                make(&[2, t, 2, 4], at, -1.0, 1.0),
                make(&[2, t, 2, 4], at + 1, -0.5, 0.5),
                make(&[2, t, 2, 3], at + 2, -1.0, 1.0),
                make(&[2, t, 2, 4], at + 3, -0.3, -0.01),
                make(&[2, t, 2], at + 4, 0.2, 1.8),
            ];
            let mut args: Vec<Tensor> = host.iter().map(|t| t.to(&device).unwrap()).collect();
            args.push(state.to(&device).unwrap());
            let got = compiled.call(&args).unwrap();
            let mut want_args = host.clone();
            want_args.push(host_state.clone());
            let want = step(&want_args).unwrap();
            for (g, w) in got.iter().zip(&want) {
                let g = g.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap();
                let w = w.to_vec::<f32>().unwrap();
                assert!(g.iter().zip(&w).all(|(a, b)| (a - b).abs() < 1e-4));
            }
            state = got[1].to(&Device::cpu()).unwrap();
            host_state = want[1].clone();
        }
        assert_eq!((compiled.compiles(), compiled.replays()), (2, 2));
    }
}
