use std::sync::{Arc, Mutex, PoisonError};

use numina::DType;

use super::anomaly::check;
use super::error::{AnomalyPhase, AutodiffError, AutodiffResult};
use super::row_grad::RowGrad;
use super::var::{Var, with_no_grad};
use crate::device::Device;
use crate::tensor::{Tensor, TensorError, kda as tensor_kda, kda_backward};
use crate::trace::{Op, TraceError, record_node, recording, trace_closed};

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
/// the inputs. Eager only: tracing it fails with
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

/// A lookup of rows of `weight` by `ids` whose backward leaves the weight a [`RowGrad`] of the looked-up rows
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

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::autodiff::check::{check_device, check_numeric, gpu, input, values};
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
        let index = ids(&tokens, &[6, 1], &cpu).broadcast_to(&[6, 3]).unwrap();
        dense
            .gather(0, &index)
            .unwrap()
            .reshape(&[2, 3, 3])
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
}
