//! Composite operations written out as differentiable primitives, for transforms that
//! need more than the composite's own fast rule: higher-order and forward-mode
//! derivatives, and gradients that reach secondary outputs.

use numina::DType;

use super::error::{TraceError, TraceResult};
use super::graph::Op;
use crate::tensor::{
    Tensor, TensorError, TensorResult, attention_composed, attention_with_composed,
    short_conv_composed,
};

const GELU_SCALE: f64 = 0.797_884_560_802_865_4;
const GELU_CUBIC: f64 = 0.044_715;

fn at(ins: &[Tensor], index: usize) -> TensorResult<&Tensor> {
    ins.get(index)
        .ok_or(TensorError::NotDifferentiable { op: "graph node" })
}

fn gelu_slope(x: &Tensor) -> TensorResult<Tensor> {
    let x2 = x.mul(x)?;
    let inner = x
        .add(&x2.mul(x)?.mul_scalar(GELU_CUBIC)?)?
        .mul_scalar(GELU_SCALE)?;
    let t = inner.tanh()?;
    let left = t.add_scalar(1.0)?.mul_scalar(0.5)?;
    let sech2 = t.mul(&t)?.neg()?.add_scalar(1.0)?;
    let poly = x2
        .mul_scalar(3.0 * GELU_CUBIC)?
        .add_scalar(1.0)?
        .mul_scalar(GELU_SCALE)?;
    let right = x.mul(&sech2)?.mul(&poly)?.mul_scalar(0.5)?;
    left.add(&right)
}

fn softmax_backward(y: &Tensor, dy: &Tensor, axis: usize, log: bool) -> TensorResult<Tensor> {
    if log {
        let total = dy.sum(&[axis], true)?;
        dy.sub(&y.exp()?.mul(&total)?)
    } else {
        let dot = dy.mul(y)?.sum(&[axis], true)?;
        y.mul(&dy.sub(&dot)?)
    }
}

fn rows(x: &Tensor) -> TensorResult<(usize, usize)> {
    let n = x.dims().last().copied().unwrap_or(1);
    Ok((x.numel() / n.max(1), n))
}

fn layer_norm(x: &Tensor, gamma: &Tensor, beta: &Tensor, eps: f64) -> TensorResult<Vec<Tensor>> {
    let (rows, _) = rows(x)?;
    let last = [x.rank() - 1];
    let mean = x.mean(&last, true)?;
    let centered = x.sub(&mean)?;
    let variance = centered.mul(&centered)?.mean(&last, true)?;
    let rstd = variance.add_scalar(eps)?.pow_scalar(-0.5)?;
    let y = centered.mul(&rstd)?.mul(gamma)?.add(beta)?;
    let stats = if x.dtype() == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    Ok(vec![
        y,
        mean.reshape(&[rows])?.to_dtype(stats)?,
        rstd.reshape(&[rows])?.to_dtype(stats)?,
    ])
}

fn layer_norm_backward(ins: &[Tensor]) -> TensorResult<Vec<Tensor>> {
    let (x, dy, gamma) = (at(ins, 0)?, at(ins, 1)?, at(ins, 2)?);
    let (rows, n) = rows(x)?;
    let dtype = x.dtype();
    let (flat, dy) = (x.reshape(&[rows, n])?, dy.reshape(&[rows, n])?);
    let mean = at(ins, 3)?.to_dtype(dtype)?.reshape(&[rows, 1])?;
    let rstd = at(ins, 4)?.to_dtype(dtype)?.reshape(&[rows, 1])?;
    let xhat = flat.sub(&mean)?.mul(&rstd)?;
    let scaled = dy.mul(gamma)?;
    let m1 = scaled.mean(&[1], true)?;
    let m2 = scaled.mul(&xhat)?.mean(&[1], true)?;
    let dx = rstd.mul(&scaled.sub(&m1)?.sub(&xhat.mul(&m2)?)?)?;
    let dgamma = dy.mul(&xhat)?.sum(&[0], false)?;
    let dbeta = dy.sum(&[0], false)?;
    Ok(vec![dx.reshape(x.dims())?, dgamma, dbeta])
}

fn rms_norm(x: &Tensor, gamma: &Tensor, eps: f64) -> TensorResult<Tensor> {
    let compute = if x.dtype() == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let wide = x.to_dtype(compute)?;
    let last = x.rank() - 1;
    let scale = wide
        .mul(&wide)?
        .mean(&[last], true)?
        .add_scalar(eps)?
        .rsqrt()?;
    let y = wide.mul(&scale)?.mul(&gamma.to_dtype(compute)?)?;
    y.to_dtype(x.dtype())
}

fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> TensorResult<Tensor> {
    let half = x.dims()[3] / 2;
    let (lo, hi) = (x.narrow(0, half, 3)?, x.narrow(half, half, 3)?);
    let turned = Tensor::cat(&[hi.neg()?, lo], 3)?;
    let (cos, sin) = (cos.unsqueeze(2)?, sin.unsqueeze(2)?);
    x.mul(&cos)?.add(&turned.mul(&sin)?)
}

fn cross_entropy_rows(x: &Tensor, targets: &Tensor) -> TensorResult<Vec<Tensor>> {
    let rows = x.dims()[0];
    let log_probs = x.log_softmax(1)?;
    let picked = log_probs.gather(&targets.reshape(&[rows, 1])?, 1)?;
    let lse = x.sub(&log_probs)?.narrow(0, 1, 1)?.reshape(&[rows])?;
    Ok(vec![
        picked.neg()?.reshape(&[rows])?,
        lse.to_dtype(DType::F32)?,
    ])
}

fn cross_entropy_backward(ins: &[Tensor]) -> TensorResult<Vec<Tensor>> {
    let (x, targets, lse, g) = (at(ins, 0)?, at(ins, 1)?, at(ins, 2)?, at(ins, 3)?);
    let (rows, classes) = (x.dims()[0], x.dims()[1]);
    let probs = x
        .sub(&lse.to_dtype(x.dtype())?.reshape(&[rows, 1])?)?
        .exp()?;
    let hits = Tensor::ones(&[rows, 1], x.dtype(), &x.device())?.scatter_add(
        &targets.reshape(&[rows, 1])?,
        &[rows, classes],
        1,
    )?;
    Ok(vec![probs.sub(&hits)?.mul(&g.reshape(&[rows, 1])?)?])
}

/// `op` over `ins` computed from primitives that each have their own derivative rules,
/// matching the op's results in shape and dtype.
pub(crate) fn decompose(op: &Op, ins: &[Tensor]) -> TraceResult<Vec<Tensor>> {
    let one = |t: TensorResult<Tensor>| t.map(|t| vec![t]);
    Ok(match op {
        Op::GeluBackward => one(at(ins, 1)?.mul(&gelu_slope(at(ins, 0)?)?)),
        Op::SoftmaxBackward { axis, log } => {
            one(softmax_backward(at(ins, 0)?, at(ins, 1)?, *axis, *log))
        }
        Op::LayerNorm { eps } => layer_norm(at(ins, 0)?, at(ins, 1)?, at(ins, 2)?, *eps),
        Op::LayerNormBackward => layer_norm_backward(ins),
        Op::RmsNorm { eps } => one(rms_norm(at(ins, 0)?, at(ins, 1)?, *eps)),
        Op::Rope => one(rope(at(ins, 0)?, at(ins, 1)?, at(ins, 2)?)),
        Op::ShortConv => short_conv_composed(ins),
        Op::Attention { causal, scale } => attention_composed(ins, *causal, *scale, false),
        Op::AttentionBackward { causal, scale } => attention_composed(ins, *causal, *scale, true),
        Op::AttentionWith(spec) => attention_with_composed(spec, ins, false),
        Op::AttentionWithBackward(spec) => attention_with_composed(spec, ins, true),
        Op::CrossEntropyRows => cross_entropy_rows(at(ins, 0)?, at(ins, 1)?),
        Op::CrossEntropyBackward => cross_entropy_backward(ins),
        Op::Fused(kernel) => {
            let refs: Vec<&Tensor> = ins.iter().collect();
            kernel.evaluate(&refs)
        }
        Op::MatmulEpilogue { bias, epilogue } => {
            let (a, b) = (at(ins, 0)?, at(ins, 1)?);
            let y = if *bias {
                a.matmul_bias(b, at(ins, 2)?)?
            } else {
                a.matmul(b)?
            };
            let x = epilogue.operand().then(|| ins.last()).flatten();
            epilogue.evaluate(y, x)
        }
        _ => {
            return Err(TraceError::Tensor(TensorError::NotDifferentiable {
                op: op.name(),
            }));
        }
    }?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::values;
    use crate::device::Device;

    fn random(dims: &[usize], seed: u64) -> Tensor {
        let n = dims.iter().product();
        let data: Vec<f32> = values(n, seed, -1.0, 1.0)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        Tensor::from_vec(data, dims, &Device::cpu()).unwrap()
    }

    fn close(a: &Tensor, b: &Tensor) {
        assert_eq!(a.dims(), b.dims());
        let (a, b) = (a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap());
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }

    #[test]
    fn grouped_heads_and_batch_mask_match_repeated_heads() {
        let (b, h, kvh, tq, tk, d) = (2, 4, 2, 3, 4, 5);
        let (q, k, v) = (
            random(&[b, h, tq, d], 1),
            random(&[b, kvh, tk, d], 2),
            random(&[b, kvh, tk, d], 3),
        );
        let mask = random(&[b, tq, tk], 4);
        let group = |x: &Tensor| x.repeat_interleave(h / kvh, 1).unwrap();
        let full = mask
            .unsqueeze(1)
            .unwrap()
            .broadcast_to(&[b, h, tq, tk])
            .unwrap()
            .contiguous()
            .unwrap();
        let op = Op::Attention {
            causal: true,
            scale: 0.4,
        };
        let got = decompose(&op, &[q.clone(), k.clone(), v.clone(), mask.clone()]).unwrap();
        let want = decompose(&op, &[q.clone(), group(&k), group(&v), full.clone()]).unwrap();
        close(&got[0], &want[0]);
        close(&got[1], &want[1]);

        let dout = random(&[b, h, tq, d], 5);
        let back = Op::AttentionBackward {
            causal: true,
            scale: 0.4,
        };
        let saved = [got[0].clone(), got[1].clone(), dout];
        let mut ins = vec![q.clone(), k, v];
        ins.extend(saved.clone());
        ins.push(mask);
        let got = decompose(&back, &ins).unwrap();
        let mut ins = vec![q, group(&ins[1]), group(&ins[2])];
        ins.extend(saved);
        ins.push(full);
        let want = decompose(&back, &ins).unwrap();
        let fold = |x: &Tensor| {
            x.reshape(&[b, kvh, h / kvh, tk, d])
                .unwrap()
                .sum(&[2], false)
                .unwrap()
        };
        close(&got[0], &want[0]);
        close(&got[1], &fold(&want[1]));
        close(&got[2], &fold(&want[2]));
    }
}
