//! Mixture-of-experts routing as plain functions: pick experts per token, sort tokens by
//! expert for [`Tensor::grouped_matmul`], and put the results back.

use numina::DType;

use super::error::{NnError, NnResult};
use crate::tensor::Tensor;

/// How router logits become expert scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RouterScore {
    Softmax,
    Sigmoid,
}

/// Options of [`route`]: `top_k` experts per token, scored by `score`, with their weights
/// rescaled to sum to one when `normalize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouterConfig {
    pub top_k: usize,
    pub score: RouterScore,
    pub normalize: bool,
}

/// Experts chosen for each of `tokens` rows: `weights` `[tokens, k]` in the logits' dtype,
/// `experts` `[tokens, k]` `I32`, and `scores`, every expert's score `[tokens, experts]`.
#[derive(Debug, Clone)]
pub struct Routing {
    pub weights: Tensor,
    pub experts: Tensor,
    pub scores: Tensor,
}

/// Tokens sorted by expert, from [`dispatch`]. Each of the `tokens * k` assignments is a
/// slot `token * k + j`; `order` names the slot at each sorted position, `tokens` its
/// token, `inverse` the sorted position of each slot, and `offsets`, `I32`
/// `[experts + 1]`, where each expert's rows start, as [`Tensor::grouped_matmul`] takes
/// them.
#[derive(Debug, Clone)]
pub struct Dispatch {
    pub order: Tensor,
    pub tokens: Tensor,
    pub inverse: Tensor,
    pub offsets: Tensor,
}

fn invalid(module: &'static str, t: &Tensor) -> NnError {
    NnError::InvalidInput {
        module,
        dims: t.dims().to_vec(),
    }
}

/// The `top_k` experts of each row of `logits`, `[tokens, experts]`. With `bias`,
/// `[experts]`, experts are chosen by score plus bias while the weights stay the plain
/// scores, the bias-only balancing of DeepSeek-V3.
pub fn route(logits: &Tensor, bias: Option<&Tensor>, config: &RouterConfig) -> NnResult<Routing> {
    let &[_, experts] = logits.dims() else {
        return Err(invalid("route", logits));
    };
    if config.top_k == 0 || config.top_k > experts {
        return Err(NnError::InvalidConfig {
            module: "route",
            field: "top_k",
        });
    }
    let scores = match config.score {
        RouterScore::Softmax => logits.softmax(1)?,
        RouterScore::Sigmoid => logits.sigmoid()?,
    };
    let (mut weights, chosen) = match bias {
        Some(bias) => {
            let (_, chosen) = scores.add(bias)?.topk(config.top_k, 1, true)?;
            (scores.gather(1, &chosen)?, chosen)
        }
        None => scores.topk(config.top_k, 1, true)?,
    };
    if config.normalize {
        weights = weights.div(&weights.sum(&[1], true)?)?;
    }
    Ok(Routing {
        weights,
        experts: chosen,
        scores,
    })
}

/// Sort the assignments of `experts`, `[tokens, k]` `I32`, by expert, keeping token order
/// within an expert. Ids of `num_experts` or more, as [`drop_over_capacity`] gives,
/// sort last and fall outside every group. Runs where `experts` is, without reading it
/// back.
pub fn dispatch(experts: &Tensor, num_experts: usize) -> NnResult<Dispatch> {
    let &[tokens, k] = experts.dims() else {
        return Err(invalid("dispatch", experts));
    };
    if experts.dtype() != DType::I32 {
        return Err(invalid("dispatch", experts));
    }
    let device = experts.device();
    let slots = tokens * k;
    let flat = experts.reshape(&[slots])?;
    let keys = flat
        .to_dtype(DType::F32)?
        .minimum_scalar(num_experts as f64)?;
    let order = keys.argsort(0, false)?;
    let tokens_of = order
        .to_dtype(DType::F32)?
        .div_scalar(k as f64)?
        .floor()?
        .to_dtype(DType::I32)?;
    let inverse = order.to_dtype(DType::F32)?.argsort(0, false)?;
    let ids = keys.to_dtype(DType::I32)?;
    let ones = Tensor::ones(&[slots], DType::F32, &device)?;
    let counts = ones
        .scatter_add(0, &ids, &[num_experts + 1])?
        .narrow(0, 0, num_experts)?;
    let zero = Tensor::zeros(&[1], DType::F32, &device)?;
    let offsets = Tensor::cat(&[zero, counts.cumsum(0)?], 0)?.to_dtype(DType::I32)?;
    Ok(Dispatch {
        order,
        tokens: tokens_of,
        inverse,
        offsets,
    })
}

/// Rows of `x`, `[tokens, dim]`, in the sorted order of `d`: `[tokens * k, dim]`.
pub fn permute(x: &Tensor, d: &Dispatch) -> NnResult<Tensor> {
    Ok(x.index_select(0, &d.tokens)?)
}

/// Rows `y`, `[tokens * k, dim]` in the sorted order of `d`, put back in token order and
/// summed over each token's `k` slots with `weights`, `[tokens, k]`.
pub fn unpermute(y: &Tensor, d: &Dispatch, weights: &Tensor) -> NnResult<Tensor> {
    let (&[tokens, k], &[_, dim]) = (weights.dims(), y.dims()) else {
        return Err(invalid("unpermute", y));
    };
    let slots = y.index_select(0, &d.inverse)?.reshape(&[tokens, k, dim])?;
    Ok(slots
        .mul(&weights.to_dtype(y.dtype())?.unsqueeze(2)?)?
        .sum(&[1], false)?)
}

/// `experts`, `[tokens, k]` `I32` ids below `num_experts`, with each assignment beyond the first `capacity` of its
/// expert replaced by `num_experts`, which [`dispatch`] leaves out of every group. Earlier
/// choices come first: every token's first expert outranks any token's second, and
/// within a choice earlier tokens win. Zero the matching weights to drop those tokens.
pub fn drop_over_capacity(
    experts: &Tensor,
    num_experts: usize,
    capacity: usize,
) -> NnResult<Tensor> {
    let &[tokens, k] = experts.dims() else {
        return Err(invalid("drop_over_capacity", experts));
    };
    let by_choice = experts
        .transpose(0, 1)?
        .contiguous()?
        .reshape(&[k * tokens])?;
    let hits = by_choice.one_hot(num_experts, DType::F32)?;
    let rank = hits.cumsum(0)?.mul(&hits)?.sum(&[1], false)?;
    let device = experts.device();
    let keep = rank.le(&Tensor::full(&[1], capacity as f64, DType::F32, &device)?)?;
    let dropped = Tensor::full(&[1], num_experts as f64, DType::F32, &device)?;
    let kept = keep.select(&by_choice.to_dtype(DType::F32)?, &dropped)?;
    Ok(kept
        .reshape(&[k, tokens])?
        .transpose(0, 1)?
        .contiguous()?
        .to_dtype(DType::I32)?)
}

/// Load-balancing loss of Switch Transformer: `experts * sum_e f_e p_e`, with `f_e` the
/// share of assignments in `experts`, `[tokens, k]`, that went to `e` and `p_e` the mean
/// score of `e` in `scores`, `[tokens, experts]`. One when the load is even.
pub fn load_balancing_loss(scores: &Tensor, experts: &Tensor) -> NnResult<Tensor> {
    let (&[_, n], &[tokens, k]) = (scores.dims(), experts.dims()) else {
        return Err(invalid("load_balancing_loss", scores));
    };
    let device = scores.device();
    let flat = experts
        .reshape(&[tokens * k])?
        .to_dtype(DType::F32)?
        .minimum_scalar(n as f64)?
        .to_dtype(DType::I32)?;
    let counts = Tensor::ones(&[tokens * k], DType::F32, &device)?
        .scatter_add(0, &flat, &[n + 1])?
        .narrow(0, 0, n)?
        .div_scalar((tokens * k).max(1) as f64)?;
    let mean = scores.mean(&[0], false)?;
    Ok(counts
        .to_dtype(scores.dtype())?
        .mul(&mean)?
        .sum_all()?
        .mul_scalar(n as f64)?)
}

/// Router z-loss of ST-MoE: the mean over tokens of `logsumexp(logits)^2`.
pub fn router_z_loss(logits: &Tensor) -> NnResult<Tensor> {
    let lse = logits.logsumexp(&[1], false)?;
    Ok(lse.mul(&lse)?.mean_all()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::nn::check::{Input, check_device, check_numeric, input, tensor};

    const EXPERTS: usize = 4;

    fn layer(v: &[Tensor], capacity: usize) -> NnResult<Tensor> {
        let config = RouterConfig {
            top_k: 2,
            score: RouterScore::Softmax,
            normalize: true,
        };
        let r = route(&v[0].matmul(&v[1])?, None, &config)?;
        let experts = drop_over_capacity(&r.experts, EXPERTS, capacity)?;
        let d = dispatch(&experts, EXPERTS)?;
        let h = permute(&v[0], &d)?
            .grouped_matmul(&v[2], &d.offsets)?
            .tanh()?;
        let aux = load_balancing_loss(&r.scores, &experts)?.mul_scalar(0.1)?;
        Ok(unpermute(&h, &d, &r.weights)?.add(&aux)?)
    }

    fn inputs() -> [Input; 3] {
        [
            input(&[9, 6], 1, -1.0, 1.0),
            input(&[6, EXPERTS], 2, -1.5, 1.5),
            input(&[EXPERTS, 6, 5], 3, -1.0, 1.0),
        ]
    }

    #[test]
    fn routed_layer_matches_dense_reference_and_gradients() {
        let cpu = Device::cpu();
        let v: Vec<Tensor> = inputs()
            .iter()
            .map(|i| tensor(i, DType::F64, &cpu))
            .collect();
        let got = layer(&v, 9).unwrap().to_vec::<f64>().unwrap();
        let config = RouterConfig {
            top_k: 2,
            score: RouterScore::Softmax,
            normalize: true,
        };
        let r = route(&v[0].matmul(&v[1]).unwrap(), None, &config).unwrap();
        let aux = load_balancing_loss(&r.scores, &r.experts)
            .unwrap()
            .item::<f64>()
            .unwrap();
        let (ws, ids) = (
            r.weights.to_vec::<f64>().unwrap(),
            r.experts.to_vec::<i32>().unwrap(),
        );
        for t in 0..9 {
            let x = v[0].narrow(0, t, 1).unwrap();
            let mut want = vec![aux * 0.1; 5];
            for j in 0..2 {
                let e = ids[t * 2 + j] as usize;
                let w = v[2].narrow(0, e, 1).unwrap().squeeze(0).unwrap();
                let h = x
                    .matmul(&w)
                    .unwrap()
                    .tanh()
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap();
                for (o, h) in want.iter_mut().zip(h) {
                    *o += ws[t * 2 + j] * h;
                }
            }
            for (a, b) in got[t * 5..t * 5 + 5].iter().zip(&want) {
                assert!((a - b).abs() < 1e-12, "{a} {b}");
            }
        }
        check_numeric(&|v| layer(v, 3), &inputs(), 1e-6);
        check_device(&|v| layer(v, 3), &inputs(), DType::F32, 1e-4);
    }

    #[test]
    fn capacity_keeps_first_choices_first() {
        let cpu = Device::cpu();
        let ids = Tensor::from_slice(&[0i32, 1, 0, 2, 1, 0, 0, 1], &[4, 2], &cpu).unwrap();
        let kept = drop_over_capacity(&ids, 3, 2).unwrap();
        assert_eq!(kept.to_vec::<i32>().unwrap(), [0, 1, 0, 2, 1, 3, 3, 3]);
        let d = dispatch(&kept, 3).unwrap();
        assert_eq!(d.offsets.to_vec::<i32>().unwrap(), [0, 2, 4, 5]);
        assert_eq!(d.tokens.to_vec::<i32>().unwrap(), [0, 1, 0, 2, 1, 2, 3, 3]);
        let even = Tensor::full(&[4, 3], 1.0 / 3.0, DType::F32, &cpu).unwrap();
        let loss = load_balancing_loss(&even, &kept)
            .unwrap()
            .item::<f32>()
            .unwrap();
        assert!((loss - 5.0 / 8.0).abs() < 1e-6);
    }
}
