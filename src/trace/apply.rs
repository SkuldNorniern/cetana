use numina::NuminaError;

use super::control::run_body;
use super::error::TraceResult;
use super::graph::{Op, ReduceOp};
use super::record::record_node_with;
use crate::tensor::{Tensor, TensorError, TensorResult, kda_backward_recorded, kda_recorded};

fn at<'a>(inputs: &[&'a Tensor], index: usize) -> TensorResult<&'a Tensor> {
    inputs
        .get(index)
        .copied()
        .ok_or(TensorError::Numina(NuminaError::InvalidOperand {
            op: "graph node",
        }))
}

/// Run `op` on `inputs` by calling the eager primitive it records.
///
/// A node that runs traced functions is recorded as one node again inside an active
/// recording.
pub(crate) fn apply(op: &Op, inputs: &[&Tensor]) -> TraceResult<Vec<Tensor>> {
    if op.runs_body() {
        let args: Vec<Tensor> = inputs.iter().map(|&t| t.clone()).collect();
        return record_node_with(|| op.clone(), inputs, || run_body(op, &args));
    }
    Ok(primitive(op, inputs)?)
}

fn primitive(op: &Op, inputs: &[&Tensor]) -> TensorResult<Vec<Tensor>> {
    let x = at(inputs, 0);
    let one = |t: TensorResult<Tensor>| t.map(|t| vec![t]);
    match op {
        Op::Input(_)
        | Op::Const(_)
        | Op::Remat(_)
        | Op::ScanLoop { .. }
        | Op::Cond { .. }
        | Op::While { .. }
        | Op::CustomVjp { .. }
        | Op::CustomJvp { .. }
        | Op::Host(_) => Err(TensorError::NotTraceable { op: op.name() }),
        Op::Binary(kind) => one(x?.binary(*kind, at(inputs, 1)?)),
        Op::BinaryScalar(kind, s) => one(x?.binary_scalar(*kind, *s)),
        Op::Unary(kind) => one(x?.unary(*kind)),
        Op::Math(kind) => one(x?.math(*kind)),
        Op::Classify(class) => one(x?.classify(*class)),
        Op::Atan2 => one(x?.atan2(at(inputs, 1)?)),
        Op::Compare(kind) => one(x?.compare(*kind, at(inputs, 1)?)),
        Op::Where => one(x?.select(at(inputs, 1)?, at(inputs, 2)?)),
        Op::Reduce {
            kind,
            axes,
            keepdim,
        } => one(match kind {
            ReduceOp::Sum => x?.sum(axes, *keepdim),
            ReduceOp::Mean => x?.mean(axes, *keepdim),
            ReduceOp::Max => x?.max(axes, *keepdim),
            ReduceOp::Min => x?.min(axes, *keepdim),
            ReduceOp::Prod => x?.prod(axes, *keepdim),
        }),
        Op::ArgReduce { max, axis, keepdim } => one(if *max {
            x?.argmax(*axis, *keepdim)
        } else {
            x?.argmin(*axis, *keepdim)
        }),
        Op::Softmax { axis, log } => one(if *log {
            x?.log_softmax(*axis)
        } else {
            x?.softmax(*axis)
        }),
        Op::Scan { kind, axis } => one(x?.scan(*kind, *axis)),
        Op::Sort { axis, descending } => {
            let (values, index) = x?.sort(*axis, *descending)?;
            Ok(vec![values, index])
        }
        Op::Matmul => one(x?.matmul(at(inputs, 1)?)),
        Op::MatmulBias => one(x?.matmul_bias(at(inputs, 1)?, at(inputs, 2)?)),
        Op::Cholesky => one(x?.cholesky()),
        Op::TriangularSolve {
            lower,
            transpose,
            unit,
        } => one(x?.triangular_solve(at(inputs, 1)?, *lower, *transpose, *unit)),
        Op::Solve => one(x?.solve(at(inputs, 1)?)),
        Op::Slogdet => {
            let (sign, logabs) = x?.slogdet()?;
            Ok(vec![sign, logabs])
        }
        Op::Qr => {
            let (q, r) = x?.qr()?;
            Ok(vec![q, r])
        }
        Op::Eigh => {
            let (w, v) = x?.eigh()?;
            Ok(vec![w, v])
        }
        Op::Svd => {
            let (u, s, vh) = x?.svd()?;
            Ok(vec![u, s, vh])
        }
        Op::Reshape(dims) => one(x?.reshape(dims)),
        Op::Permute(perm) => one(x?.permute(perm)),
        Op::Transpose(a, b) => one(x?.transpose(*a, *b)),
        Op::Flip(axes) => one(x?.flip(axes)),
        Op::Slice {
            axis,
            start,
            end,
            step,
        } => one(x?.slice(*start, *end, *step, *axis)),
        Op::BroadcastTo(dims) => one(x?.broadcast_to(dims)),
        Op::Unsqueeze(axis) => one(x?.unsqueeze(*axis)),
        Op::Squeeze(axis) => one(x?.squeeze(*axis)),
        Op::ScatterSlice {
            dims,
            axis,
            start,
            end,
            step,
        } => one(x?.scatter_slice(dims, *axis, *start, *end, *step)),
        Op::ScatterSlices { dims, axis, ranges } => {
            let parts: Vec<Tensor> = inputs.iter().map(|&t| t.clone()).collect();
            one(Tensor::scatter_slices(&parts, dims, *axis, ranges))
        }
        Op::WriteSliceAt { axis } => one(x?.write_slice_at(at(inputs, 1)?, at(inputs, 2)?, *axis)),
        Op::Contiguous => one(x?.contiguous()),
        Op::Copy => one(x?.copy()),
        Op::StopGradient => one(x?.stop_gradient()),
        Op::ToDType(dtype) => one(x?.to_dtype(*dtype)),
        Op::ToDevice(device) => one(x?.to(device)),
        Op::Gather(axis) => one(x?.gather(at(inputs, 1)?, *axis)),
        Op::ScatterAdd { axis, dims } => one(x?.scatter_add(at(inputs, 1)?, dims, *axis)),
        Op::Cat0 => {
            let parts: Vec<Tensor> = inputs.iter().map(|&t| t.clone()).collect();
            one(Tensor::cat0(&parts))
        }
        Op::LayerNorm { eps } => {
            let (y, mean, rstd) = x?.layer_norm(at(inputs, 1)?, at(inputs, 2)?, *eps)?;
            Ok(vec![y, mean, rstd])
        }
        Op::LayerNormBackward => {
            let (dx, dgamma, dbeta) = x?.layer_norm_backward(
                at(inputs, 1)?,
                at(inputs, 2)?,
                at(inputs, 3)?,
                at(inputs, 4)?,
            )?;
            Ok(vec![dx, dgamma, dbeta])
        }
        Op::RmsNorm { eps } => one(x?.rms_norm(at(inputs, 1)?, *eps)),
        Op::Rope => one(x?.rope(at(inputs, 1)?, at(inputs, 2)?)),
        Op::Kda(spec) => {
            let (o, s) = kda_recorded(inputs, spec)?;
            Ok(vec![o, s])
        }
        Op::KdaBackward { spec, dstate } => kda_backward_recorded(inputs, spec, *dstate),
        Op::IntBinary(kind) => one(x?.int_binary(*kind, at(inputs, 1)?)),
        Op::ShortConv => {
            let (y, next) = x?.short_conv(at(inputs, 1)?, at(inputs, 2)?, at(inputs, 3)?)?;
            Ok(vec![y, next])
        }
        Op::Attention { causal, scale } => {
            let (out, lse) = x?.attention(
                at(inputs, 1)?,
                at(inputs, 2)?,
                inputs.get(3).copied(),
                *causal,
                *scale,
            )?;
            Ok(vec![out, lse])
        }
        Op::AttentionBackward { causal, scale } => {
            let (dq, dk, dv) = x?.attention_backward(
                at(inputs, 1)?,
                at(inputs, 2)?,
                inputs.get(6).copied(),
                [at(inputs, 3)?, at(inputs, 4)?, at(inputs, 5)?],
                *causal,
                *scale,
            )?;
            Ok(vec![dq, dk, dv])
        }
        Op::AttentionWith(spec) => {
            let config = spec.config(inputs.get(3..).unwrap_or_default())?;
            let (out, lse) = x?.attention_with(at(inputs, 1)?, at(inputs, 2)?, &config)?;
            Ok(vec![out, lse])
        }
        Op::AttentionWithBackward(spec) => {
            let config = spec.config(inputs.get(6..).unwrap_or_default())?;
            let saved = [at(inputs, 3)?, at(inputs, 4)?, at(inputs, 5)?];
            let (dq, dk, dv) =
                x?.attention_with_backward(at(inputs, 1)?, at(inputs, 2)?, saved, &config)?;
            Ok(vec![dq, dk, dv])
        }
        Op::GroupedMatmul => one(x?.grouped_matmul(at(inputs, 1)?, at(inputs, 2)?)),
        Op::GroupedMatmulWeight => one(x?.grouped_matmul_weight(at(inputs, 1)?, at(inputs, 2)?)),
        Op::GeluBackward => one(x?.gelu_backward(at(inputs, 1)?)),
        Op::SoftmaxBackward { axis, log } => one(x?.softmax_backward(at(inputs, 1)?, *axis, *log)),
        Op::CrossEntropyRows => {
            let (loss, lse) = x?.cross_entropy_rows(at(inputs, 1)?)?;
            Ok(vec![loss, lse])
        }
        Op::CrossEntropyBackward => {
            one(x?.cross_entropy_backward(at(inputs, 1)?, at(inputs, 2)?, at(inputs, 3)?))
        }
        Op::TargetWeights {
            classes,
            ignore,
            weighted,
        } => {
            let weight = if *weighted {
                Some(at(inputs, 1)?)
            } else {
                None
            };
            let (ids, weights) = x?.target_weights(*classes, *ignore, weight)?;
            Ok(vec![ids, weights])
        }
        Op::Conv2d(spec) => one(x?.conv2d(at(inputs, 1)?, spec)),
        Op::Conv2dBackwardInput { input_dims, spec } => {
            one(x?.conv2d_backward_input(at(inputs, 1)?, input_dims, spec))
        }
        Op::Conv2dBackwardWeight { weight_dims, spec } => {
            one(x?.conv2d_backward_weight(at(inputs, 1)?, weight_dims, spec))
        }
        Op::Unfold2d(spec) => one(x?.unfold2d(spec)),
        Op::Fold2d { output, spec } => one(x?.fold2d(*output, spec)),
        Op::MaxPool2d(spec) => {
            let (out, indices) = x?.max_pool2d(spec)?;
            Ok(vec![out, indices])
        }
        Op::MaxPool2dBackward { input_dims, spec } => {
            one(x?.max_pool2d_backward(at(inputs, 1)?, input_dims, spec))
        }
        Op::AvgPool2d(spec) => one(x?.avg_pool2d(spec)),
        Op::AvgPool2dBackward { input_dims, spec } => one(x?.avg_pool2d_backward(input_dims, spec)),
        Op::AdaptiveAvgPool2d(out) => one(x?.adaptive_avg_pool2d(*out)),
        Op::AdaptiveAvgPool2dBackward { input_dims } => {
            one(x?.adaptive_avg_pool2d_backward(input_dims))
        }
        Op::Random { kind, dims, dtype } => one(Tensor::random(*kind, dims, *dtype, x?)),
        Op::FoldIn { data } => one(Tensor::random_fold_in(x?, *data)),
        Op::SampleLogits(config) => one(x?.sample_logits_at(config, at(inputs, 1)?)),
        Op::Fused(kernel) => Tensor::fused(kernel, inputs),
        Op::MatmulEpilogue { bias, epilogue } => Tensor::matmul_epilogue(inputs, *bias, *epilogue),
    }
}
