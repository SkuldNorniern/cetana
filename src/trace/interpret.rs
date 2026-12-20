use super::apply::apply;
use super::error::{TraceError, TraceResult};
use super::graph::{Graph, Op, ValueId};
use super::record::Recording;
use crate::tensor::{Tensor, TensorError};

impl Graph {
    /// Index of the last node that reads each value, with outputs living to the end.
    pub(crate) fn last_uses(&self) -> Vec<usize> {
        let mut last = vec![0usize; self.values.len()];
        for (at, node) in self.nodes.iter().enumerate() {
            for input in &node.inputs {
                last[input.index()] = at;
            }
        }
        for output in &self.outputs {
            last[output.index()] = self.nodes.len();
        }
        last
    }

    /// Check that `inputs` have the shapes and dtypes the graph was traced with.
    pub fn check_inputs(&self, inputs: &[Tensor]) -> TraceResult<()> {
        if inputs.len() != self.inputs.len() {
            return Err(TraceError::Arity {
                expected: self.inputs.len(),
                got: inputs.len(),
            });
        }
        for (index, (id, tensor)) in self.inputs.iter().zip(inputs).enumerate() {
            let info = self.info(*id);
            let device_matches = tensor.device() == info.device;
            if tensor.dims() != info.dims || tensor.dtype() != info.dtype || !device_matches {
                return Err(TraceError::InputMismatch {
                    index,
                    expected_dims: info.dims.clone(),
                    expected_dtype: info.dtype,
                    got_dims: tensor.dims().to_vec(),
                    got_dtype: tensor.dtype(),
                });
            }
        }
        Ok(())
    }

    /// Replay the graph on `inputs` by calling the eager primitives, dropping each value
    /// after its last use so its buffer returns to the pool.
    pub fn run(&self, inputs: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        self.check_inputs(inputs)?;
        let last = self.last_uses();
        let mut env: Vec<Option<Tensor>> = vec![None; self.values.len()];
        for (at, node) in self.nodes.iter().enumerate() {
            let outs = match &node.op {
                Op::Input(index) => vec![inputs.get(*index).cloned().ok_or(TraceError::Arity {
                    expected: *index + 1,
                    got: inputs.len(),
                })?],
                Op::Const(tensor) => vec![tensor.clone()],
                op => {
                    let args = gather_inputs(&env, &node.inputs)?;
                    let refs: Vec<&Tensor> = args.iter().collect();
                    apply(op, &refs)?
                }
            };
            for (id, out) in node.outputs.iter().zip(outs) {
                env[id.index()] = Some(out);
            }
            for input in &node.inputs {
                if last[input.index()] == at {
                    env[input.index()] = None;
                }
            }
            for output in &node.outputs {
                if last[output.index()] <= at && !self.outputs.contains(output) {
                    env[output.index()] = None;
                }
            }
        }
        self.outputs
            .iter()
            .map(|id| value(&env, *id))
            .collect::<TraceResult<_>>()
    }
}

fn value(env: &[Option<Tensor>], id: ValueId) -> TraceResult<Tensor> {
    env.get(id.index())
        .cloned()
        .flatten()
        .ok_or(TraceError::Tensor(TensorError::NotTraceable {
            op: "dead value",
        }))
}

fn gather_inputs(env: &[Option<Tensor>], ids: &[ValueId]) -> TraceResult<Vec<Tensor>> {
    ids.iter().map(|&id| value(env, id)).collect()
}

/// Run `f` once on `inputs` recording every primitive it calls, and return the graph
/// together with the outputs it computed.
///
/// Tensors that `f` captures or creates without reading its arguments become constants
/// of the graph; host reads inside `f` fail with
/// [`NotTraceable`](TensorError::NotTraceable).
pub fn trace<E>(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>, E>,
    inputs: &[Tensor],
) -> Result<(Graph, Vec<Tensor>), E> {
    let (recording, placeholders) = Recording::begin(inputs);
    let outputs = f(&placeholders)?;
    let graph = recording.finish(&outputs);
    let untagged = outputs.iter().map(Tensor::detached).collect();
    Ok((graph, untagged))
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::slice::from_ref;

    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::tensor::{Conv2dSpec, Pool2dSpec, TensorError};
    use crate::trace::check::{assert_close, gpu, rand};
    use crate::trace::record::tracing;

    fn mixed(inputs: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let (x, w, b) = (&inputs[0], &inputs[1], &inputs[2]);
        let h = x.matmul(w)?.add(b)?.gelu()?;
        let soft = h.softmax(2)?;
        let top = soft.max(&[1], true)?;
        let kept = h.sub(&top)?.exp()?.mean(&[2], false)?;
        let mask = h.gt(&h.mean(&[2], true)?)?;
        let picked = mask.where_(&h, &h.neg()?)?;
        let index = Tensor::from_slice(&[1i32, 0, 2, 2, 1, 0], &[2, 3, 1], &x.device())?;
        let gathered = picked
            .permute(&[0, 2, 1])?
            .gather(2, &index.broadcast_to(&[2, 3, 1])?)?;
        let tail = picked
            .narrow(1, 1, 2)?
            .reshape(&[2, 10])?
            .mul_scalar(0.5)?
            .maximum_scalar(-0.1)?;
        Ok(vec![kept, gathered, tail, h.log_softmax(1)?])
    }

    fn mixed_inputs(seed: u64, device: &Device) -> Vec<Tensor> {
        vec![
            rand(&[2, 3, 4], seed, device),
            rand(&[4, 5], seed + 1, device),
            rand(&[5], seed + 2, device),
        ]
    }

    #[test]
    fn replay_matches_eager_on_new_data() {
        let cpu = Device::cpu();
        let (graph, traced) = trace(mixed, &mixed_inputs(1, &cpu)).unwrap();
        assert_close(&traced, &mixed(&mixed_inputs(1, &cpu)).unwrap(), 0.0);
        assert_eq!(graph.inputs().len(), 3);
        assert_eq!(graph.outputs().len(), 4);
        let fresh = mixed_inputs(7, &cpu);
        assert_close(&graph.run(&fresh).unwrap(), &mixed(&fresh).unwrap(), 0.0);
        if let Some(device) = gpu() {
            let inputs = mixed_inputs(3, &device);
            let (graph, _) = trace(mixed, &inputs).unwrap();
            let fresh = mixed_inputs(9, &device);
            assert_close(
                &graph.run(&fresh).unwrap(),
                &mixed(&mixed_inputs(9, &cpu)).unwrap(),
                2e-3,
            );
        }
    }

    fn layers(inputs: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let (img, kernel, gamma, beta, logits) =
            (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4]);
        let spec = Conv2dSpec {
            padding: [1, 1],
            ..Conv2dSpec::default()
        };
        let conv = img.conv2d(kernel, &spec)?;
        let (pooled, arg) = conv.max_pool2d(&Pool2dSpec::new(2))?;
        let back = pooled.max_pool2d_backward(&arg, conv.dims(), &Pool2dSpec::new(2))?;
        let avg = conv
            .avg_pool2d(&Pool2dSpec::new(2))?
            .adaptive_avg_pool2d([1, 1])?;
        let dx = back.conv2d_backward_input(kernel, img.dims(), &spec)?;
        let dw = conv.conv2d_backward_weight(img, kernel.dims(), &spec)?;
        let flat = logits.reshape(&[6, 5])?;
        let (normed, mean, rstd) = flat.layer_norm(gamma, beta, 1e-5)?;
        let (dnorm, _, _) = flat.layer_norm_backward(&normed, gamma, &mean, &rstd)?;
        let targets = Tensor::from_slice(&[1i32, 4, 0, 2, 2, 3], &[6], &img.device())?;
        let (ids, weights) = targets.target_weights(5, Some(4), None)?;
        let (loss, lse) = flat.cross_entropy_rows(&ids)?;
        let dlogits = flat.cross_entropy_backward(&ids, &lse, &loss)?;
        let joined = Tensor::cat0(&[dlogits.clone(), dnorm.clone()])?;
        let spread = loss
            .reshape(&[6, 1])?
            .scatter_slice(&[6, 3], 1, 1, 2, 1)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?;
        let soft = flat.softmax_backward(&dnorm, 1, false)?;
        let gelu = flat.gelu_backward(&soft)?;
        Ok(vec![
            avg,
            dx,
            dw,
            joined.contiguous()?,
            weights,
            spread,
            gelu.transpose(0, 1)?.copy()?,
        ])
    }

    fn layer_inputs(device: &Device) -> Vec<Tensor> {
        vec![
            rand(&[2, 2, 6, 6], 11, device),
            rand(&[3, 2, 3, 3], 12, device),
            rand(&[5], 13, device),
            rand(&[5], 14, device),
            rand(&[2, 3, 5], 15, device),
        ]
    }

    #[test]
    fn replay_covers_layer_primitives() {
        let cpu = Device::cpu();
        let inputs = layer_inputs(&cpu);
        let (graph, traced) = trace(layers, &inputs).unwrap();
        let want = layers(&inputs).unwrap();
        assert_close(&traced, &want, 0.0);
        assert_close(&graph.run(&inputs).unwrap(), &want, 0.0);
        if let Some(device) = gpu() {
            let on_gpu = layer_inputs(&device);
            let (graph, _) = trace(layers, &on_gpu).unwrap();
            assert_close(&graph.run(&on_gpu).unwrap(), &want, 5e-3);
        }
    }

    #[test]
    fn tracing_rejects_what_a_graph_cannot_replay() {
        let cpu = Device::cpu();
        let x = rand(&[3], 1, &cpu);
        let peek = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let first = v[0].to_vec::<f32>()?[0];
            Ok(vec![v[0].mul_scalar(f64::from(first))?])
        };
        assert!(matches!(
            trace(peek, from_ref(&x)),
            Err(TraceError::Tensor(TensorError::NotTraceable { .. }))
        ));
        let nested = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let (inner, _) = trace(|w| Ok::<_, TraceError>(vec![w[0].exp()?]), v)?;
            assert_eq!(inner.compute_nodes(), 1);
            Ok(vec![v[0].neg()?])
        };
        let (outer, _) = trace(nested, from_ref(&x)).unwrap();
        assert_eq!(outer.compute_nodes(), 1);
        let (graph, _) = trace(|v| Ok::<_, TraceError>(vec![v[0].exp()?]), from_ref(&x)).unwrap();
        assert!(matches!(
            graph.run(&[rand(&[4], 2, &cpu)]),
            Err(TraceError::InputMismatch { index: 0, .. })
        ));
        assert!(matches!(graph.run(&[]), Err(TraceError::Arity { .. })));
        assert_eq!(x.to_vec::<f32>().unwrap().len(), 3);
    }

    #[test]
    fn panic_inside_trace_leaves_eager_ops_working() {
        let cpu = Device::cpu();
        let x = rand(&[3], 1, &cpu);
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _: TraceResult<_> = trace(|_| panic!("boom"), from_ref(&x));
        }));
        assert!(panicked.is_err());
        assert!(!tracing());
        assert_eq!(x.exp().unwrap().to_vec::<f32>().unwrap().len(), 3);
    }
}
