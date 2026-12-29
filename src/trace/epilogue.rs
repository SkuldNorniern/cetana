use std::collections::{HashMap, HashSet};

use numina::DType;
use numina::cpu::{BinaryOp, UnaryOp};

use super::graph::{Graph, Node, Op, ValueId};
use crate::tensor::{Tensor, TensorError, TensorResult};

/// What a fused product does to each result, rounded to the product's dtype as a plain
/// product stores it, before the store. The second operand, when there is one, is the
/// node's last input and has the product's shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Epilogue {
    /// `gelu(y)`; with `keep`, `y` is a result too, before it.
    Gelu { keep: bool },
    /// `x.gelu_backward(y)` of the second operand `x`.
    GeluBackward,
    /// `x + y` of the second operand `x`.
    Residual,
}

impl Epilogue {
    /// Whether it reads a second operand.
    pub fn operand(self) -> bool {
        !matches!(self, Epilogue::Gelu { .. })
    }

    /// The epilogue on the product `y` as separate eager operations: the reference for the
    /// kernel.
    pub fn evaluate(self, y: Tensor, x: Option<&Tensor>) -> TensorResult<Vec<Tensor>> {
        let x = || {
            x.ok_or(TensorError::NotTraceable {
                op: "matmul epilogue",
            })
        };
        Ok(match self {
            Epilogue::Gelu { keep: false } => vec![y.gelu()?],
            Epilogue::Gelu { keep: true } => {
                let g = y.gelu()?;
                vec![y, g]
            }
            Epilogue::GeluBackward => vec![x()?.gelu_backward(&y)?],
            Epilogue::Residual => vec![x()?.add(&y)?],
        })
    }
}

impl Graph {
    /// Merge `bf16` products with the GELU, GELU gradient or residual sum that reads them
    /// into `matmul_epilogue` nodes, saving a pass over the product. A product read
    /// elsewhere too is merged only with its GELU, and kept as a result.
    pub fn fuse_epilogues(&self) -> Graph {
        let mut uses = vec![0usize; self.values.len()];
        for id in self
            .nodes
            .iter()
            .flat_map(|n| &n.inputs)
            .chain(&self.outputs)
        {
            uses[id.index()] += 1;
        }
        let producer: HashMap<ValueId, usize> = self
            .nodes
            .iter()
            .enumerate()
            .flat_map(|(at, n)| n.outputs.iter().map(move |&id| (id, at)))
            .collect();
        let mut taken: HashSet<usize> = HashSet::new();
        let mut replaced: HashMap<usize, Node> = HashMap::new();
        let mut dropped: HashSet<usize> = HashSet::new();
        let product = |id: ValueId, taken: &HashSet<usize>| {
            let at = *producer.get(&id)?;
            let node = &self.nodes[at];
            let bias = match node.op {
                Op::Matmul => false,
                Op::MatmulBias => true,
                _ => return None,
            };
            (self.info(id).dtype == DType::BF16 && !taken.contains(&at)).then_some((at, bias))
        };
        for (at, node) in self.nodes.iter().enumerate() {
            let fused = match (&node.op, &node.inputs[..]) {
                (Op::Unary(UnaryOp::Gelu), &[y]) => product(y, &taken).map(|(m, bias)| {
                    let keep = uses[y.index()] > 1;
                    let mut outputs = if keep { vec![y] } else { Vec::new() };
                    outputs.extend(&node.outputs);
                    (m, at, bias, Epilogue::Gelu { keep }, None, outputs)
                }),
                (Op::GeluBackward, &[x, y]) if uses[y.index()] == 1 => {
                    product(y, &taken).map(|(m, bias)| {
                        (
                            at,
                            m,
                            bias,
                            Epilogue::GeluBackward,
                            Some(x),
                            node.outputs.clone(),
                        )
                    })
                }
                (Op::Binary(BinaryOp::Add), &[l, r]) => [(l, r), (r, l)]
                    .into_iter()
                    .filter(|&(x, y)| {
                        x != y
                            && uses[y.index()] == 1
                            && self.info(x).dims == self.info(y).dims
                            && self.info(x).dtype == self.info(y).dtype
                    })
                    .find_map(|(x, y)| product(y, &taken).map(|found| (found, x)))
                    .map(|((m, bias), x)| {
                        (
                            at,
                            m,
                            bias,
                            Epilogue::Residual,
                            Some(x),
                            node.outputs.clone(),
                        )
                    }),
                _ => None,
            };
            let Some((place, gone, bias, epilogue, x, outputs)) = fused else {
                continue;
            };
            let m = place.min(gone);
            taken.insert(m);
            let mut inputs = self.nodes[m].inputs.clone();
            inputs.extend(x);
            replaced.insert(
                place,
                Node {
                    op: Op::MatmulEpilogue { bias, epilogue },
                    inputs,
                    outputs,
                },
            );
            dropped.insert(gone);
        }
        let nodes = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(at, _)| !dropped.contains(at))
            .map(|(at, node)| replaced.get(&at).unwrap_or(node).clone())
            .collect();
        Graph {
            values: self.values.clone(),
            nodes,
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::profiler::launches;
    use crate::trace::check::{assert_close, gpu, rand};
    use crate::trace::{TraceResult, trace};
    use numina::{DeviceApi, Location};

    fn block(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let (x, w1, b1, w2, dy) = (&v[0], &v[1], &v[2], &v[3], &v[4]);
        let h = x.matmul_bias(w1, b1)?;
        let y = x.add(&h.gelu()?.matmul(w2)?)?;
        let dh = h.gelu_backward(&dy.matmul(&w2.transpose(0, 1)?)?)?;
        Ok(vec![y, dh, x.matmul(w1)?.gelu()?])
    }

    fn inputs(seed: u64, device: &Device) -> Vec<Tensor> {
        [
            &[2usize, 37, 40][..],
            &[40, 96],
            &[96],
            &[96, 40],
            &[2, 37, 40],
        ]
        .iter()
        .enumerate()
        .map(|(i, dims)| {
            rand(dims, seed + i as u64, device)
                .to_dtype(DType::BF16)
                .unwrap()
        })
        .collect()
    }

    fn epilogues(graph: &Graph) -> usize {
        graph
            .nodes()
            .iter()
            .filter(|n| matches!(n.op, Op::MatmulEpilogue { .. }))
            .count()
    }

    #[test]
    fn fused_products_round_like_separate_kernels() {
        let mut devices = vec![Device::cpu()];
        devices.extend(gpu());
        for device in devices {
            let (graph, _) = trace(block, &inputs(1, &device)).unwrap();
            let fused = graph.fuse_epilogues();
            assert_eq!(epilogues(&fused), 4);
            assert_eq!(fused.compute_nodes() + 4, graph.compute_nodes());
            let fresh = inputs(7, &device);
            let before = launches();
            let want = block(&fresh).unwrap();
            let separate = launches() - before;
            let before = launches();
            let got = fused.run(&fresh).unwrap();
            let saved = match device.location() {
                Location::Host => None,
                // its products store whole quads, which take no epilogue
                Location::Device {
                    api: DeviceApi::Cuda,
                    ..
                } => Some(0),
                _ => Some(4),
            };
            if let Some(saved) = saved {
                assert_eq!(launches() - before + saved, separate);
            }
            assert_close(&got, &want, 0.0);
        }
    }
}
