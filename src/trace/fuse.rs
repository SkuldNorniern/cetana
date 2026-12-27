use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use numina::DType;
use numina::cpu::{BinaryOp, CompareOp, UnaryOp};

use super::graph::{Graph, Node, Op, ValueId};
use crate::tensor::{Tensor, TensorError, TensorResult};

/// Most distinct external tensors one fused kernel reads.
const MAX_INPUTS: usize = 8;
/// Most scalar constants one fused kernel carries.
const MAX_SCALARS: usize = 8;
/// Most buffers, inputs plus outputs, one fused kernel binds.
const MAX_BUFFERS: usize = 14;

/// One step of a fused elementwise kernel; operands are earlier step indices.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Step {
    /// The external input with this index.
    Load(usize),
    Binary(BinaryOp, usize, usize),
    BinaryScalar(BinaryOp, usize, f64),
    Unary(UnaryOp, usize),
    Compare(CompareOp, usize, usize),
    Where(usize, usize, usize),
}

/// A chain or tree of elementwise operations over one shape, run as a single kernel.
///
/// Inputs broadcast to `shape`; every step is computed in `dtype` (`f32` or `bf16`,
/// rounding after each step exactly as separate kernels would) except comparisons,
/// which give booleans.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Fused {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub input_dtypes: Vec<DType>,
    pub steps: Vec<Step>,
    /// Step index of each result.
    pub outputs: Vec<usize>,
}

impl Fused {
    /// Dtype of the value `step` computes.
    #[cfg(feature = "gpu")]
    pub fn step_dtype(&self, step: usize) -> DType {
        match self.steps.get(step) {
            Some(Step::Load(input)) => self.input_dtypes.get(*input).copied().unwrap_or(self.dtype),
            Some(Step::Compare(..)) => DType::Bool,
            _ => self.dtype,
        }
    }

    /// Run the steps as separate eager operations: the reference for the kernel.
    pub fn evaluate(&self, inputs: &[&Tensor]) -> TensorResult<Vec<Tensor>> {
        let missing = || TensorError::NotTraceable { op: "fused step" };
        let mut values: Vec<Tensor> = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            let at = |i: usize| values.get(i).ok_or_else(missing);
            let value = match step {
                Step::Load(input) => (*inputs.get(*input).ok_or_else(missing)?).clone(),
                Step::Binary(op, a, b) => at(*a)?.binary(*op, at(*b)?)?,
                Step::BinaryScalar(op, a, s) => at(*a)?.binary_scalar(*op, *s)?,
                Step::Unary(op, a) => at(*a)?.unary(*op)?,
                Step::Compare(op, a, b) => at(*a)?.compare(*op, at(*b)?)?,
                Step::Where(m, a, b) => at(*m)?.where_(at(*a)?, at(*b)?)?,
            };
            values.push(value);
        }
        let shape = self.shape.as_slice();
        self.outputs
            .iter()
            .map(|&i| {
                let out = values.get(i).ok_or_else(missing)?;
                if out.dims() == shape {
                    Ok(out.clone())
                } else {
                    out.broadcast_to(shape)?.contiguous()
                }
            })
            .collect()
    }
}

fn supported_binary(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Mul
            | BinaryOp::Div
            | BinaryOp::Pow
            | BinaryOp::Maximum
            | BinaryOp::Minimum
    )
}

fn supported_unary(op: UnaryOp) -> bool {
    matches!(
        op,
        UnaryOp::Neg
            | UnaryOp::Abs
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Exp
            | UnaryOp::Log
            | UnaryOp::Sqrt
            | UnaryOp::Tanh
            | UnaryOp::Sigmoid
            | UnaryOp::Relu
            | UnaryOp::Gelu
            | UnaryOp::Silu
    )
}

fn supported_compare(op: CompareOp) -> bool {
    matches!(
        op,
        CompareOp::Eq
            | CompareOp::Ne
            | CompareOp::Lt
            | CompareOp::Le
            | CompareOp::Gt
            | CompareOp::Ge
    )
}

fn float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::BF16)
}

struct Group {
    shape: Vec<usize>,
    dtype: DType,
    members: Vec<usize>,
    externals: HashSet<ValueId>,
    scalars: usize,
}

impl Graph {
    /// Group of `node` when it is a fusable elementwise operation: its dtype and its
    /// output shape.
    fn fusable(&self, node: &Node) -> Option<(DType, Vec<usize>)> {
        let out = self.info(*node.outputs.first()?);
        let supported = match &node.op {
            Op::Binary(op) | Op::BinaryScalar(op, _) => supported_binary(*op),
            Op::Unary(op) => supported_unary(*op),
            Op::Compare(op) => supported_compare(*op),
            Op::Where => true,
            _ => false,
        };
        if !supported {
            return None;
        }
        let dtype = match &node.op {
            Op::Compare(_) => self.info(node.inputs[0]).dtype,
            _ => out.dtype,
        };
        let inputs_ok = node.inputs.iter().all(|&id| {
            let d = self.info(id).dtype;
            d == dtype || (matches!(node.op, Op::Where) && id == node.inputs[0] && d == DType::Bool)
        });
        (float(dtype) && inputs_ok).then(|| (dtype, out.dims.clone()))
    }

    /// Merge chains and trees of elementwise operations on `f32` or `bf16` into
    /// [`Op::Fused`] nodes, one kernel each.
    pub fn fuse_elementwise(&self) -> Graph {
        let producer: HashMap<ValueId, usize> = self
            .nodes
            .iter()
            .enumerate()
            .flat_map(|(at, n)| n.outputs.iter().map(move |&id| (id, at)))
            .collect();
        let mut groups: Vec<Group> = Vec::new();
        let mut group_of: Vec<Option<usize>> = vec![None; self.nodes.len()];
        let mut reach: Vec<HashSet<usize>> = vec![HashSet::new(); self.nodes.len()];
        let mut made: Vec<usize> = vec![0; self.nodes.len()];
        for (at, node) in self.nodes.iter().enumerate() {
            made[at] = match &node.op {
                Op::Input(_) | Op::Const(_) => 0,
                op if op.is_view() => node
                    .inputs
                    .iter()
                    .filter_map(|id| producer.get(id).map(|&p| made[p]))
                    .max()
                    .unwrap_or(0),
                _ => at,
            };
            let mut seen: HashSet<usize> = HashSet::new();
            for id in &node.inputs {
                if let Some(&p) = producer.get(id) {
                    seen.extend(reach[p].iter().copied());
                }
            }
            let mut joined = None;
            if let Some((dtype, shape)) = self.fusable(node) {
                let candidates: Vec<usize> = node
                    .inputs
                    .iter()
                    .filter_map(|id| producer.get(id).and_then(|&p| group_of[p]))
                    .collect();
                for g in candidates {
                    let group = &groups[g];
                    if group.dtype != dtype || group.shape != shape {
                        continue;
                    }
                    let start = group.members[0];
                    let cyclic = node.inputs.iter().any(|id| {
                        producer.get(id).is_some_and(|&p| {
                            group_of[p] != Some(g) && (reach[p].contains(&g) || made[p] > start)
                        })
                    });
                    let mut externals = group.externals.clone();
                    externals.extend(
                        node.inputs
                            .iter()
                            .copied()
                            .filter(|id| producer.get(id).is_none_or(|&p| group_of[p] != Some(g))),
                    );
                    let scalars =
                        group.scalars + usize::from(matches!(node.op, Op::BinaryScalar(..)));
                    if !cyclic && externals.len() <= MAX_INPUTS && scalars <= MAX_SCALARS {
                        joined = Some((g, externals, scalars));
                        break;
                    }
                }
                match joined {
                    Some((g, externals, scalars)) => {
                        let group = &mut groups[g];
                        group.members.push(at);
                        group.externals = externals;
                        group.scalars = scalars;
                        group_of[at] = Some(g);
                    }
                    None => {
                        groups.push(Group {
                            shape,
                            dtype,
                            members: vec![at],
                            externals: node.inputs.iter().copied().collect(),
                            scalars: usize::from(matches!(node.op, Op::BinaryScalar(..))),
                        });
                        group_of[at] = Some(groups.len() - 1);
                    }
                }
            }
            if let Some(g) = group_of[at] {
                seen.insert(g);
            }
            reach[at] = seen;
        }
        self.assemble(&groups, &producer)
    }

    fn assemble(&self, groups: &[Group], producer: &HashMap<ValueId, usize>) -> Graph {
        let mut consumers: HashMap<ValueId, Vec<usize>> = HashMap::new();
        for (at, node) in self.nodes.iter().enumerate() {
            for id in &node.inputs {
                consumers.entry(*id).or_default().push(at);
            }
        }
        let outputs: HashSet<ValueId> = self.outputs.iter().copied().collect();
        let mut fused_nodes: HashMap<usize, Node> = HashMap::new();
        let mut member_of: HashMap<usize, usize> = HashMap::new();
        for (g, group) in groups.iter().enumerate() {
            if group.members.len() < 2 {
                continue;
            }
            if let Some(node) = self.fused_node(group, &consumers, &outputs) {
                for &m in &group.members {
                    member_of.insert(m, g);
                }
                fused_nodes.insert(g, node);
            }
        }
        let units = self.nodes.len() + groups.len();
        let unit_of = |at: usize| member_of.get(&at).map_or(at, |g| self.nodes.len() + g);
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); units];
        let mut first: Vec<usize> = (0..units).collect();
        for (at, node) in self.nodes.iter().enumerate() {
            let unit = unit_of(at);
            first[unit] = first[unit].min(at);
            for id in &node.inputs {
                if let Some(&p) = producer.get(id) {
                    let dep = unit_of(p);
                    if dep != unit {
                        deps[unit].push(dep);
                    }
                }
            }
        }
        let mut order: Vec<usize> = (0..self.nodes.len())
            .filter(|at| !member_of.contains_key(at))
            .chain(fused_nodes.keys().map(|g| self.nodes.len() + g))
            .collect();
        order.sort_by_key(|&u| first[u]);
        let mut done = vec![false; units];
        let mut nodes = Vec::with_capacity(order.len());
        for &start in &order {
            let mut stack = vec![start];
            while let Some(&u) = stack.last() {
                if done[u] {
                    stack.pop();
                    continue;
                }
                let pending: Vec<usize> = deps[u].iter().copied().filter(|&d| !done[d]).collect();
                if pending.is_empty() {
                    done[u] = true;
                    stack.pop();
                    nodes.push(if u < self.nodes.len() {
                        self.nodes[u].clone()
                    } else {
                        fused_nodes[&(u - self.nodes.len())].clone()
                    });
                } else {
                    stack.extend(pending);
                }
            }
        }
        Graph {
            values: self.values.clone(),
            nodes,
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
        }
    }

    fn fused_node(
        &self,
        group: &Group,
        consumers: &HashMap<ValueId, Vec<usize>>,
        outputs: &HashSet<ValueId>,
    ) -> Option<Node> {
        let members: HashSet<usize> = group.members.iter().copied().collect();
        let mut inputs: Vec<ValueId> = Vec::new();
        let mut step_of: HashMap<ValueId, usize> = HashMap::new();
        let mut steps: Vec<Step> = Vec::new();
        for &at in &group.members {
            let node = &self.nodes[at];
            let mut operands = Vec::with_capacity(node.inputs.len());
            for id in &node.inputs {
                if let Some(&step) = step_of.get(id) {
                    operands.push(step);
                    continue;
                }
                let index = match inputs.iter().position(|x| x == id) {
                    Some(index) => index,
                    None => {
                        inputs.push(*id);
                        inputs.len() - 1
                    }
                };
                steps.push(Step::Load(index));
                step_of.insert(*id, steps.len() - 1);
                operands.push(steps.len() - 1);
            }
            steps.push(match &node.op {
                Op::Binary(op) => Step::Binary(*op, operands[0], operands[1]),
                Op::BinaryScalar(op, s) => Step::BinaryScalar(*op, operands[0], *s),
                Op::Unary(op) => Step::Unary(*op, operands[0]),
                Op::Compare(op) => Step::Compare(*op, operands[0], operands[1]),
                Op::Where => Step::Where(operands[0], operands[1], operands[2]),
                _ => return None,
            });
            step_of.insert(node.outputs[0], steps.len() - 1);
        }
        let mut result_ids = Vec::new();
        let mut result_steps = Vec::new();
        for &at in &group.members {
            let id = self.nodes[at].outputs[0];
            let escapes = outputs.contains(&id)
                || consumers
                    .get(&id)
                    .is_some_and(|c| c.iter().any(|x| !members.contains(x)));
            if escapes {
                result_ids.push(id);
                result_steps.push(step_of[&id]);
            }
        }
        if result_ids.is_empty() || inputs.len() + result_ids.len() > MAX_BUFFERS {
            return None;
        }
        let fused = Fused {
            shape: group.shape.clone(),
            dtype: group.dtype,
            input_dtypes: inputs.iter().map(|&id| self.info(id).dtype).collect(),
            steps,
            outputs: result_steps,
        };
        Some(Node {
            op: Op::Fused(Arc::new(fused)),
            inputs,
            outputs: result_ids,
        })
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::trace::check::{assert_close, rand};
    use crate::trace::{TraceResult, trace};

    pub(super) fn chain(v: &[Tensor]) -> TraceResult<Vec<Tensor>> {
        let (x, w, b) = (&v[0], &v[1], &v[2]);
        let h = x.mul(w)?.add(b)?.gelu()?.mul_scalar(2.0)?;
        let mask = h.gt(&b.mul_scalar(0.1)?)?;
        let picked = mask.where_(&h, &h.neg()?)?.relu()?;
        let mixed = x.matmul(&w.transpose(0, 1)?)?.add(&picked)?.sigmoid()?;
        Ok(vec![
            picked.sub_scalar(1.0)?.exp()?,
            mixed,
            mask.where_(x, w)?,
        ])
    }

    pub(super) fn inputs(dtype: DType, seed: u64, device: &Device) -> Vec<Tensor> {
        [&[4usize, 4][..], &[4, 4], &[4]]
            .iter()
            .enumerate()
            .map(|(i, dims)| rand(dims, seed + i as u64, device).to_dtype(dtype).unwrap())
            .collect()
    }

    #[test]
    fn fusion_merges_elementwise_groups_and_keeps_results() {
        let cpu = Device::cpu();
        for dtype in [DType::F32, DType::BF16] {
            let ins = inputs(dtype, 1, &cpu);
            let (graph, _) = trace(chain, &ins).unwrap();
            let fused = graph.optimize().unwrap().fuse_elementwise();
            let kernels = fused
                .nodes()
                .iter()
                .filter(|n| matches!(n.op, Op::Fused(_)))
                .count();
            assert!(kernels >= 1);
            assert!(fused.compute_nodes() < graph.compute_nodes());
            let fresh = inputs(dtype, 5, &cpu);
            assert_close(&fused.run(&fresh).unwrap(), &chain(&fresh).unwrap(), 0.0);
        }
    }

    #[test]
    fn fusion_never_merges_across_a_dependency_that_leaves_the_group() {
        let cpu = Device::cpu();
        let f = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let a = v[0].exp()?.add_scalar(1.0)?;
            let outside = a.matmul(&v[1])?;
            Ok(vec![a.mul(&outside)?.tanh()?.neg()?])
        };
        let ins = [rand(&[3, 3], 1, &cpu), rand(&[3, 3], 2, &cpu)];
        let (graph, _) = trace(f, &ins).unwrap();
        let fused = graph.fuse_elementwise();
        assert_close(&fused.run(&ins).unwrap(), &f(&ins).unwrap(), 0.0);
        let groups: Vec<usize> = fused
            .nodes()
            .iter()
            .filter_map(|n| match &n.op {
                Op::Fused(k) => Some(k.steps.len()),
                _ => None,
            })
            .collect();
        assert!(groups.len() >= 2);
    }
}

#[cfg(all(test, feature = "gpu"))]
mod device_tests {
    use numina::DType;

    use super::tests::{chain, inputs};
    use super::*;
    use crate::profiler::launches;
    use crate::trace::check::{assert_close, gpu};
    use crate::trace::flat_jit;

    #[test]
    fn device_kernel_matches_eager_and_launches_less() {
        let Some(device) = gpu() else { return };
        for (dtype, tol) in [(DType::F32, 1e-5), (DType::BF16, 1e-6)] {
            let ins = inputs(dtype, 3, &device);
            let compiled = flat_jit(chain);
            let kernels = compiled
                .graph(&ins)
                .unwrap()
                .nodes()
                .iter()
                .filter(|n| matches!(n.op, Op::Fused(_)))
                .count();
            assert!(kernels >= 1);
            compiled.call(&ins).unwrap();
            let fresh = inputs(dtype, 9, &device);
            let before = launches();
            let want = chain(&fresh).unwrap();
            let eager = launches() - before;
            let before = launches();
            let got = compiled.call(&fresh).unwrap();
            let jitted = launches() - before;
            assert!(jitted < eager, "{jitted} launches vs {eager} eager");
            assert_close(&got, &want, tol);
        }
    }
}
