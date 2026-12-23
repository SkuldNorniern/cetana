use std::collections::{HashMap, HashSet};

use numina::cpu::BinaryOp;

use super::apply::apply;
use super::error::TraceResult;
use super::graph::{Graph, Node, Op, ValueId};
use super::record::recomputable;
use crate::tensor::Tensor;

/// Largest constant, in elements, that folding may materialise.
const FOLD_LIMIT: usize = 1 << 16;

fn remapped(remap: &[ValueId], id: ValueId) -> ValueId {
    remap[id.index()]
}

fn rebuild(graph: &Graph, nodes: Vec<Node>, remap: &[ValueId]) -> Graph {
    Graph {
        values: graph.values.clone(),
        nodes,
        inputs: graph.inputs.clone(),
        outputs: graph
            .outputs
            .iter()
            .map(|&id| remapped(remap, id))
            .collect(),
    }
}

type Scatter = (Vec<usize>, usize, Vec<(usize, usize)>, Vec<ValueId>);

fn scattered(
    nodes: &[Node],
    at: &HashMap<ValueId, usize>,
    uses: &[usize],
    id: ValueId,
) -> Option<Scatter> {
    if uses[id.index()] != 1 {
        return None;
    }
    let node = &nodes[*at.get(&id)?];
    match &node.op {
        Op::ScatterSlice {
            dims,
            axis,
            start,
            end,
            step: 1,
        } => Some((
            dims.clone(),
            *axis,
            vec![(*start, *end)],
            node.inputs.clone(),
        )),
        Op::ScatterSlices { dims, axis, ranges } => {
            Some((dims.clone(), *axis, ranges.clone(), node.inputs.clone()))
        }
        _ => None,
    }
}

fn merge_pair(
    nodes: &[Node],
    at: &HashMap<ValueId, usize>,
    uses: &[usize],
    add: &Node,
) -> Option<Node> {
    let [left, right] = add.inputs[..] else {
        return None;
    };
    let (dims, axis, mut ranges, mut inputs) = scattered(nodes, at, uses, left)?;
    let (dims2, axis2, ranges2, inputs2) = scattered(nodes, at, uses, right)?;
    if dims != dims2 || axis != axis2 {
        return None;
    }
    ranges.extend(ranges2);
    inputs.extend(inputs2);
    let mut sorted = ranges.clone();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0].1 > w[1].0) {
        return None;
    }
    Some(Node {
        op: Op::ScatterSlices { dims, axis, ranges },
        inputs,
        outputs: add.outputs.clone(),
    })
}

impl Graph {
    /// Evaluate nodes whose inputs are all constants and replace them by constants.
    pub(crate) fn fold_constants(&self) -> TraceResult<Graph> {
        self.fold_up_to(FOLD_LIMIT)
    }

    /// Like [`fold_constants`](Graph::fold_constants) for results of at most `limit`
    /// elements.
    pub(crate) fn fold_up_to(&self, limit: usize) -> TraceResult<Graph> {
        let mut known: HashMap<ValueId, Tensor> = HashMap::new();
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            if let Op::Const(t) = &node.op {
                known.insert(node.outputs[0], t.clone());
                nodes.push(node.clone());
                continue;
            }
            let foldable = !matches!(node.op, Op::Input(_))
                && !node.op.updates_input()
                && !node.inputs.is_empty()
                && node.inputs.iter().all(|id| known.contains_key(id))
                && node
                    .outputs
                    .iter()
                    .all(|&id| self.info(id).dims.iter().product::<usize>() <= limit);
            if !foldable {
                nodes.push(node.clone());
                continue;
            }
            let args: Vec<&Tensor> = node.inputs.iter().filter_map(|id| known.get(id)).collect();
            let outs = apply(&node.op, &args)?;
            for (&id, out) in node.outputs.iter().zip(outs) {
                known.insert(id, out.clone());
                nodes.push(Node {
                    op: Op::Const(out),
                    inputs: Vec::new(),
                    outputs: vec![id],
                });
            }
        }
        let identity: Vec<ValueId> = (0..self.values.len() as u32).map(ValueId).collect();
        Ok(rebuild(self, nodes, &identity))
    }

    /// Merge nodes that apply the same operation to the same values.
    pub(crate) fn eliminate_common_subexpressions(&self) -> Graph {
        let mut remap: Vec<ValueId> = (0..self.values.len() as u32).map(ValueId).collect();
        let mut seen: HashMap<String, Vec<ValueId>> = HashMap::new();
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let inputs: Vec<ValueId> = node.inputs.iter().map(|&id| remapped(&remap, id)).collect();
            let key = match &node.op {
                Op::Input(_) => None,
                Op::Const(t) => Some(format!("const {} {:?}", t.storage_key(), t.layout())),
                op => Some(format!("{op:?} {inputs:?}")),
            };
            if let Some(key) = key {
                if let Some(previous) = seen.get(&key) {
                    for (&out, &prev) in node.outputs.iter().zip(previous) {
                        remap[out.index()] = prev;
                    }
                    continue;
                }
                seen.insert(key, node.outputs.clone());
            }
            nodes.push(Node {
                op: node.op.clone(),
                inputs,
                outputs: node.outputs.clone(),
            });
        }
        rebuild(self, nodes, &remap)
    }

    /// Drop nodes that no output depends on; inputs stay.
    pub(crate) fn eliminate_dead_code(&self) -> Graph {
        let mut live: HashSet<ValueId> = self.outputs.iter().copied().collect();
        let mut keep = vec![false; self.nodes.len()];
        for (at, node) in self.nodes.iter().enumerate().rev() {
            if matches!(node.op, Op::Input(_)) || node.outputs.iter().any(|id| live.contains(id)) {
                keep[at] = true;
                live.extend(node.inputs.iter().copied());
            }
        }
        let nodes = self
            .nodes
            .iter()
            .zip(keep)
            .filter(|&(_, keep)| keep)
            .map(|(node, _)| node.clone())
            .collect();
        let identity: Vec<ValueId> = (0..self.values.len() as u32).map(ValueId).collect();
        rebuild(self, nodes, &identity)
    }

    /// Replace sums of `scatter_slice` results over disjoint ranges of one axis by a single
    /// `scatter_slices`, which writes every part into one zeroed buffer.
    pub(crate) fn merge_scatter_slices(&self) -> Graph {
        let mut uses = vec![0usize; self.values.len()];
        for id in self.nodes.iter().flat_map(|node| &node.inputs) {
            uses[id.index()] += 1;
        }
        for id in &self.outputs {
            uses[id.index()] += 1;
        }
        let mut nodes: Vec<Node> = Vec::with_capacity(self.nodes.len());
        let mut at: HashMap<ValueId, usize> = HashMap::new();
        for node in &self.nodes {
            let merged = match node.op {
                Op::Binary(BinaryOp::Add) => merge_pair(&nodes, &at, &uses, node),
                _ => None,
            };
            let node = merged.unwrap_or_else(|| node.clone());
            for &out in &node.outputs {
                at.insert(out, nodes.len());
            }
            nodes.push(node);
        }
        let identity: Vec<ValueId> = (0..self.values.len() as u32).map(ValueId).collect();
        rebuild(self, nodes, &identity)
    }

    /// Replace nodes that rematerialize one cheap node by that node, so common
    /// subexpression elimination hands the backward pass the value the forward pass made
    /// instead of computing it again.
    pub(crate) fn reuse_recomputed(&self) -> Graph {
        let nodes = self
            .nodes
            .iter()
            .map(|node| {
                let Op::Remat(body) = &node.op else {
                    return node.clone();
                };
                let graph = body.graph();
                let mut inner = graph.nodes.iter().filter(|n| !matches!(n.op, Op::Input(_)));
                let (Some(only), None) = (inner.next(), inner.next()) else {
                    return node.clone();
                };
                let direct = recomputable(&only.op)
                    && only.inputs == graph.inputs
                    && only.outputs == graph.outputs
                    && graph.inputs.len() == node.inputs.len();
                if !direct {
                    return node.clone();
                }
                Node {
                    op: only.op.clone(),
                    inputs: node.inputs.clone(),
                    outputs: node.outputs.clone(),
                }
            })
            .collect();
        let identity: Vec<ValueId> = (0..self.values.len() as u32).map(ValueId).collect();
        rebuild(self, nodes, &identity)
    }

    /// Constant folding, then common subexpression elimination, scatter merging and dead
    /// code removal.
    pub fn optimize(&self) -> TraceResult<Graph> {
        Ok(self
            .fold_constants()?
            .eliminate_common_subexpressions()
            .merge_scatter_slices()
            .eliminate_dead_code())
    }
}
