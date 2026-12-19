use std::collections::{HashMap, HashSet};

use super::apply::apply;
use super::error::TraceResult;
use super::graph::{Graph, Node, Op, ValueId};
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

impl Graph {
    /// Evaluate nodes whose inputs are all constants and replace them by constants.
    pub fn fold_constants(&self) -> TraceResult<Graph> {
        let mut known: HashMap<ValueId, Tensor> = HashMap::new();
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            if let Op::Const(t) = &node.op {
                known.insert(node.outputs[0], t.clone());
                nodes.push(node.clone());
                continue;
            }
            let foldable = !matches!(node.op, Op::Input(_))
                && !node.inputs.is_empty()
                && node.inputs.iter().all(|id| known.contains_key(id))
                && node
                    .outputs
                    .iter()
                    .all(|&id| self.info(id).dims.iter().product::<usize>() <= FOLD_LIMIT);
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
    pub fn eliminate_common_subexpressions(&self) -> Graph {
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
    pub fn eliminate_dead_code(&self) -> Graph {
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

    /// Constant folding, then common subexpression elimination, then dead code removal.
    pub fn optimize(&self) -> TraceResult<Graph> {
        Ok(self
            .fold_constants()?
            .eliminate_common_subexpressions()
            .eliminate_dead_code())
    }
}
