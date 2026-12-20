use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;

use numina::DType;
use numina::cpu::{BinaryOp, CompareOp, UnaryOp};

use super::fuse::Fused;
use crate::device::Device;
use crate::tensor::{Conv2dSpec, FloatClass, MathOp, Pool2dSpec, RandomKind, ScanOp, Tensor};

/// Name of one value in a [`Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub(crate) u32);

impl ValueId {
    /// Position of the value in [`Graph::values`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Which reduction a [`Op::Reduce`] performs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
}

/// A traced function that one node of an outer [`Graph`] runs.
#[derive(Clone)]
pub struct Body(pub(crate) Arc<Graph>);

impl Body {
    pub(crate) fn new(graph: Graph) -> Body {
        Body(Arc::new(graph))
    }

    /// The traced function.
    pub fn graph(&self) -> &Graph {
        &self.0
    }
}

impl Debug for Body {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(
            f,
            "Body({:p}, {} nodes)",
            Arc::as_ptr(&self.0),
            self.0.nodes.len()
        )
    }
}

/// One operation of a [`Graph`]; the same set as the eager [`Tensor`] primitives, plus
/// nodes that run traced functions.
#[derive(Debug, Clone)]
pub enum Op {
    /// The `n`-th argument of the traced function.
    Input(usize),
    /// A tensor captured by value while tracing.
    Const(Tensor),
    Binary(BinaryOp),
    BinaryScalar(BinaryOp, f64),
    Unary(UnaryOp),
    Math(MathOp),
    Classify(FloatClass),
    Atan2,
    Compare(CompareOp),
    Where,
    Reduce {
        kind: ReduceOp,
        axes: Vec<usize>,
        keepdim: bool,
    },
    ArgReduce {
        max: bool,
        axis: usize,
        keepdim: bool,
    },
    Softmax {
        axis: usize,
        log: bool,
    },
    Scan {
        kind: ScanOp,
        axis: usize,
    },
    /// Sorted values and their `I32` positions along `axis`.
    Sort {
        axis: usize,
        descending: bool,
    },
    Matmul,
    MatmulBias,
    Reshape(Vec<usize>),
    Permute(Vec<usize>),
    Transpose(usize, usize),
    Flip(Vec<usize>),
    Slice {
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    },
    BroadcastTo(Vec<usize>),
    Unsqueeze(usize),
    Squeeze(usize),
    ScatterSlice {
        dims: Vec<usize>,
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    },
    ScatterSlices {
        dims: Vec<usize>,
        axis: usize,
        ranges: Vec<(usize, usize)>,
    },
    Contiguous,
    Copy,
    ToDType(DType),
    ToDevice(Device),
    Gather(usize),
    ScatterAdd {
        axis: usize,
        dims: Vec<usize>,
    },
    Cat0,
    LayerNorm {
        eps: f64,
    },
    LayerNormBackward,
    /// Scaled dot-product attention over `[batch, heads, time, dim]` queries, keys and
    /// values with an optional `[tq, tk]` additive mask as a fourth input; gives the output
    /// and the log-sum-exp of each row.
    Attention {
        causal: bool,
        scale: f64,
    },
    AttentionBackward {
        causal: bool,
        scale: f64,
    },
    GeluBackward,
    SoftmaxBackward {
        axis: usize,
        log: bool,
    },
    CrossEntropyRows,
    CrossEntropyBackward,
    TargetWeights {
        classes: usize,
        ignore: Option<i32>,
        weighted: bool,
    },
    Conv2d(Conv2dSpec),
    Conv2dBackwardInput {
        input_dims: Vec<usize>,
        spec: Conv2dSpec,
    },
    Conv2dBackwardWeight {
        weight_dims: Vec<usize>,
        spec: Conv2dSpec,
    },
    MaxPool2d(Pool2dSpec),
    MaxPool2dBackward {
        input_dims: Vec<usize>,
        spec: Pool2dSpec,
    },
    AvgPool2d(Pool2dSpec),
    AvgPool2dBackward {
        input_dims: Vec<usize>,
        spec: Pool2dSpec,
    },
    AdaptiveAvgPool2d([usize; 2]),
    AdaptiveAvgPool2dBackward {
        input_dims: Vec<usize>,
    },
    /// Draws from the Philox stream named by the input key tensor; see [`Tensor::random`].
    Random {
        kind: RandomKind,
        dims: Vec<usize>,
        dtype: DType,
    },
    /// Elementwise steps compiled into one kernel by [`Graph::fuse_elementwise`].
    Fused(Arc<Fused>),
    /// A function run as one node whose intermediates are recomputed, not kept, for its
    /// gradient; inputs are the function's arguments then the values it captured. See
    /// [`checkpoint`](super::checkpoint).
    Remat(Body),
}

impl Op {
    /// Short name for diagnostics.
    pub fn name(&self) -> &'static str {
        match self {
            Op::Input(_) => "input",
            Op::Const(_) => "const",
            Op::Binary(_) => "binary",
            Op::BinaryScalar(..) => "binary_scalar",
            Op::Unary(_) => "unary",
            Op::Math(op) => op.name(),
            Op::Classify(class) => class.name(),
            Op::Atan2 => "atan2",
            Op::Compare(_) => "compare",
            Op::Where => "where",
            Op::Reduce { .. } => "reduce",
            Op::ArgReduce { .. } => "arg_reduce",
            Op::Softmax { .. } => "softmax",
            Op::Scan { kind, .. } => kind.name(),
            Op::Sort { .. } => "sort",
            Op::Matmul => "matmul",
            Op::MatmulBias => "matmul_bias",
            Op::Reshape(_) => "reshape",
            Op::Permute(_) => "permute",
            Op::Transpose(..) => "transpose",
            Op::Flip(_) => "flip",
            Op::Slice { .. } => "slice",
            Op::BroadcastTo(_) => "broadcast_to",
            Op::Unsqueeze(_) => "unsqueeze",
            Op::Squeeze(_) => "squeeze",
            Op::ScatterSlice { .. } => "scatter_slice",
            Op::ScatterSlices { .. } => "scatter_slices",
            Op::Contiguous => "contiguous",
            Op::Copy => "copy",
            Op::ToDType(_) => "to_dtype",
            Op::ToDevice(_) => "to_device",
            Op::Gather(_) => "gather",
            Op::ScatterAdd { .. } => "scatter_add",
            Op::Cat0 => "cat0",
            Op::LayerNorm { .. } => "layer_norm",
            Op::LayerNormBackward => "layer_norm_backward",
            Op::Attention { .. } => "attention",
            Op::AttentionBackward { .. } => "attention_backward",
            Op::GeluBackward => "gelu_backward",
            Op::SoftmaxBackward { .. } => "softmax_backward",
            Op::CrossEntropyRows => "cross_entropy_rows",
            Op::CrossEntropyBackward => "cross_entropy_backward",
            Op::TargetWeights { .. } => "target_weights",
            Op::Conv2d(_) => "conv2d",
            Op::Conv2dBackwardInput { .. } => "conv2d_backward_input",
            Op::Conv2dBackwardWeight { .. } => "conv2d_backward_weight",
            Op::MaxPool2d(_) => "max_pool2d",
            Op::MaxPool2dBackward { .. } => "max_pool2d_backward",
            Op::AvgPool2d(_) => "avg_pool2d",
            Op::AvgPool2dBackward { .. } => "avg_pool2d_backward",
            Op::AdaptiveAvgPool2d(_) => "adaptive_avg_pool2d",
            Op::AdaptiveAvgPool2dBackward { .. } => "adaptive_avg_pool2d_backward",
            Op::Random { .. } => "random",
            Op::Fused(_) => "fused",
            Op::Remat(_) => "remat",
        }
    }

    /// True for operations that only reinterpret strides and launch no kernel.
    pub fn is_view(&self) -> bool {
        matches!(
            self,
            Op::Reshape(_)
                | Op::Permute(_)
                | Op::Transpose(..)
                | Op::Slice { .. }
                | Op::BroadcastTo(_)
                | Op::Unsqueeze(_)
                | Op::Squeeze(_)
                | Op::Input(_)
                | Op::Const(_)
        )
    }
}

/// Shape, dtype and device of one value.
#[derive(Debug, Clone)]
pub struct ValueInfo {
    pub dims: Vec<usize>,
    pub dtype: DType,
    pub device: Device,
}

impl ValueInfo {
    pub(crate) fn of(t: &Tensor) -> ValueInfo {
        ValueInfo {
            dims: t.dims().to_vec(),
            dtype: t.dtype(),
            device: t.device(),
        }
    }
}

/// One operation with the values it reads and writes.
#[derive(Debug, Clone)]
pub struct Node {
    pub op: Op,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
}

/// Static single-assignment program over tensors: nodes in execution order, each value
/// written once.
#[derive(Debug, Clone, Default)]
pub struct Graph {
    pub(crate) values: Vec<ValueInfo>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) inputs: Vec<ValueId>,
    pub(crate) outputs: Vec<ValueId>,
}

impl Graph {
    /// Nodes in execution order.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Shape, dtype and device of every value, indexed by [`ValueId::index`].
    pub fn values(&self) -> &[ValueInfo] {
        &self.values
    }

    /// Values bound to the function arguments, in order.
    pub fn inputs(&self) -> &[ValueId] {
        &self.inputs
    }

    /// Values the function returned, in order.
    pub fn outputs(&self) -> &[ValueId] {
        &self.outputs
    }

    /// Info of `id`.
    pub fn info(&self, id: ValueId) -> &ValueInfo {
        &self.values[id.index()]
    }

    pub(crate) fn push(
        &mut self,
        op: Op,
        inputs: Vec<ValueId>,
        infos: Vec<ValueInfo>,
    ) -> Vec<ValueId> {
        let outputs: Vec<ValueId> = infos
            .into_iter()
            .map(|info| {
                self.values.push(info);
                ValueId((self.values.len() - 1) as u32)
            })
            .collect();
        self.nodes.push(Node {
            op,
            inputs,
            outputs: outputs.clone(),
        });
        outputs
    }

    /// The graph with `f` applied to the function of every node that runs one.
    pub(crate) fn map_bodies(&self, f: &dyn Fn(&Graph) -> Graph) -> Graph {
        let mut graph = self.clone();
        for node in &mut graph.nodes {
            if let Op::Remat(body) = &node.op {
                node.op = Op::Remat(Body::new(f(&body.0)));
            }
        }
        graph
    }

    /// Number of nodes that launch work: everything but inputs, constants and views.
    pub fn compute_nodes(&self) -> usize {
        self.nodes.iter().filter(|n| !n.op.is_view()).count()
    }
}
