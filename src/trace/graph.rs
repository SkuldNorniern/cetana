use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;

use numina::DType;
use numina::cpu::{BinaryOp, CompareOp, UnaryOp};

use super::epilogue::Epilogue;
use super::error::TraceResult;
use super::fuse::Fused;
use crate::device::Device;
use crate::tensor::{
    AttentionSpec, Conv2dSpec, FloatClass, IntOp, KdaSpec, MathOp, Pool2dSpec, RandomKind,
    SampleConfig, ScanOp, Tensor, Unfold2dSpec,
};

/// Name of one value in a [`Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub(crate) u32);

impl ValueId {
    /// Position of the value in [`Graph::values`].
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Which reduction a `reduce` node or a collective performs. Collectives reject `Prod`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
}

/// A traced function that one node of an outer [`Graph`] runs.
#[derive(Clone)]
pub(crate) struct Body(pub(crate) Arc<Graph>);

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
pub(crate) enum Op {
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
    /// [`cholesky`](crate::tensor::Tensor::cholesky) of the input.
    Cholesky,
    /// [`triangular_solve`](crate::tensor::Tensor::triangular_solve) of the first input
    /// against the second.
    TriangularSolve {
        lower: bool,
        transpose: bool,
        unit: bool,
    },
    /// [`solve`](crate::tensor::Tensor::solve) of the first input against the second.
    Solve,
    /// [`slogdet`](crate::tensor::Tensor::slogdet): sign and log absolute determinant.
    Slogdet,
    /// [`qr`](crate::tensor::Tensor::qr): `q` and `r`.
    Qr,
    /// [`eigh`](crate::tensor::Tensor::eigh): eigenvalues and eigenvectors.
    Eigh,
    /// [`svd`](crate::tensor::Tensor::svd): `u`, singular values and `vh`.
    Svd,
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
    /// The first input with the second written over it along `axis`, from the start held
    /// in the third; see [`Tensor::write_slice_at`]. On a device the first input is updated
    /// in place.
    WriteSliceAt {
        axis: usize,
    },
    Contiguous,
    Copy,
    /// The input unchanged, with no derivative.
    StopGradient,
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
    /// [`rms_norm`](crate::tensor::Tensor::rms_norm) of the input scaled by the second.
    RmsNorm {
        eps: f64,
    },
    /// [`rope`](crate::tensor::Tensor::rope) of the input by cosines and sines.
    Rope,
    /// A wrapping operation on `I64` bits; see [`Tensor::int_binary`].
    IntBinary(IntOp),
    /// Kimi delta attention; see [`kda`](crate::nn::functional::kda).
    Kda(KdaSpec),
    /// Gradients of [`Op::Kda`], given its inputs, the output gradient and, with
    /// `dstate`, the final state gradient.
    KdaBackward {
        spec: KdaSpec,
        dstate: bool,
    },
    /// One step of a depthwise causal convolution; see [`Tensor::short_conv`].
    ShortConv,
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
    /// [`attention`](crate::nn::functional::attention) with score changes over queries, keys,
    /// values and the tensors the spec names; gives the output and each row's log-sum-exp.
    AttentionWith(AttentionSpec),
    AttentionWithBackward(AttentionSpec),
    /// [`grouped_matmul`](crate::tensor::Tensor::grouped_matmul) of rows, weights and
    /// group offsets.
    GroupedMatmul,
    GroupedMatmulWeight,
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
    Unfold2d(Unfold2dSpec),
    Fold2d {
        output: [usize; 2],
        spec: Unfold2dSpec,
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
    /// The key derived from the input key and `data`; see [`Tensor::random_fold_in`].
    FoldIn {
        data: u32,
    },
    /// One `I32` token per row of logits drawn as the config says, with the step read from
    /// the second input; see [`Tensor::sample_logits_at`].
    SampleLogits(SampleConfig),
    /// Elementwise steps compiled into one kernel by [`Graph::fuse_elementwise`].
    Fused(Arc<Fused>),
    /// A product with `epilogue` applied before the store, made by
    /// [`Graph::fuse_epilogues`]: inputs are the operands, the bias when `bias`, then the
    /// epilogue's second operand.
    MatmulEpilogue {
        bias: bool,
        epilogue: Epilogue,
    },
    /// A function run as one node whose intermediates are recomputed, not kept, for its
    /// gradient; inputs are the function's arguments then the values it captured. See
    /// [`remat`](super::remat()).
    Remat(Body),
    /// [`scan`](super::scan): `body` over `carry` values and one slice of each of `xs`
    /// scanned inputs per step for `length` steps, then the values it captured; gives the
    /// final carry and the stacked per-step outputs.
    ScanLoop {
        body: Body,
        carry: usize,
        xs: usize,
        length: usize,
    },
    /// [`cond`](super::cond): a bool predicate, then the arguments of the first branch,
    /// then those of the second; runs one branch.
    Cond {
        branches: [Body; 2],
    },
    /// [`while_loop`](super::while_loop): `carry` values, then the values the predicate
    /// captured, then those the body captured.
    While {
        cond: Body,
        body: Body,
        carry: usize,
    },
    /// [`custom_vjp`](super::custom_vjp): the function's `inputs` and the values its
    /// forward captured, then those its backward captured; gives the outputs, the first
    /// `outputs` of them, then the residuals the backward reads.
    CustomVjp {
        forward: Body,
        backward: Body,
        inputs: usize,
        outputs: usize,
    },
    /// [`custom_jvp`](super::custom_jvp): the function's `inputs` and the values it
    /// captured, then those its tangent rule captured.
    CustomJvp {
        function: Body,
        tangent: Body,
        inputs: usize,
    },
    /// A step that runs host code, such as a collective, with a gradient rule of its own.
    /// Neither can be transformed further, so only reverse mode sees through it.
    Host(Arc<HostRule>),
}

type HostForward = dyn Fn(&[Tensor]) -> TraceResult<Vec<Tensor>> + Send + Sync;
type HostBackward = dyn Fn(&[Tensor], &[Tensor], &[Option<Tensor>]) -> TraceResult<Vec<Option<Tensor>>>
    + Send
    + Sync;

/// Forward and gradient functions of an [`Op::Host`] node.
pub(crate) struct HostRule {
    pub(crate) name: &'static str,
    pub(crate) forward: Box<HostForward>,
    pub(crate) backward: Box<HostBackward>,
}

impl Debug for HostRule {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "HostRule({})", self.name)
    }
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
            Op::Cholesky => "cholesky",
            Op::TriangularSolve { .. } => "triangular_solve",
            Op::Solve => "solve",
            Op::Slogdet => "slogdet",
            Op::Qr => "qr",
            Op::Eigh => "eigh",
            Op::Svd => "svd",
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
            Op::WriteSliceAt { .. } => "write_slice_at",
            Op::Contiguous => "contiguous",
            Op::Copy => "copy",
            Op::StopGradient => "stop_gradient",
            Op::ToDType(_) => "to_dtype",
            Op::ToDevice(_) => "to_device",
            Op::Gather(_) => "gather",
            Op::ScatterAdd { .. } => "scatter_add",
            Op::Cat0 => "cat0",
            Op::LayerNorm { .. } => "layer_norm",
            Op::LayerNormBackward => "layer_norm_backward",
            Op::RmsNorm { .. } => "rms_norm",
            Op::Rope => "rope",
            Op::IntBinary(_) => "int_binary",
            Op::Kda(_) => "kda",
            Op::KdaBackward { .. } => "kda_backward",
            Op::ShortConv => "short_conv",
            Op::Attention { .. } => "attention",
            Op::AttentionBackward { .. } => "attention_backward",
            Op::AttentionWith(_) => "attention_with",
            Op::AttentionWithBackward(_) => "attention_with_backward",
            Op::GroupedMatmul => "grouped_matmul",
            Op::GroupedMatmulWeight => "grouped_matmul_weight",
            Op::GeluBackward => "gelu_backward",
            Op::SoftmaxBackward { .. } => "softmax_backward",
            Op::CrossEntropyRows => "cross_entropy_rows",
            Op::CrossEntropyBackward => "cross_entropy_backward",
            Op::TargetWeights { .. } => "target_weights",
            Op::Conv2d(_) => "conv2d",
            Op::Conv2dBackwardInput { .. } => "conv2d_backward_input",
            Op::Conv2dBackwardWeight { .. } => "conv2d_backward_weight",
            Op::Unfold2d(_) => "unfold2d",
            Op::Fold2d { .. } => "fold2d",
            Op::MaxPool2d(_) => "max_pool2d",
            Op::MaxPool2dBackward { .. } => "max_pool2d_backward",
            Op::AvgPool2d(_) => "avg_pool2d",
            Op::AvgPool2dBackward { .. } => "avg_pool2d_backward",
            Op::AdaptiveAvgPool2d(_) => "adaptive_avg_pool2d",
            Op::AdaptiveAvgPool2dBackward { .. } => "adaptive_avg_pool2d_backward",
            Op::Random { .. } => "random",
            Op::FoldIn { .. } => "fold_in",
            Op::SampleLogits(_) => "sample_logits",
            Op::Fused(_) => "fused",
            Op::MatmulEpilogue { .. } => "matmul_epilogue",
            Op::Remat(_) => "remat",
            Op::ScanLoop { .. } => "scan",
            Op::Cond { .. } => "cond",
            Op::While { .. } => "while_loop",
            Op::CustomVjp { .. } => "custom_vjp",
            Op::CustomJvp { .. } => "custom_jvp",
            Op::Host(rule) => rule.name,
        }
    }

    /// True for nodes that run traced functions rather than one primitive.
    pub fn runs_body(&self) -> bool {
        matches!(
            self,
            Op::Remat(_)
                | Op::ScanLoop { .. }
                | Op::Cond { .. }
                | Op::While { .. }
                | Op::CustomVjp { .. }
                | Op::CustomJvp { .. }
                | Op::Host(_)
        )
    }

    /// True for operations that write into their first input instead of making a new
    /// value, so they must run at their place in the graph and never at compile time.
    pub fn updates_input(&self) -> bool {
        matches!(self, Op::WriteSliceAt { .. })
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
                | Op::StopGradient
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
    pub(crate) op: Op,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
}

impl Node {
    /// Short name of the operation, for diagnostics.
    pub fn name(&self) -> &'static str {
        self.op.name()
    }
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
        let map = |body: &Body| Body::new(f(&body.0));
        let mut graph = self.clone();
        for node in &mut graph.nodes {
            node.op = match &node.op {
                Op::Remat(body) => Op::Remat(map(body)),
                Op::ScanLoop {
                    body,
                    carry,
                    xs,
                    length,
                } => Op::ScanLoop {
                    body: map(body),
                    carry: *carry,
                    xs: *xs,
                    length: *length,
                },
                Op::Cond { branches } => Op::Cond {
                    branches: [map(&branches[0]), map(&branches[1])],
                },
                Op::While { cond, body, carry } => Op::While {
                    cond: map(cond),
                    body: map(body),
                    carry: *carry,
                },
                op => op.clone(),
            };
        }
        graph
    }

    /// Number of nodes that launch work: everything but inputs, constants and views.
    pub fn compute_nodes(&self) -> usize {
        self.nodes.iter().filter(|n| !n.op.is_view()).count()
    }
}
