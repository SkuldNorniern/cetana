use std::cell::Cell;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use numina::{DType, NdArray};

use super::anomaly::check;
use super::error::{AnomalyPhase, AutodiffError, AutodiffResult};
use super::row_grad::RowGrad;
use crate::device::Device;
use crate::tensor::Storage;
use crate::tensor::{Tensor, TensorError};
use crate::trace::{Op, vjp_rule};

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// True unless a [`NoGradGuard`] is alive on this thread.
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

/// Stops recording on this thread until dropped; guards nest.
#[must_use = "recording resumes when the guard is dropped"]
pub struct NoGradGuard {
    previous: bool,
}

/// Disable graph recording on this thread for the life of the guard.
pub fn no_grad() -> NoGradGuard {
    NoGradGuard {
        previous: GRAD_ENABLED.with(|flag| flag.replace(false)),
    }
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|flag| flag.set(self.previous));
    }
}

/// Run `f` with recording disabled on this thread.
pub fn with_no_grad<R>(f: impl FnOnce() -> R) -> R {
    let _guard = no_grad();
    f()
}

/// An operation with the forward values its gradient rule reads.
pub(super) struct Recorded {
    op: Op,
    ins: Vec<Tensor>,
    outs: Vec<Tensor>,
    output: usize,
    need: Vec<bool>,
    epoch: u64,
}

impl Recorded {
    /// Gradients of the operation's inputs given the gradient of the output the node
    /// stands for, `None` for inputs that need none.
    pub(super) fn backward(&self, grad: &Tensor) -> AutodiffResult<Vec<Option<Tensor>>> {
        let stale = |t: &Tensor| t.modified_after(self.epoch);
        if self.ins.iter().any(stale) || self.outs.iter().any(stale) {
            return Err(AutodiffError::SavedTensorModified { op: self.op.name() });
        }
        let mut gs = vec![None; self.output + 1];
        gs[self.output] = Some(grad.clone());
        Ok(vjp_rule(&self.op, &self.ins, &self.outs, &gs, &self.need)?)
    }
}

/// Callback run when a leaf's gradient is final for the current backward pass.
pub type GradHook = Arc<dyn Fn(&Var) + Send + Sync>;

/// Gradient rule of a [`Var::custom`] node: one optional gradient per input from the
/// gradient of the output.
pub type BackwardFn = Arc<dyn Fn(&Tensor) -> AutodiffResult<Vec<Option<Tensor>>> + Send + Sync>;

pub(super) enum Rule {
    Recorded(Recorded),
    Custom(BackwardFn),
}

impl Rule {
    pub(super) fn name(&self) -> &'static str {
        match self {
            Rule::Recorded(recorded) => recorded.op.name(),
            Rule::Custom(_) => "custom",
        }
    }

    pub(super) fn backward(&self, grad: &Tensor) -> AutodiffResult<Vec<Option<Tensor>>> {
        match self {
            Rule::Recorded(recorded) => recorded.backward(grad),
            Rule::Custom(rule) => rule(grad),
        }
    }
}

pub(super) struct Edge {
    pub(super) inputs: Vec<Var>,
    pub(super) rule: Rule,
    /// Set when the node is a unit-step slice of its single input along `axis`, so a
    /// backward pass can write several such gradients into one buffer.
    pub(super) window: Option<Window>,
}

#[derive(Clone, Copy)]
pub(super) struct Window {
    pub(super) axis: usize,
    pub(super) start: usize,
    pub(super) end: usize,
}

pub(super) struct Node {
    pub(super) id: u64,
    value: RwLock<Tensor>,
    requires_grad: bool,
    pub(super) grad: Mutex<Option<Tensor>>,
    pub(super) rows: Mutex<Option<RowGrad>>,
    ready: Mutex<Option<GradHook>>,
    pub(super) edge: Option<Edge>,
}

impl Drop for Node {
    fn drop(&mut self) {
        let Some(edge) = self.edge.take() else { return };
        let mut pending = edge.inputs;
        while let Some(var) = pending.pop() {
            if let Ok(mut node) = Arc::try_unwrap(var.0) {
                if let Some(edge) = node.edge.take() {
                    pending.extend(edge.inputs);
                }
            }
        }
    }
}

/// A tensor value that records the operations applied to it for reverse-mode
/// differentiation.
///
/// Clones share the node. Leaves hold their gradient; results of operations keep the
/// graph alive through their inputs.
#[derive(Clone)]
pub struct Var(pub(super) Arc<Node>);

impl Debug for Var {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("Var")
            .field("value", &self.value())
            .field("requires_grad", &self.requires_grad())
            .finish()
    }
}

impl Var {
    fn build(value: Tensor, requires_grad: bool, edge: Option<Edge>) -> Var {
        Var(Arc::new(Node {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            value: RwLock::new(value),
            requires_grad,
            grad: Mutex::new(None),
            rows: Mutex::new(None),
            ready: Mutex::new(None),
            edge,
        }))
    }

    /// Leaf that never receives a gradient.
    pub fn new(value: Tensor) -> Var {
        Var::build(value, false, None)
    }

    /// Leaf that accumulates a gradient.
    pub fn parameter(value: Tensor) -> Var {
        Var::build(value, true, None)
    }

    /// Leaf with `requires_grad` as given.
    pub fn leaf(value: Tensor, requires_grad: bool) -> Var {
        Var::build(value, requires_grad, None)
    }

    /// Result of `op` applied to `ins`, the values of `inputs` and any constants, which
    /// produced `outs`, the value first. Gradients come from the shared [`vjp_rule`] table.
    pub(super) fn recorded(
        op: Op,
        inputs: &[&Var],
        ins: Vec<Tensor>,
        outs: Vec<Tensor>,
        window: Option<Window>,
    ) -> AutodiffResult<Var> {
        for out in &outs {
            check(op.name(), AnomalyPhase::Forward, out)?;
        }
        Ok(Var::recorded_unchecked(op, inputs, ins, outs, window))
    }

    /// One [`Var`] per result of `op`, each differentiated through its own output.
    pub(super) fn recorded_each(
        op: Op,
        inputs: &[&Var],
        ins: Vec<Tensor>,
        outs: Vec<Tensor>,
    ) -> AutodiffResult<Vec<Var>> {
        for out in &outs {
            check(op.name(), AnomalyPhase::Forward, out)?;
        }
        Ok((0..outs.len())
            .map(|output| {
                Var::recorded_at(op.clone(), inputs, ins.clone(), outs.clone(), output, None)
            })
            .collect())
    }

    /// [`Var::recorded`] without the anomaly check.
    pub(super) fn recorded_unchecked(
        op: Op,
        inputs: &[&Var],
        ins: Vec<Tensor>,
        outs: Vec<Tensor>,
        window: Option<Window>,
    ) -> Var {
        Var::recorded_at(op, inputs, ins, outs, 0, window)
    }

    fn recorded_at(
        op: Op,
        inputs: &[&Var],
        ins: Vec<Tensor>,
        outs: Vec<Tensor>,
        output: usize,
        window: Option<Window>,
    ) -> Var {
        let value = outs[output].clone();
        if !is_grad_enabled() || !inputs.iter().any(|input| input.requires_grad()) {
            return Var::new(value);
        }
        let need = inputs.iter().map(|input| input.requires_grad()).collect();
        let epoch = Storage::write_epoch();
        let edge = Edge {
            inputs: inputs.iter().map(|&input| input.clone()).collect(),
            rule: Rule::Recorded(Recorded {
                op,
                ins,
                outs,
                output,
                need,
                epoch,
            }),
            window,
        };
        Var::build(value, true, Some(edge))
    }

    /// Result `value` of a computation that ran outside the graph, differentiated by
    /// `backward` instead: it receives the gradient of the result and returns one gradient
    /// per entry of `inputs`, `None` for those that need none. Like any node it is a plain
    /// leaf when recording is off or no input requires grad.
    pub fn custom(inputs: &[&Var], value: Tensor, backward: BackwardFn) -> Var {
        if !is_grad_enabled() || !inputs.iter().any(|input| input.requires_grad()) {
            return Var::new(value);
        }
        let edge = Edge {
            inputs: inputs.iter().map(|&input| input.clone()).collect(),
            rule: Rule::Custom(backward),
            window: None,
        };
        Var::build(value, true, Some(edge))
    }

    /// Replace the value of a leaf with one of any shape, for parameters that are only
    /// materialized while they are in use. The dtype and device must stay the same.
    pub fn replace_value(&self, value: Tensor) -> AutodiffResult<()> {
        let current = self.value();
        if value.dtype() != current.dtype() {
            return Err(TensorError::DTypeMismatch {
                op: "set_value",
                left: current.dtype(),
                right: value.dtype(),
            }
            .into());
        }
        if value.device() != current.device() {
            return Err(TensorError::DeviceMismatch {
                left: current.location(),
                right: value.location(),
            }
            .into());
        }
        *self.0.value.write().unwrap_or_else(PoisonError::into_inner) = value;
        Ok(())
    }

    /// The current value; shares storage with the node.
    pub fn value(&self) -> Tensor {
        self.0
            .value
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Replace the value of a leaf in place, as an optimizer step does. Shape, dtype and
    /// device must stay the same; recorded graphs keep the values they saved.
    pub fn set_value(&self, value: Tensor) -> AutodiffResult<()> {
        let current = self.value();
        if value.dims() != current.dims() {
            return Err(AutodiffError::ShapeMismatch {
                expected: current.dims().to_vec(),
                got: value.dims().to_vec(),
            });
        }
        self.replace_value(value)
    }

    /// Extents of the value.
    pub fn dims(&self) -> Vec<usize> {
        self.value().dims().to_vec()
    }

    /// Element type of the value.
    pub fn dtype(&self) -> DType {
        self.value().dtype()
    }

    /// Device that holds the value and its gradient.
    pub fn device(&self) -> Device {
        self.value().device()
    }

    /// True when a gradient flows to this node.
    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }

    /// Gradient accumulated on this leaf by [`backward`](Var::backward).
    pub fn grad(&self) -> Option<Tensor> {
        self.0
            .grad
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Drop the accumulated dense and row-list gradients.
    pub fn zero_grad(&self) {
        *self.0.grad.lock().unwrap_or_else(PoisonError::into_inner) = None;
        self.set_row_grad(None);
    }

    /// Replace the accumulated gradient, as gradient clipping does.
    pub fn set_grad(&self, grad: Option<Tensor>) {
        *self.0.grad.lock().unwrap_or_else(PoisonError::into_inner) = grad;
    }

    /// Run `hook` on this leaf each time a backward pass has accumulated its last
    /// contribution, while the rest of that pass is still running. Replaces any earlier
    /// hook; `None` removes it. The hook must not call [`backward`](Var::backward).
    pub fn on_grad_ready(&self, hook: Option<GradHook>) {
        *self.0.ready.lock().unwrap_or_else(PoisonError::into_inner) = hook;
    }

    pub(super) fn notify_grad_ready(&self) {
        let hook = self
            .0
            .ready
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(hook) = hook {
            hook(self);
        }
    }

    pub(super) fn accumulate_grad(&self, grad: Tensor) -> AutodiffResult<()> {
        let mut slot = self.0.grad.lock().unwrap_or_else(PoisonError::into_inner);
        if self
            .0
            .rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
        {
            return Err(AutodiffError::MixedGrad);
        }
        let next = match slot.take() {
            Some(total) => total.add(&grad)?,
            None => grad.contiguous()?,
        };
        *slot = Some(next);
        Ok(())
    }

    /// New leaf sharing this value with no history and no gradient.
    pub fn detach(&self) -> Var {
        Var::new(self.value())
    }

    /// True when both handles name the same node.
    pub fn ptr_eq(&self, other: &Var) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn var_is_send_and_sync() {
        fn check<T: Send + Sync>() {}
        check::<Var>();
    }

    #[test]
    fn custom_node_runs_its_rule_and_reaches_the_leaf() {
        let cpu = Device::cpu();
        let x = Var::parameter(Tensor::from_slice(&[1.0f32, -2.0, 3.0], &[3], &cpu).unwrap());
        let saved = x.value();
        let rule: BackwardFn =
            Arc::new(move |grad| Ok(vec![Some(grad.mul(&saved.mul_scalar(2.0)?)?)]));
        let squared = x.value().mul(&x.value()).unwrap();
        let y = Var::custom(&[&x], squared, rule);
        y.mul_scalar(3.0)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(
            x.grad().unwrap().to_vec::<f32>().unwrap(),
            [6.0, -12.0, 18.0]
        );
        let held = Var::new(x.value());
        let plain = Var::custom(&[&held], held.value(), Arc::new(|_| Ok(vec![None])));
        assert!(!plain.requires_grad());
        x.replace_value(Tensor::zeros(&[0], DType::F32, &cpu).unwrap())
            .unwrap();
        assert_eq!(x.dims(), [0]);
        assert!(
            x.set_value(Tensor::zeros(&[3], DType::F32, &cpu).unwrap())
                .is_err()
        );
    }

    #[test]
    fn no_grad_nests_and_restores() {
        assert!(is_grad_enabled());
        {
            let _outer = no_grad();
            assert!(!is_grad_enabled());
            with_no_grad(|| assert!(!is_grad_enabled()));
            assert!(!is_grad_enabled());
        }
        assert!(is_grad_enabled());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn optimizer_step_invalidates_saved_values() {
        use crate::autodiff::check::gpu;
        use crate::tensor::SgdUpdate;

        let Some(device) = gpu() else { return };
        let make = |values: &[f32]| Tensor::from_slice(values, &[2], &device).unwrap();
        let update = SgdUpdate {
            lr: 0.1,
            momentum: 0.0,
            nesterov: false,
            weight_decay: 0.0,
            first: true,
        };
        let w = Var::parameter(make(&[1.0, 2.0]));
        let (grad, buf) = (make(&[1.0, 1.0]), make(&[0.0, 0.0]));

        let loss = w.mul(&w).unwrap().sum_all().unwrap();
        loss.backward().unwrap();
        w.value().sgd_update_(&grad, &buf, &update).unwrap();

        let stale = w.mul(&w).unwrap().sum_all().unwrap();
        w.value().sgd_update_(&grad, &buf, &update).unwrap();
        assert!(matches!(
            stale.backward(),
            Err(AutodiffError::SavedTensorModified { .. })
        ));

        w.zero_grad();
        let fresh = w.mul(&w).unwrap().sum_all().unwrap();
        fresh.backward().unwrap();
    }
}
