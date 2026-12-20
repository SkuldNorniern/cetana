use std::cell::Cell;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use numina::{DType, NdArray};

use super::error::{AutodiffError, AutodiffResult};
use crate::device::Device;
use crate::storage::Storage;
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
    need: Vec<bool>,
    epoch: u64,
}

impl Recorded {
    /// Gradients of the operation's inputs given the gradient of its first output, `None`
    /// for inputs that need none.
    pub(super) fn backward(&self, grad: &Tensor) -> AutodiffResult<Vec<Option<Tensor>>> {
        let stale = |t: &Tensor| t.modified_after(self.epoch);
        if self.ins.iter().any(stale) || self.outs.iter().any(stale) {
            return Err(AutodiffError::SavedTensorModified { op: self.op.name() });
        }
        Ok(vjp_rule(
            &self.op,
            &self.ins,
            &self.outs,
            &[Some(grad.clone())],
            &self.need,
        )?)
    }
}

/// Callback run when a leaf's gradient is final for the current backward pass.
pub type GradHook = Arc<dyn Fn(&Var) + Send + Sync>;

pub(super) struct Edge {
    pub(super) inputs: Vec<Var>,
    pub(super) rule: Recorded,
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
    grad: Mutex<Option<Tensor>>,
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
    ) -> Var {
        let value = outs[0].clone();
        if !is_grad_enabled() || !inputs.iter().any(|input| input.requires_grad()) {
            return Var::new(value);
        }
        let need = inputs.iter().map(|input| input.requires_grad()).collect();
        let epoch = Storage::write_epoch();
        let edge = Edge {
            inputs: inputs.iter().map(|&input| input.clone()).collect(),
            rule: Recorded {
                op,
                ins,
                outs,
                need,
                epoch,
            },
            window,
        };
        Var::build(value, true, Some(edge))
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

    /// Drop the accumulated gradient.
    pub fn zero_grad(&self) {
        *self.0.grad.lock().unwrap_or_else(PoisonError::into_inner) = None;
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
