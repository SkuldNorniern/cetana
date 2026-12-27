use std::cell::Cell;

use super::error::{AnomalyPhase, NonFinite, TraceError, TraceResult};
use super::graph::Op;
use super::record::unrecorded;
use crate::tensor::{Tensor, TensorResult};

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static FOUND: Cell<Option<(&'static str, NonFinite)>> = const { Cell::new(None) };
}

/// Whether [`detect_anomaly_guard`] is in force on this thread.
pub fn detect_anomaly() -> bool {
    ENABLED.with(Cell::get)
}

/// Restores the previous anomaly setting when dropped.
#[must_use = "the previous setting returns when the guard is dropped"]
pub struct AnomalyGuard {
    previous: bool,
}

/// Check every recorded operation's value and every gradient of
/// [`value_and_grad`](super::value_and_grad), [`grad`](super::grad) and [`vjp`](super::vjp)
/// for NaN and infinity for the life of the guard, failing with
/// [`TraceError::NonFiniteValue`] naming the first op that made one. Off by default and per
/// thread; while on, each checked tensor is read back from its device, so use it to find a
/// bad op and not in a timed run. Replays of a [`jit`](super::jit) graph are not checked.
pub fn detect_anomaly_guard() -> AnomalyGuard {
    FOUND.with(|found| found.set(None));
    AnomalyGuard {
        previous: ENABLED.with(|flag| flag.replace(true)),
    }
}

impl Drop for AnomalyGuard {
    fn drop(&mut self) {
        ENABLED.with(|flag| flag.set(self.previous));
        FOUND.with(|found| found.set(None));
    }
}

fn non_finite(tensor: &Tensor) -> TensorResult<Option<NonFinite>> {
    if !tensor.is_float() {
        return Ok(None);
    }
    unrecorded(|| {
        let axes: Vec<usize> = (0..tensor.rank()).collect();
        if tensor.isfinite()?.all(&axes, false)?.item::<bool>()? {
            return Ok(None);
        }
        let nan = tensor.isnan()?.any(&axes, false)?.item::<bool>()?;
        Ok(Some(if nan { NonFinite::Nan } else { NonFinite::Inf }))
    })
}

/// Remember the first recorded value that is not finite.
pub(crate) fn note(op: &Op, outs: &[Tensor]) -> TensorResult<()> {
    if !detect_anomaly() || FOUND.with(Cell::get).is_some() {
        return Ok(());
    }
    for out in outs {
        if let Some(kind) = non_finite(out)? {
            FOUND.with(|found| found.set(Some((op.name(), kind))));
            break;
        }
    }
    Ok(())
}

/// The value [`note`] found since the last call, leaving none.
pub(crate) fn take() -> Option<(&'static str, NonFinite)> {
    FOUND.with(Cell::take)
}

pub(crate) fn restore(found: Option<(&'static str, NonFinite)>) {
    FOUND.with(|slot| slot.set(found));
}

pub(crate) fn forward_error(found: Option<(&'static str, NonFinite)>) -> TraceResult<()> {
    match found {
        Some((op, kind)) => Err(TraceError::NonFiniteValue {
            op,
            phase: AnomalyPhase::Forward,
            kind,
        }),
        None => Ok(()),
    }
}

/// Fail when the gradient `op` gave is not finite.
pub(crate) fn check_grad(op: &Op, grad: &Tensor) -> TraceResult<()> {
    if !detect_anomaly() {
        return Ok(());
    }
    match non_finite(grad)? {
        Some(kind) => Err(TraceError::NonFiniteValue {
            op: op.name(),
            phase: AnomalyPhase::Backward,
            kind,
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::trace::value_and_grad;

    #[test]
    fn names_the_op_that_produces_a_non_finite_value() {
        let cpu = Device::cpu();
        let x = vec![Tensor::from_vec(vec![0.0f32, 1.0], &[2], &cpu).unwrap()];
        let log = value_and_grad(|p: &Vec<Tensor>, (): &()| -> TraceResult<Tensor> {
            Ok(p[0].log()?.sum(&[0], false)?)
        });
        let root = value_and_grad(|p: &Vec<Tensor>, (): &()| -> TraceResult<Tensor> {
            Ok(p[0].sqrt()?.sum(&[0], false)?)
        });
        assert!(log(&x, &()).is_ok());
        let _guard = detect_anomaly_guard();
        assert!(matches!(
            log(&x, &()),
            Err(TraceError::NonFiniteValue {
                op: "unary",
                phase: AnomalyPhase::Forward,
                kind: NonFinite::Inf
            })
        ));
        assert!(matches!(
            root(&x, &()),
            Err(TraceError::NonFiniteValue {
                phase: AnomalyPhase::Backward,
                ..
            })
        ));
    }
}
