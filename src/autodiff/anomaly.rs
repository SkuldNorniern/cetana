use std::cell::Cell;

use super::error::{AnomalyPhase, AutodiffResult, NonFinite};
use crate::tensor::Tensor;
use crate::trace::{recording, unrecorded};

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
}

/// Check every operation's forward value and gradient for NaN and infinity, failing with
/// [`AutodiffError::NonFiniteValue`](super::AutodiffError::NonFiniteValue) at the first one.
/// Off by default and per thread, like [`no_grad`](super::no_grad); while on, each checked tensor is read back from its device, so use it
/// to find a bad op and not in a timed run. Traced regions are not checked.
pub fn set_detect_anomaly(on: bool) {
    ENABLED.with(|flag| flag.set(on));
}

pub fn detect_anomaly() -> bool {
    ENABLED.with(Cell::get)
}

/// Restores the previous anomaly setting when dropped.
#[must_use = "the previous setting returns when the guard is dropped"]
pub struct AnomalyGuard {
    previous: bool,
}

/// Turn anomaly detection on for the life of the guard.
pub fn detect_anomaly_guard() -> AnomalyGuard {
    AnomalyGuard {
        previous: ENABLED.with(|flag| flag.replace(true)),
    }
}

impl Drop for AnomalyGuard {
    fn drop(&mut self) {
        ENABLED.with(|flag| flag.set(self.previous));
    }
}

pub(super) fn check(op: &'static str, phase: AnomalyPhase, tensor: &Tensor) -> AutodiffResult<()> {
    if !detect_anomaly() || !tensor.is_float() || (recording() && tensor.trace_tag().is_some()) {
        return Ok(());
    }
    let kind = unrecorded(|| -> AutodiffResult<Option<NonFinite>> {
        let axes: Vec<usize> = (0..tensor.rank()).collect();
        let finite = tensor.isfinite()?.all(&axes, false)?.item::<bool>()?;
        if finite {
            return Ok(None);
        }
        let nan = tensor.isnan()?.any(&axes, false)?.item::<bool>()?;
        Ok(Some(if nan { NonFinite::Nan } else { NonFinite::Inf }))
    })?;
    match kind {
        None => Ok(()),
        Some(kind) => Err(super::AutodiffError::NonFiniteValue { op, phase, kind }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::{AutodiffError, Var};
    use crate::device::Device;

    #[test]
    fn names_the_op_that_produces_a_non_finite_value() {
        let cpu = Device::cpu();
        let zero = Var::parameter(Tensor::from_vec(vec![0.0f32, 1.0], &[2], &cpu).unwrap());
        assert!(zero.log().is_ok());
        let _guard = detect_anomaly_guard();
        let err = zero.log().unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::NonFiniteValue {
                op: "unary",
                phase: AnomalyPhase::Forward,
                kind: NonFinite::Inf
            }
        ));

        let x = Var::parameter(Tensor::from_vec(vec![0.0f32, 4.0], &[2], &cpu).unwrap());
        let root = x.sqrt().unwrap().sum(&[0], false).unwrap();
        let err = root.backward().unwrap_err();
        assert!(matches!(
            err,
            AutodiffError::NonFiniteValue {
                phase: AnomalyPhase::Backward,
                ..
            }
        ));
    }
}
