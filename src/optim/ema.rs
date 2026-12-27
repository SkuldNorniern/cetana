use std::hash::Hasher;

use numina::DType;

use super::error::{OptimResult, require};
use super::state::{scalar_on, zero_step};
use crate::tensor::Tensor;
use crate::tree::{self, Tree, TreeError, join};

/// Exponential moving average of parameter values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ema {
    /// In `[0, 1)`.
    pub decay: f64,
}

/// The averages, a tree shaped like the parameters with `f32` leaves on each parameter's
/// device, named `ema.<param>`, and the count of updates as one `f32` named `ema_updates`.
#[derive(Debug, Clone)]
pub struct EmaState<P> {
    pub average: P,
    pub updates: Tensor,
}

impl<P: Tree> Tree for EmaState<P> {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.average.leaves(out);
        out.push(self.updates.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> Result<EmaState<P>, TreeError> {
        Ok(EmaState {
            average: self.average.rebuild(leaves)?,
            updates: leaves.next().ok_or(TreeError::TooFewLeaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.average.names(&join(prefix, "ema"), out);
        out.push(join(prefix, "ema_updates"));
    }

    fn statics(&self, state: &mut dyn Hasher) {
        self.average.statics(state);
    }
}

impl Ema {
    /// An average starting at the current values of `params`.
    pub fn init<P: Tree>(&self, params: &P) -> OptimResult<EmaState<P>> {
        require((0.0..1.0).contains(&self.decay), "decay", self.decay)?;
        let average = tree::map(params, |w| -> OptimResult<Tensor> {
            Ok(w.to_dtype(DType::F32)?.copy()?)
        })?;
        Ok(EmaState {
            average,
            updates: zero_step()?,
        })
    }

    /// Fold the current values of `params` in. The decay is capped at `(1 + n) / (10 + n)`
    /// after `n` updates so the average follows quickly at first. Composed of tensor ops.
    pub fn update<P: Tree>(&self, state: &mut EmaState<P>, params: &P) -> OptimResult<()> {
        let n = &state.updates;
        let decay = n
            .add_scalar(1.0)?
            .div(&n.add_scalar(10.0)?)?
            .minimum_scalar(self.decay)?;
        fold(state, params, &decay)
    }
}

/// Equal-weight average of the parameter values folded in, as stochastic weight averaging
/// keeps it, in the state of [`Ema`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Swa;

impl Swa {
    /// An average of nothing yet; the values of `params` only give its shape.
    pub fn init<P: Tree>(&self, params: &P) -> OptimResult<EmaState<P>> {
        Ema { decay: 0.0 }.init(params)
    }

    /// Fold the current values of `params` in with weight `1 / (n + 1)` after `n` updates.
    pub fn update<P: Tree>(&self, state: &mut EmaState<P>, params: &P) -> OptimResult<()> {
        let n = &state.updates;
        let decay = n.div(&n.add_scalar(1.0)?)?;
        fold(state, params, &decay)
    }
}

/// `average * decay + params * (1 - decay)`, counting the update.
fn fold<P: Tree>(state: &mut EmaState<P>, params: &P, decay: &Tensor) -> OptimResult<()> {
    let average = tree::zip_map(&state.average, params, |avg, w| -> OptimResult<Tensor> {
        let d = scalar_on(decay, &avg.device())?;
        let keep = d.mul_scalar(-1.0)?.add_scalar(1.0)?;
        Ok(avg.mul(&d)?.add(&w.to_dtype(DType::F32)?.mul(&keep)?)?)
    })?;
    state.average = average;
    state.updates = state.updates.add_scalar(1.0)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    fn vector(values: &[f32]) -> Tensor {
        Tensor::from_slice(values, &[values.len()], &Device::cpu()).unwrap()
    }

    #[test]
    fn swa_is_the_plain_mean_of_updates() {
        let mut state = Swa.init(&vector(&[9.0])).unwrap();
        for v in [1.0, 2.0, 6.0] {
            Swa.update(&mut state, &vector(&[v])).unwrap();
        }
        assert!((state.average.to_vec::<f32>().unwrap()[0] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn average_follows_the_recurrence() {
        let ema = Ema { decay: 0.9 };
        let mut state = ema.init(&vector(&[1.0, 2.0])).unwrap();
        ema.update(&mut state, &vector(&[3.0, 0.0])).unwrap();
        ema.update(&mut state, &vector(&[5.0, 1.0])).unwrap();
        let (d1, d2) = (0.1, 2.0 / 11.0);
        let first = [1.0 * d1 + 3.0 * (1.0 - d1), 2.0 * d1];
        let want = [first[0] * d2 + 5.0 * (1.0 - d2), first[1] * d2 + (1.0 - d2)];
        let got = state.average.to_vec::<f32>().unwrap();
        for (a, b) in got.iter().zip(want) {
            assert!((f64::from(*a) - b).abs() < 1e-6, "{got:?} {want:?}");
        }
        let saved = tree::named_leaves(&state);
        assert_eq!(saved.keys().collect::<Vec<_>>(), ["ema", "ema_updates"]);
        assert_eq!(saved["ema_updates"].to_vec::<f32>().unwrap(), [2.0]);
        assert!(Ema { decay: 1.0 }.init(&vector(&[0.0])).is_err());
    }
}
