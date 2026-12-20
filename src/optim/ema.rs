use std::collections::BTreeMap;

use numina::DType;

use super::error::{OptimError, OptimResult, require};
use super::state::{check_names, reject_unknown, step_tensor, take_buffer, take_step};
use crate::autodiff::Var;
use crate::tensor::Tensor;

const AVERAGE: &str = "ema";
const UPDATES: &str = "ema_updates";

/// Exponential moving average of parameter values, kept in `f32` on each parameter's
/// device. [`apply`](Ema::apply) swaps the averages into the parameters for evaluation and
/// [`restore`](Ema::restore) puts the live values back.
#[derive(Debug)]
pub struct Ema {
    params: Vec<Var>,
    shadow: Vec<Tensor>,
    decay: f64,
    updates: i32,
    backup: Option<Vec<Tensor>>,
}

impl Ema {
    /// Average starting at the current values. `decay` must lie in `[0, 1)`.
    pub fn new(params: Vec<Var>, decay: f64) -> OptimResult<Ema> {
        require((0.0..1.0).contains(&decay), "decay", decay)?;
        let shadow = params
            .iter()
            .map(|param| Ok(param.value().to_dtype(DType::F32)?.copy()?))
            .collect::<OptimResult<Vec<Tensor>>>()?;
        Ok(Ema {
            params,
            shadow,
            decay,
            updates: 0,
            backup: None,
        })
    }

    /// Number of [`update`](Ema::update) calls so far.
    pub fn updates(&self) -> i32 {
        self.updates
    }

    /// Fold the current parameter values in. The decay is capped at `(1 + n) / (10 + n)`
    /// after `n` updates so the average follows quickly at first.
    pub fn update(&mut self) -> OptimResult<()> {
        let n = f64::from(self.updates);
        let decay = self.decay.min((1.0 + n) / (10.0 + n));
        let mut next = Vec::with_capacity(self.shadow.len());
        for (param, shadow) in self.params.iter().zip(&self.shadow) {
            let live = param.value().to_dtype(DType::F32)?;
            next.push(
                shadow
                    .mul_scalar(decay)?
                    .add(&live.mul_scalar(1.0 - decay)?)?,
            );
        }
        self.shadow = next;
        self.updates += 1;
        Ok(())
    }

    /// Put the averages into the parameters, remembering the live values.
    pub fn apply(&mut self) -> OptimResult<()> {
        if self.backup.is_some() {
            return Err(OptimError::EmaApplied);
        }
        let live: Vec<Tensor> = self.params.iter().map(Var::value).collect();
        for ((param, shadow), value) in self.params.iter().zip(&self.shadow).zip(&live) {
            param.set_value(shadow.to_dtype(value.dtype())?)?;
        }
        self.backup = Some(live);
        Ok(())
    }

    /// Put back the values [`apply`](Ema::apply) replaced.
    pub fn restore(&mut self) -> OptimResult<()> {
        let live = self.backup.take().ok_or(OptimError::EmaNotApplied)?;
        for (param, value) in self.params.iter().zip(live) {
            param.set_value(value)?;
        }
        Ok(())
    }

    /// Averages as `ema.<name>` and the update count as `ema_updates`; `names` pair with
    /// the parameters the average was built from.
    pub fn state_dict(&self, names: &[String]) -> OptimResult<BTreeMap<String, Tensor>> {
        check_names(&self.params, names)?;
        let mut out = BTreeMap::new();
        for (name, shadow) in names.iter().zip(&self.shadow) {
            out.insert(format!("{AVERAGE}.{name}"), shadow.copy()?);
        }
        out.insert(UPDATES.to_owned(), step_tensor(self.updates)?);
        Ok(out)
    }

    /// Replace the averages from a [`state_dict`](Ema::state_dict); untouched on error.
    pub fn load_state_dict(
        &mut self,
        names: &[String],
        state: &BTreeMap<String, Tensor>,
    ) -> OptimResult<()> {
        check_names(&self.params, names)?;
        let mut known = vec![UPDATES.to_owned()];
        let mut next = Vec::with_capacity(names.len());
        for (name, param) in names.iter().zip(&self.params) {
            let key = format!("{AVERAGE}.{name}");
            next.push(take_buffer(state, &key, param)?);
            known.push(key);
        }
        let updates = take_step(state, UPDATES)?;
        reject_unknown(state, &known)?;
        self.shadow = next;
        self.updates = updates;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    fn param(values: &[f32]) -> Var {
        let w = Tensor::from_slice(values, &[values.len()], &Device::cpu()).unwrap();
        Var::parameter(w)
    }

    fn read(var: &Var) -> Vec<f32> {
        var.value().to_vec().unwrap()
    }

    #[test]
    fn average_follows_the_recurrence_and_swaps_in_and_out() {
        let w = param(&[1.0, 2.0]);
        let mut ema = Ema::new(vec![w.clone()], 0.9).unwrap();
        w.set_value(Tensor::from_slice(&[3.0f32, 0.0], &[2], &Device::cpu()).unwrap())
            .unwrap();
        ema.update().unwrap();
        let d = 0.1;
        let want = [1.0 * d + 3.0 * (1.0 - d), 2.0 * d];
        ema.apply().unwrap();
        for (a, b) in read(&w).iter().zip(want) {
            assert!((f64::from(*a) - b).abs() < 1e-6);
        }
        assert!(matches!(ema.apply(), Err(OptimError::EmaApplied)));
        ema.restore().unwrap();
        assert_eq!(read(&w), [3.0, 0.0]);
        assert!(matches!(ema.restore(), Err(OptimError::EmaNotApplied)));

        let names = vec!["w".to_owned()];
        let state = ema.state_dict(&names).unwrap();
        let other = param(&[0.0, 0.0]);
        let mut resumed = Ema::new(vec![other.clone()], 0.9).unwrap();
        resumed.load_state_dict(&names, &state).unwrap();
        assert_eq!(resumed.updates(), 1);
        resumed.apply().unwrap();
        for (a, b) in read(&other).iter().zip(want) {
            assert!((f64::from(*a) - b).abs() < 1e-6);
        }
        let mut stray = state;
        stray.insert(
            "ema.x".to_owned(),
            Tensor::zeros(&[2], DType::F32, &Device::cpu()).unwrap(),
        );
        assert!(resumed.load_state_dict(&names, &stray).is_err());
        assert!(Ema::new(Vec::new(), 1.0).is_err());
    }
}
