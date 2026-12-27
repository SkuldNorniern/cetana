use std::f64::consts::PI;

use super::error::OptimResult;
use crate::tensor::Tensor;

/// Learning rate as a function of the step index.
pub trait LrSchedule {
    /// Learning rate for `step`, counted from zero.
    fn lr(&self, step: usize) -> f64;

    /// [`lr`](LrSchedule::lr) as the tensor [`Optimizer::update`](super::Optimizer::update)
    /// takes, from [`lr_tensor`](super::lr_tensor).
    fn lr_tensor(&self, step: usize) -> OptimResult<Tensor> {
        super::lr_tensor(self.lr(step))
    }
}

/// Fixed rate.
#[derive(Debug, Clone, Copy)]
pub struct Constant(pub f64);

impl LrSchedule for Constant {
    fn lr(&self, _step: usize) -> f64 {
        self.0
    }
}

/// Ramp to `base` over `warmup_steps` as `base * (step + 1) / warmup_steps`, then hold.
#[derive(Debug, Clone, Copy)]
pub struct LinearWarmup {
    pub base: f64,
    pub warmup_steps: usize,
}

impl LrSchedule for LinearWarmup {
    fn lr(&self, step: usize) -> f64 {
        warmup(self.base, self.warmup_steps, step).unwrap_or(self.base)
    }
}

/// Linear warmup, then cosine decay from `base` to `min` at `total_steps`; `min` after.
#[derive(Debug, Clone, Copy)]
pub struct Cosine {
    pub base: f64,
    pub min: f64,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl LrSchedule for Cosine {
    fn lr(&self, step: usize) -> f64 {
        if let Some(lr) = warmup(self.base, self.warmup_steps, step) {
            return lr;
        }
        let span = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let progress = ((step - self.warmup_steps) as f64 / span as f64).min(1.0);
        self.min + 0.5 * (self.base - self.min) * (1.0 + (PI * progress).cos())
    }
}

/// Multiply by `gamma` every `step_size` steps.
#[derive(Debug, Clone, Copy)]
pub struct StepDecay {
    pub base: f64,
    pub step_size: usize,
    pub gamma: f64,
}

impl LrSchedule for StepDecay {
    fn lr(&self, step: usize) -> f64 {
        let drops = step / self.step_size.max(1);
        self.base * self.gamma.powi(i32::try_from(drops).unwrap_or(i32::MAX))
    }
}

/// One-cycle policy: cosine rise from `max_lr / div_factor` to `max_lr` over the first
/// `pct_start` of `total_steps`, then cosine fall to `max_lr / (div_factor *
/// final_div_factor)`; the end value holds after.
#[derive(Debug, Clone, Copy)]
pub struct OneCycle {
    pub max_lr: f64,
    pub total_steps: usize,
    pub pct_start: f64,
    pub div_factor: f64,
    pub final_div_factor: f64,
}

impl OneCycle {
    /// Peak `max_lr` after 30% of `total_steps`, starting at `max_lr / 25` and ending at
    /// `max_lr / 25e4`.
    pub fn new(max_lr: f64, total_steps: usize) -> OneCycle {
        OneCycle {
            max_lr,
            total_steps,
            pct_start: 0.3,
            div_factor: 25.0,
            final_div_factor: 1e4,
        }
    }
}

fn cosine_between(start: f64, end: f64, progress: f64) -> f64 {
    end + (start - end) / 2.0 * ((PI * progress).cos() + 1.0)
}

impl LrSchedule for OneCycle {
    fn lr(&self, step: usize) -> f64 {
        let initial = self.max_lr / self.div_factor;
        let last = initial / self.final_div_factor;
        let peak = self.pct_start * self.total_steps as f64 - 1.0;
        let end = self.total_steps as f64 - 1.0;
        let step = (step as f64).min(end.max(0.0));
        if step <= peak {
            cosine_between(initial, self.max_lr, step / peak.max(f64::MIN_POSITIVE))
        } else {
            let span = (end - peak).max(f64::MIN_POSITIVE);
            cosine_between(self.max_lr, last, ((step - peak) / span).min(1.0))
        }
    }
}

/// Decay from `base` to `end` over `total_steps` as `(base - end) * (1 - step / total)^power
/// + end`; `end` after.
#[derive(Debug, Clone, Copy)]
pub struct Polynomial {
    pub base: f64,
    pub end: f64,
    pub total_steps: usize,
    pub power: f64,
}

impl LrSchedule for Polynomial {
    fn lr(&self, step: usize) -> f64 {
        let progress = (step as f64 / self.total_steps.max(1) as f64).min(1.0);
        (self.base - self.end) * (1.0 - progress).powf(self.power) + self.end
    }
}

/// Cosine decay from `base` to `min` over a first cycle of `first_cycle` steps, then
/// restarts at `base` with each cycle `cycle_growth` times as long as the one before.
#[derive(Debug, Clone, Copy)]
pub struct CosineWarmRestarts {
    pub base: f64,
    pub min: f64,
    pub first_cycle: usize,
    pub cycle_growth: usize,
}

impl LrSchedule for CosineWarmRestarts {
    fn lr(&self, step: usize) -> f64 {
        let mut length = self.first_cycle.max(1);
        let mut at = step;
        while at >= length {
            at -= length;
            let grown = length.saturating_mul(self.cycle_growth.max(1));
            if grown == length && self.cycle_growth <= 1 {
                at %= length;
                break;
            }
            length = grown;
        }
        cosine_between(self.base, self.min, at as f64 / length as f64)
    }
}

fn warmup(base: f64, warmup_steps: usize, step: usize) -> Option<f64> {
    (step < warmup_steps).then(|| base * (step + 1) as f64 / warmup_steps as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_match_closed_forms() {
        assert_eq!(Constant(0.1).lr(1000), 0.1);
        let warm = LinearWarmup {
            base: 1.0,
            warmup_steps: 4,
        };
        assert_eq!(
            [0, 1, 3, 4, 9].map(|s| warm.lr(s)),
            [0.25, 0.5, 1.0, 1.0, 1.0]
        );
        let step = StepDecay {
            base: 1.0,
            step_size: 10,
            gamma: 0.5,
        };
        assert_eq!([0, 9, 10, 25].map(|s| step.lr(s)), [1.0, 1.0, 0.5, 0.25]);
        let cosine = Cosine {
            base: 1.0,
            min: 0.1,
            warmup_steps: 2,
            total_steps: 12,
        };
        assert_eq!(cosine.lr(0), 0.5);
        assert!((cosine.lr(2) - 1.0).abs() < 1e-12);
        assert!((cosine.lr(7) - 0.55).abs() < 1e-12);
        assert!((cosine.lr(12) - 0.1).abs() < 1e-12);
        assert!((cosine.lr(100) - 0.1).abs() < 1e-12);

        let cycle = OneCycle::new(1.0, 10);
        assert!((cycle.lr(0) - 0.04).abs() < 1e-12);
        assert!((cycle.lr(2) - 1.0).abs() < 1e-12);
        assert!((cycle.lr(9) - 0.04 / 1e4).abs() < 1e-12);
        assert!((cycle.lr(500) - 0.04 / 1e4).abs() < 1e-12);
        let poly = Polynomial {
            base: 1.0,
            end: 0.2,
            total_steps: 10,
            power: 2.0,
        };
        assert!((poly.lr(5) - (0.8 * 0.25 + 0.2)).abs() < 1e-12);
        assert!((poly.lr(30) - 0.2).abs() < 1e-12);
        let restarts = CosineWarmRestarts {
            base: 1.0,
            min: 0.0,
            first_cycle: 4,
            cycle_growth: 2,
        };
        assert!((restarts.lr(0) - 1.0).abs() < 1e-12);
        assert!((restarts.lr(2) - 0.5).abs() < 1e-12);
        assert!((restarts.lr(4) - 1.0).abs() < 1e-12);
        assert!((restarts.lr(8) - 0.5).abs() < 1e-12);
        assert!((restarts.lr(12) - 1.0).abs() < 1e-12);
        let fixed = CosineWarmRestarts {
            cycle_growth: 1,
            ..restarts
        };
        assert!((fixed.lr(6) - 0.5).abs() < 1e-12);
    }
}
