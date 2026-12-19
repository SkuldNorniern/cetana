use std::f64::consts::PI;

use super::Optimizer;

/// Learning rate as a function of the step index.
pub trait LrSchedule {
    /// Learning rate for `step`, counted from zero.
    fn lr(&self, step: usize) -> f64;

    /// Set the optimizer's learning rate for `step`.
    fn apply(&self, optimizer: &mut dyn Optimizer, step: usize) {
        optimizer.set_lr(self.lr(step));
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
    }
}
