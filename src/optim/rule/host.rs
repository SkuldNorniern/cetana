use numina::Float;

use crate::optim::host::Kernel;

/// An element-wise [`UpdateRule`](super::UpdateRule) step that runs in place on host
/// memory, from [`UpdateRule::host_rule`](super::UpdateRule::host_rule).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HostRule(pub(crate) ElementRule);

/// The constants of a host step, in the `f32` the composed ops round them to. `l2` times
/// the weight is added to the gradient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ElementRule {
    /// Slots: the square average, then the gradient average when `centered`, then the
    /// momentum buffer when there is `momentum`.
    RmsProp {
        lr: f32,
        l2: Option<f32>,
        alpha: f32,
        rest: f32,
        eps: f32,
        centered: bool,
        momentum: Option<f32>,
    },
    /// Slot: the sum of squares.
    Adagrad {
        rate: f32,
        l2: Option<f32>,
        eps: f32,
    },
    /// Slot: the momentum. The weight is multiplied by `keep`.
    Lion {
        lr: f32,
        keep: f32,
        beta1: f32,
        rest1: f32,
        beta2: f32,
        rest2: f32,
    },
}

impl HostRule {
    pub(crate) fn name(&self) -> &'static str {
        match self.0 {
            ElementRule::RmsProp { .. } => "rmsprop",
            ElementRule::Adagrad { .. } => "adagrad",
            ElementRule::Lion { .. } => "lion",
        }
    }

    /// How many state slots the step reads, in the order the rule keeps them.
    pub(crate) fn slots(&self) -> usize {
        match self.0 {
            ElementRule::RmsProp {
                centered, momentum, ..
            } => 1 + usize::from(centered) + usize::from(momentum.is_some()),
            ElementRule::Adagrad { .. } | ElementRule::Lion { .. } => 1,
        }
    }
}

fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

fn decayed<G: Float>(g: G, x: f32, l2: Option<f32>) -> f32 {
    match l2 {
        Some(l2) => g.to_f32() + x * l2,
        None => g.to_f32(),
    }
}

impl Kernel for HostRule {
    fn run<W: Float, G: Float>(&self, w: &mut [W], g: &[G], slots: &mut [&mut [f32]]) {
        match (self.0, slots) {
            (
                ElementRule::RmsProp {
                    lr,
                    l2,
                    alpha,
                    rest,
                    eps,
                    centered,
                    momentum,
                },
                [square, more @ ..],
            ) => {
                let (mut mean, mut buf) = match (centered, momentum.is_some(), more) {
                    (true, true, [a, b]) => (Some(a), Some(b)),
                    (true, false, [a]) => (Some(a), None),
                    (false, true, [b]) => (None, Some(b)),
                    (false, false, []) => (None, None),
                    _ => return,
                };
                for i in 0..w.len() {
                    let x = w[i].to_f32();
                    let grad = decayed(g[i], x, l2);
                    let sq = square[i] * alpha + grad * grad * rest;
                    square[i] = sq;
                    let mut denom = sq;
                    if let Some(mean) = mean.as_deref_mut() {
                        let m = mean[i] * alpha + grad * rest;
                        mean[i] = m;
                        denom = sq - m * m;
                    }
                    let mut dir = grad / (denom.sqrt() + eps);
                    if let (Some(m), Some(buf)) = (momentum, buf.as_deref_mut()) {
                        dir += buf[i] * m;
                        buf[i] = dir;
                    }
                    w[i] = W::from_f32(x - dir * lr);
                }
            }
            (ElementRule::Adagrad { rate, l2, eps }, [sum]) => {
                for i in 0..w.len() {
                    let x = w[i].to_f32();
                    let grad = decayed(g[i], x, l2);
                    let s = sum[i] + grad * grad;
                    sum[i] = s;
                    w[i] = W::from_f32(x - grad / (s.sqrt() + eps) * rate);
                }
            }
            (
                ElementRule::Lion {
                    lr,
                    keep,
                    beta1,
                    rest1,
                    beta2,
                    rest2,
                },
                [m],
            ) => {
                for i in 0..w.len() {
                    let x = w[i].to_f32();
                    let grad = g[i].to_f32();
                    let dir = sign(m[i] * beta1 + grad * rest1);
                    w[i] = W::from_f32(x * keep - dir * lr);
                    m[i] = m[i] * beta2 + grad * rest2;
                }
            }
            _ => {}
        }
    }
}
