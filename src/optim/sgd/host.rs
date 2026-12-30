use numina::Float;

use crate::optim::host::Kernel;

/// Constants of one leaf's host SGD step, in the `f32` the composed ops round them to.
#[derive(Debug, Clone, Copy)]
pub(super) struct SgdStep {
    pub lr: f32,
    /// The weight times this is added to the gradient.
    pub l2: Option<f32>,
    pub momentum: Option<f32>,
    pub nesterov: bool,
}

impl Kernel for SgdStep {
    fn run<W: Float, G: Float>(&self, w: &mut [W], g: &[G], slots: &mut [&mut [f32]]) {
        let decayed = |x: f32, g: G| match self.l2 {
            Some(l2) => g.to_f32() + x * l2,
            None => g.to_f32(),
        };
        match (self.momentum, slots.first_mut()) {
            (Some(m), Some(buf)) => {
                for i in 0..w.len() {
                    let x = w[i].to_f32();
                    let grad = decayed(x, g[i]);
                    let next = buf[i] * m + grad;
                    buf[i] = next;
                    let step = if self.nesterov { grad + next * m } else { next };
                    w[i] = W::from_f32(x - step * self.lr);
                }
            }
            _ => {
                for (w, &g) in w.iter_mut().zip(g) {
                    let x = w.to_f32();
                    *w = W::from_f32(x - decayed(x, g) * self.lr);
                }
            }
        }
    }
}
