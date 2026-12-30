use numina::Float;

use crate::optim::host::Kernel;

/// Constants of one leaf's host step, in the `f32` the composed ops round them to.
#[derive(Debug, Clone, Copy)]
pub(super) struct HostStep {
    pub lr: f32,
    pub beta1: f32,
    pub rest1: f32,
    pub beta2: f32,
    pub rest2: f32,
    pub eps: f32,
    pub bias1: f32,
    pub bias2: f32,
    pub decay: Decay,
    /// The clipping factor the gradient is multiplied by in its own dtype.
    pub scale: Option<f32>,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Decay {
    None,
    /// The weight is multiplied by this.
    Keep(f32),
    /// The weight times this is added to the gradient.
    L2(f32),
}

impl Kernel for HostStep {
    fn run<W: Float, G: Float>(&self, w: &mut [W], g: &[G], slots: &mut [&mut [f32]]) {
        if let [m, v, rest @ ..] = slots {
            kernel(w, g, m, v, rest.first_mut().map(|x| &mut **x), self);
        }
    }
}

fn kernel<W: Float, G: Float>(
    w: &mut [W],
    g: &[G],
    m: &mut [f32],
    v: &mut [f32],
    mut master: Option<&mut [f32]>,
    s: &HostStep,
) {
    let scale = s.scale.map(|k| G::from_f32(k).to_f32());
    for i in 0..w.len() {
        let start = match &master {
            Some(x) => x[i],
            None => w[i].to_f32(),
        };
        let mut grad = g[i].to_f32();
        if let Some(k) = scale {
            grad = G::from_f32(grad * k).to_f32();
        }
        let mut x = start;
        match s.decay {
            Decay::None => {}
            Decay::Keep(keep) => x *= keep,
            Decay::L2(l2) => grad += x * l2,
        }
        let mi = m[i] * s.beta1 + grad * s.rest1;
        let vi = v[i] * s.beta2 + grad * grad * s.rest2;
        let denom = (vi / s.bias2).sqrt() + s.eps;
        let next = x - mi / s.bias1 / denom * s.lr;
        m[i] = mi;
        v[i] = vi;
        if let Some(x) = master.as_deref_mut() {
            x[i] = next;
        }
        w[i] = W::from_f32(next);
    }
}
