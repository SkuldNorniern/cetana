use std::mem::take;
use std::thread;

use numina::{BFloat16, DType, Float, Float16, NuminaError};

use crate::tensor::{Tensor, TensorResult};

/// Elements per piece a big leaf is split into across threads.
const PIECE: usize = 1 << 16;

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

enum Weight<'a> {
    F32(&'a mut [f32]),
    BF16(&'a mut [BFloat16]),
    F16(&'a mut [Float16]),
}

enum Grad<'a> {
    F32(&'a [f32]),
    BF16(&'a [BFloat16]),
    F16(&'a [Float16]),
}

impl<'a> Weight<'a> {
    fn of(t: &'a mut Tensor) -> TensorResult<Weight<'a>> {
        Ok(match t.dtype() {
            DType::BF16 => Weight::BF16(t.host_slice_mut()?),
            DType::F16 => Weight::F16(t.host_slice_mut()?),
            _ => Weight::F32(t.host_slice_mut()?),
        })
    }

    fn len(&self) -> usize {
        match self {
            Weight::F32(w) => w.len(),
            Weight::BF16(w) => w.len(),
            Weight::F16(w) => w.len(),
        }
    }

    fn split(self, at: usize) -> (Weight<'a>, Weight<'a>) {
        match self {
            Weight::F32(w) => {
                let (a, b) = w.split_at_mut(at);
                (Weight::F32(a), Weight::F32(b))
            }
            Weight::BF16(w) => {
                let (a, b) = w.split_at_mut(at);
                (Weight::BF16(a), Weight::BF16(b))
            }
            Weight::F16(w) => {
                let (a, b) = w.split_at_mut(at);
                (Weight::F16(a), Weight::F16(b))
            }
        }
    }
}

impl<'a> Grad<'a> {
    fn of(t: &'a Tensor) -> TensorResult<Grad<'a>> {
        Ok(match t.dtype() {
            DType::BF16 => Grad::BF16(t.host_slice()?),
            DType::F16 => Grad::F16(t.host_slice()?),
            _ => Grad::F32(t.host_slice()?),
        })
    }

    fn len(&self) -> usize {
        match self {
            Grad::F32(g) => g.len(),
            Grad::BF16(g) => g.len(),
            Grad::F16(g) => g.len(),
        }
    }

    fn split(self, at: usize) -> (Grad<'a>, Grad<'a>) {
        match self {
            Grad::F32(g) => {
                let (a, b) = g.split_at(at);
                (Grad::F32(a), Grad::F32(b))
            }
            Grad::BF16(g) => {
                let (a, b) = g.split_at(at);
                (Grad::BF16(a), Grad::BF16(b))
            }
            Grad::F16(g) => {
                let (a, b) = g.split_at(at);
                (Grad::F16(a), Grad::F16(b))
            }
        }
    }
}

/// True for the dtypes [`step_leaves`] takes as weight or gradient.
pub(super) fn host_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
}

/// One leaf of a host step: the weight, its gradient, moments and `f32` master copy.
pub(super) struct HostLeaf<'a> {
    pub weight: &'a mut Tensor,
    pub grad: &'a Tensor,
    pub m: &'a mut Tensor,
    pub v: &'a mut Tensor,
    pub master: Option<&'a mut Tensor>,
    pub step: HostStep,
}

struct Piece<'a> {
    w: Weight<'a>,
    g: Grad<'a>,
    m: &'a mut [f32],
    v: &'a mut [f32],
    master: Option<&'a mut [f32]>,
    step: HostStep,
}

impl Piece<'_> {
    fn run(&mut self) {
        let master = self.master.as_deref_mut();
        let (m, v, s) = (&mut *self.m, &mut *self.v, &self.step);
        match (&mut self.w, &self.g) {
            (Weight::F32(w), Grad::F32(g)) => kernel(w, g, m, v, master, s),
            (Weight::F32(w), Grad::BF16(g)) => kernel(w, g, m, v, master, s),
            (Weight::F32(w), Grad::F16(g)) => kernel(w, g, m, v, master, s),
            (Weight::BF16(w), Grad::F32(g)) => kernel(w, g, m, v, master, s),
            (Weight::BF16(w), Grad::BF16(g)) => kernel(w, g, m, v, master, s),
            (Weight::BF16(w), Grad::F16(g)) => kernel(w, g, m, v, master, s),
            (Weight::F16(w), Grad::F32(g)) => kernel(w, g, m, v, master, s),
            (Weight::F16(w), Grad::BF16(g)) => kernel(w, g, m, v, master, s),
            (Weight::F16(w), Grad::F16(g)) => kernel(w, g, m, v, master, s),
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

/// Step every leaf in place on the host, the pieces of big leaves spread over threads.
/// Each element is computed alone, so the result does not depend on the thread count.
pub(super) fn step_leaves(leaves: Vec<HostLeaf<'_>>) -> TensorResult<()> {
    let mut pieces = Vec::new();
    let mut total = 0;
    for leaf in leaves {
        let mut w = Weight::of(leaf.weight)?;
        let mut g = Grad::of(leaf.grad)?;
        let mut m = leaf.m.host_slice_mut::<f32>()?;
        let mut v = leaf.v.host_slice_mut::<f32>()?;
        let mut master = match leaf.master {
            Some(t) => Some(t.host_slice_mut::<f32>()?),
            None => None,
        };
        let n = w.len();
        let lens = [
            g.len(),
            m.len(),
            v.len(),
            master.as_ref().map_or(n, |x| x.len()),
        ];
        if lens.iter().any(|&len| len != n) {
            return Err(NuminaError::ShapeMismatch {
                expected: vec![n],
                got: lens.to_vec(),
            }
            .into());
        }
        total += n;
        while w.len() > 0 {
            let at = w.len().min(PIECE);
            let (w_head, w_tail) = w.split(at);
            let (g_head, g_tail) = g.split(at);
            let (m_head, m_tail) = take(&mut m).split_at_mut(at);
            let (v_head, v_tail) = take(&mut v).split_at_mut(at);
            let (x_head, x_tail) = match master.take() {
                Some(x) => {
                    let (a, b) = x.split_at_mut(at);
                    (Some(a), Some(b))
                }
                None => (None, None),
            };
            pieces.push(Piece {
                w: w_head,
                g: g_head,
                m: m_head,
                v: v_head,
                master: x_head,
                step: leaf.step,
            });
            (w, g, m, v, master) = (w_tail, g_tail, m_tail, v_tail, x_tail);
        }
    }
    let threads = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(total.div_ceil(PIECE))
        .max(1);
    if threads == 1 {
        pieces.iter_mut().for_each(Piece::run);
        return Ok(());
    }
    let per = pieces.len().div_ceil(threads);
    thread::scope(|scope| {
        for chunk in pieces.chunks_mut(per) {
            scope.spawn(move || chunk.iter_mut().for_each(Piece::run));
        }
    });
    Ok(())
}
