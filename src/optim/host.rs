use std::mem::take;
use std::thread;

use numina::{BFloat16, DType, Float, Float16, NuminaError};

use super::state::on_host;
use crate::tensor::{Tensor, TensorResult};

/// Elements per piece a big leaf is split into across threads.
const PIECE: usize = 1 << 16;

/// The element-wise arithmetic of one leaf's host step.
pub(super) trait Kernel: Copy + Send {
    /// Step `w` from `g` and the `f32` `slots` of the leaf, all of one length.
    fn run<W: Float, G: Float>(&self, w: &mut [W], g: &[G], slots: &mut [&mut [f32]]);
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
fn host_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
}

/// True when [`step_leaves`] can update `w` in place from `grad` and the `f32` `slots`
/// once nothing else holds their storage: dense host tensors of matching shape.
pub(super) fn host_fusable<'a>(
    w: &Tensor,
    grad: &Tensor,
    slots: impl IntoIterator<Item = &'a Tensor>,
) -> bool {
    w.host_in_place()
        && host_float(w.dtype())
        && host_float(grad.dtype())
        && on_host(grad)
        && grad.is_contiguous()
        && grad.dims() == w.dims()
        && slots
            .into_iter()
            .all(|t| t.host_in_place() && t.dtype() == DType::F32 && t.dims() == w.dims())
}

/// One leaf of a host step: the weight, its gradient, its `f32` state and its arithmetic.
pub(super) struct HostLeaf<'a, K> {
    pub weight: &'a mut Tensor,
    pub grad: &'a Tensor,
    pub slots: Vec<&'a mut Tensor>,
    pub kernel: K,
}

struct Piece<'a, K> {
    w: Weight<'a>,
    g: Grad<'a>,
    slots: Vec<&'a mut [f32]>,
    kernel: K,
}

impl<K: Kernel> Piece<'_, K> {
    fn run(&mut self) {
        let (k, s) = (&self.kernel, &mut self.slots[..]);
        match (&mut self.w, &self.g) {
            (Weight::F32(w), Grad::F32(g)) => k.run(w, g, s),
            (Weight::F32(w), Grad::BF16(g)) => k.run(w, g, s),
            (Weight::F32(w), Grad::F16(g)) => k.run(w, g, s),
            (Weight::BF16(w), Grad::F32(g)) => k.run(w, g, s),
            (Weight::BF16(w), Grad::BF16(g)) => k.run(w, g, s),
            (Weight::BF16(w), Grad::F16(g)) => k.run(w, g, s),
            (Weight::F16(w), Grad::F32(g)) => k.run(w, g, s),
            (Weight::F16(w), Grad::BF16(g)) => k.run(w, g, s),
            (Weight::F16(w), Grad::F16(g)) => k.run(w, g, s),
        }
    }
}

/// Step every leaf in place on the host, the pieces of big leaves spread over threads.
/// Each element is computed alone, so the result does not depend on the thread count.
pub(super) fn step_leaves<K: Kernel>(leaves: Vec<HostLeaf<'_, K>>) -> TensorResult<()> {
    let mut pieces = Vec::new();
    let mut total = 0;
    for leaf in leaves {
        let mut w = Weight::of(leaf.weight)?;
        let mut g = Grad::of(leaf.grad)?;
        let mut slots = leaf
            .slots
            .into_iter()
            .map(|t| t.host_slice_mut::<f32>())
            .collect::<TensorResult<Vec<_>>>()?;
        let n = w.len();
        let lens: Vec<usize> = [g.len()]
            .into_iter()
            .chain(slots.iter().map(|s| s.len()))
            .collect();
        if lens.iter().any(|&len| len != n) {
            return Err(NuminaError::ShapeMismatch {
                expected: vec![n],
                got: lens,
            }
            .into());
        }
        total += n;
        while w.len() > 0 {
            let at = w.len().min(PIECE);
            let (w_head, w_tail) = w.split(at);
            let (g_head, g_tail) = g.split(at);
            let (s_head, s_tail) = slots.iter_mut().map(|s| take(s).split_at_mut(at)).unzip();
            pieces.push(Piece {
                w: w_head,
                g: g_head,
                slots: s_head,
                kernel: leaf.kernel,
            });
            (w, g, slots) = (w_tail, g_tail, s_tail);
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
