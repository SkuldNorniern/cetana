use std::thread::{available_parallelism, scope};

use numina::{
    Array, ArrayView, BFloat16, Complex32, Complex64, Complex128, DType, Element, Float8E4M3Fn,
    Float8E5M2, Float16, Layout, NdArray, Shape,
};

const TILE: usize = 32;
const THREAD_BYTES: usize = 4 << 20;
const MAX_THREADS: usize = 16;

/// Row-major copy of a host view, walking whole rows instead of single elements.
pub(super) fn contiguous_copy(view: &ArrayView<'_>) -> numina::Result<Array> {
    match view.dtype() {
        DType::F32 => copy_as::<f32>(view),
        DType::F64 => copy_as::<f64>(view),
        DType::F16 => copy_as::<Float16>(view),
        DType::BF16 => copy_as::<BFloat16>(view),
        DType::F8E4M3FN => copy_as::<Float8E4M3Fn>(view),
        DType::F8E5M2 => copy_as::<Float8E5M2>(view),
        DType::I8 => copy_as::<i8>(view),
        DType::I16 => copy_as::<i16>(view),
        DType::I32 => copy_as::<i32>(view),
        DType::I64 => copy_as::<i64>(view),
        DType::U8 => copy_as::<u8>(view),
        DType::U16 => copy_as::<u16>(view),
        DType::U32 => copy_as::<u32>(view),
        DType::U64 => copy_as::<u64>(view),
        DType::Bool => copy_as::<bool>(view),
        DType::Complex32 => copy_as::<Complex32>(view),
        DType::Complex64 => copy_as::<Complex64>(view),
        DType::Complex128 => copy_as::<Complex128>(view),
        _ => view.to_owned(),
    }
}

fn copy_as<T: Element>(view: &ArrayView<'_>) -> numina::Result<Array> {
    let layout = view.layout();
    let mut out = Array::zeros(T::DTYPE, layout.shape().clone())?;
    if layout.numel() == 0 {
        return Ok(out);
    }
    let bytes = view.host_bytes().unwrap_or_default();
    let len = bytes.len() / size_of::<T>();
    let whole = Layout::contiguous(Shape::new(vec![len])?)?;
    let src = ArrayView::new(T::DTYPE, whole, &bytes[..len * size_of::<T>()])?.as_slice::<T>()?;
    let walk = Walk::new(layout);
    let dst = out.as_mut_slice::<T>()?;
    let rows = dst.len() / walk.cols;
    let threads = if size_of_val(dst) < THREAD_BYTES {
        1
    } else {
        available_parallelism()
            .map_or(1, |n| n.get())
            .min(MAX_THREADS)
            .min(rows.div_ceil(TILE))
            .max(1)
    };
    if threads == 1 {
        walk.copy_rows(src, 0, dst);
        return Ok(out);
    }
    let per = rows.div_ceil(threads).next_multiple_of(TILE);
    let walk = &walk;
    scope(|scope| {
        for (part, chunk) in dst.chunks_mut(per * walk.cols).enumerate() {
            scope.spawn(move || walk.copy_rows(src, part * per, chunk));
        }
    });
    Ok(out)
}

struct Walk {
    outer: Vec<(usize, isize)>,
    cols: usize,
    step: isize,
    offset: isize,
}

impl Walk {
    fn new(layout: &Layout) -> Self {
        let mut axes: Vec<(usize, isize)> = Vec::new();
        for (&dim, &stride) in layout.shape().dims().iter().zip(layout.strides()) {
            if dim == 1 {
                continue;
            }
            match axes.last_mut() {
                Some(last) if last.1 == stride * dim as isize => *last = (last.0 * dim, stride),
                _ => axes.push((dim, stride)),
            }
        }
        let (cols, step) = axes.pop().unwrap_or((1, 1));
        Self {
            outer: axes,
            cols,
            step,
            offset: layout.offset() as isize,
        }
    }

    fn copy_rows<T: Copy>(&self, src: &[T], first: usize, dst: &mut [T]) {
        let mut index = vec![0; self.outer.len()];
        let mut base = self.offset;
        let mut rest = first;
        for (axis, &(dim, stride)) in self.outer.iter().enumerate().rev() {
            index[axis] = rest % dim;
            base += (rest % dim) as isize * stride;
            rest /= dim;
        }
        let mut next = || {
            let row = base;
            for (axis, &(dim, stride)) in self.outer.iter().enumerate().rev() {
                index[axis] += 1;
                base += stride;
                if index[axis] < dim {
                    break;
                }
                base -= stride * dim as isize;
                index[axis] = 0;
            }
            row as usize
        };
        let cols = self.cols;
        match self.step {
            1 => {
                for row in dst.chunks_exact_mut(cols) {
                    let at = next();
                    row.copy_from_slice(&src[at..at + cols]);
                }
            }
            0 => {
                for row in dst.chunks_exact_mut(cols) {
                    row.fill(src[next()]);
                }
            }
            step => {
                let mut bases = [0isize; TILE];
                for group in dst.chunks_mut(TILE * cols) {
                    let count = group.len() / cols;
                    for slot in &mut bases[..count] {
                        *slot = next() as isize;
                    }
                    for start in (0..cols).step_by(TILE) {
                        let end = (start + TILE).min(cols);
                        for (row, &at) in group.chunks_exact_mut(cols).zip(&bases[..count]) {
                            for (col, out) in row[start..end].iter_mut().enumerate() {
                                *out = src[(at + (start + col) as isize * step) as usize];
                            }
                        }
                    }
                }
            }
        }
    }
}
