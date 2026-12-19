use std::ops::{AddAssign, Div};

use numina::NuminaError;

use super::error::{TensorError, TensorResult};

/// Geometry of an NCHW window sweep: input extents, output extents and the window.
#[derive(Debug, Clone, Copy)]
pub(super) struct Geom {
    pub n: usize,
    pub c: usize,
    pub size: [usize; 2],
    pub out: [usize; 2],
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub pad: [usize; 2],
    pub dilation: [usize; 2],
    /// Whether averaging windows count their padding in the divisor.
    pub count_pad: bool,
}

fn extent(
    size: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    ceil: bool,
) -> Option<usize> {
    let span = dilation
        .checked_mul(kernel.checked_sub(1)?)?
        .checked_add(1)?;
    let padded = size.checked_add(pad.checked_mul(2)?)?;
    let room = padded.checked_sub(span)?;
    let steps = if ceil {
        room.div_ceil(stride)
    } else {
        room / stride
    };
    let out = steps + 1;
    if ceil && (out - 1) * stride >= size + pad {
        Some(out - 1)
    } else {
        Some(out)
    }
}

/// Floating element a host window loop computes in.
pub(super) trait Real:
    Copy + Default + PartialOrd + AddAssign + Div<Output = Self> + numina::Element
{
    const LOWEST: Self;
    fn from_count(count: usize) -> Self;
}

impl Real for f32 {
    const LOWEST: f32 = f32::NEG_INFINITY;
    fn from_count(count: usize) -> f32 {
        count as f32
    }
}

impl Real for f64 {
    const LOWEST: f64 = f64::NEG_INFINITY;
    fn from_count(count: usize) -> f64 {
        count as f64
    }
}

/// Dtype to compute a host tensor in when its own has no host loops: `f32` for the
/// narrower floats, an error for everything that is not a float.
pub(super) fn host_compute(
    op: &'static str,
    t: &super::dense::Tensor,
) -> TensorResult<Option<numina::DType>> {
    use numina::DType;
    #[cfg(feature = "gpu")]
    if t.on_gpu() {
        return Ok(None);
    }
    match t.dtype() {
        DType::F32 | DType::F64 => Ok(None),
        _ if t.is_float() => Ok(Some(DType::F32)),
        dtype => Err(TensorError::UnsupportedOnDevice { op, dtype }),
    }
}

impl Geom {
    pub(super) fn new(
        op: &'static str,
        input: &[usize],
        kernel: [usize; 2],
        stride: [usize; 2],
        pad: [usize; 2],
        dilation: [usize; 2],
    ) -> TensorResult<Geom> {
        Geom::build(op, input, kernel, stride, pad, dilation, false)
    }

    /// Like [`Geom::new`], rounding the output extent up when `ceil` and dropping a last
    /// window that would start in the right padding.
    pub(super) fn build(
        op: &'static str,
        input: &[usize],
        kernel: [usize; 2],
        stride: [usize; 2],
        pad: [usize; 2],
        dilation: [usize; 2],
        ceil: bool,
    ) -> TensorResult<Geom> {
        if input.len() != 4 {
            return Err(NuminaError::RankMismatch {
                expected: 4,
                got: input.len(),
            }
            .into());
        }
        let invalid = || TensorError::InvalidWindow {
            op,
            input: input.to_vec(),
            kernel: kernel.to_vec(),
        };
        let mut out = [0; 2];
        for d in 0..2 {
            if kernel[d] == 0 || stride[d] == 0 || dilation[d] == 0 {
                return Err(invalid());
            }
            out[d] = extent(
                input[2 + d],
                kernel[d],
                stride[d],
                pad[d],
                dilation[d],
                ceil,
            )
            .ok_or_else(invalid)?;
        }
        Ok(Geom {
            n: input[0],
            c: input[1],
            size: [input[2], input[3]],
            out,
            kernel,
            stride,
            pad,
            dilation,
            count_pad: true,
        })
    }

    pub(super) fn taps(&self) -> usize {
        self.kernel[0] * self.kernel[1]
    }

    pub(super) fn positions(&self) -> usize {
        self.out[0] * self.out[1]
    }

    pub(super) fn input_dims(&self) -> [usize; 4] {
        [self.n, self.c, self.size[0], self.size[1]]
    }

    /// Input row or column that tap `k` of output `o` reads along axis `d`, if inside.
    pub(super) fn source(&self, d: usize, o: usize, k: usize) -> Option<usize> {
        let at = (o * self.stride[d] + k * self.dilation[d]).checked_sub(self.pad[d])?;
        (at < self.size[d]).then_some(at)
    }

    /// Columns `lo..hi` of output axis `d` whose tap `k` reads inside the input.
    fn valid(&self, d: usize, k: usize) -> (usize, usize) {
        let lead = self.pad[d].saturating_sub(k * self.dilation[d]);
        let lo = lead.div_ceil(self.stride[d]);
        let reach = self.size[d] + self.pad[d];
        let hi = match reach.checked_sub(k * self.dilation[d]) {
            Some(r) if r > 0 => ((r - 1) / self.stride[d] + 1).min(self.out[d]),
            _ => 0,
        };
        (lo, hi.max(lo))
    }

    /// Row-major `[c * taps, n * positions]` unfolding of `[n, c, h, w]` values, with the
    /// columns of every image side by side so one product covers the batch.
    pub(super) fn im2col<T: Copy + Default>(&self, x: &[T]) -> Vec<T> {
        let (h, w) = (self.size[0], self.size[1]);
        let positions = self.positions();
        let width = self.n * positions;
        let mut cols = vec![T::default(); self.c * self.taps() * width];
        for ch in 0..self.c {
            for ky in 0..self.kernel[0] {
                for kx in 0..self.kernel[1] {
                    let row = (ch * self.taps() + ky * self.kernel[1] + kx) * width;
                    let (y0, y1) = self.valid(0, ky);
                    let (x0, x1) = self.valid(1, kx);
                    for b in 0..self.n {
                        let plane = (b * self.c + ch) * h * w;
                        for oy in y0..y1 {
                            let Some(iy) = self.source(0, oy, ky) else {
                                continue;
                            };
                            let dst = row + b * positions + oy * self.out[1];
                            let src = plane + iy * w;
                            for ox in x0..x1 {
                                let ix = ox * self.stride[1] + kx * self.dilation[1] - self.pad[1];
                                cols[dst + ox] = x[src + ix];
                            }
                        }
                    }
                }
            }
        }
        cols
    }

    /// Adjoint of [`Geom::im2col`]: sums every tap back onto its input pixel.
    pub(super) fn col2im<T: Copy + Default + AddAssign>(&self, cols: &[T]) -> Vec<T> {
        let (h, w) = (self.size[0], self.size[1]);
        let positions = self.positions();
        let width = self.n * positions;
        let mut x = vec![T::default(); self.n * self.c * h * w];
        for ch in 0..self.c {
            for ky in 0..self.kernel[0] {
                for kx in 0..self.kernel[1] {
                    let row = (ch * self.taps() + ky * self.kernel[1] + kx) * width;
                    let (y0, y1) = self.valid(0, ky);
                    let (x0, x1) = self.valid(1, kx);
                    for b in 0..self.n {
                        let plane = (b * self.c + ch) * h * w;
                        for oy in y0..y1 {
                            let Some(iy) = self.source(0, oy, ky) else {
                                continue;
                            };
                            let src = row + b * positions + oy * self.out[1];
                            let dst = plane + iy * w;
                            for ox in x0..x1 {
                                let ix = ox * self.stride[1] + kx * self.dilation[1] - self.pad[1];
                                x[dst + ix] += cols[src + ox];
                            }
                        }
                    }
                }
            }
        }
        x
    }
}
