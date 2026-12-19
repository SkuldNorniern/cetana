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
}

fn extent(size: usize, kernel: usize, stride: usize, pad: usize, dilation: usize) -> Option<usize> {
    let span = dilation
        .checked_mul(kernel.checked_sub(1)?)?
        .checked_add(1)?;
    let padded = size.checked_add(pad.checked_mul(2)?)?;
    Some(padded.checked_sub(span)? / stride + 1)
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
            out[d] = extent(input[2 + d], kernel[d], stride[d], pad[d], dilation[d])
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

    /// Row-major `[n, c * taps, positions]` unfolding of `[n, c, h, w]` values.
    pub(super) fn im2col(&self, x: &[f64]) -> Vec<f64> {
        let (h, w) = (self.size[0], self.size[1]);
        let positions = self.positions();
        let mut cols = vec![0.0; self.n * self.c * self.taps() * positions];
        let mut at = 0;
        for plane in 0..self.n * self.c {
            for ky in 0..self.kernel[0] {
                for kx in 0..self.kernel[1] {
                    for oy in 0..self.out[0] {
                        let row = self.source(0, oy, ky);
                        for ox in 0..self.out[1] {
                            if let (Some(iy), Some(ix)) = (row, self.source(1, ox, kx)) {
                                cols[at] = x[(plane * h + iy) * w + ix];
                            }
                            at += 1;
                        }
                    }
                }
            }
        }
        cols
    }

    /// Adjoint of [`Geom::im2col`]: sums every tap back onto its input pixel.
    pub(super) fn col2im(&self, cols: &[f64]) -> Vec<f64> {
        let (h, w) = (self.size[0], self.size[1]);
        let mut x = vec![0.0; self.n * self.c * h * w];
        let mut at = 0;
        for plane in 0..self.n * self.c {
            for ky in 0..self.kernel[0] {
                for kx in 0..self.kernel[1] {
                    for oy in 0..self.out[0] {
                        let row = self.source(0, oy, ky);
                        for ox in 0..self.out[1] {
                            if let (Some(iy), Some(ix)) = (row, self.source(1, ox, kx)) {
                                x[(plane * h + iy) * w + ix] += cols[at];
                            }
                            at += 1;
                        }
                    }
                }
            }
        }
        x
    }
}
