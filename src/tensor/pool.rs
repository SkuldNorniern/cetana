use numina::{DType, NuminaError};

use super::composite::Composite;
use super::conv::expect_dims;
use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use super::window::{Geom, Real, host_compute};
use crate::device::Device;
use crate::trace::{Op, pair, record, record_many};

/// Window, stride, zero padding and rounding of a 2-D pooling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pool2dSpec {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    /// Gap between window taps; only max pooling accepts anything but `[1, 1]`.
    pub dilation: [usize; 2],
    /// Round the output extent up instead of down, as long as the last window starts
    /// inside the input or its left padding.
    pub ceil_mode: bool,
    /// Whether averaging divides by the window size including zero padding (`true`) or by
    /// the input elements it covers (`false`).
    pub count_include_pad: bool,
}

impl Pool2dSpec {
    /// Square window of `kernel` that moves by its own size without padding.
    pub fn new(kernel: usize) -> Pool2dSpec {
        Pool2dSpec {
            kernel: [kernel; 2],
            stride: [kernel; 2],
            padding: [0; 2],
            dilation: [1; 2],
            ceil_mode: false,
            count_include_pad: true,
        }
    }
}

/// Window, stride, zero padding and rounding of a 1-D pooling; the fields are those of
/// [`Pool2dSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pool1dSpec {
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
}

impl Pool1dSpec {
    /// Window of `kernel` that moves by its own size without padding.
    pub fn new(kernel: usize) -> Pool1dSpec {
        Pool1dSpec {
            kernel,
            stride: kernel,
            padding: 0,
            dilation: 1,
            ceil_mode: false,
            count_include_pad: true,
        }
    }

    /// The 2-D pooling of `[n, c, 1, l]` that does the same.
    pub(crate) fn planar(&self) -> Pool2dSpec {
        Pool2dSpec {
            kernel: [1, self.kernel],
            stride: [1, self.stride],
            padding: [0, self.padding],
            dilation: [1, self.dilation],
            ceil_mode: self.ceil_mode,
            count_include_pad: self.count_include_pad,
        }
    }
}

pub(crate) fn lift_line<T: Composite>(x: &T) -> Result<T, T::Error> {
    let &[n, c, l] = x.extents().as_slice() else {
        return Err(TensorError::from(NuminaError::RankMismatch {
            expected: 3,
            got: x.extents().len(),
        })
        .into());
    };
    x.contiguous()?.reshape(&[n, c, 1, l])
}

pub(crate) fn drop_line<T: Composite>(x: &T) -> Result<T, T::Error> {
    let dims = x.extents();
    x.contiguous()?.reshape(&[dims[0], dims[1], dims[3]])
}

/// The flat `h * w` position of the first maximum of each adaptive region of `x`.
fn adaptive_argmax(x: &Tensor, out: [usize; 2]) -> TensorResult<Tensor> {
    let geom = Geom::adaptive("adaptive_max_pool2d", x.dims(), out)?;
    let ([n, c], [h, w]) = ([geom.n, geom.c], geom.size);
    let region =
        |size: usize, out: usize, o: usize| (o * size / out, ((o + 1) * size).div_ceil(out));
    let regions: Vec<Vec<usize>> = (0..out[0])
        .flat_map(|oy| (0..out[1]).map(move |ox| (oy, ox)))
        .map(|(oy, ox)| {
            let ((y0, y1), (x0, x1)) = (region(h, out[0], oy), region(w, out[1], ox));
            (y0..y1)
                .flat_map(|iy| (x0..x1).map(move |ix| iy * w + ix))
                .collect()
        })
        .collect();
    let taps = regions.iter().map(Vec::len).max().unwrap_or(0);
    if taps == 0 || h * w > i32::MAX as usize {
        return Err(TensorError::InvalidWindow {
            op: "adaptive_max_pool2d",
            input: x.dims().to_vec(),
            kernel: out.to_vec(),
        });
    }
    // Shorter regions repeat their last element, which never comes before the maximum.
    let picks: Vec<i32> = regions
        .iter()
        .flat_map(|r| (0..taps).map(|k| r[k.min(r.len() - 1)] as i32))
        .collect();
    let positions = regions.len();
    let picks = Tensor::from_vec(picks, &[positions * taps], &Device::cpu())?.to(&x.device())?;
    let best = x
        .contiguous()?
        .reshape(&[n, c, h * w])?
        .index_select(2, &picks)?
        .reshape(&[n, c, positions, taps])?
        .sort(3, true)?
        .1
        .narrow(3, 0, 1)?
        .contiguous()?;
    picks
        .to_dtype(DType::F32)?
        .reshape(&[1, 1, positions, taps])?
        .broadcast_to(&[n, c, positions, taps])?
        .gather(3, &best)?
        .to_dtype(DType::I32)?
        .reshape(&[n, c, out[0], out[1]])
}

pub(crate) fn adaptive_max_pool2d<T: Composite>(
    x: &T,
    out: [usize; 2],
) -> Result<(T, Tensor), T::Error> {
    let indices = adaptive_argmax(&x.values(), out)?;
    let dims = x.extents();
    let (n, c, positions) = (dims[0], dims[1], out[0] * out[1]);
    let values = x
        .contiguous()?
        .reshape(&[n, c, dims[2] * dims[3]])?
        .gather(2, &indices.reshape(&[n, c, positions])?)?
        .reshape(&[n, c, out[0], out[1]])?;
    Ok((values, indices))
}

fn pool_geom(op: &'static str, input: &[usize], spec: &Pool2dSpec) -> TensorResult<Geom> {
    if (0..2).any(|d| spec.padding[d] > spec.kernel[d] / 2) {
        return Err(TensorError::InvalidWindow {
            op,
            input: input.to_vec(),
            kernel: spec.kernel.to_vec(),
        });
    }
    let mut geom = Geom::build(
        op,
        input,
        spec.kernel,
        spec.stride,
        spec.padding,
        spec.dilation,
        spec.ceil_mode,
    )?;
    geom.count_pad = spec.count_include_pad;
    Ok(geom)
}

fn avg_geom(op: &'static str, input: &[usize], spec: &Pool2dSpec) -> TensorResult<Geom> {
    if spec.dilation != [1, 1] {
        return Err(TensorError::InvalidWindow {
            op,
            input: input.to_vec(),
            kernel: spec.kernel.to_vec(),
        });
    }
    pool_geom(op, input, spec)
}

impl Geom {
    /// Output extents fixed to `out`, with every input pixel covered by some region.
    pub(super) fn adaptive(
        op: &'static str,
        input: &[usize],
        out: [usize; 2],
    ) -> TensorResult<Geom> {
        if input.len() != 4 {
            return Err(NuminaError::RankMismatch {
                expected: 4,
                got: input.len(),
            }
            .into());
        }
        if out[0] == 0 || out[1] == 0 {
            return Err(TensorError::InvalidWindow {
                op,
                input: input.to_vec(),
                kernel: out.to_vec(),
            });
        }
        Ok(Geom {
            n: input[0],
            c: input[1],
            size: [input[2], input[3]],
            out,
            kernel: [1, 1],
            stride: [1, 1],
            pad: [0, 0],
            dilation: [1, 1],
            count_pad: true,
        })
    }

    pub(super) fn output_dims(&self) -> [usize; 4] {
        [self.n, self.c, self.out[0], self.out[1]]
    }

    /// Maxima over each window and the flat in-plane index of each; the first maximum
    /// wins and padding never does.
    pub(super) fn max_pool<T: Real>(&self, x: &[T]) -> (Vec<T>, Vec<i32>) {
        let (h, w) = (self.size[0], self.size[1]);
        let mut values = Vec::with_capacity(self.n * self.c * self.positions());
        let mut args = Vec::with_capacity(values.capacity());
        for plane in 0..self.n * self.c {
            for oy in 0..self.out[0] {
                for ox in 0..self.out[1] {
                    let (mut best, mut arg) = (T::LOWEST, 0);
                    for ky in 0..self.kernel[0] {
                        let Some(iy) = self.source(0, oy, ky) else {
                            continue;
                        };
                        for kx in 0..self.kernel[1] {
                            let Some(ix) = self.source(1, ox, kx) else {
                                continue;
                            };
                            let v = x[(plane * h + iy) * w + ix];
                            if v > best {
                                best = v;
                                arg = (iy * w + ix) as i32;
                            }
                        }
                    }
                    values.push(best);
                    args.push(arg);
                }
            }
        }
        (values, args)
    }

    pub(super) fn max_pool_backward<T: Real>(&self, g: &[T], args: &[i32]) -> Vec<T> {
        let plane_in = self.size[0] * self.size[1];
        let mut x = vec![T::default(); self.n * self.c * plane_in];
        for (o, (&g, &arg)) in g.iter().zip(args).enumerate() {
            let plane = o / self.positions();
            x[plane * plane_in + arg as usize] += g;
        }
        x
    }

    /// Window length along axis `d` at output `o`: the input elements it covers, plus the
    /// padding it reaches when `count_pad`.
    fn span(&self, d: usize, o: usize) -> usize {
        let start = (o * self.stride[d]) as isize - self.pad[d] as isize;
        let end = (start + self.kernel[d] as isize).min((self.size[d] + self.pad[d]) as isize);
        if self.count_pad {
            (end - start) as usize
        } else {
            (end.min(self.size[d] as isize) - start.max(0)) as usize
        }
    }

    fn divisor(&self, oy: usize, ox: usize) -> usize {
        self.span(0, oy) * self.span(1, ox)
    }

    /// Mean over each window; the divisor follows `count_pad`.
    pub(super) fn avg_pool<T: Real>(&self, x: &[T]) -> Vec<T> {
        let (h, w) = (self.size[0], self.size[1]);
        let mut out = Vec::with_capacity(self.n * self.c * self.positions());
        for plane in 0..self.n * self.c {
            for oy in 0..self.out[0] {
                for ox in 0..self.out[1] {
                    let mut sum = T::default();
                    for ky in 0..self.kernel[0] {
                        let Some(iy) = self.source(0, oy, ky) else {
                            continue;
                        };
                        for kx in 0..self.kernel[1] {
                            if let Some(ix) = self.source(1, ox, kx) {
                                sum += x[(plane * h + iy) * w + ix];
                            }
                        }
                    }
                    out.push(sum / T::from_count(self.divisor(oy, ox)));
                }
            }
        }
        out
    }

    pub(super) fn avg_pool_backward<T: Real>(&self, g: &[T]) -> Vec<T> {
        let (h, w) = (self.size[0], self.size[1]);
        let mut x = vec![T::default(); self.n * self.c * h * w];
        let mut o = 0;
        for plane in 0..self.n * self.c {
            for oy in 0..self.out[0] {
                for ox in 0..self.out[1] {
                    let share = g[o] / T::from_count(self.divisor(oy, ox));
                    o += 1;
                    for ky in 0..self.kernel[0] {
                        let Some(iy) = self.source(0, oy, ky) else {
                            continue;
                        };
                        for kx in 0..self.kernel[1] {
                            if let Some(ix) = self.source(1, ox, kx) {
                                x[(plane * h + iy) * w + ix] += share;
                            }
                        }
                    }
                }
            }
        }
        x
    }

    /// Rows or columns `start..end` along axis `d` that region `o` averages.
    fn region(&self, d: usize, o: usize) -> (usize, usize) {
        let (size, out) = (self.size[d], self.out[d]);
        (o * size / out, ((o + 1) * size).div_ceil(out))
    }

    pub(super) fn adaptive_pool<T: Real>(&self, x: &[T]) -> Vec<T> {
        let (h, w) = (self.size[0], self.size[1]);
        let mut out = Vec::with_capacity(self.n * self.c * self.positions());
        for plane in 0..self.n * self.c {
            for oy in 0..self.out[0] {
                let (y0, y1) = self.region(0, oy);
                for ox in 0..self.out[1] {
                    let (x0, x1) = self.region(1, ox);
                    let mut sum = T::default();
                    for iy in y0..y1 {
                        for ix in x0..x1 {
                            sum += x[(plane * h + iy) * w + ix];
                        }
                    }
                    out.push(sum / T::from_count((y1 - y0) * (x1 - x0)));
                }
            }
        }
        out
    }

    pub(super) fn adaptive_pool_backward<T: Real>(&self, g: &[T]) -> Vec<T> {
        let (h, w) = (self.size[0], self.size[1]);
        let mut x = vec![T::default(); self.n * self.c * h * w];
        let mut o = 0;
        for plane in 0..self.n * self.c {
            for oy in 0..self.out[0] {
                let (y0, y1) = self.region(0, oy);
                for ox in 0..self.out[1] {
                    let (x0, x1) = self.region(1, ox);
                    let share = g[o] / T::from_count((y1 - y0) * (x1 - x0));
                    o += 1;
                    for iy in y0..y1 {
                        for ix in x0..x1 {
                            x[(plane * h + iy) * w + ix] += share;
                        }
                    }
                }
            }
        }
        x
    }
}

fn host_map<T: Real>(
    x: &Tensor,
    dims: &[usize],
    f: impl FnOnce(&[T]) -> Vec<T>,
) -> TensorResult<Tensor> {
    Tensor::from_vec(f(&x.to_vec::<T>()?), dims, &Device::cpu())
}

impl Tensor {
    /// Maxima over windows of `[n, c, l]`, and the position of each along `l` in an `I32`
    /// tensor.
    pub fn max_pool1d(&self, spec: &Pool1dSpec) -> TensorResult<(Tensor, Tensor)> {
        let (values, indices) = lift_line(self)?.max_pool2d(&spec.planar())?;
        Ok((drop_line(&values)?, drop_line(&indices)?))
    }

    /// Means over windows of `[n, c, l]`, as [`avg_pool2d`](Tensor::avg_pool2d).
    pub fn avg_pool1d(&self, spec: &Pool1dSpec) -> TensorResult<Tensor> {
        drop_line(&lift_line(self)?.avg_pool2d(&spec.planar())?)
    }

    /// Maximum of each of the `out[0] x out[1]` regions that partition each image, and its
    /// flat `h * w` position as `I32`; the first maximum wins.
    pub fn adaptive_max_pool2d(&self, out: [usize; 2]) -> TensorResult<(Tensor, Tensor)> {
        adaptive_max_pool2d(self, out)
    }

    /// Maxima over windows of `[n, c, h, w]`, and the flat `h * w` index of each in an
    /// `I32` tensor for the backward pass.
    pub fn max_pool2d(&self, spec: &Pool2dSpec) -> TensorResult<(Tensor, Tensor)> {
        let outs = record_many(
            || Op::MaxPool2d(*spec),
            &[self],
            || {
                let (a, b) = self.max_pool2d_run(spec)?;
                Ok(vec![a, b])
            },
        )?;
        pair(outs)
    }

    fn max_pool2d_run(&self, spec: &Pool2dSpec) -> TensorResult<(Tensor, Tensor)> {
        let geom = pool_geom("max_pool2d", self.dims(), spec)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::max_pool(self, &geom);
        }
        if let Some(wide) = host_compute("max_pool2d", self)? {
            let (values, indices) = self.to_dtype(wide)?.max_pool2d(spec)?;
            return Ok((values.to_dtype(self.dtype())?, indices));
        }
        let dims = geom.output_dims();
        let (values, args) = match self.dtype() {
            DType::F64 => {
                let (v, a) = geom.max_pool(&self.to_vec::<f64>()?);
                (Tensor::from_vec(v, &dims, &Device::cpu())?, a)
            }
            _ => {
                let (v, a) = geom.max_pool(&self.to_vec::<f32>()?);
                (Tensor::from_vec(v, &dims, &Device::cpu())?, a)
            }
        };
        Ok((values, Tensor::from_vec(args, &dims, &Device::cpu())?))
    }

    /// Gradient of [`max_pool2d`](Tensor::max_pool2d) for the output gradient `self`.
    pub(crate) fn max_pool2d_backward(
        &self,
        indices: &Tensor,
        input_dims: &[usize],
        spec: &Pool2dSpec,
    ) -> TensorResult<Tensor> {
        record(
            || Op::MaxPool2dBackward {
                input_dims: input_dims.to_vec(),
                spec: *spec,
            },
            &[self, indices],
            || self.max_pool2d_backward_run(indices, input_dims, spec),
        )
    }

    fn max_pool2d_backward_run(
        &self,
        indices: &Tensor,
        input_dims: &[usize],
        spec: &Pool2dSpec,
    ) -> TensorResult<Tensor> {
        self.same_device(indices)?;
        let geom = pool_geom("max_pool2d_backward", input_dims, spec)?;
        expect_dims(self, &geom.output_dims())?;
        expect_dims(indices, &geom.output_dims())?;
        if indices.dtype() != DType::I32 {
            return Err(TensorError::IndexDType {
                op: "max_pool2d_backward",
                dtype: indices.dtype(),
            });
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::max_pool_backward(self, indices, &geom);
        }
        if let Some(wide) = host_compute("max_pool2d_backward", self)? {
            let out = self
                .to_dtype(wide)?
                .max_pool2d_backward(indices, input_dims, spec)?;
            return out.to_dtype(self.dtype());
        }
        let args = indices.to_vec::<i32>()?;
        let dims = geom.input_dims();
        match self.dtype() {
            DType::F64 => host_map(self, &dims, |g: &[f64]| geom.max_pool_backward(g, &args)),
            _ => host_map(self, &dims, |g: &[f32]| geom.max_pool_backward(g, &args)),
        }
    }

    /// Means over windows of `[n, c, h, w]`; the divisor counts zero padding unless
    /// `count_include_pad` is off. Dilation must be `[1, 1]`.
    pub fn avg_pool2d(&self, spec: &Pool2dSpec) -> TensorResult<Tensor> {
        record(
            || Op::AvgPool2d(*spec),
            &[self],
            || self.avg_pool2d_run(spec),
        )
    }

    fn avg_pool2d_run(&self, spec: &Pool2dSpec) -> TensorResult<Tensor> {
        let geom = avg_geom("avg_pool2d", self.dims(), spec)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::avg_pool(self, &geom);
        }
        if let Some(wide) = host_compute("avg_pool2d", self)? {
            return self
                .to_dtype(wide)?
                .avg_pool2d(spec)?
                .to_dtype(self.dtype());
        }
        let dims = geom.output_dims();
        match self.dtype() {
            DType::F64 => host_map(self, &dims, |x: &[f64]| geom.avg_pool(x)),
            _ => host_map(self, &dims, |x: &[f32]| geom.avg_pool(x)),
        }
    }

    /// Gradient of [`avg_pool2d`](Tensor::avg_pool2d) for the output gradient `self`.
    pub(crate) fn avg_pool2d_backward(
        &self,
        input_dims: &[usize],
        spec: &Pool2dSpec,
    ) -> TensorResult<Tensor> {
        record(
            || Op::AvgPool2dBackward {
                input_dims: input_dims.to_vec(),
                spec: *spec,
            },
            &[self],
            || self.avg_pool2d_backward_run(input_dims, spec),
        )
    }

    fn avg_pool2d_backward_run(
        &self,
        input_dims: &[usize],
        spec: &Pool2dSpec,
    ) -> TensorResult<Tensor> {
        let geom = avg_geom("avg_pool2d_backward", input_dims, spec)?;
        expect_dims(self, &geom.output_dims())?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::avg_pool_backward(self, &geom);
        }
        if let Some(wide) = host_compute("avg_pool2d_backward", self)? {
            let out = self.to_dtype(wide)?.avg_pool2d_backward(input_dims, spec)?;
            return out.to_dtype(self.dtype());
        }
        let dims = geom.input_dims();
        match self.dtype() {
            DType::F64 => host_map(self, &dims, |g: &[f64]| geom.avg_pool_backward(g)),
            _ => host_map(self, &dims, |g: &[f32]| geom.avg_pool_backward(g)),
        }
    }

    /// Means over the `out[0] x out[1]` regions that evenly partition each image.
    pub fn adaptive_avg_pool2d(&self, out: [usize; 2]) -> TensorResult<Tensor> {
        record(
            || Op::AdaptiveAvgPool2d(out),
            &[self],
            || self.adaptive_avg_pool2d_run(out),
        )
    }

    fn adaptive_avg_pool2d_run(&self, out: [usize; 2]) -> TensorResult<Tensor> {
        let geom = Geom::adaptive("adaptive_avg_pool2d", self.dims(), out)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::adaptive_pool(self, &geom);
        }
        if let Some(wide) = host_compute("adaptive_avg_pool2d", self)? {
            let pooled = self.to_dtype(wide)?.adaptive_avg_pool2d(out)?;
            return pooled.to_dtype(self.dtype());
        }
        let dims = geom.output_dims();
        match self.dtype() {
            DType::F64 => host_map(self, &dims, |x: &[f64]| geom.adaptive_pool(x)),
            _ => host_map(self, &dims, |x: &[f32]| geom.adaptive_pool(x)),
        }
    }

    /// Gradient of [`adaptive_avg_pool2d`](Tensor::adaptive_avg_pool2d) for the output
    /// gradient `self`.
    pub(crate) fn adaptive_avg_pool2d_backward(
        &self,
        input_dims: &[usize],
    ) -> TensorResult<Tensor> {
        record(
            || Op::AdaptiveAvgPool2dBackward {
                input_dims: input_dims.to_vec(),
            },
            &[self],
            || self.adaptive_avg_pool2d_backward_run(input_dims),
        )
    }

    fn adaptive_avg_pool2d_backward_run(&self, input_dims: &[usize]) -> TensorResult<Tensor> {
        if self.rank() != 4 {
            return Err(NuminaError::RankMismatch {
                expected: 4,
                got: self.rank(),
            }
            .into());
        }
        let geom = Geom::adaptive(
            "adaptive_avg_pool2d_backward",
            input_dims,
            [self.dims()[2], self.dims()[3]],
        )?;
        expect_dims(self, &geom.output_dims())?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::adaptive_pool_backward(self, &geom);
        }
        if let Some(wide) = host_compute("adaptive_avg_pool2d_backward", self)? {
            let out = self
                .to_dtype(wide)?
                .adaptive_avg_pool2d_backward(input_dims)?;
            return out.to_dtype(self.dtype());
        }
        let dims = geom.input_dims();
        match self.dtype() {
            DType::F64 => host_map(self, &dims, |g: &[f64]| geom.adaptive_pool_backward(g)),
            _ => host_map(self, &dims, |g: &[f32]| geom.adaptive_pool_backward(g)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iota(dims: &[usize]) -> Tensor {
        let n: usize = dims.iter().product();
        let data: Vec<f32> = (0..n).map(|i| ((i * 7) % 13) as f32).collect();
        Tensor::from_vec(data, dims, &Device::cpu()).unwrap()
    }

    #[test]
    fn adaptive_max_and_line_pools_match_hand_values() {
        let check = |device: &Device| {
            let data = vec![1.0f32, 9.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 2.0];
            let x = Tensor::from_vec(data, &[1, 1, 3, 3], &Device::cpu())
                .unwrap()
                .to(device)
                .unwrap();
            let floats = |t: &Tensor| t.to_vec::<f32>().unwrap();
            let (max, at) = x.adaptive_max_pool2d([2, 2]).unwrap();
            assert_eq!(floats(&max), [9.0, 9.0, 8.0, 8.0]);
            assert_eq!(at.to_vec::<i32>().unwrap(), [1, 1, 7, 7]);
            let line = x.reshape(&[1, 1, 9]).unwrap();
            let (max, at) = line.max_pool1d(&Pool1dSpec::new(3)).unwrap();
            assert_eq!(max.dims(), [1, 1, 3]);
            assert_eq!(floats(&max), [9.0, 6.0, 8.0]);
            assert_eq!(at.to_vec::<i32>().unwrap(), [1, 5, 7]);
            let avg = line.avg_pool1d(&Pool1dSpec::new(4)).unwrap();
            assert_eq!(floats(&avg), [4.25, 6.5]);
        };
        check(&Device::cpu());
        #[cfg(feature = "gpu")]
        if let Ok(gpu) = Device::default_gpu() {
            check(&gpu);
        }
    }

    #[test]
    fn pooling_options_match_hand_values() {
        let cpu = Device::cpu();
        let x = Tensor::from_vec((1..=9).map(|v| v as f32).collect(), &[1, 1, 3, 3], &cpu).unwrap();
        let ceil = Pool2dSpec {
            ceil_mode: true,
            ..Pool2dSpec::new(2)
        };
        let (max, _) = x.max_pool2d(&ceil).unwrap();
        assert_eq!(max.to_vec::<f32>().unwrap(), [5.0, 6.0, 8.0, 9.0]);
        let avg = x.avg_pool2d(&ceil).unwrap();
        assert_eq!(avg.to_vec::<f32>().unwrap(), [3.0, 4.5, 7.5, 9.0]);
        let padded = Pool2dSpec {
            padding: [1, 1],
            ..Pool2dSpec::new(2)
        };
        let counted = x.avg_pool2d(&padded).unwrap();
        assert_eq!(counted.to_vec::<f32>().unwrap(), [0.25, 1.25, 2.75, 7.0]);
        let exact = Pool2dSpec {
            count_include_pad: false,
            ..padded
        };
        let covered = x.avg_pool2d(&exact).unwrap();
        assert_eq!(covered.to_vec::<f32>().unwrap(), [1.0, 2.5, 5.5, 7.0]);
        let dilated = Pool2dSpec {
            dilation: [2, 2],
            ..Pool2dSpec::new(2)
        };
        let (max, _) = x.max_pool2d(&dilated).unwrap();
        assert_eq!(max.to_vec::<f32>().unwrap(), [9.0]);
        assert!(x.avg_pool2d(&dilated).is_err());
    }

    #[test]
    fn pooling_matches_hand_values() {
        let x = Tensor::from_vec(
            vec![
                1.0f32, 5.0, 2.0, 0.0, 3.0, 4.0, 9.0, 1.0, 0.0, 2.0, 6.0, 7.0, 8.0, 1.0, 3.0, 2.0,
            ],
            &[1, 1, 4, 4],
            &Device::cpu(),
        )
        .unwrap();
        let spec = Pool2dSpec::new(2);
        let (max, idx) = x.max_pool2d(&spec).unwrap();
        assert_eq!(max.to_vec::<f32>().unwrap(), [5.0, 9.0, 8.0, 7.0]);
        assert_eq!(idx.to_vec::<i32>().unwrap(), [1, 6, 12, 11]);
        let avg = x.avg_pool2d(&spec).unwrap();
        assert_eq!(avg.to_vec::<f32>().unwrap(), [3.25, 3.0, 2.75, 4.5]);
        let adaptive = x.adaptive_avg_pool2d([1, 1]).unwrap();
        assert_eq!(adaptive.to_vec::<f32>().unwrap(), [3.375]);
        let g = Tensor::ones(&[1, 1, 2, 2], DType::F32, &Device::cpu()).unwrap();
        let back = g.max_pool2d_backward(&idx, x.dims(), &spec).unwrap();
        assert_eq!(back.to_vec::<f32>().unwrap().iter().sum::<f32>(), 4.0);
        assert_eq!(back.to_vec::<f32>().unwrap()[6], 1.0);
        let uneven = iota(&[1, 2, 5, 7]);
        let pooled = uneven.adaptive_avg_pool2d([2, 3]).unwrap();
        assert_eq!(pooled.dims(), [1, 2, 2, 3]);
        assert!(
            x.max_pool2d(&Pool2dSpec {
                padding: [2, 0],
                ..spec
            })
            .is_err()
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn pooling_matches_cpu_on_device() {
        let Ok(gpu) = Device::default_gpu() else {
            println!("skipping pool gpu test");
            return;
        };
        let cpu = Device::cpu();
        let dims = [2, 3, 9, 8];
        let x = Tensor::from_vec(
            (0..432)
                .map(|i| ((i * 37) % 101) as f32 / 10.0 - 5.0)
                .collect(),
            &dims,
            &cpu,
        )
        .unwrap();
        let spec = Pool2dSpec {
            kernel: [3, 2],
            stride: [2, 1],
            padding: [1, 1],
            ..Pool2dSpec::new(1)
        };
        let (max, idx) = x.max_pool2d(&spec).unwrap();
        let g = Tensor::from_vec(
            (0..max.numel()).map(|i| (i % 7) as f32 - 3.0).collect(),
            max.dims(),
            &cpu,
        )
        .unwrap();
        let adaptive = x.adaptive_avg_pool2d([4, 3]).unwrap();
        let ga = Tensor::from_vec(
            (0..adaptive.numel()).map(|i| (i % 5) as f32).collect(),
            adaptive.dims(),
            &cpu,
        )
        .unwrap();
        let avg = x.avg_pool2d(&spec).unwrap();
        let gavg = Tensor::from_vec(
            (0..avg.numel()).map(|i| (i % 4) as f32 - 1.5).collect(),
            avg.dims(),
            &cpu,
        )
        .unwrap();
        let want = [
            max.clone(),
            avg.clone(),
            adaptive.clone(),
            g.max_pool2d_backward(&idx, &dims, &spec).unwrap(),
            gavg.avg_pool2d_backward(&dims, &spec).unwrap(),
            ga.adaptive_avg_pool2d_backward(&dims).unwrap(),
        ];
        for dtype in [DType::F32, DType::BF16] {
            let up = |t: &Tensor| t.to_dtype(dtype).unwrap().to(&gpu).unwrap();
            let (gx, gg, gga, gaa) = (up(&x), up(&g), up(&gavg), up(&ga));
            let (gmax, gidx) = gx.max_pool2d(&spec).unwrap();
            let got = [
                gmax,
                gx.avg_pool2d(&spec).unwrap(),
                gx.adaptive_avg_pool2d([4, 3]).unwrap(),
                gg.max_pool2d_backward(&gidx, &dims, &spec).unwrap(),
                gga.avg_pool2d_backward(&dims, &spec).unwrap(),
                gaa.adaptive_avg_pool2d_backward(&dims).unwrap(),
            ];
            assert_eq!(
                gidx.to(&cpu).unwrap().to_vec::<i32>().unwrap().len(),
                idx.numel()
            );
            let tol = if dtype == DType::F32 { 1e-4 } else { 5e-2 };
            for (k, (got, want)) in got.iter().zip(&want).enumerate() {
                let got = got.to(&cpu).unwrap().to_dtype(DType::F32).unwrap();
                let want = want.to_vec::<f32>().unwrap();
                for (a, b) in got.to_vec::<f32>().unwrap().iter().zip(&want) {
                    assert!(
                        (a - b).abs() <= tol * (1.0 + b.abs()),
                        "{dtype:?} op {k}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
