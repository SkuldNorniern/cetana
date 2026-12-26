use numina::NuminaError;

use super::conv::{col2im, im2col};
use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use super::window::{Geom, host_compute};
use crate::trace::{Op, record};

/// Window, stride, zero padding and tap spacing of [`Tensor::unfold2d`] and
/// [`Tensor::fold2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unfold2dSpec {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
}

impl Unfold2dSpec {
    /// Windows of `kernel` at every position, without padding.
    pub fn new(kernel: [usize; 2]) -> Unfold2dSpec {
        Unfold2dSpec {
            kernel,
            stride: [1; 2],
            padding: [0; 2],
            dilation: [1; 2],
        }
    }
}

fn geom(op: &'static str, input: &[usize], spec: &Unfold2dSpec) -> TensorResult<Geom> {
    Geom::new(
        op,
        input,
        spec.kernel,
        spec.stride,
        spec.padding,
        spec.dilation,
    )
}

impl Tensor {
    /// The windows of `[n, c, h, w]` as columns `[n, c * kh * kw, positions]`, positions
    /// in row-major order, as PyTorch's `unfold`.
    pub fn unfold2d(&self, spec: &Unfold2dSpec) -> TensorResult<Tensor> {
        record(|| Op::Unfold2d(*spec), &[self], || self.unfold2d_run(spec))
    }

    fn unfold2d_run(&self, spec: &Unfold2dSpec) -> TensorResult<Tensor> {
        let geom = geom("unfold2d", self.dims(), spec)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::im2col(self, &geom);
        }
        if let Some(wide) = host_compute("unfold2d", self)? {
            let out = self.to_dtype(wide)?.unfold2d(spec)?;
            return out.to_dtype(self.dtype());
        }
        let rows = geom.c * geom.taps();
        im2col(self, &geom)?
            .reshape(&[rows, geom.n, geom.positions()])?
            .permute(&[1, 0, 2])?
            .contiguous()
    }

    /// Adds the columns of `[n, c * kh * kw, positions]` back into windows of a zeroed
    /// `[n, c, output[0], output[1]]`; the adjoint of [`unfold2d`](Tensor::unfold2d), so
    /// overlapping windows sum.
    pub fn fold2d(&self, output: [usize; 2], spec: &Unfold2dSpec) -> TensorResult<Tensor> {
        record(
            || Op::Fold2d {
                output,
                spec: *spec,
            },
            &[self],
            || self.fold2d_run(output, spec),
        )
    }

    fn fold2d_run(&self, output: [usize; 2], spec: &Unfold2dSpec) -> TensorResult<Tensor> {
        let &[n, rows, positions] = self.dims() else {
            return Err(NuminaError::RankMismatch {
                expected: 3,
                got: self.rank(),
            }
            .into());
        };
        let taps = spec.kernel[0].saturating_mul(spec.kernel[1]);
        let invalid = || TensorError::InvalidWindow {
            op: "fold2d",
            input: self.dims().to_vec(),
            kernel: spec.kernel.to_vec(),
        };
        if taps == 0 || rows % taps != 0 {
            return Err(invalid());
        }
        let geom = geom("fold2d", &[n, rows / taps, output[0], output[1]], spec)?;
        if positions != geom.positions() {
            return Err(invalid());
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::col2im(self, &geom);
        }
        if let Some(wide) = host_compute("fold2d", self)? {
            let out = self.to_dtype(wide)?.fold2d(output, spec)?;
            return out.to_dtype(self.dtype());
        }
        let cols = self
            .permute(&[1, 0, 2])?
            .contiguous()?
            .reshape(&[rows, n * positions])?;
        col2im(&cols, &geom)
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, gpu, input};
    use crate::device::Device;
    use crate::trace::{TraceError, flat_jit};

    #[test]
    fn unfold_orders_taps_and_fold_sums_overlaps() {
        let cpu = Device::cpu();
        let data: Vec<f32> = (0..18).map(|i| i as f32).collect();
        let x = Tensor::from_vec(data, &[2, 1, 3, 3], &cpu).unwrap();
        let spec = Unfold2dSpec::new([2, 2]);
        let cols = x.unfold2d(&spec).unwrap();
        assert_eq!(cols.dims(), [2, 4, 4]);
        let values = cols.to_vec::<f32>().unwrap();
        assert_eq!(values[..8], [0., 1., 3., 4., 1., 2., 4., 5.]);
        assert_eq!(values[16..20], [9., 10., 12., 13.]);
        let back = cols.fold2d([3, 3], &spec).unwrap();
        assert_eq!(
            back.to_vec::<f32>().unwrap()[..9],
            [0., 2., 2., 6., 16., 10., 6., 14., 8.]
        );
        assert!(cols.fold2d([4, 4], &spec).is_err());
        let jitted = flat_jit(move |inputs| {
            Ok::<_, TraceError>(vec![inputs[0].unfold2d(&spec)?.fold2d([3, 3], &spec)?])
        });
        let out = jitted.call(&[x]).unwrap();
        assert_eq!(
            out[0].to_vec::<f32>().unwrap(),
            back.to_vec::<f32>().unwrap()
        );
        let Some(device) = gpu() else { return };
        let on = cols.to(&device).unwrap().fold2d([3, 3], &spec).unwrap();
        assert_eq!(on.to_vec::<f32>().unwrap(), back.to_vec::<f32>().unwrap());
    }

    #[test]
    fn unfold_and_fold_match_finite_differences() {
        let spec = Unfold2dSpec {
            stride: [2, 1],
            padding: [1, 1],
            dilation: [1, 2],
            ..Unfold2dSpec::new([3, 2])
        };
        let x = [input(&[2, 3, 5, 6], 148, -1.0, 1.0)];
        let op = |v: &[Var]| v[0].unfold2d(&spec)?.exp()?.fold2d([5, 6], &spec);
        check_numeric(&op, &x, 1e-6);
        check_device(&op, &x, DType::F32, 1e-3);
    }
}
