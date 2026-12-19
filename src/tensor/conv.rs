use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use super::window::{Geom, host_compute};
use crate::device::Device;
use crate::trace::{Op, record};

/// Stride, zero padding, dilation and channel groups of a 2-D convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dSpec {
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2dSpec {
    fn default() -> Self {
        Conv2dSpec {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

fn conv_geom(
    op: &'static str,
    input: &[usize],
    weight: &[usize],
    spec: &Conv2dSpec,
) -> TensorResult<Geom> {
    if weight.len() != 4 {
        return Err(NuminaError::RankMismatch {
            expected: 4,
            got: weight.len(),
        }
        .into());
    }
    let groups = spec.groups;
    let grouped = groups != 0
        && input.len() == 4
        && input[1] % groups == 0
        && weight[0] % groups == 0
        && weight[1] == input[1] / groups;
    if !grouped {
        return Err(TensorError::InvalidWindow {
            op,
            input: input.to_vec(),
            kernel: weight.to_vec(),
        });
    }
    Geom::new(
        op,
        input,
        [weight[2], weight[3]],
        spec.stride,
        spec.padding,
        spec.dilation,
    )
}

pub(super) fn expect_dims(grad: &Tensor, dims: &[usize]) -> TensorResult<()> {
    if grad.dims() == dims {
        Ok(())
    } else {
        Err(NuminaError::ShapeMismatch {
            expected: dims.to_vec(),
            got: grad.dims().to_vec(),
        }
        .into())
    }
}

/// Host unfolding of `x` to `[c * taps, n * positions]`, images side by side.
fn im2col(x: &Tensor, geom: &Geom) -> TensorResult<Tensor> {
    let dims = [geom.c * geom.taps(), geom.n * geom.positions()];
    let cpu = Device::cpu();
    match x.dtype() {
        DType::F64 => Tensor::from_vec(geom.im2col(&x.to_vec::<f64>()?), &dims, &cpu),
        _ => Tensor::from_vec(geom.im2col(&x.to_vec::<f32>()?), &dims, &cpu),
    }
}

/// Host adjoint of [`im2col`].
fn col2im(cols: &Tensor, geom: &Geom) -> TensorResult<Tensor> {
    let cpu = Device::cpu();
    match cols.dtype() {
        DType::F64 => Tensor::from_vec(
            geom.col2im(&cols.to_vec::<f64>()?),
            &geom.input_dims(),
            &cpu,
        ),
        _ => Tensor::from_vec(
            geom.col2im(&cols.to_vec::<f32>()?),
            &geom.input_dims(),
            &cpu,
        ),
    }
}

/// `[n, o, positions]` regrouped as `[groups, o / groups, n * positions]`, the layout of
/// the column matrix.
fn batch_flat(t: &Tensor, geom: &Geom, o: usize, groups: usize) -> TensorResult<Tensor> {
    let flat = if geom.n == 1 {
        t.clone()
    } else {
        t.reshape(&[geom.n, o, geom.positions()])?
            .permute(&[1, 0, 2])?
            .contiguous()?
    };
    flat.reshape(&[groups, o / groups, geom.n * geom.positions()])
}

/// Device path: columns stay per image, `[n, groups, depth, positions]`, and every product
/// is one batched launch.
#[cfg(feature = "gpu")]
fn gpu_forward(
    x: &Tensor,
    weight: &Tensor,
    geom: &Geom,
    spec: &Conv2dSpec,
) -> TensorResult<Tensor> {
    let (o, groups) = (weight.dims()[0], spec.groups);
    let depth = weight.dims()[1] * geom.taps();
    let cols = super::window_kernel::im2col(x, geom)?.reshape(&[
        geom.n,
        groups,
        depth,
        geom.positions(),
    ])?;
    let w = weight
        .reshape(&[1, groups, o / groups, depth])?
        .broadcast_to(&[geom.n, groups, o / groups, depth])?;
    w.matmul(&cols)?
        .reshape(&[geom.n, o, geom.out[0], geom.out[1]])
}

#[cfg(feature = "gpu")]
fn gpu_backward_input(
    grad: &Tensor,
    weight: &Tensor,
    geom: &Geom,
    spec: &Conv2dSpec,
) -> TensorResult<Tensor> {
    let (o, groups) = (weight.dims()[0], spec.groups);
    let depth = weight.dims()[1] * geom.taps();
    let grad = grad.reshape(&[geom.n, groups, o / groups, geom.positions()])?;
    let w = weight
        .reshape(&[1, groups, o / groups, depth])?
        .transpose(2, 3)?
        .broadcast_to(&[geom.n, groups, depth, o / groups])?;
    let cols = w
        .matmul(&grad)?
        .reshape(&[geom.n, geom.c * geom.taps(), geom.positions()])?;
    super::window_kernel::col2im(&cols, geom)
}

#[cfg(feature = "gpu")]
fn gpu_backward_weight(
    grad: &Tensor,
    x: &Tensor,
    geom: &Geom,
    spec: &Conv2dSpec,
    weight_dims: &[usize],
) -> TensorResult<Tensor> {
    let (o, groups) = (weight_dims[0], spec.groups);
    let depth = weight_dims[1] * geom.taps();
    let cols = super::window_kernel::im2col(x, geom)?
        .reshape(&[geom.n, groups, depth, geom.positions()])?
        .transpose(2, 3)?;
    let grad = grad.reshape(&[geom.n, groups, o / groups, geom.positions()])?;
    grad.matmul(&cols)?.sum(&[0], false)?.reshape(weight_dims)
}

impl Tensor {
    /// Cross-correlation of `[n, c, h, w]` with `[o, c / groups, kh, kw]` weights through
    /// im2col and one matrix product per group over the whole batch, giving
    /// `[n, o, oh, ow]`.
    pub fn conv2d(&self, weight: &Tensor, spec: &Conv2dSpec) -> TensorResult<Tensor> {
        record(
            || Op::Conv2d(*spec),
            &[self, weight],
            || self.conv2d_run(weight, spec),
        )
    }

    fn conv2d_run(&self, weight: &Tensor, spec: &Conv2dSpec) -> TensorResult<Tensor> {
        self.same_device(weight)?;
        self.same_dtype("conv2d", weight)?;
        if let Some(wide) = host_compute("conv2d", self)? {
            let out = self.to_dtype(wide)?.conv2d(&weight.to_dtype(wide)?, spec)?;
            return out.to_dtype(self.dtype());
        }
        let geom = conv_geom("conv2d", self.dims(), weight.dims(), spec)?;
        let (o, groups) = (weight.dims()[0], spec.groups);
        let depth = weight.dims()[1] * geom.taps();
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return gpu_forward(self, weight, &geom, spec);
        }
        let cols = im2col(self, &geom)?;
        let (n, pos) = (geom.n, geom.positions());
        let w = weight.reshape(&[groups, o / groups, depth])?;
        let product = w.matmul(&cols.reshape(&[groups, depth, n * pos])?)?;
        let out = product.reshape(&[o, n, pos])?;
        let out = if n == 1 {
            out
        } else {
            out.permute(&[1, 0, 2])?.contiguous()?
        };
        out.reshape(&[n, o, geom.out[0], geom.out[1]])
    }

    /// Gradient of [`conv2d`](Tensor::conv2d) with respect to its input, for the output
    /// gradient `self`: a product with the weights followed by col2im.
    pub fn conv2d_backward_input(
        &self,
        weight: &Tensor,
        input_dims: &[usize],
        spec: &Conv2dSpec,
    ) -> TensorResult<Tensor> {
        record(
            || Op::Conv2dBackwardInput {
                input_dims: input_dims.to_vec(),
                spec: *spec,
            },
            &[self, weight],
            || self.conv2d_backward_input_run(weight, input_dims, spec),
        )
    }

    fn conv2d_backward_input_run(
        &self,
        weight: &Tensor,
        input_dims: &[usize],
        spec: &Conv2dSpec,
    ) -> TensorResult<Tensor> {
        self.same_device(weight)?;
        self.same_dtype("conv2d_backward_input", weight)?;
        if let Some(wide) = host_compute("conv2d_backward_input", self)? {
            let out = self.to_dtype(wide)?.conv2d_backward_input(
                &weight.to_dtype(wide)?,
                input_dims,
                spec,
            )?;
            return out.to_dtype(self.dtype());
        }
        let geom = conv_geom("conv2d_backward_input", input_dims, weight.dims(), spec)?;
        let (o, groups) = (weight.dims()[0], spec.groups);
        expect_dims(self, &[geom.n, o, geom.out[0], geom.out[1]])?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return gpu_backward_input(self, weight, &geom, spec);
        }
        let depth = weight.dims()[1] * geom.taps();
        let grad = batch_flat(self, &geom, o, groups)?;
        let cols = weight
            .reshape(&[groups, o / groups, depth])?
            .transpose(1, 2)?
            .matmul(&grad)?
            .reshape(&[geom.c * geom.taps(), geom.n * geom.positions()])?;
        col2im(&cols, &geom)
    }

    /// Gradient of [`conv2d`](Tensor::conv2d) with respect to its weights, for the output
    /// gradient `self` and the forward input `x`: one product of the gradient with the
    /// unfolded input over the whole batch.
    pub fn conv2d_backward_weight(
        &self,
        x: &Tensor,
        weight_dims: &[usize],
        spec: &Conv2dSpec,
    ) -> TensorResult<Tensor> {
        record(
            || Op::Conv2dBackwardWeight {
                weight_dims: weight_dims.to_vec(),
                spec: *spec,
            },
            &[self, x],
            || self.conv2d_backward_weight_run(x, weight_dims, spec),
        )
    }

    fn conv2d_backward_weight_run(
        &self,
        x: &Tensor,
        weight_dims: &[usize],
        spec: &Conv2dSpec,
    ) -> TensorResult<Tensor> {
        self.same_device(x)?;
        self.same_dtype("conv2d_backward_weight", x)?;
        if let Some(wide) = host_compute("conv2d_backward_weight", self)? {
            let out = self.to_dtype(wide)?.conv2d_backward_weight(
                &x.to_dtype(wide)?,
                weight_dims,
                spec,
            )?;
            return out.to_dtype(self.dtype());
        }
        let geom = conv_geom("conv2d_backward_weight", x.dims(), weight_dims, spec)?;
        let (o, groups) = (weight_dims[0], spec.groups);
        expect_dims(self, &[geom.n, o, geom.out[0], geom.out[1]])?;
        let depth = weight_dims[1] * geom.taps();
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return gpu_backward_weight(self, x, &geom, spec, weight_dims);
        }
        let cols = im2col(x, &geom)?;
        let (n, pos) = (geom.n, geom.positions());
        let cols = cols.reshape(&[groups, depth, n * pos])?;
        batch_flat(self, &geom, o, groups)?
            .matmul(&cols.transpose(1, 2)?)?
            .reshape(weight_dims)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    fn fill(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761) | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    }

    fn direct(
        x: &[f32],
        w: &[f32],
        xd: [usize; 4],
        wd: [usize; 4],
        spec: &Conv2dSpec,
    ) -> (Vec<f32>, [usize; 4]) {
        let [n, c, h, wi] = xd;
        let [o, cg, kh, kw] = wd;
        let oh = (h + 2 * spec.padding[0] - spec.dilation[0] * (kh - 1) - 1) / spec.stride[0] + 1;
        let ow = (wi + 2 * spec.padding[1] - spec.dilation[1] * (kw - 1) - 1) / spec.stride[1] + 1;
        let og = o / spec.groups;
        let mut out = vec![0.0f32; n * o * oh * ow];
        for b in 0..n {
            for oc in 0..o {
                let group = oc / og;
                for y in 0..oh {
                    for xx in 0..ow {
                        let mut acc = 0.0f64;
                        for ic in 0..cg {
                            for ky in 0..kh {
                                for kx in 0..kw {
                                    let iy = (y * spec.stride[0] + ky * spec.dilation[0]) as isize
                                        - spec.padding[0] as isize;
                                    let ix = (xx * spec.stride[1] + kx * spec.dilation[1]) as isize
                                        - spec.padding[1] as isize;
                                    if iy < 0 || ix < 0 || iy >= h as isize || ix >= wi as isize {
                                        continue;
                                    }
                                    let channel = group * cg + ic;
                                    let xv =
                                        x[((b * c + channel) * h + iy as usize) * wi + ix as usize];
                                    let wv = w[((oc * cg + ic) * kh + ky) * kw + kx];
                                    acc += f64::from(xv) * f64::from(wv);
                                }
                            }
                        }
                        out[((b * o + oc) * oh + y) * ow + xx] = acc as f32;
                    }
                }
            }
        }
        (out, [n, o, oh, ow])
    }

    #[test]
    fn conv2d_matches_direct_loops() {
        let cpu = Device::cpu();
        let cases = [
            ([2, 3, 7, 6], [4, 3, 3, 3], Conv2dSpec::default()),
            (
                [2, 4, 9, 8],
                [6, 2, 3, 2],
                Conv2dSpec {
                    stride: [2, 1],
                    padding: [1, 2],
                    dilation: [1, 2],
                    groups: 2,
                },
            ),
            (
                [1, 4, 8, 8],
                [4, 1, 3, 3],
                Conv2dSpec {
                    stride: [1, 2],
                    padding: [2, 1],
                    dilation: [2, 1],
                    groups: 4,
                },
            ),
            ([3, 2, 5, 5], [5, 2, 1, 1], Conv2dSpec::default()),
        ];
        for (i, (xd, wd, spec)) in cases.iter().enumerate() {
            let x = fill(xd.iter().product(), 1 + i as u32);
            let w = fill(wd.iter().product(), 9 + i as u32);
            let (want, dims) = direct(&x, &w, *xd, *wd, spec);
            let xt = Tensor::from_vec(x, xd, &cpu).unwrap();
            let wt = Tensor::from_vec(w, wd, &cpu).unwrap();
            let got = xt.conv2d(&wt, spec).unwrap();
            assert_eq!(got.dims(), dims);
            for (a, b) in got.to_vec::<f32>().unwrap().iter().zip(&want) {
                assert!((a - b).abs() < 1e-5, "case {i}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn conv2d_bf16_host_follows_f32() {
        use numina::DType;
        let cpu = Device::cpu();
        let spec = Conv2dSpec {
            padding: [1, 1],
            ..Conv2dSpec::default()
        };
        let x = Tensor::from_vec(fill(2 * 3 * 6 * 6, 1), &[2, 3, 6, 6], &cpu).unwrap();
        let w = Tensor::from_vec(fill(4 * 3 * 9, 2), &[4, 3, 3, 3], &cpu).unwrap();
        let want = x.conv2d(&w, &spec).unwrap().to_vec::<f32>().unwrap();
        let (xb, wb) = (
            x.to_dtype(DType::BF16).unwrap(),
            w.to_dtype(DType::BF16).unwrap(),
        );
        let got = xb.conv2d(&wb, &spec).unwrap();
        assert_eq!(got.dtype(), DType::BF16);
        let got = got.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 0.1, "{a} vs {b}");
        }
    }

    #[test]
    fn conv2d_rejects_bad_shapes() {
        let cpu = Device::cpu();
        let x = Tensor::zeros(&[1, 4, 5, 5], numina::DType::F32, &cpu).unwrap();
        let w = Tensor::zeros(&[4, 2, 3, 3], numina::DType::F32, &cpu).unwrap();
        assert!(x.conv2d(&w, &Conv2dSpec::default()).is_err());
        let spec = Conv2dSpec {
            groups: 2,
            ..Conv2dSpec::default()
        };
        assert!(x.conv2d(&w, &spec).is_ok());
        let big = Tensor::zeros(&[4, 2, 7, 7], numina::DType::F32, &cpu).unwrap();
        assert!(matches!(
            x.conv2d(&big, &spec),
            Err(TensorError::InvalidWindow { .. })
        ));
        let zero_stride = Conv2dSpec {
            stride: [0, 1],
            ..spec
        };
        assert!(x.conv2d(&w, &zero_stride).is_err());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn conv2d_and_backward_match_cpu_on_device() {
        use numina::DType;
        let Ok(gpu) = Device::default_gpu() else {
            println!("skipping conv gpu test");
            return;
        };
        let cpu = Device::cpu();
        let spec = Conv2dSpec {
            stride: [2, 1],
            padding: [1, 2],
            dilation: [1, 2],
            groups: 2,
        };
        let (xd, wd) = ([3, 4, 9, 10], [6, 2, 3, 3]);
        let x = Tensor::from_vec(fill(xd.iter().product(), 3), &xd, &cpu).unwrap();
        let w = Tensor::from_vec(fill(wd.iter().product(), 4), &wd, &cpu).unwrap();
        let y = x.conv2d(&w, &spec).unwrap();
        let g = Tensor::from_vec(fill(y.numel(), 5), y.dims(), &cpu).unwrap();
        let dx = g.conv2d_backward_input(&w, &xd, &spec).unwrap();
        let dw = g.conv2d_backward_weight(&x, &wd, &spec).unwrap();
        for (dtype, tol) in [(DType::F32, 1e-4f32), (DType::BF16, 5e-2)] {
            let up = |t: &Tensor| t.to_dtype(dtype).unwrap().to(&gpu).unwrap();
            let (gx, gw, gg) = (up(&x), up(&w), up(&g));
            let got = [
                gx.conv2d(&gw, &spec).unwrap(),
                gg.conv2d_backward_input(&gw, &xd, &spec).unwrap(),
                gg.conv2d_backward_weight(&gx, &wd, &spec).unwrap(),
            ];
            for (got, want) in got.iter().zip([&y, &dx, &dw]) {
                assert_eq!(got.dtype(), dtype);
                let got = got.to(&cpu).unwrap().to_dtype(DType::F32).unwrap();
                let want = want.to_vec::<f32>().unwrap();
                for (a, b) in got.to_vec::<f32>().unwrap().iter().zip(&want) {
                    assert!(
                        (a - b).abs() <= tol * (1.0 + b.abs()),
                        "{dtype:?}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
