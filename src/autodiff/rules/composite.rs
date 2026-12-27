use numina::DType;

use crate::autodiff::error::{AutodiffError, AutodiffResult};
use crate::autodiff::var::Var;
use crate::device::Device;
use crate::tensor::{
    Composite, PadMode, ScatterReduce, Tensor, cdist, cosine_similarity, diag, einsum, kthvalue,
    median, pad, pairwise_distance, pixel_shuffle, pixel_unshuffle, quantile, repeat_interleave,
    scatter_reduce, tile, upsample_bilinear2d, upsample_nearest2d, weighted_bincount,
};

impl Composite for Var {
    type Error = AutodiffError;
    fn extents(&self) -> Vec<usize> {
        self.dims()
    }
    fn device_of(&self) -> Device {
        self.device()
    }
    fn dtype_of(&self) -> DType {
        self.dtype()
    }
    fn lift(value: Tensor) -> Self {
        Var::new(value)
    }
    fn reshape(&self, dims: &[usize]) -> AutodiffResult<Self> {
        Var::reshape(self, dims)
    }
    fn broadcast_to(&self, dims: &[usize]) -> AutodiffResult<Self> {
        Var::broadcast_to(self, dims)
    }
    fn contiguous(&self) -> AutodiffResult<Self> {
        Var::contiguous(self)
    }
    fn permute(&self, perm: &[usize]) -> AutodiffResult<Self> {
        Var::permute(self, perm)
    }
    fn sum(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Self> {
        Var::sum(self, axes, keepdim)
    }
    fn matmul(&self, rhs: &Self) -> AutodiffResult<Self> {
        Var::matmul(self, rhs)
    }
    fn add(&self, rhs: &Self) -> AutodiffResult<Self> {
        Var::add(self, rhs)
    }
    fn mul(&self, rhs: &Self) -> AutodiffResult<Self> {
        Var::mul(self, rhs)
    }
    fn gather(&self, index: &Tensor, axis: usize) -> AutodiffResult<Self> {
        Var::gather(self, index, axis)
    }
    fn scatter_add(&self, index: &Tensor, dims: &[usize], axis: usize) -> AutodiffResult<Self> {
        Var::scatter_add(self, index, dims, axis)
    }
    fn div(&self, rhs: &Self) -> AutodiffResult<Self> {
        Var::div(self, rhs)
    }
    fn sub(&self, rhs: &Self) -> AutodiffResult<Self> {
        Var::sub(self, rhs)
    }
    fn abs(&self) -> AutodiffResult<Self> {
        Var::abs(self)
    }
    fn sqrt(&self) -> AutodiffResult<Self> {
        Var::sqrt(self)
    }
    fn pow_scalar(&self, p: f64) -> AutodiffResult<Self> {
        Var::pow_scalar(self, p)
    }
    fn maximum_scalar(&self, s: f64) -> AutodiffResult<Self> {
        Var::maximum_scalar(self, s)
    }
    fn max(&self, axes: &[usize], keepdim: bool) -> AutodiffResult<Self> {
        Var::max(self, axes, keepdim)
    }
    fn narrow(&self, start: usize, len: usize, axis: usize) -> AutodiffResult<Self> {
        Var::narrow(self, start, len, axis)
    }
    fn sort(&self, axis: usize) -> AutodiffResult<(Self, Tensor)> {
        Var::sort(self, axis, false)
    }
    fn values(&self) -> Tensor {
        self.value()
    }
    fn cat(parts: &[Self], axis: usize) -> AutodiffResult<Self> {
        Var::cat(parts, axis)
    }
    fn choose(mask: &Tensor, on_true: &Self, on_false: &Self) -> AutodiffResult<Self> {
        Var::select(mask, on_true, on_false)
    }
}

impl Var {
    /// `self` repeated `reps[i]` times along each axis.
    pub fn tile(&self, reps: &[usize]) -> AutodiffResult<Var> {
        tile(self, reps)
    }

    /// Each element repeated `repeats` times in place along `axis`.
    pub fn repeat_interleave(&self, repeats: usize, axis: usize) -> AutodiffResult<Var> {
        repeat_interleave(self, repeats, axis)
    }

    /// `self` with `widths[i] = [before, after]` new elements on the `i`-th of the last
    /// `widths.len()` axes.
    pub fn pad(&self, widths: &[[usize; 2]], mode: PadMode) -> AutodiffResult<Var> {
        pad(self, widths, mode)
    }

    /// A matrix with a rank-1 `self` on diagonal `offset`, or that diagonal of a matrix.
    pub fn diag(&self, offset: isize) -> AutodiffResult<Var> {
        diag(self, offset)
    }

    /// `[n, c, h, w]` resized to `size` by repeating the nearest input element.
    pub fn upsample_nearest2d(&self, size: [usize; 2]) -> AutodiffResult<Var> {
        upsample_nearest2d(self, size)
    }

    /// `[n, c, h, w]` resized to `size` by bilinear interpolation, `align_corners = false`.
    pub fn upsample_bilinear2d(&self, size: [usize; 2]) -> AutodiffResult<Var> {
        upsample_bilinear2d(self, size)
    }

    /// [`Tensor::scatter_reduce`] with gradients for `self` and `src`.
    pub fn scatter_reduce(
        &self,
        index: &Tensor,
        src: &Var,
        reduce: ScatterReduce,
        axis: usize,
        include_self: bool,
    ) -> AutodiffResult<Var> {
        scatter_reduce(self, axis, index, src, reduce, include_self)
    }

    /// [`Tensor::kthvalue`]; the gradient flows to the picked position.
    pub fn kthvalue(&self, k: usize, axis: usize, keepdim: bool) -> AutodiffResult<(Var, Tensor)> {
        kthvalue(self, k, axis, keepdim)
    }

    /// [`Tensor::median`]; the gradient flows to the picked position.
    pub fn median(&self, axis: usize, keepdim: bool) -> AutodiffResult<(Var, Tensor)> {
        median(self, axis, keepdim)
    }

    /// [`Tensor::quantile`]; the gradient flows to the two interpolated positions.
    pub fn quantile(&self, q: f64, axis: usize, keepdim: bool) -> AutodiffResult<Var> {
        quantile(self, q, axis, keepdim)
    }

    /// Sum of `weights` per bin of the integer tensor `x`, as [`Tensor::bincount`].
    pub fn bincount(x: &Tensor, len: usize, weights: &Var) -> AutodiffResult<Var> {
        weighted_bincount(x, len, weights)
    }

    /// [`Tensor::cdist`].
    pub fn cdist(&self, other: &Var, p: f64) -> AutodiffResult<Var> {
        cdist(self, other, p)
    }

    /// [`Tensor::cosine_similarity`].
    pub fn cosine_similarity(&self, other: &Var, axis: usize, eps: f64) -> AutodiffResult<Var> {
        cosine_similarity(self, other, axis, eps)
    }

    /// [`Tensor::pairwise_distance`].
    pub fn pairwise_distance(
        &self,
        other: &Var,
        p: f64,
        eps: f64,
        keepdim: bool,
    ) -> AutodiffResult<Var> {
        pairwise_distance(self, other, p, eps, keepdim)
    }

    /// [`Tensor::pixel_shuffle`].
    pub fn pixel_shuffle(&self, factor: usize) -> AutodiffResult<Var> {
        pixel_shuffle(self, factor)
    }

    /// [`Tensor::pixel_unshuffle`].
    pub fn pixel_unshuffle(&self, factor: usize) -> AutodiffResult<Var> {
        pixel_unshuffle(self, factor)
    }

    /// Sum of products over the labels of `equation`.
    pub fn einsum(equation: &str, operands: &[Var]) -> AutodiffResult<Var> {
        einsum(equation, operands)
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use numina::DType;

    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, input};
    use crate::device::Device;
    use crate::tensor::{EinsumError, PadMode, Tensor, TensorError};

    fn iota(dims: &[usize]) -> Tensor {
        let n: usize = dims.iter().product();
        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        Tensor::from_vec(data, dims, &Device::cpu()).unwrap()
    }

    fn values(t: Tensor) -> Vec<f32> {
        t.to_vec::<f32>().unwrap()
    }

    #[test]
    fn shape_compositions_match_hand_values() {
        let v = iota(&[3]);
        assert_eq!(
            values(v.tile(&[2, 2]).unwrap()),
            [0., 1., 2., 0., 1., 2., 0., 1., 2., 0., 1., 2.]
        );
        assert_eq!(
            values(v.repeat_interleave(2, 0).unwrap()),
            [0., 0., 1., 1., 2., 2.]
        );
        assert_eq!(
            values(v.pad(&[[2, 1]], PadMode::Reflect).unwrap()),
            [2., 1., 0., 1., 2., 1.]
        );
        assert_eq!(
            values(v.pad(&[[1, 2]], PadMode::Replicate).unwrap()),
            [0., 0., 1., 2., 2., 2.]
        );
        assert_eq!(
            values(v.pad(&[[1, 0]], PadMode::Constant(9.0)).unwrap()),
            [9., 0., 1., 2.]
        );
        assert!(v.pad(&[[3, 0]], PadMode::Reflect).is_err());
        assert_eq!(
            values(v.diag(1).unwrap()),
            [
                0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 2., 0., 0., 0., 0.
            ]
        );
        let m = iota(&[3, 4]);
        assert_eq!(values(m.diag(0).unwrap()), [0., 5., 10.]);
        assert_eq!(values(m.diag(-1).unwrap()), [4., 9.]);
        let img = iota(&[1, 1, 2, 2]);
        assert_eq!(
            values(img.upsample_nearest2d([3, 4]).unwrap()),
            [0., 0., 1., 1., 0., 0., 1., 1., 2., 2., 3., 3.]
        );
        assert_eq!(
            values(img.upsample_bilinear2d([2, 4]).unwrap()),
            [0., 0.25, 0.75, 1., 2., 2.25, 2.75, 3.]
        );
        let a = iota(&[2, 3]);
        let b = iota(&[3, 2]);
        let want = values(a.matmul(&b).unwrap());
        assert_eq!(
            values(Tensor::einsum("ij,jk->ik", &[a.clone(), b.clone()]).unwrap()),
            want
        );
        assert_eq!(
            values(Tensor::einsum("ij,jk", &[a.clone(), b.clone()]).unwrap()),
            want
        );
        assert_eq!(
            values(Tensor::einsum("ij->j", from_ref(&a)).unwrap()),
            [3., 5., 7.]
        );
        assert_eq!(
            values(Tensor::einsum("ij->ji", from_ref(&a)).unwrap()),
            values(a.transpose(0, 1).unwrap().contiguous().unwrap())
        );
        assert!(matches!(
            Tensor::einsum("ii->i", &[iota(&[2, 2])]),
            Err(TensorError::Einsum(EinsumError::RepeatedLabel('i')))
        ));
        assert!(matches!(
            Tensor::einsum("ij,jk->ik", &[a.clone(), a]),
            Err(TensorError::Einsum(EinsumError::ExtentMismatch {
                label: 'j',
                ..
            }))
        ));
    }

    #[test]
    fn pixel_shuffle_interleaves_channels_and_inverts() {
        let x = iota(&[1, 4, 2, 2]);
        let up = x.pixel_shuffle(2).unwrap();
        assert_eq!(up.dims(), [1, 1, 4, 4]);
        assert_eq!(values(up.clone())[..8], [0., 4., 1., 5., 8., 12., 9., 13.]);
        assert_eq!(up.pixel_unshuffle(2).unwrap().dims(), x.dims());
        assert_eq!(values(up.pixel_unshuffle(2).unwrap()), values(x.clone()));
        assert!(x.pixel_shuffle(3).is_err());
        assert!(x.pixel_unshuffle(0).is_err());
        let input = [input(&[2, 8, 3, 4], 56, -1.0, 1.0)];
        let op = |v: &[Var]| v[0].pixel_shuffle(2)?.exp()?.pixel_unshuffle(2);
        check_numeric(&op, &input, 1e-6);
        check_device(&op, &input, DType::F32, 1e-4);
    }

    #[test]
    fn shape_compositions_match_finite_differences() {
        let x = [input(&[2, 3, 4], 51, -1.0, 1.0)];
        let w = |v: &[Var]| v[0].exp();
        check_numeric(&|v| w(v)?.tile(&[2, 1, 1, 2]), &x, 1e-6);
        check_numeric(&|v| w(v)?.repeat_interleave(3, 1), &x, 1e-6);
        for mode in [PadMode::Constant(0.5), PadMode::Reflect, PadMode::Replicate] {
            check_numeric(&|v| w(v)?.pad(&[[1, 2], [2, 1]], mode), &x, 1e-6);
        }
        check_numeric(&|v| v[0].reshape(&[6, 4])?.diag(1), &x, 1e-6);
        check_numeric(
            &|v| v[0].reshape(&[24])?.narrow(0, 4, 0)?.diag(-1),
            &x,
            1e-6,
        );
        let img = [input(&[1, 2, 3, 4], 52, -1.0, 1.0)];
        check_numeric(&|v| w(v)?.upsample_nearest2d([5, 7]), &img, 1e-6);
        check_numeric(&|v| w(v)?.upsample_bilinear2d([5, 7]), &img, 1e-6);
        check_numeric(&|v| w(v)?.upsample_bilinear2d([2, 3]), &img, 1e-6);
        let three = [
            input(&[2, 3, 4], 53, -1.0, 1.0),
            input(&[2, 4, 5], 54, -1.0, 1.0),
            input(&[5, 3], 55, -1.0, 1.0),
        ];
        check_numeric(&|v| Var::einsum("bij,bjk,kl->bil", v), &three, 1e-6);
        check_numeric(&|v| Var::einsum("bij,bjk,kc->c", v), &three, 1e-6);
        check_numeric(&|v| Var::einsum("bij,bjk->ki", v), &three[..2], 1e-6);
        let op = |v: &[Var]| {
            Var::einsum("bij,bjk->bik", &v[..2])?
                .pad(&[[1, 1], [0, 2]], PadMode::Reflect)?
                .unsqueeze(0)?
                .upsample_bilinear2d([4, 9])?
                .add(&v[2].diag(0)?.repeat_interleave(3, 0)?.tile(&[4, 1])?)
        };
        check_device(&op, &three, DType::F32, 1e-4);
    }
}
