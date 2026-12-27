use numina::NuminaError;

use super::composite::Composite;
use super::dense::Tensor;
use super::error::{TensorError, TensorResult};

fn check_order(op: &'static str, p: f64) -> TensorResult<()> {
    if p >= 0.0 {
        Ok(())
    } else {
        Err(NuminaError::InvalidOperand { op }.into())
    }
}

fn scalar<T: Composite>(like: &T, value: f64) -> TensorResult<Tensor> {
    Tensor::full(&[1], value, like.dtype_of(), &like.device_of())
}

/// `x^(1 / p)` with a zero gradient, not an infinite one, where `x` is not positive.
fn root<T: Composite>(x: &T, p: f64) -> Result<T, T::Error> {
    let zero = x.values().le(&scalar(x, 0.0)?)?;
    let safe = T::choose(&zero, &T::lift(scalar(x, 1.0)?), x)?;
    let out = if p == 2.0 {
        safe.sqrt()?
    } else {
        safe.pow_scalar(1.0 / p)?
    };
    T::choose(&zero, &T::lift(scalar(x, 0.0)?), &out)
}

/// The `p`-norm of `x` over `axis`.
fn norm<T: Composite>(x: &T, p: f64, axis: usize, keepdim: bool) -> Result<T, T::Error> {
    if p == f64::INFINITY {
        return x.abs()?.max(&[axis], keepdim);
    }
    if p == 0.0 {
        let values = x.values();
        let nonzero = values
            .ne(&scalar(x, 0.0)?)?
            .select(&scalar(x, 1.0)?, &scalar(x, 0.0)?)?;
        return Ok(T::lift(nonzero.sum(&[axis], keepdim)?));
    }
    if p == 1.0 {
        return x.abs()?.sum(&[axis], keepdim);
    }
    if p == 2.0 {
        return root(&x.mul(x)?.sum(&[axis], keepdim)?, p);
    }
    // The power is taken away from zero, where its slope is infinite for `p < 1`.
    let magnitude = x.abs()?;
    let zero = magnitude.values().eq(&scalar(x, 0.0)?)?;
    let safe = T::choose(&zero, &T::lift(scalar(x, 1.0)?), &magnitude)?;
    let powers = T::choose(&zero, &T::lift(scalar(x, 0.0)?), &safe.pow_scalar(p)?)?;
    root(&powers.sum(&[axis], keepdim)?, p)
}

pub(crate) fn cdist<T: Composite>(x1: &T, x2: &T, p: f64) -> Result<T, T::Error> {
    check_order("cdist", p)?;
    let (a, b) = (x1.extents(), x2.extents());
    let rank = a.len();
    if rank < 2 || b.len() != rank {
        return Err(TensorError::from(NuminaError::RankMismatch {
            expected: rank.max(2),
            got: b.len(),
        })
        .into());
    }
    let (rows, cols, width) = (a[rank - 2], b[rank - 2], a[rank - 1]);
    if a[..rank - 2] != b[..rank - 2] || b[rank - 1] != width {
        return Err(TensorError::from(NuminaError::ShapeMismatch {
            expected: a,
            got: b,
        })
        .into());
    }
    if p == 2.0 {
        let mut swap: Vec<usize> = (0..rank).collect();
        swap.swap(rank - 2, rank - 1);
        let own = |x: &T| x.mul(x)?.sum(&[rank - 1], true);
        let cross = x1.matmul(&x2.permute(&swap)?.contiguous()?)?;
        let squared = own(x1)?
            .add(&own(x2)?.permute(&swap)?)?
            .add(&cross.mul(&T::lift(scalar(x1, -2.0)?))?)?;
        return root(&squared, p);
    }
    let mut left = a[..rank - 2].to_vec();
    let mut right = left.clone();
    left.extend([rows, 1, width]);
    right.extend([1, cols, width]);
    let diff = x1
        .contiguous()?
        .reshape(&left)?
        .sub(&x2.contiguous()?.reshape(&right)?)?;
    norm(&diff, p, rank, false)
}

pub(crate) fn cosine_similarity<T: Composite>(
    a: &T,
    b: &T,
    axis: usize,
    eps: f64,
) -> Result<T, T::Error> {
    let product = a.mul(b)?;
    let dims = product.extents();
    if axis >= dims.len() {
        return Err(TensorError::from(NuminaError::AxisOutOfRange {
            axis,
            rank: dims.len(),
        })
        .into());
    }
    let length = |x: &T| {
        let x = x.broadcast_to(&dims)?;
        x.mul(&x)?
            .sum(&[axis], false)?
            .maximum_scalar(eps * eps)?
            .sqrt()
    };
    product
        .sum(&[axis], false)?
        .div(&length(a)?.mul(&length(b)?)?)
}

pub(crate) fn pairwise_distance<T: Composite>(
    a: &T,
    b: &T,
    p: f64,
    eps: f64,
    keepdim: bool,
) -> Result<T, T::Error> {
    check_order("pairwise_distance", p)?;
    let diff = a.sub(b)?.add(&T::lift(scalar(a, eps)?))?;
    let Some(last) = diff.extents().len().checked_sub(1) else {
        return Err(TensorError::from(NuminaError::RankMismatch {
            expected: 1,
            got: 0,
        })
        .into());
    };
    norm(&diff, p, last, keepdim)
}

impl Tensor {
    /// `p`-norm distances `[.., p, r]` between the rows of `[.., p, m]` `self` and of
    /// `[.., r, m]` `other`. `p = 2` expands the square through one matmul, which loses
    /// relative precision between near-identical rows.
    pub fn cdist(&self, other: &Tensor, p: f64) -> TensorResult<Tensor> {
        cdist(self, other, p)
    }

    /// Cosine of the angle between the vectors along `axis`, each length floored at `eps`.
    pub fn cosine_similarity(&self, other: &Tensor, axis: usize, eps: f64) -> TensorResult<Tensor> {
        cosine_similarity(self, other, axis, eps)
    }

    /// `p`-norm of `self - other + eps` over the last axis.
    pub fn pairwise_distance(
        &self,
        other: &Tensor,
        p: f64,
        eps: f64,
        keepdim: bool,
    ) -> TensorResult<Tensor> {
        pairwise_distance(self, other, p, eps, keepdim)
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, input};
    use crate::device::Device;

    #[test]
    fn distances_match_hand_values_and_stay_finite() {
        let cpu = Device::cpu();
        let a = Tensor::from_slice(&[0.0f32, 0.0, 3.0, 4.0], &[2, 2], &cpu).unwrap();
        let b = Tensor::from_slice(&[3.0f32, 4.0, 0.0, 0.0, 6.0, 8.0], &[3, 2], &cpu).unwrap();
        let floats = |t: Tensor| t.to_vec::<f32>().unwrap();
        assert_eq!(
            floats(a.cdist(&b, 2.0).unwrap()),
            [5.0, 0.0, 10.0, 0.0, 5.0, 5.0]
        );
        assert_eq!(
            floats(a.cdist(&b, 1.0).unwrap()),
            [7.0, 0.0, 14.0, 0.0, 7.0, 7.0]
        );
        assert_eq!(floats(a.cdist(&b, 0.0).unwrap())[..3], [2.0, 0.0, 2.0]);
        assert_eq!(
            floats(a.cdist(&b, f64::INFINITY).unwrap())[..3],
            [4.0, 0.0, 8.0]
        );
        let similar = floats(a.cosine_similarity(&a, 1, 1e-8).unwrap());
        assert_eq!(similar[0], 0.0);
        assert!((similar[1] - 1.0).abs() < 1e-6);
        for p in [0.5, 2.0, 3.0] {
            let x = Var::parameter(a.clone());
            x.cdist(&Var::new(b.clone()), p)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            assert!(floats(x.grad().unwrap()).iter().all(|v| v.is_finite()));
        }
        assert!(a.cdist(&b, -1.0).is_err());
    }

    #[test]
    fn distances_match_finite_differences() {
        let x = [
            input(&[2, 3, 4], 144, -1.0, 1.0),
            input(&[2, 5, 4], 145, -1.0, 1.0),
        ];
        for p in [1.0, 2.0, 3.0, f64::INFINITY] {
            let op = |v: &[Var]| v[0].cdist(&v[1], p);
            check_numeric(&op, &x, 1e-5);
            check_device(&op, &x, DType::F32, 1e-3);
        }
        let y = [
            input(&[3, 4], 146, -1.0, 1.0),
            input(&[3, 4], 147, -1.0, 1.0),
        ];
        let op = |v: &[Var]| {
            v[0].cosine_similarity(&v[1], 1, 1e-8)?
                .add(&v[0].pairwise_distance(&v[1], 2.0, 1e-6, false)?)?
                .add(&v[0].pairwise_distance(&v[1], 3.0, 1e-6, false)?)
        };
        check_numeric(&op, &y, 1e-5);
        check_device(&op, &y, DType::F32, 1e-3);
    }
}
