use numina::DType;

use super::composite::Composite;
use super::dense::Tensor;
use super::error::{TensorError, TensorResult};

/// How [`Tensor::scatter_reduce`] combines the elements that reach one position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScatterReduce {
    Sum,
    Prod,
    Mean,
    Amax,
    Amin,
}

fn scalar(like: &Tensor, value: f64) -> TensorResult<Tensor> {
    Tensor::full(&[1], value, like.dtype(), &like.device())
}

/// 1 where `mask`, else 0, in the dtype of `like`.
fn indicator(mask: &Tensor, like: &Tensor) -> TensorResult<Tensor> {
    mask.select(&scalar(like, 1.0)?, &scalar(like, 0.0)?)
}

/// `b` where it beats `a` or is NaN, else `a`.
fn pick(a: &Tensor, b: &Tensor, max: bool) -> TensorResult<Tensor> {
    let beats = if max { b.gt(a)? } else { b.lt(a)? };
    let nan = b.ne(b)?;
    nan.select(b, &beats.select(b, a)?)
}

/// Elements of `src` ordered so equal indices are adjacent along `axis`, folded by pointer
/// doubling until the first element of each run holds the fold of the run. Returns the
/// folds, a mask of the run heads and the ordered `I32` index.
fn runs<T: Composite>(
    src: &T,
    axis: usize,
    index: &Tensor,
    combine: impl Fn(&T, &T) -> Result<T, T::Error>,
) -> Result<(T, Tensor, Tensor), T::Error> {
    let (keys, order) = index.to_dtype(DType::F32)?.sort(axis, false)?;
    let n = keys.dims()[axis];
    let mut folded = src.gather(axis, &order)?;
    let mut step = 1;
    while step < n {
        let same = keys
            .narrow(axis, 0, n - step)?
            .eq(&keys.narrow(axis, step, n - step)?)?;
        let head = folded.narrow(axis, 0, n - step)?;
        let both = combine(&head, &folded.narrow(axis, step, n - step)?)?;
        let merged = T::choose(&same, &both, &head)?;
        folded = T::cat(&[merged, folded.narrow(axis, n - step, step)?], axis)?;
        step *= 2;
    }
    let heads = if n < 2 {
        keys.eq(&keys)?
    } else {
        let changes = keys
            .narrow(axis, 1, n - 1)?
            .ne(&keys.narrow(axis, 0, n - 1)?)?;
        let first = scalar(&keys, 1.0)?.broadcast_to(keys.narrow(axis, 0, 1)?.dims())?;
        Tensor::cat(&[first, indicator(&changes, &keys)?], axis)?.gt(&scalar(&keys, 0.5)?)?
    };
    Ok((folded, heads, keys.to_dtype(DType::I32)?))
}

pub(crate) fn scatter_reduce<T: Composite>(
    x: &T,
    axis: usize,
    index: &Tensor,
    src: &T,
    reduce: ScatterReduce,
    include_self: bool,
) -> Result<T, T::Error> {
    let dims = x.extents();
    let like = src.values();
    if like.dims() != index.dims() {
        return Err(TensorError::from(numina::NuminaError::ShapeMismatch {
            expected: index.dims().to_vec(),
            got: like.dims().to_vec(),
        })
        .into());
    }
    let ones = scalar(&like, 1.0)?.broadcast_to(like.dims())?;
    let hits = ones.scatter_add(axis, index, &dims)?;
    let hit = hits.gt(&scalar(&like, 0.5)?)?;
    let own = x.values();
    match reduce {
        ScatterReduce::Sum => {
            let total = src.scatter_add(axis, index, &dims)?;
            if include_self {
                x.add(&total)
            } else {
                T::choose(&hit, &total, x)
            }
        }
        ScatterReduce::Mean => {
            let mut total = src.scatter_add(axis, index, &dims)?;
            let mut count = hits;
            if include_self {
                total = total.add(x)?;
                count = count.add(&scalar(&like, 1.0)?)?;
            } else {
                count = hit.select(&count, &scalar(&like, 1.0)?)?;
            }
            let mean = total.div(&T::lift(count))?;
            T::choose(&hit, &mean, x)
        }
        ScatterReduce::Prod => {
            let (folded, heads, ordered) = runs(src, axis, index, |a, b| a.mul(b))?;
            let zero = T::lift(scalar(&like, 0.0)?);
            let product = T::choose(&heads, &folded, &zero)?.scatter_add(axis, &ordered, &dims)?;
            let product = if include_self {
                x.mul(&product)?
            } else {
                product
            };
            T::choose(&hit, &product, x)
        }
        ScatterReduce::Amax | ScatterReduce::Amin => {
            let max = reduce == ScatterReduce::Amax;
            let (folded, heads, ordered) = runs(&like, axis, index, |a, b| pick(a, b, max))?;
            let zero = scalar(&like, 0.0)?;
            let mut best = heads
                .select(&folded, &zero)?
                .scatter_add(axis, &ordered, &dims)?;
            if include_self {
                best = pick(&own, &best, max)?;
            }
            let best = hit.select(&best, &own)?;
            let ties = |t: &Tensor, to: &Tensor| -> TensorResult<Tensor> {
                let nan = indicator(&t.ne(t)?, t)?.mul(&indicator(&to.ne(to)?, t)?)?;
                indicator(&t.eq(to)?, t)?.add(&nan)?.gt(&scalar(t, 0.5)?)
            };
            let from_src = ties(&like, &best.gather(axis, index)?)?;
            let mut from_self = ties(&own, &best)?;
            if !include_self {
                from_self = indicator(&from_self, &own)?
                    .mul(&indicator(&hit, &own)?.neg()?.add_scalar(1.0)?)?
                    .gt(&scalar(&own, 0.5)?)?;
            }
            let count = indicator(&from_src, &like)?
                .scatter_add(axis, index, &dims)?
                .add(&indicator(&from_self, &own)?)?;
            let zero = T::lift(zero);
            let shared = T::choose(&from_src, src, &zero)?.scatter_add(axis, index, &dims)?;
            T::choose(&from_self, x, &zero)?
                .add(&shared)?
                .div(&T::lift(count))
        }
    }
}

impl Tensor {
    /// `self` with the elements of `src` reduced into the positions `index` names along
    /// `axis`, as PyTorch's `scatter_reduce`. `src` has the shape of `index`; positions
    /// that nothing reaches keep their value. `include_self` counts the value of `self`
    /// among the reduced ones. The gradient of `Amax` and `Amin` is split evenly between
    /// tied elements, `self` included.
    pub fn scatter_reduce(
        &self,
        axis: usize,
        index: &Tensor,
        src: &Tensor,
        reduce: ScatterReduce,
        include_self: bool,
    ) -> TensorResult<Tensor> {
        scatter_reduce(self, axis, index, src, reduce, include_self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, input};
    use crate::device::Device;

    const ALL: [ScatterReduce; 5] = [
        ScatterReduce::Sum,
        ScatterReduce::Prod,
        ScatterReduce::Mean,
        ScatterReduce::Amax,
        ScatterReduce::Amin,
    ];

    #[test]
    fn scatter_reduce_matches_torch_values() {
        let cpu = Device::cpu();
        let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[4], &cpu).unwrap();
        let src = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[6], &cpu).unwrap();
        let index = Tensor::from_slice(&[0i32, 1, 0, 1, 2, 1], &[6], &cpu).unwrap();
        let run = |reduce, include| {
            x.scatter_reduce(0, &index, &src, reduce, include)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        };
        assert_eq!(run(ScatterReduce::Sum, true), [5.0, 14.0, 8.0, 4.0]);
        assert_eq!(run(ScatterReduce::Sum, false), [4.0, 12.0, 5.0, 4.0]);
        assert_eq!(run(ScatterReduce::Prod, true), [3.0, 96.0, 15.0, 4.0]);
        assert_eq!(run(ScatterReduce::Prod, false), [3.0, 48.0, 5.0, 4.0]);
        assert_eq!(run(ScatterReduce::Mean, true), [5.0 / 3.0, 3.5, 4.0, 4.0]);
        assert_eq!(run(ScatterReduce::Mean, false), [2.0, 4.0, 5.0, 4.0]);
        assert_eq!(run(ScatterReduce::Amax, true), [3.0, 6.0, 5.0, 4.0]);
        assert_eq!(run(ScatterReduce::Amin, true), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(run(ScatterReduce::Amin, false), [1.0, 2.0, 5.0, 4.0]);
    }

    #[test]
    fn scatter_reduce_splits_tied_gradients() {
        let cpu = Device::cpu();
        let x = Var::parameter(Tensor::from_slice(&[3.0f32, 9.0], &[2], &cpu).unwrap());
        let src = Var::parameter(Tensor::from_slice(&[3.0f32, 3.0, 1.0], &[3], &cpu).unwrap());
        let index = Tensor::from_slice(&[0i32, 0, 0], &[3], &cpu).unwrap();
        x.scatter_reduce(0, &index, &src, ScatterReduce::Amax, true)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        let third = 1.0f32 / 3.0;
        assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [third, 1.0]);
        assert_eq!(
            src.grad().unwrap().to_vec::<f32>().unwrap(),
            [third, third, 0.0]
        );
    }

    #[test]
    fn scatter_reduce_matches_finite_differences() {
        let inputs = [
            input(&[3, 5], 140, 0.5, 1.5),
            input(&[3, 7], 141, -1.0, 1.0),
        ];
        let picks: Vec<i32> = (0..21).map(|i| (i * 5 + i / 4) % 4).collect();
        for reduce in ALL {
            for include in [true, false] {
                let op = |v: &[Var]| {
                    let index = Tensor::from_slice(&picks, &[3, 7], &v[0].device())?;
                    v[0].scatter_reduce(1, &index, &v[1], reduce, include)
                };
                check_numeric(&op, &inputs, 1e-6);
                check_device(&op, &inputs, DType::F32, 1e-4);
            }
        }
    }
}
