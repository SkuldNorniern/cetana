use numina::{DType, NuminaError};

use crate::autodiff::error::{AutodiffError, AutodiffResult};
use crate::autodiff::var::{Var, Window};
use crate::tensor::{Tensor, TensorError, TensorResult, chunk_sizes};

/// Gradient of `reshape` for an input of `dims`.
pub(crate) fn reshape_vjp(g: &Tensor, dims: &[usize]) -> TensorResult<Tensor> {
    g.reshape(dims)
}

/// Gradient of `permute(perm)`.
pub(crate) fn permute_vjp(g: &Tensor, perm: &[usize]) -> TensorResult<Tensor> {
    let mut inverse = vec![0; perm.len()];
    for (at, &axis) in perm.iter().enumerate() {
        inverse[axis] = at;
    }
    g.permute(&inverse)
}

/// Gradient of `slice` for an input of `dims`.
pub(crate) fn slice_vjp(
    g: &Tensor,
    dims: &[usize],
    axis: usize,
    start: usize,
    end: usize,
    step: usize,
) -> TensorResult<Tensor> {
    g.scatter_slice(dims, axis, start, end, step)
}

/// Gradient of `gather` for a source of `dims`.
pub(crate) fn gather_vjp(
    g: &Tensor,
    axis: usize,
    index: &Tensor,
    dims: &[usize],
) -> TensorResult<Tensor> {
    g.scatter_add(axis, index, dims)
}

impl Var {
    /// View with another shape.
    pub fn reshape(&self, shape: &[usize]) -> AutodiffResult<Var> {
        let value = self.value().reshape(shape)?;
        let dims = self.dims();
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(reshape_vjp(g, &dims)?)])
        }))
    }

    /// View with dimensions reordered.
    pub fn permute(&self, perm: &[usize]) -> AutodiffResult<Var> {
        let value = self.value().permute(perm)?;
        let perm = perm.to_vec();
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(permute_vjp(g, &perm)?)])
        }))
    }

    /// View with two dimensions swapped.
    pub fn transpose(&self, a: usize, b: usize) -> AutodiffResult<Var> {
        let value = self.value().transpose(a, b)?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.transpose(a, b)?)])
        }))
    }

    /// View of `start..end` with `step` along `axis`.
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> AutodiffResult<Var> {
        let value = self.value().slice(axis, start, end, step)?;
        let dims = self.dims();
        let rule = move |g: &Tensor| Ok(vec![Some(slice_vjp(g, &dims, axis, start, end, step)?)]);
        if step == 1 {
            let window = Window { axis, start, end };
            return Ok(Var::from_window(value, self, window, rule));
        }
        Ok(Var::from_op(value, &[self], rule))
    }

    /// View of `len` elements from `start` along `axis`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> AutodiffResult<Var> {
        self.slice(axis, start, start.saturating_add(len), 1)
    }

    /// Join `parts` along `axis`.
    pub fn cat(parts: &[Var], axis: usize) -> AutodiffResult<Var> {
        let values: Vec<Tensor> = parts.iter().map(Var::value).collect();
        let value = Tensor::cat(&values, axis)?;
        let lens: Vec<usize> = parts.iter().map(|part| part.dims()[axis]).collect();
        let inputs: Vec<&Var> = parts.iter().collect();
        Ok(Var::from_op(value, &inputs, move |g| {
            let mut at = 0;
            lens.iter()
                .map(|&len| {
                    let piece = g.narrow(axis, at, len)?;
                    at += len;
                    Ok(Some(piece))
                })
                .collect()
        }))
    }

    /// Stack `parts` of equal shape along a new `axis`.
    pub fn stack(parts: &[Var], axis: usize) -> AutodiffResult<Var> {
        let lifted = parts
            .iter()
            .map(|part| part.unsqueeze(axis))
            .collect::<AutodiffResult<Vec<Var>>>()?;
        Var::cat(&lifted, axis)
    }

    /// Views of consecutive pieces of `sizes` along `axis`; the sizes must add up to the
    /// extent of the axis.
    pub fn split(&self, sizes: &[usize], axis: usize) -> AutodiffResult<Vec<Var>> {
        let extent = self.dims().get(axis).copied().unwrap_or(0);
        if sizes.iter().sum::<usize>() != extent {
            return Err(TensorError::from(NuminaError::ShapeMismatch {
                expected: vec![extent],
                got: sizes.to_vec(),
            })
            .into());
        }
        let mut at = 0;
        sizes
            .iter()
            .map(|&len| {
                let piece = self.narrow(axis, at, len);
                at += len;
                piece
            })
            .collect()
    }

    /// Views of `chunks` pieces along `axis`, each `ceil(extent / chunks)` long except a
    /// shorter last one.
    pub fn chunk(&self, chunks: usize, axis: usize) -> AutodiffResult<Vec<Var>> {
        let extent = self.dims().get(axis).copied().unwrap_or(0);
        self.split(&chunk_sizes(extent, chunks), axis)
    }

    /// View broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> AutodiffResult<Var> {
        let value = self.value().broadcast_to(shape)?;
        Ok(Var::from_op(value, &[self], |g| Ok(vec![Some(g.clone())])))
    }

    /// View with an extent-1 dimension inserted at `axis`.
    pub fn unsqueeze(&self, axis: usize) -> AutodiffResult<Var> {
        let value = self.value().unsqueeze(axis)?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.squeeze(axis)?)])
        }))
    }

    /// View without the extent-1 dimension at `axis`.
    pub fn squeeze(&self, axis: usize) -> AutodiffResult<Var> {
        let value = self.value().squeeze(axis)?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.unsqueeze(axis)?)])
        }))
    }

    /// Row-major copy when the value has gaps or a broadcast.
    pub fn contiguous(&self) -> AutodiffResult<Var> {
        let value = self.value().contiguous()?;
        Ok(Var::from_op(value, &[self], |g| Ok(vec![Some(g.clone())])))
    }

    /// Value converted to `dtype`; the gradient is converted back.
    pub fn to_dtype(&self, dtype: DType) -> AutodiffResult<Var> {
        let source = self.dtype();
        if dtype == source {
            return Ok(self.clone());
        }
        let float = |d: DType| matches!(d, DType::F16 | DType::BF16 | DType::F32 | DType::F64);
        if self.requires_grad() && !(float(source) && float(dtype)) {
            return Err(AutodiffError::NotFloat { op: "to_dtype" });
        }
        let value = self.value().to_dtype(dtype)?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.to_dtype(source)?)])
        }))
    }

    /// Elements `self[.., index[i, ..], ..]` along `axis`; `index` gets no gradient.
    pub fn gather(&self, axis: usize, index: &Tensor) -> AutodiffResult<Var> {
        let value = self.value().gather(axis, index)?;
        let (dims, index) = (self.dims(), index.clone());
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(gather_vjp(g, axis, &index, &dims)?)])
        }))
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, input};
    use crate::device::Device;
    use crate::tensor::Tensor;

    #[test]
    fn view_rules_match_finite_differences() {
        let x = [input(&[2, 3, 4], 31, -1.0, 1.0)];
        check_numeric(&|v| v[0].reshape(&[6, 4])?.mul_scalar(2.0), &x, 1e-6);
        check_numeric(&|v| v[0].permute(&[2, 0, 1])?.exp(), &x, 1e-6);
        check_numeric(
            &|v| v[0].transpose(0, 2)?.contiguous()?.reshape(&[4, 6]),
            &x,
            1e-6,
        );
        check_numeric(&|v| v[0].slice(2, 1, 4, 2)?.exp(), &x, 1e-6);
        check_numeric(&|v| v[0].narrow(1, 1, 2)?.sigmoid(), &x, 1e-6);
        let split = |v: &[Var]| {
            v[0].narrow(1, 0, 1)?
                .exp()?
                .add(&v[0].narrow(1, 1, 1)?.sigmoid()?)?
                .add(&v[0].narrow(1, 2, 1)?.mul_scalar(3.0)?)?
                .add(&v[0].narrow(1, 1, 1)?.exp()?)
        };
        check_numeric(&split, &x, 1e-6);
        check_numeric(&|v| v[0].unsqueeze(1)?.squeeze(1)?.unsqueeze(3), &x, 1e-6);
        check_numeric(
            &|v| {
                v[0].narrow(0, 0, 1)?
                    .broadcast_to(&[3, 3, 4])?
                    .mul(&v[0].narrow(1, 0, 1)?.broadcast_to(&[3, 3, 4])?)
            },
            &[input(&[1, 3, 4], 32, -1.0, 1.0)],
            1e-6,
        );
    }

    #[test]
    fn joins_and_splits_match_finite_differences() {
        let x = [input(&[2, 3, 4], 36, -1.0, 1.0)];
        let y = [input(&[2, 3, 4], 37, -1.0, 1.0)];
        let both = [x[0].clone(), y[0].clone()];
        for axis in 0..3 {
            check_numeric(
                &|v| Var::cat(&[v[0].exp()?, v[1].clone(), v[0].tanh()?], axis),
                &both,
                1e-6,
            );
            check_numeric(
                &|v| Var::stack(&[v[0].exp()?, v[1].clone()], axis),
                &both,
                1e-6,
            );
        }
        check_numeric(
            &|v| {
                let parts = v[0].chunk(2, 2)?;
                parts[1].exp()?.add(&parts[0].sigmoid()?)
            },
            &x,
            1e-6,
        );
        check_numeric(
            &|v| {
                let parts = v[0].split(&[1, 2], 1)?;
                parts[1].exp()?.add(&parts[0].broadcast_to(&[2, 2, 4])?)
            },
            &x,
            1e-6,
        );
        let op = |v: &[Var]| {
            Var::cat(&[v[0].exp()?, v[1].clone()], 1)?
                .mul(&Var::cat(&[v[1].clone(), v[0].clone()], 1)?)
        };
        check_device(&op, &both, DType::F32, 1e-4);
        let var = Var::new(Tensor::zeros(&[2, 3], DType::F32, &Device::cpu()).unwrap());
        assert!(var.split(&[1, 1], 1).is_err());
        assert!(Var::cat(&[], 0).is_err());
    }

    #[test]
    fn gather_rule_scatters_back() {
        let cpu = Device::cpu();
        let index = Tensor::from_slice(&[2i32, 0, 0, 1, 1, 1], &[2, 3], &cpu).unwrap();
        check_numeric(
            &|v| v[0].gather(1, &index)?.exp(),
            &[input(&[2, 4], 33, -1.0, 1.0)],
            1e-6,
        );
    }

    #[test]
    fn view_rules_agree_on_device() {
        let x = [input(&[2, 3, 4], 34, -1.0, 1.0)];
        let op = |v: &[Var]| {
            let a = v[0].permute(&[1, 0, 2])?.slice(2, 0, 4, 2)?;
            let b = v[0].narrow(1, 1, 2)?.transpose(0, 2)?;
            a.reshape(&[6, 2])?.exp()?.sum(&[1], true)?.add(
                &b.contiguous()?
                    .reshape(&[2, 8])?
                    .sum(&[0], true)?
                    .sum_all()?,
            )
        };
        check_device(&op, &x, DType::F32, 1e-4);
        let mixed = |v: &[Var]| {
            v[0].to_dtype(DType::BF16)?
                .slice(1, 0, 3, 2)?
                .exp()?
                .to_dtype(DType::F32)
        };
        check_device(&mixed, &x, DType::F32, 2e-2);
        let split = |v: &[Var]| {
            v[0].narrow(1, 0, 1)?
                .exp()?
                .add(&v[0].narrow(1, 2, 1)?.mul_scalar(3.0)?)?
                .add(&v[0].narrow(1, 1, 1)?.sigmoid()?)
        };
        check_device(&split, &x, DType::F32, 1e-4);
        check_device(&split, &x, DType::BF16, 5e-2);
        let picked = |v: &[Var]| {
            let index = Tensor::from_slice(&[2i32, 0, 0, 1, 1, 1], &[2, 3], &v[0].device())?;
            v[0].gather(1, &index)?.mul_scalar(2.0)
        };
        check_device(&picked, &[input(&[2, 4], 35, -1.0, 1.0)], DType::F32, 1e-5);
    }
}
