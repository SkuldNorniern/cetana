use numina::{DType, NuminaError};

use crate::autodiff::error::{AutodiffError, AutodiffResult};
use crate::autodiff::var::{Var, Window};
use crate::tensor::{Tensor, TensorError, along_axis_dims, chunk_sizes, roll_split, select_index};
use crate::trace::Op;

impl Var {
    /// View with another shape.
    pub fn reshape(&self, shape: &[usize]) -> AutodiffResult<Var> {
        let value = self.value().reshape(shape)?;
        Ok(Var::recorded(
            Op::Reshape(shape.to_vec()),
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
    }

    /// View with dimensions reordered.
    pub fn permute(&self, perm: &[usize]) -> AutodiffResult<Var> {
        let value = self.value().permute(perm)?;
        Ok(Var::recorded(
            Op::Permute(perm.to_vec()),
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
    }

    /// View with two dimensions swapped.
    pub fn transpose(&self, a: usize, b: usize) -> AutodiffResult<Var> {
        let value = self.value().transpose(a, b)?;
        Ok(Var::recorded(
            Op::Transpose(a, b),
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
    }

    /// View of `start..end` with `step` along `axis`.
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> AutodiffResult<Var> {
        let value = self.value().slice(axis, start, end, step)?;
        let window = (step == 1).then_some(Window { axis, start, end });
        let op = Op::Slice {
            axis,
            start,
            end,
            step,
        };
        Ok(Var::recorded(
            op,
            &[self],
            vec![self.value()],
            vec![value],
            window,
        ))
    }

    /// View of `len` elements from `start` along `axis`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> AutodiffResult<Var> {
        self.slice(axis, start, start.saturating_add(len), 1)
    }

    /// Join `parts` along `axis`.
    pub fn cat(parts: &[Var], axis: usize) -> AutodiffResult<Var> {
        let values: Vec<Tensor> = parts.iter().map(Var::value).collect();
        let value = Tensor::cat(&values, axis)?;
        let inputs: Vec<&Var> = parts.iter().collect();
        let op = if axis == 0 {
            Op::Cat0
        } else {
            let mut at = 0;
            let ranges = parts
                .iter()
                .map(|part| {
                    let range = (at, at + part.dims()[axis]);
                    at = range.1;
                    range
                })
                .collect();
            Op::ScatterSlices {
                dims: value.dims().to_vec(),
                axis,
                ranges,
            }
        };
        Ok(Var::recorded(op, &inputs, values, vec![value], None))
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
        Ok(Var::recorded(
            Op::BroadcastTo(shape.to_vec()),
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
    }

    /// View with the elements of each of `axes` in reverse order.
    pub fn flip(&self, axes: &[usize]) -> AutodiffResult<Var> {
        let value = self.value().flip(axes)?;
        Ok(Var::recorded(
            Op::Flip(axes.to_vec()),
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
    }

    /// Elements shifted by `shift` places along `axis`, wrapping around the end.
    pub fn roll(&self, shift: isize, axis: usize) -> AutodiffResult<Var> {
        let n = self.dims().get(axis).copied().unwrap_or(0);
        let s = roll_split(shift, n);
        if s == 0 {
            return Ok(self.clone());
        }
        Var::cat(
            &[self.narrow(axis, n - s, s)?, self.narrow(axis, 0, n - s)?],
            axis,
        )
    }

    /// View with an extent-1 dimension inserted at `axis`.
    pub fn unsqueeze(&self, axis: usize) -> AutodiffResult<Var> {
        let value = self.value().unsqueeze(axis)?;
        Ok(Var::recorded(
            Op::Unsqueeze(axis),
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
    }

    /// View without the extent-1 dimension at `axis`.
    pub fn squeeze(&self, axis: usize) -> AutodiffResult<Var> {
        let value = self.value().squeeze(axis)?;
        Ok(Var::recorded(
            Op::Squeeze(axis),
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
    }

    /// Row-major copy when the value has gaps or a broadcast.
    pub fn contiguous(&self) -> AutodiffResult<Var> {
        let value = self.value().contiguous()?;
        Ok(Var::recorded(
            Op::Contiguous,
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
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
        Ok(Var::recorded(
            Op::ToDType(dtype),
            &[self],
            vec![self.value()],
            vec![value],
            None,
        ))
    }

    /// Elements `self[.., index[i, ..], ..]` along `axis`; `index` gets no gradient.
    pub fn gather(&self, axis: usize, index: &Tensor) -> AutodiffResult<Var> {
        let value = self.value().gather(axis, index)?;
        let index_var = Var::new(index.clone());
        Ok(Var::recorded(
            Op::Gather(axis),
            &[self, &index_var],
            vec![self.value(), index.clone()],
            vec![value],
            None,
        ))
    }

    /// Zero tensor of `dims` with each element added at `index` along `axis`.
    pub fn scatter_add(&self, axis: usize, index: &Tensor, dims: &[usize]) -> AutodiffResult<Var> {
        let value = self.value().scatter_add(axis, index, dims)?;
        let index_var = Var::new(index.clone());
        Ok(Var::recorded(
            Op::ScatterAdd {
                axis,
                dims: dims.to_vec(),
            },
            &[self, &index_var],
            vec![self.value(), index.clone()],
            vec![value],
            None,
        ))
    }

    /// Slices along `axis` at the positions in the rank-1 `index`.
    pub fn index_select(&self, axis: usize, index: &Tensor) -> AutodiffResult<Var> {
        self.gather(axis, &select_index(&self.dims(), axis, index)?)
    }

    /// [`gather`](Var::gather) with `index` broadcast over every axis but `axis`.
    pub fn take_along_axis(&self, axis: usize, index: &Tensor) -> AutodiffResult<Var> {
        let target = along_axis_dims(&self.dims(), axis, index)?;
        self.gather(axis, &index.broadcast_to(&target)?)
    }

    /// `self` with `src` written at `index` along `axis`; overwritten elements get no
    /// gradient and a position named more than once gets the sum of its sources.
    pub fn scatter(&self, axis: usize, index: &Tensor, src: &Var) -> AutodiffResult<Var> {
        let dims = self.dims();
        let (dtype, device) = (src.dtype(), src.device());
        let ones = Tensor::full(&[1], 1.0, dtype, &device)?.broadcast_to(&src.dims())?;
        let hit =
            ones.scatter_add(axis, index, &dims)?
                .gt(&Tensor::full(&[1], 0.5, dtype, &device)?)?;
        Var::where_(&hit, &src.scatter_add(axis, index, &dims)?, self)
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

    #[test]
    fn flip_and_roll_match_finite_differences() {
        let x = [input(&[2, 3, 4], 38, -1.0, 1.0)];
        check_numeric(&|v| v[0].flip(&[0, 2])?.exp()?.mul(&v[0]), &x, 1e-6);
        check_numeric(&|v| v[0].roll(-5, 2)?.exp()?.mul(&v[0]), &x, 1e-6);
        let op = |v: &[Var]| {
            v[0].flip(&[1])?
                .roll(2, 1)?
                .exp()?
                .mul(&v[0].flip(&[0, 2])?)
        };
        check_device(&op, &x, DType::F32, 1e-5);
        let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[4], &Device::cpu()).unwrap();
        assert_eq!(
            t.flip(&[0]).unwrap().to_vec::<f32>().unwrap(),
            [4.0, 3.0, 2.0, 1.0]
        );
        assert_eq!(
            t.roll(1, 0).unwrap().to_vec::<f32>().unwrap(),
            [4.0, 1.0, 2.0, 3.0]
        );
        assert!(t.flip(&[0, 0]).is_err());
    }

    #[test]
    fn index_selection_matches_finite_differences() {
        let x = [input(&[3, 4], 39, -1.0, 1.0)];
        let both = [x[0].clone(), input(&[2, 4], 40, -1.0, 1.0)];
        let cpu = Device::cpu();
        let pick = Tensor::from_slice(&[2i32, 0, 2], &[3], &cpu).unwrap();
        let rows = Tensor::from_slice(&[1i32, 0, 1, 2, 2, 0, 1, 2], &[2, 4], &cpu).unwrap();
        let along = Tensor::from_slice(&[3i32, 1], &[1, 2], &cpu).unwrap();
        check_numeric(&|v| v[0].index_select(0, &pick)?.exp(), &x, 1e-6);
        check_numeric(&|v| v[0].take_along_axis(1, &along)?.exp(), &x, 1e-6);
        let target = Tensor::from_slice(&[0i32, 2, 1, 1, 2, 1, 0, 0], &[2, 4], &cpu).unwrap();
        check_numeric(&|v| v[0].scatter(0, &target, &v[1].exp()?), &both, 1e-6);
        let on_device = |v: &[Var]| {
            let device = v[0].device();
            let pick = pick.to(&device)?;
            let rows = rows.to(&device)?;
            let target = target.to(&device)?;
            v[0].index_select(0, &pick)?
                .sum(&[0], true)?
                .add(&v[0].scatter(0, &target, &v[1].exp()?)?)?
                .add(&v[0].gather(0, &rows)?.sum(&[0], true)?)
        };
        check_device(&on_device, &both, DType::F32, 1e-5);
        let labels = Tensor::from_slice(&[2i32, 0, 1], &[3], &cpu).unwrap();
        assert_eq!(
            labels
                .one_hot(3, DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        );
        let replaced = Tensor::zeros(&[2, 2], DType::F32, &cpu)
            .unwrap()
            .scatter(
                1,
                &Tensor::from_slice(&[1i32, 0], &[2, 1], &cpu).unwrap(),
                &Tensor::from_slice(&[5.0f32, 7.0], &[2, 1], &cpu).unwrap(),
            )
            .unwrap();
        assert_eq!(replaced.to_vec::<f32>().unwrap(), [0.0, 5.0, 7.0, 0.0]);
    }
}
