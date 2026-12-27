use numina::{Layout, NuminaError, Shape};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::trace::{Op, record};

/// Elements a roll of `shift` over an axis of `n` moves from the end to the front.
pub(crate) fn roll_split(shift: isize, n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    shift.rem_euclid(n as isize) as usize
}

/// The tensor of `dims` that `parts` already are, side by side along `axis` at `ranges`
/// covering it, when they are views of one storage laid out as slices of a single view.
fn stitched(
    parts: &[Tensor],
    dims: &[usize],
    axis: usize,
    ranges: &[(usize, usize)],
) -> Option<Tensor> {
    let first = parts.first()?;
    let mut order: Vec<usize> = (0..parts.len()).collect();
    order.sort_by_key(|&i| ranges[i].0);
    let mut next = 0;
    for &i in &order {
        if ranges[i].0 != next {
            return None;
        }
        next = ranges[i].1;
    }
    if next != *dims.get(axis)? {
        return None;
    }
    let lead = &parts[order[0]];
    let (s0, o0) = (ranges[order[0]].0, lead.layout.offset());
    let mut step: Option<isize> = None;
    for (part, &(start, end)) in parts.iter().zip(ranges) {
        if !part.shares_storage(first) || part.rank() != dims.len() {
            return None;
        }
        if end - start > 1 {
            let own = part.layout.strides()[axis];
            if step.is_some_and(|s| s != own) {
                return None;
            }
            step = Some(own);
        }
    }
    for (part, &(start, _)) in parts.iter().zip(ranges) {
        let (gap, shift) = (
            start as isize - s0 as isize,
            part.layout.offset() as isize - o0 as isize,
        );
        if gap == 0 {
            if shift != 0 {
                return None;
            }
            continue;
        }
        if shift % gap != 0 || step.is_some_and(|s| s != shift / gap) {
            return None;
        }
        step = Some(shift / gap);
    }
    let step = step.unwrap_or(0);
    if step <= 0 && dims[axis] > 1 {
        return None;
    }
    let mut strides = lead.layout.strides().to_vec();
    for (d, stride) in strides.iter_mut().enumerate() {
        if d == axis {
            *stride = step;
            continue;
        }
        let along: Vec<isize> = parts
            .iter()
            .filter(|_| dims[d] > 1)
            .map(|p| p.layout.strides()[d])
            .collect();
        if along.windows(2).any(|w| w[0] != w[1]) {
            return None;
        }
    }
    let offset = usize::try_from(o0 as isize - s0 as isize * step).ok()?;
    let layout = Layout::from_parts(Shape::try_from(dims).ok()?, strides, offset).ok()?;
    Some(lead.view_of(layout))
}

impl Tensor {
    /// View with another shape; copies only when the strides cannot express it.
    pub fn reshape(&self, shape: &[usize]) -> TensorResult<Tensor> {
        record(
            || Op::Reshape(shape.to_vec()),
            &[self],
            || self.reshape_run(shape),
        )
    }

    fn reshape_run(&self, shape: &[usize]) -> TensorResult<Tensor> {
        let shape = Shape::try_from(shape)?;
        match self.layout.reshape(shape.clone()) {
            Ok(layout) => Ok(self.view_of(layout)),
            Err(NuminaError::NotContiguous) => self.contiguous()?.reshape(shape.dims()),
            Err(error) => Err(error.into()),
        }
    }

    /// View with dimensions reordered.
    pub fn permute(&self, perm: &[usize]) -> TensorResult<Tensor> {
        record(
            || Op::Permute(perm.to_vec()),
            &[self],
            || self.permute_run(perm),
        )
    }

    fn permute_run(&self, perm: &[usize]) -> TensorResult<Tensor> {
        Ok(self.view_of(self.layout.permute(perm)?))
    }

    /// View with two dimensions swapped.
    pub fn transpose(&self, a: usize, b: usize) -> TensorResult<Tensor> {
        record(|| Op::Transpose(a, b), &[self], || self.transpose_run(a, b))
    }

    fn transpose_run(&self, a: usize, b: usize) -> TensorResult<Tensor> {
        Ok(self.view_of(self.layout.transpose(a, b)?))
    }

    /// View of `start..end` with `step` along `axis`.
    pub fn slice(
        &self,
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> TensorResult<Tensor> {
        record(
            || Op::Slice {
                axis,
                start,
                end,
                step,
            },
            &[self],
            || self.slice_run(axis, start, end, step),
        )
    }

    fn slice_run(
        &self,
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> TensorResult<Tensor> {
        Ok(self.view_of(self.layout.slice(axis, start, end, step)?))
    }

    /// View of `len` elements from `start` along `axis`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> TensorResult<Tensor> {
        let end = start.saturating_add(len);
        self.slice(axis, start, end, 1)
    }

    /// View broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> TensorResult<Tensor> {
        record(
            || Op::BroadcastTo(shape.to_vec()),
            &[self],
            || self.broadcast_to_run(shape),
        )
    }

    fn broadcast_to_run(&self, shape: &[usize]) -> TensorResult<Tensor> {
        let shape = Shape::try_from(shape)?;
        Ok(self.view_of(self.layout.broadcast_to(&shape)?))
    }

    /// View with the elements of each of `axes` in reverse order.
    pub fn flip(&self, axes: &[usize]) -> TensorResult<Tensor> {
        record(|| Op::Flip(axes.to_vec()), &[self], || self.flip_run(axes))
    }

    fn flip_run(&self, axes: &[usize]) -> TensorResult<Tensor> {
        let rank = self.rank();
        let mut strides = self.layout.strides().to_vec();
        let mut offset = self.layout.offset();
        let mut seen = vec![false; rank];
        for &axis in axes {
            let flag = seen
                .get_mut(axis)
                .ok_or(NuminaError::AxisOutOfRange { axis, rank })?;
            if *flag {
                return Err(NuminaError::DuplicateAxis { axis }.into());
            }
            *flag = true;
            let last = self.dims()[axis].saturating_sub(1);
            if last == 0 {
                continue;
            }
            let span = strides[axis] * last as isize;
            offset = offset
                .checked_add_signed(span)
                .ok_or(NuminaError::InvalidOperand { op: "flip" })?;
            strides[axis] = -strides[axis];
        }
        let layout = Layout::from_parts(self.shape().clone(), strides, offset)?;
        Ok(self.view_of(layout))
    }

    /// Elements shifted by `shift` places along `axis`, wrapping around the end.
    pub fn roll(&self, shift: isize, axis: usize) -> TensorResult<Tensor> {
        let rank = self.rank();
        let n = *self
            .dims()
            .get(axis)
            .ok_or(NuminaError::AxisOutOfRange { axis, rank })?;
        let s = roll_split(shift, n);
        if s == 0 {
            return Ok(self.clone());
        }
        Tensor::cat(
            &[self.narrow(axis, n - s, s)?, self.narrow(axis, 0, n - s)?],
            axis,
        )
    }

    /// View with an extent-1 dimension inserted at `axis`.
    pub fn unsqueeze(&self, axis: usize) -> TensorResult<Tensor> {
        record(|| Op::Unsqueeze(axis), &[self], || self.unsqueeze_run(axis))
    }

    fn unsqueeze_run(&self, axis: usize) -> TensorResult<Tensor> {
        Ok(self.view_of(self.layout.unsqueeze(axis)?))
    }

    /// View without the extent-1 dimension at `axis`.
    pub fn squeeze(&self, axis: usize) -> TensorResult<Tensor> {
        record(|| Op::Squeeze(axis), &[self], || self.squeeze_run(axis))
    }

    fn squeeze_run(&self, axis: usize) -> TensorResult<Tensor> {
        Ok(self.view_of(self.layout.squeeze(axis)?))
    }

    /// Zero tensor of `dims` with `self` written into the slice `start..end` with `step`
    /// along `axis`: the adjoint of [`slice`](Tensor::slice).
    pub(crate) fn scatter_slice(
        &self,
        dims: &[usize],
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> TensorResult<Tensor> {
        record(
            || Op::ScatterSlice {
                dims: dims.to_vec(),
                axis,
                start,
                end,
                step,
            },
            &[self],
            || self.scatter_slice_run(dims, axis, start, end, step),
        )
    }

    fn scatter_slice_run(
        &self,
        dims: &[usize],
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> TensorResult<Tensor> {
        let target = Layout::contiguous(Shape::try_from(dims)?)?.slice(axis, start, end, step)?;
        if target.shape().dims() != self.dims() {
            return Err(NuminaError::ShapeMismatch {
                expected: target.shape().dims().to_vec(),
                got: self.dims().to_vec(),
            }
            .into());
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::scatter_slice(self, dims, &target);
        }
        let values = super::index::float_values("scatter_slice", self)?;
        let mut out = vec![0.0; dims.iter().product()];
        for (offset, value) in target.offsets().zip(values) {
            out[offset] = value;
        }
        super::index::from_values(out, dims, self.dtype())
    }

    /// Zero tensor of `dims` with `parts[i]` written into `ranges[i]` along `axis` and the
    /// results summed: the adjoint of several [`narrow`](Tensor::narrow) views of one
    /// tensor. Disjoint ranges on a device take one zero fill and one copy per part.
    pub(crate) fn scatter_slices(
        parts: &[Tensor],
        dims: &[usize],
        axis: usize,
        ranges: &[(usize, usize)],
    ) -> TensorResult<Tensor> {
        record(
            || Op::ScatterSlices {
                dims: dims.to_vec(),
                axis,
                ranges: ranges.to_vec(),
            },
            &parts.iter().collect::<Vec<&Tensor>>(),
            || Self::scatter_slices_run(parts, dims, axis, ranges),
        )
    }

    fn scatter_slices_run(
        parts: &[Tensor],
        dims: &[usize],
        axis: usize,
        ranges: &[(usize, usize)],
    ) -> TensorResult<Tensor> {
        let first = parts.first().ok_or(TensorError::EmptyConcat)?;
        if parts.len() != ranges.len() {
            return Err(NuminaError::ShapeMismatch {
                expected: vec![ranges.len()],
                got: vec![parts.len()],
            }
            .into());
        }
        let layout = Layout::contiguous(Shape::try_from(dims)?)?;
        let mut targets = Vec::with_capacity(parts.len());
        for (part, &(start, end)) in parts.iter().zip(ranges) {
            first.same_device(part)?;
            first.same_dtype("scatter_slices", part)?;
            let target = layout.slice(axis, start, end, 1)?;
            if target.shape().dims() != part.dims() {
                return Err(NuminaError::ShapeMismatch {
                    expected: target.shape().dims().to_vec(),
                    got: part.dims().to_vec(),
                }
                .into());
            }
            targets.push(target);
        }
        if let Some(whole) = stitched(parts, dims, axis, ranges) {
            return Ok(whole);
        }
        #[cfg(feature = "gpu")]
        if first.on_gpu() {
            let mut order: Vec<usize> = (0..ranges.len()).collect();
            order.sort_by_key(|&i| ranges[i].0);
            if order.windows(2).all(|w| ranges[w[0]].1 <= ranges[w[1]].0) {
                return super::gpu::scatter_slices(parts, dims, &targets);
            }
        }
        let mut total: Option<Tensor> = None;
        for (part, &(start, end)) in parts.iter().zip(ranges) {
            let next = part.scatter_slice_run(dims, axis, start, end, 1)?;
            total = Some(match total {
                Some(total) => total.add(&next)?,
                None => next,
            });
        }
        total.ok_or(TensorError::EmptyConcat)
    }

    /// This tensor when row-major without gaps, otherwise a row-major copy.
    pub fn contiguous(&self) -> TensorResult<Tensor> {
        record(|| Op::Contiguous, &[self], || self.contiguous_run())
    }

    fn contiguous_run(&self) -> TensorResult<Tensor> {
        if self.is_contiguous() && self.numel() != 0 {
            return Ok(self.clone());
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::contiguous(self);
        }
        Ok(Tensor::from_array(self.to_host_array()?))
    }

    /// Contiguous copy with its own storage, on the same device.
    pub fn copy(&self) -> TensorResult<Tensor> {
        record(|| Op::Copy, &[self], || self.copy_run())
    }

    /// The same values with no derivative: transforms see a constant, so gradients and
    /// tangents through it are zero. Shares storage with `self`.
    pub fn stop_gradient(&self) -> TensorResult<Tensor> {
        record(|| Op::StopGradient, &[self], || Ok(self.clone()))
    }

    fn copy_run(&self) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::copy(self);
        }
        Ok(Tensor::from_array(self.to_host_array()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::trace::{TraceResult, grad, jit, jvp, vmap};
    use numina::DType;
    use std::slice::from_ref;

    fn iota(dims: &[usize]) -> Tensor {
        let n: usize = dims.iter().product();
        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        Tensor::from_vec(data, dims, &Device::cpu()).unwrap()
    }

    #[test]
    fn scatter_slices_of_adjacent_views_is_their_view() {
        let base = iota(&[4, 3, 5]).permute(&[1, 0, 2]).unwrap();
        let parts: Vec<Tensor> = [(2, 4), (0, 1), (1, 2)]
            .iter()
            .map(|&(a, b)| base.narrow(1, a, b - a).unwrap())
            .collect();
        let ranges = [(2, 4), (0, 1), (1, 2)];
        let whole = Tensor::scatter_slices(&parts, base.dims(), 1, &ranges).unwrap();
        assert!(whole.shares_storage(&base));
        assert_eq!(
            whole.contiguous().unwrap().to_vec::<f32>().unwrap(),
            base.contiguous().unwrap().to_vec::<f32>().unwrap()
        );
        let apart = [parts[0].clone(), parts[1].copy().unwrap(), parts[2].clone()];
        let summed = Tensor::scatter_slices(&apart, base.dims(), 1, &ranges).unwrap();
        assert!(!summed.shares_storage(&base));
        assert_eq!(
            summed.to_vec::<f32>().unwrap(),
            base.contiguous().unwrap().to_vec::<f32>().unwrap()
        );
    }

    #[test]
    fn views_share_storage_until_copy_is_needed() {
        let t = iota(&[2, 3]);
        let p = t.transpose(0, 1).unwrap();
        assert!(p.shares_storage(&t) && !p.is_contiguous());
        assert_eq!(p.to_vec::<f32>().unwrap(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        let n = t.narrow(1, 1, 2).unwrap();
        assert!(n.shares_storage(&t));
        assert_eq!(n.to_vec::<f32>().unwrap(), [1.0, 2.0, 4.0, 5.0]);
        let r = t.reshape(&[3, 2]).unwrap();
        assert!(r.shares_storage(&t));
        let r = p.reshape(&[6]).unwrap();
        assert!(!r.shares_storage(&t) && r.is_contiguous());
        assert_eq!(r.to_vec::<f32>().unwrap(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        let b = iota(&[3])
            .unsqueeze(0)
            .unwrap()
            .broadcast_to(&[2, 3])
            .unwrap();
        assert_eq!(b.to_vec::<f32>().unwrap(), [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]);
        assert_eq!(b.unsqueeze(2).unwrap().squeeze(2).unwrap().dims(), [2, 3]);
        assert!(t.reshape(&[4]).is_err());
        let c = p.contiguous().unwrap();
        assert!(c.is_contiguous() && c.layout().offset() == 0);
    }

    #[test]
    fn scatter_slice_is_the_adjoint_of_slice() {
        let t = iota(&[2, 6]);
        let part = t.slice(1, 1, 6, 2).unwrap();
        let back = part.scatter_slice(&[2, 6], 1, 1, 6, 2).unwrap();
        assert_eq!(
            back.to_vec::<f32>().unwrap(),
            [0.0, 1.0, 0.0, 3.0, 0.0, 5.0, 0.0, 7.0, 0.0, 9.0, 0.0, 11.0]
        );
        let flat = t
            .narrow(0, 1, 1)
            .unwrap()
            .scatter_slice(&[3, 6], 0, 2, 3, 1)
            .unwrap();
        assert_eq!(flat.dims(), [3, 6]);
        assert_eq!(
            flat.to_vec::<f32>().unwrap()[12..],
            [6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
        );
        assert!(part.scatter_slice(&[2, 6], 1, 0, 6, 1).is_err());
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap()
    }

    #[test]
    fn stop_gradient_has_zero_derivative_under_every_transform() {
        #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
        let mut devices = vec![Device::cpu()];
        #[cfg(feature = "gpu")]
        devices.extend(Device::default_gpu().ok());
        let half =
            |x: &Tensor| -> TraceResult<Tensor> { Ok(x.mul(&x.stop_gradient()?)?.sum_all()?) };
        for device in devices {
            let x = Tensor::from_slice(&[1.5f32, -2.0, 0.25, 3.0, -0.5, 4.0], &[2, 3], &device)
                .unwrap();
            let want = host(&x);
            let g = grad(|x: &Tensor, (): &()| half(x))(&x, &()).unwrap();
            assert_eq!(host(&g), want);
            let jitted = jit(move |x: &Tensor| grad(|x: &Tensor, (): &()| half(x))(x, &()));
            assert_eq!(host(&jitted.call(&x).unwrap()), want);
            let ones = Tensor::ones(&[2, 3], DType::F32, &device).unwrap();
            let (_, tangents) = jvp(
                |v: &[Tensor]| -> TraceResult<Vec<Tensor>> { Ok(vec![half(&v[0])?]) },
                from_ref(&x),
                from_ref(&ones),
            )
            .unwrap();
            let total: f32 = want.iter().sum();
            assert_eq!(host(&tangents[0]), [total]);
            let rows = vmap(
                |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
                    Ok(vec![grad(|x: &Tensor, (): &()| half(x))(&v[0], &())?])
                },
                &[Some(0)],
                &[0],
            )(from_ref(&x))
            .unwrap();
            assert_eq!(host(&rows[0]), want);
        }
    }
}
