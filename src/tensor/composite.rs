use std::iter::repeat_n;

use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{EinsumError, TensorError, TensorResult};
use super::index::select_index;
use crate::device::Device;

/// How [`pad`](Tensor::pad) fills the new border.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PadMode {
    /// Every new element holds the value.
    Constant(f64),
    /// Mirror the elements next to the edge, not repeating the edge itself.
    Reflect,
    /// Repeat the edge element.
    Replicate,
}

/// The primitives the shared shape compositions are written over, so [`Tensor`] and
/// [`Var`](crate::autodiff::Var) get the same code and the same gradients.
pub(crate) trait Composite: Sized + Clone {
    type Error: From<TensorError>;
    fn extents(&self) -> Vec<usize>;
    fn device_of(&self) -> Device;
    fn dtype_of(&self) -> DType;
    fn lift(value: Tensor) -> Self;
    fn reshape(&self, dims: &[usize]) -> Result<Self, Self::Error>;
    fn broadcast_to(&self, dims: &[usize]) -> Result<Self, Self::Error>;
    fn contiguous(&self) -> Result<Self, Self::Error>;
    fn permute(&self, perm: &[usize]) -> Result<Self, Self::Error>;
    fn sum(&self, axes: &[usize], keepdim: bool) -> Result<Self, Self::Error>;
    fn matmul(&self, rhs: &Self) -> Result<Self, Self::Error>;
    fn add(&self, rhs: &Self) -> Result<Self, Self::Error>;
    fn mul(&self, rhs: &Self) -> Result<Self, Self::Error>;
    fn gather(&self, index: &Tensor, axis: usize) -> Result<Self, Self::Error>;
    fn scatter_add(&self, index: &Tensor, dims: &[usize], axis: usize)
    -> Result<Self, Self::Error>;
    fn div(&self, rhs: &Self) -> Result<Self, Self::Error>;
    fn sub(&self, rhs: &Self) -> Result<Self, Self::Error>;
    fn abs(&self) -> Result<Self, Self::Error>;
    fn sqrt(&self) -> Result<Self, Self::Error>;
    fn pow_scalar(&self, p: f64) -> Result<Self, Self::Error>;
    fn maximum_scalar(&self, s: f64) -> Result<Self, Self::Error>;
    fn max(&self, axes: &[usize], keepdim: bool) -> Result<Self, Self::Error>;
    fn narrow(&self, start: usize, len: usize, axis: usize) -> Result<Self, Self::Error>;
    /// Ascending values along `axis` and the `I32` position each came from.
    fn sort(&self, axis: usize) -> Result<(Self, Tensor), Self::Error>;
    /// The current values, outside of any gradient.
    fn values(&self) -> Tensor;
    fn cat(parts: &[Self], axis: usize) -> Result<Self, Self::Error>;
    fn choose(mask: &Tensor, on_true: &Self, on_false: &Self) -> Result<Self, Self::Error>;
}

impl Composite for Tensor {
    type Error = TensorError;
    fn extents(&self) -> Vec<usize> {
        self.dims().to_vec()
    }
    fn device_of(&self) -> Device {
        self.device()
    }
    fn dtype_of(&self) -> DType {
        self.dtype()
    }
    fn lift(value: Tensor) -> Self {
        value
    }
    fn reshape(&self, dims: &[usize]) -> TensorResult<Self> {
        Tensor::reshape(self, dims)
    }
    fn broadcast_to(&self, dims: &[usize]) -> TensorResult<Self> {
        Tensor::broadcast_to(self, dims)
    }
    fn contiguous(&self) -> TensorResult<Self> {
        Tensor::contiguous(self)
    }
    fn permute(&self, perm: &[usize]) -> TensorResult<Self> {
        Tensor::permute(self, perm)
    }
    fn sum(&self, axes: &[usize], keepdim: bool) -> TensorResult<Self> {
        Tensor::sum(self, axes, keepdim)
    }
    fn matmul(&self, rhs: &Self) -> TensorResult<Self> {
        Tensor::matmul(self, rhs)
    }
    fn add(&self, rhs: &Self) -> TensorResult<Self> {
        Tensor::add(self, rhs)
    }
    fn mul(&self, rhs: &Self) -> TensorResult<Self> {
        Tensor::mul(self, rhs)
    }
    fn gather(&self, index: &Tensor, axis: usize) -> TensorResult<Self> {
        Tensor::gather(self, index, axis)
    }
    fn scatter_add(&self, index: &Tensor, dims: &[usize], axis: usize) -> TensorResult<Self> {
        Tensor::scatter_add(self, index, dims, axis)
    }
    fn div(&self, rhs: &Self) -> TensorResult<Self> {
        Tensor::div(self, rhs)
    }
    fn sub(&self, rhs: &Self) -> TensorResult<Self> {
        Tensor::sub(self, rhs)
    }
    fn abs(&self) -> TensorResult<Self> {
        Tensor::abs(self)
    }
    fn sqrt(&self) -> TensorResult<Self> {
        Tensor::sqrt(self)
    }
    fn pow_scalar(&self, p: f64) -> TensorResult<Self> {
        Tensor::pow_scalar(self, p)
    }
    fn maximum_scalar(&self, s: f64) -> TensorResult<Self> {
        Tensor::maximum_scalar(self, s)
    }
    fn max(&self, axes: &[usize], keepdim: bool) -> TensorResult<Self> {
        Tensor::max(self, axes, keepdim)
    }
    fn narrow(&self, start: usize, len: usize, axis: usize) -> TensorResult<Self> {
        Tensor::narrow(self, start, len, axis)
    }
    fn sort(&self, axis: usize) -> TensorResult<(Self, Tensor)> {
        Tensor::sort(self, axis, false)
    }
    fn values(&self) -> Tensor {
        self.clone()
    }
    fn cat(parts: &[Self], axis: usize) -> TensorResult<Self> {
        Tensor::cat(parts, axis)
    }
    fn choose(mask: &Tensor, on_true: &Self, on_false: &Self) -> TensorResult<Self> {
        mask.select(on_true, on_false)
    }
}

fn axis_extent(dims: &[usize], axis: usize) -> TensorResult<usize> {
    dims.get(axis).copied().ok_or(
        NuminaError::AxisOutOfRange {
            axis,
            rank: dims.len(),
        }
        .into(),
    )
}

fn indices(values: &[usize], device: &Device) -> TensorResult<Tensor> {
    let values = values
        .iter()
        .map(|&v| i32::try_from(v).map_err(|_| NuminaError::InvalidOperand { op: "index" }))
        .collect::<Result<Vec<i32>, _>>()?;
    let n = values.len();
    Tensor::from_vec(values, &[n], &Device::cpu())?.to(device)
}

fn index_select<T: Composite>(x: &T, axis: usize, picks: &[usize]) -> Result<T, T::Error> {
    let index = indices(picks, &x.device_of())?;
    x.gather(&select_index(&x.extents(), axis, &index)?, axis)
}

fn constant<T: Composite>(like: &T, dims: &[usize], value: f64) -> Result<T, T::Error> {
    Ok(T::lift(Tensor::full(
        dims,
        value,
        like.dtype_of(),
        &like.device_of(),
    )?))
}

pub(crate) fn tile<T: Composite>(x: &T, reps: &[usize]) -> Result<T, T::Error> {
    let dims = x.extents();
    let lead = reps
        .len()
        .checked_sub(dims.len())
        .ok_or(NuminaError::RankMismatch {
            expected: dims.len(),
            got: reps.len(),
        })
        .map_err(TensorError::from)?;
    let padded: Vec<usize> = repeat_n(1, lead).chain(dims).collect();
    let (mut lifted, mut spread, mut out) = (Vec::new(), Vec::new(), Vec::new());
    for (&d, &r) in padded.iter().zip(reps) {
        lifted.extend([1, d]);
        spread.extend([r, d]);
        out.push(r * d);
    }
    x.reshape(&lifted)?
        .broadcast_to(&spread)?
        .contiguous()?
        .reshape(&out)
}

pub(crate) fn repeat_interleave<T: Composite>(
    x: &T,
    repeats: usize,
    axis: usize,
) -> Result<T, T::Error> {
    let dims = x.extents();
    let extent = axis_extent(&dims, axis)?;
    let mut lifted = dims.clone();
    lifted.insert(axis + 1, 1);
    let mut spread = dims.clone();
    spread.insert(axis + 1, repeats);
    let mut out = dims;
    out[axis] = extent * repeats;
    x.reshape(&lifted)?
        .broadcast_to(&spread)?
        .contiguous()?
        .reshape(&out)
}

fn border(position: isize, n: usize, mode: PadMode) -> usize {
    let last = n as isize - 1;
    let at = match mode {
        PadMode::Reflect if position < 0 => -position,
        PadMode::Reflect if position > last => 2 * last - position,
        _ => position.clamp(0, last),
    };
    at as usize
}

pub(crate) fn pad<T: Composite>(
    x: &T,
    widths: &[[usize; 2]],
    mode: PadMode,
) -> Result<T, T::Error> {
    let rank = x.extents().len();
    let first = rank
        .checked_sub(widths.len())
        .ok_or(NuminaError::RankMismatch {
            expected: rank,
            got: widths.len(),
        })
        .map_err(TensorError::from)?;
    let mut y = x.clone();
    for (i, &[before, after]) in widths.iter().enumerate() {
        let axis = first + i;
        let dims = y.extents();
        let n = dims[axis];
        if before == 0 && after == 0 {
            continue;
        }
        if let PadMode::Constant(value) = mode {
            let fill = |width: usize| {
                let mut side = dims.clone();
                side[axis] = width;
                constant(&y, &side, value)
            };
            let mut parts = Vec::with_capacity(3);
            if before > 0 {
                parts.push(fill(before)?);
            }
            parts.push(y.clone());
            if after > 0 {
                parts.push(fill(after)?);
            }
            y = T::cat(&parts, axis)?;
            continue;
        }
        if n == 0 || (mode == PadMode::Reflect && (before >= n || after >= n)) {
            return Err(TensorError::InvalidPad {
                axis,
                extent: n,
                before,
                after,
            }
            .into());
        }
        let picks: Vec<usize> = (-(before as isize)..(n + after) as isize)
            .map(|p| border(p, n, mode))
            .collect();
        y = index_select(&y, axis, &picks)?;
    }
    Ok(y)
}

pub(crate) fn diag<T: Composite>(x: &T, offset: isize) -> Result<T, T::Error> {
    let dims = x.extents();
    let shift = offset.unsigned_abs();
    match dims.len() {
        1 => {
            let m = dims[0] + shift;
            let padded = pad(x, &[[0, shift]], PadMode::Constant(0.0))?;
            let mut picks = Vec::with_capacity(m * m);
            let mut keep = Vec::with_capacity(m * m);
            for r in 0..m {
                for c in 0..m {
                    picks.push(r.min(c));
                    keep.push(c as isize - r as isize == offset);
                }
            }
            let spread = index_select(&padded, 0, &picks)?.reshape(&[m, m])?;
            let mask = Tensor::from_vec(keep, &[m, m], &Device::cpu())?.to(&x.device_of())?;
            T::choose(&mask, &spread, &constant(x, &[1], 0.0)?)
        }
        2 => {
            let (rows, cols) = (dims[0], dims[1]);
            let picks: Vec<usize> = (0..rows)
                .filter_map(|r| {
                    let c = r as isize + offset;
                    (c >= 0 && (c as usize) < cols).then(|| r * cols + c as usize)
                })
                .collect();
            index_select(&x.contiguous()?.reshape(&[rows * cols])?, 0, &picks)
        }
        rank => Err(TensorError::from(NuminaError::RankMismatch {
            expected: 2,
            got: rank,
        })
        .into()),
    }
}

fn spatial(x: &[usize], size: [usize; 2]) -> TensorResult<[usize; 2]> {
    if x.len() != 4 {
        return Err(NuminaError::RankMismatch {
            expected: 4,
            got: x.len(),
        }
        .into());
    }
    if size.contains(&0) || x[2] == 0 || x[3] == 0 {
        return Err(TensorError::InvalidWindow {
            op: "upsample",
            input: x.to_vec(),
            kernel: size.to_vec(),
        });
    }
    Ok([x[2], x[3]])
}

pub(crate) fn upsample_nearest2d<T: Composite>(x: &T, size: [usize; 2]) -> Result<T, T::Error> {
    let input = spatial(&x.extents(), size)?;
    let mut y = x.clone();
    for (k, (&from, &to)) in input.iter().zip(&size).enumerate() {
        let picks: Vec<usize> = (0..to).map(|o| o * from / to).collect();
        y = index_select(&y, 2 + k, &picks)?;
    }
    Ok(y)
}

pub(crate) fn upsample_bilinear2d<T: Composite>(x: &T, size: [usize; 2]) -> Result<T, T::Error> {
    let input = spatial(&x.extents(), size)?;
    let mut y = x.clone();
    for (k, (&from, &to)) in input.iter().zip(&size).enumerate() {
        let scale = from as f64 / to as f64;
        let (mut low, mut high, mut w_low, mut w_high) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for o in 0..to {
            let src = ((o as f64 + 0.5) * scale - 0.5).max(0.0);
            let i0 = (src.floor() as usize).min(from - 1);
            let frac = src - i0 as f64;
            low.push(i0);
            high.push((i0 + 1).min(from - 1));
            w_low.push(1.0 - frac);
            w_high.push(frac);
        }
        let shape: Vec<usize> = if k == 0 { vec![to, 1] } else { vec![to] };
        let weight = |w: Vec<f64>| -> TensorResult<T> {
            Ok(T::lift(
                Tensor::from_vec(w, &shape, &Device::cpu())?
                    .to_dtype(y.dtype_of())?
                    .to(&y.device_of())?,
            ))
        };
        let a = index_select(&y, 2 + k, &low)?.mul(&weight(w_low)?)?;
        let b = index_select(&y, 2 + k, &high)?.mul(&weight(w_high)?)?;
        y = a.add(&b)?;
    }
    Ok(y)
}

/// The leading dims and the last three of `x`, checking that `factor` divides the one
/// `split` positions from the end.
fn shuffle_parts(
    op: &'static str,
    x: &[usize],
    factor: usize,
) -> TensorResult<(Vec<usize>, [usize; 3])> {
    let lead = x.len().checked_sub(3).ok_or(NuminaError::RankMismatch {
        expected: 3,
        got: x.len(),
    })?;
    if factor == 0 {
        return Err(NuminaError::InvalidOperand { op }.into());
    }
    Ok((x[..lead].to_vec(), [x[lead], x[lead + 1], x[lead + 2]]))
}

/// The order that keeps `lead` axes first and takes the last five in `tail` order.
fn tail_order(lead: usize, tail: [usize; 5]) -> Vec<usize> {
    (0..lead).chain(tail.map(|i| lead + i)).collect()
}

pub(crate) fn pixel_shuffle<T: Composite>(x: &T, factor: usize) -> Result<T, T::Error> {
    let dims = x.extents();
    let (lead, [c, h, w]) = shuffle_parts("pixel_shuffle", &dims, factor)?;
    let square = factor.saturating_mul(factor);
    if c % square != 0 {
        return Err(TensorError::from(NuminaError::InvalidOperand {
            op: "pixel_shuffle",
        })
        .into());
    }
    let mut split = lead.clone();
    split.extend([c / square, factor, factor, h, w]);
    let mut out = lead.clone();
    out.extend([c / square, h * factor, w * factor]);
    x.contiguous()?
        .reshape(&split)?
        .permute(&tail_order(lead.len(), [0, 3, 1, 4, 2]))?
        .contiguous()?
        .reshape(&out)
}

pub(crate) fn pixel_unshuffle<T: Composite>(x: &T, factor: usize) -> Result<T, T::Error> {
    let dims = x.extents();
    let (lead, [c, h, w]) = shuffle_parts("pixel_unshuffle", &dims, factor)?;
    if h % factor != 0 || w % factor != 0 {
        return Err(TensorError::from(NuminaError::InvalidOperand {
            op: "pixel_unshuffle",
        })
        .into());
    }
    let mut split = lead.clone();
    split.extend([c, h / factor, factor, w / factor, factor]);
    let mut out = lead.clone();
    out.extend([c * factor * factor, h / factor, w / factor]);
    x.contiguous()?
        .reshape(&split)?
        .permute(&tail_order(lead.len(), [0, 2, 4, 1, 3]))?
        .contiguous()?
        .reshape(&out)
}

type Labels = Vec<char>;

fn parse_einsum(equation: &str, operands: usize) -> Result<(Vec<Labels>, Labels), EinsumError> {
    let clean: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
    let (lhs, rhs) = match clean.split_once("->") {
        Some((lhs, rhs)) => (lhs, Some(rhs)),
        None => (clean.as_str(), None),
    };
    let letters = |s: &str| -> Result<Labels, EinsumError> {
        if s.chars().all(|c| c.is_ascii_alphabetic()) {
            Ok(s.chars().collect())
        } else {
            Err(EinsumError::Syntax)
        }
    };
    let inputs = lhs.split(',').map(letters).collect::<Result<Vec<_>, _>>()?;
    if inputs.len() != operands {
        return Err(EinsumError::OperandCount {
            expected: inputs.len(),
            got: operands,
        });
    }
    let output = match rhs {
        Some(rhs) => letters(rhs)?,
        None => {
            let mut once: Labels = inputs
                .iter()
                .flatten()
                .copied()
                .filter(|c| inputs.iter().flatten().filter(|d| *d == c).count() == 1)
                .collect();
            once.sort_unstable();
            once
        }
    };
    for labels in inputs.iter().chain([&output]) {
        for (i, c) in labels.iter().enumerate() {
            if labels[..i].contains(c) {
                return Err(EinsumError::RepeatedLabel(*c));
            }
        }
    }
    if let Some(&c) = output
        .iter()
        .find(|c| !inputs.iter().flatten().any(|d| d == *c))
    {
        return Err(EinsumError::UnknownLabel(c));
    }
    Ok((inputs, output))
}

fn extent_of(labels: &[char], dims: &[usize], c: char) -> usize {
    labels.iter().position(|&d| d == c).map_or(1, |i| dims[i])
}

fn sum_out<T: Composite>(x: &T, labels: &mut Labels, keep: &[char]) -> Result<T, T::Error> {
    let axes: Vec<usize> = (0..labels.len())
        .filter(|&i| !keep.contains(&labels[i]))
        .collect();
    if axes.is_empty() {
        return Ok(x.clone());
    }
    labels.retain(|c| keep.contains(c));
    x.sum(&axes, false)
}

fn contract<T: Composite>(
    a: (&T, &Labels),
    b: (&T, &Labels),
    keep: &[char],
) -> Result<(T, Labels), T::Error> {
    let (da, db) = (a.0.extents(), b.0.extents());
    let pick = |f: &dyn Fn(char) -> bool, from: &Labels| -> Labels {
        from.iter().copied().filter(|&c| f(c)).collect()
    };
    let batch = pick(&|c| b.1.contains(&c) && keep.contains(&c), a.1);
    let inner = pick(&|c| b.1.contains(&c) && !keep.contains(&c), a.1);
    let left = pick(&|c| !b.1.contains(&c), a.1);
    let right = pick(&|c| !a.1.contains(&c), b.1);
    let positions = |order: &[&Labels], labels: &Labels| -> Vec<usize> {
        order
            .iter()
            .flat_map(|group| group.iter())
            .map(|c| labels.iter().position(|d| d == c).unwrap_or(0))
            .collect()
    };
    let size = |labels: &Labels, from: &Labels, dims: &[usize]| -> usize {
        labels.iter().map(|&c| extent_of(from, dims, c)).product()
    };
    let (nb, nl, nk, nr) = (
        size(&batch, a.1, &da),
        size(&left, a.1, &da),
        size(&inner, a.1, &da),
        size(&right, b.1, &db),
    );
    let lhs =
        a.0.permute(&positions(&[&batch, &left, &inner], a.1))?
            .reshape(&[nb, nl, nk])?;
    let rhs =
        b.0.permute(&positions(&[&batch, &inner, &right], b.1))?
            .reshape(&[nb, nk, nr])?;
    let mut dims: Vec<usize> = batch.iter().map(|&c| extent_of(a.1, &da, c)).collect();
    dims.extend(left.iter().map(|&c| extent_of(a.1, &da, c)));
    dims.extend(right.iter().map(|&c| extent_of(b.1, &db, c)));
    let labels: Labels = batch.into_iter().chain(left).chain(right).collect();
    Ok((lhs.matmul(&rhs)?.reshape(&dims)?, labels))
}

pub(crate) fn einsum<T: Composite>(equation: &str, operands: &[T]) -> Result<T, T::Error> {
    let (inputs, output) = parse_einsum(equation, operands.len()).map_err(TensorError::from)?;
    let mut extents: Vec<(char, usize)> = Vec::new();
    for (k, (labels, x)) in inputs.iter().zip(operands).enumerate() {
        let dims = x.extents();
        if dims.len() != labels.len() {
            return Err(TensorError::from(EinsumError::RankMismatch {
                operand: k,
                labels: labels.len(),
                rank: dims.len(),
            })
            .into());
        }
        for (&c, &d) in labels.iter().zip(&dims) {
            match extents.iter().find(|(e, _)| *e == c) {
                Some(&(_, first)) if first != d => {
                    return Err(TensorError::from(EinsumError::ExtentMismatch {
                        label: c,
                        first,
                        other: d,
                    })
                    .into());
                }
                Some(_) => {}
                None => extents.push((c, d)),
            }
        }
    }
    let needed_after = |k: usize| -> Labels {
        inputs[k + 1..]
            .iter()
            .flatten()
            .chain(&output)
            .copied()
            .collect()
    };
    let Some(first) = operands.first() else {
        return Err(TensorError::from(EinsumError::Syntax).into());
    };
    let mut labels = inputs[0].clone();
    let mut acc = sum_out(first, &mut labels, &needed_after(0))?;
    for k in 1..operands.len() {
        let later = needed_after(k);
        let mut own = inputs[k].clone();
        let mut keep_b = later.clone();
        keep_b.extend(&labels);
        let b = sum_out(&operands[k], &mut own, &keep_b)?;
        let (next, next_labels) = contract((&acc, &labels), (&b, &own), &later)?;
        acc = next;
        labels = next_labels;
    }
    acc = sum_out(&acc, &mut labels, &output)?;
    let perm: Vec<usize> = output
        .iter()
        .map(|c| labels.iter().position(|d| d == c).unwrap_or(0))
        .collect();
    acc.permute(&perm)
}

impl Tensor {
    /// `self` repeated `reps[i]` times along each axis, `reps` padded with leading ones
    /// on the tensor side when longer than the rank.
    pub fn tile(&self, reps: &[usize]) -> TensorResult<Tensor> {
        tile(self, reps)
    }

    /// Each element repeated `repeats` times in place along `axis`.
    pub fn repeat_interleave(&self, repeats: usize, axis: usize) -> TensorResult<Tensor> {
        repeat_interleave(self, repeats, axis)
    }

    /// `self` with `widths[i] = [before, after]` new elements on the `i`-th of the last
    /// `widths.len()` axes.
    pub fn pad(&self, widths: &[[usize; 2]], mode: PadMode) -> TensorResult<Tensor> {
        pad(self, widths, mode)
    }

    /// A matrix with a rank-1 `self` on diagonal `offset`, or diagonal `offset` of a
    /// matrix as a rank-1 tensor.
    pub fn diag(&self, offset: isize) -> TensorResult<Tensor> {
        diag(self, offset)
    }

    /// `[n, c, h, w]` resized to `size` by repeating the nearest input element.
    pub fn upsample_nearest2d(&self, size: [usize; 2]) -> TensorResult<Tensor> {
        upsample_nearest2d(self, size)
    }

    /// `[n, c, h, w]` resized to `size` by bilinear interpolation with half-pixel
    /// centers, as `align_corners = false`.
    pub fn upsample_bilinear2d(&self, size: [usize; 2]) -> TensorResult<Tensor> {
        upsample_bilinear2d(self, size)
    }

    /// `[.., c * r * r, h, w]` rearranged to `[.., c, h * r, w * r]`, as PyTorch's
    /// `pixel_shuffle`.
    pub fn pixel_shuffle(&self, factor: usize) -> TensorResult<Tensor> {
        pixel_shuffle(self, factor)
    }

    /// The inverse of [`pixel_shuffle`](Tensor::pixel_shuffle).
    pub fn pixel_unshuffle(&self, factor: usize) -> TensorResult<Tensor> {
        pixel_unshuffle(self, factor)
    }

    /// Sum of products over the labels of `equation`, such as `"bij,bjk->bik"`; pairs of
    /// operands contract through one batched matmul.
    pub fn einsum(equation: &str, operands: &[Tensor]) -> TensorResult<Tensor> {
        einsum(equation, operands)
    }
}
