use numina::DType;

use super::dense::Tensor;
use super::error::TensorResult;

/// Element count over `axes` of `dims`.
pub(crate) fn reduced_count(dims: &[usize], axes: &[usize]) -> usize {
    axes.iter()
        .map(|&a| dims.get(a).copied().unwrap_or(1))
        .product()
}

/// Dims after reducing `axes` of `dims`.
pub(crate) fn reduced_dims(dims: &[usize], axes: &[usize], keepdim: bool) -> Vec<usize> {
    dims.iter()
        .enumerate()
        .filter_map(|(i, &d)| match (axes.contains(&i), keepdim) {
            (false, _) => Some(d),
            (true, true) => Some(1),
            (true, false) => None,
        })
        .collect()
}

/// Divisor of a variance with `correction`: `count - correction`, never below zero.
pub(crate) fn variance_divisor(count: usize, correction: usize) -> f64 {
    count.saturating_sub(correction) as f64
}

impl Tensor {
    /// Variance over `axes` divided by `count - correction`; `correction = 1` is the
    /// unbiased estimate.
    pub fn var(&self, axes: &[usize], correction: usize, keepdim: bool) -> TensorResult<Tensor> {
        let centered = self.sub(&self.mean(axes, true)?)?;
        let divisor = variance_divisor(reduced_count(self.dims(), axes), correction);
        centered
            .mul(&centered)?
            .sum(axes, keepdim)?
            .div_scalar(divisor)
    }

    /// Standard deviation over `axes`; see [`var`](Tensor::var).
    pub fn std(&self, axes: &[usize], correction: usize, keepdim: bool) -> TensorResult<Tensor> {
        self.var(axes, correction, keepdim)?.sqrt()
    }

    /// `ln(sum(exp(x)))` over `axes`, shifted by the maximum so it cannot overflow.
    pub fn logsumexp(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        let shift = finite_max(self, axes)?;
        let out = self
            .sub(&shift)?
            .exp()?
            .sum(axes, true)?
            .log()?
            .add(&shift)?;
        out.reshape(&reduced_dims(self.dims(), axes, keepdim))
    }

    /// `p`-norm over `axes`: `sum(|x|^p)^(1/p)`, the largest `|x|` for infinite `p`.
    pub fn norm(&self, p: f64, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        let magnitude = self.abs()?;
        if p == f64::INFINITY {
            return magnitude.max(axes, keepdim);
        }
        if p == 1.0 {
            return magnitude.sum(axes, keepdim);
        }
        if p == 2.0 {
            return self.mul(self)?.sum(axes, keepdim)?.sqrt();
        }
        magnitude
            .pow_scalar(p)?
            .sum(axes, keepdim)?
            .pow_scalar(1.0 / p)
    }

    /// True where any element over `axes` is nonzero.
    pub fn any(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        self.truth(axes, keepdim, true)
    }

    /// True where every element over `axes` is nonzero.
    pub fn all(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        self.truth(axes, keepdim, false)
    }

    fn truth(&self, axes: &[usize], keepdim: bool, any: bool) -> TensorResult<Tensor> {
        let device = self.device();
        if reduced_count(self.dims(), axes) == 0 {
            let dims = reduced_dims(self.dims(), axes, keepdim);
            return Tensor::full(&dims, f64::from(u8::from(!any)), DType::Bool, &device);
        }
        let set = if self.dtype() == DType::Bool {
            self.clone()
        } else {
            self.ne(&Tensor::full(&[1], 0.0, self.dtype(), &device)?)?
        };
        let one = Tensor::full(&[1], 1.0, DType::F32, &device)?;
        let zero = Tensor::full(&[1], 0.0, DType::F32, &device)?;
        let flags = set.where_(&one, &zero)?;
        let folded = if any {
            flags.max(axes, keepdim)?
        } else {
            flags.min(axes, keepdim)?
        };
        folded.gt(&Tensor::full(&[1], 0.5, DType::F32, &device)?)
    }
}

/// Maximum over `axes` kept as unit dims, with infinite maxima replaced by zero so a row
/// of `-inf` gives `-inf` rather than NaN.
pub(crate) fn finite_max(t: &Tensor, axes: &[usize]) -> TensorResult<Tensor> {
    let top = t.max(axes, true)?;
    let zero = Tensor::full(&[1], 0.0, t.dtype(), &t.device())?;
    top.isfinite()?.where_(&top, &zero)
}
