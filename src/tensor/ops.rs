use numina::DType;
use numina::cpu::{self, BinaryOp, CompareOp, UnaryOp};

use super::dense::Tensor;
use super::error::TensorResult;
use crate::trace::{Op, record};

impl Tensor {
    /// Elementwise `op` with broadcasting; dtypes and devices must match.
    pub(crate) fn binary(&self, op: BinaryOp, rhs: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::Binary(op),
            &[self, rhs],
            || {
                self.same_device(rhs)?;
                self.same_dtype("binary", rhs)?;
                #[cfg(feature = "gpu")]
                if self.on_gpu() {
                    return super::gpu::binary(op, self, rhs);
                }
                Ok(Tensor::from_array(cpu::binary(op, self, rhs)?))
            },
        )
    }

    /// Elementwise `op` with `scalar` converted to this dtype.
    pub(crate) fn binary_scalar(&self, op: BinaryOp, scalar: f64) -> TensorResult<Tensor> {
        record(
            || Op::BinaryScalar(op, scalar),
            &[self],
            || {
                #[cfg(feature = "gpu")]
                if self.on_gpu() {
                    return super::gpu::binary_scalar(op, self, scalar);
                }
                Ok(Tensor::from_array(cpu::binary_scalar(op, self, scalar)?))
            },
        )
    }

    /// Elementwise `op`.
    pub(crate) fn unary(&self, op: UnaryOp) -> TensorResult<Tensor> {
        record(
            || Op::Unary(op),
            &[self],
            || {
                #[cfg(feature = "gpu")]
                if self.on_gpu() {
                    return super::gpu::unary(op, self);
                }
                Ok(Tensor::from_array(cpu::unary(op, self)?))
            },
        )
    }

    /// Elementwise comparison producing a bool tensor.
    pub(crate) fn compare(&self, op: CompareOp, rhs: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::Compare(op),
            &[self, rhs],
            || {
                self.same_device(rhs)?;
                self.same_dtype("compare", rhs)?;
                #[cfg(feature = "gpu")]
                if self.on_gpu() {
                    return super::gpu::compare(op, self, rhs);
                }
                Ok(Tensor::from_array(cpu::compare(op, self, rhs)?))
            },
        )
    }

    /// Elements of `on_true` where this bool tensor is true, else of `on_false`.
    pub fn select(&self, on_true: &Tensor, on_false: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::Where,
            &[self, on_true, on_false],
            || {
                self.same_device(on_true)?;
                self.same_device(on_false)?;
                on_true.same_dtype("where", on_false)?;
                #[cfg(feature = "gpu")]
                if self.on_gpu() {
                    return super::gpu::select(self, on_true, on_false);
                }
                Ok(Tensor::from_array(cpu::select(self, on_true, on_false)?))
            },
        )
    }

    /// Sum with broadcasting.
    pub fn add(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.binary(BinaryOp::Add, rhs)
    }

    /// Difference with broadcasting.
    pub fn sub(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.binary(BinaryOp::Sub, rhs)
    }

    /// Product with broadcasting.
    pub fn mul(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.binary(BinaryOp::Mul, rhs)
    }

    /// Quotient with broadcasting.
    pub fn div(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.binary(BinaryOp::Div, rhs)
    }

    /// Larger of each pair with broadcasting.
    pub fn maximum(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.binary(BinaryOp::Maximum, rhs)
    }

    /// Smaller of each pair with broadcasting.
    pub fn minimum(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.binary(BinaryOp::Minimum, rhs)
    }

    /// `self` to the power `rhs` with broadcasting.
    pub fn pow(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.binary(BinaryOp::Pow, rhs)
    }

    /// Add a scalar.
    pub fn add_scalar(&self, s: f64) -> TensorResult<Tensor> {
        self.binary_scalar(BinaryOp::Add, s)
    }

    /// Subtract a scalar.
    pub fn sub_scalar(&self, s: f64) -> TensorResult<Tensor> {
        self.binary_scalar(BinaryOp::Sub, s)
    }

    /// Multiply by a scalar.
    pub fn mul_scalar(&self, s: f64) -> TensorResult<Tensor> {
        self.binary_scalar(BinaryOp::Mul, s)
    }

    /// Divide by a scalar.
    pub fn div_scalar(&self, s: f64) -> TensorResult<Tensor> {
        self.binary_scalar(BinaryOp::Div, s)
    }

    /// Larger of each element and a scalar.
    pub fn maximum_scalar(&self, s: f64) -> TensorResult<Tensor> {
        self.binary_scalar(BinaryOp::Maximum, s)
    }

    /// Smaller of each element and a scalar.
    pub fn minimum_scalar(&self, s: f64) -> TensorResult<Tensor> {
        self.binary_scalar(BinaryOp::Minimum, s)
    }

    /// Each element to the power `s`.
    pub fn pow_scalar(&self, s: f64) -> TensorResult<Tensor> {
        self.binary_scalar(BinaryOp::Pow, s)
    }

    /// Negation.
    pub fn neg(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Neg)
    }

    /// Absolute value.
    pub fn abs(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Abs)
    }

    /// `e^x`.
    pub fn exp(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Exp)
    }

    /// Natural logarithm.
    pub fn log(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Log)
    }

    /// Square root.
    pub fn sqrt(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Sqrt)
    }

    /// Sine.
    pub fn sin(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Sin)
    }

    /// Cosine.
    pub fn cos(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Cos)
    }

    /// Reciprocal square root, `x^-0.5`.
    pub fn rsqrt(&self) -> TensorResult<Tensor> {
        self.pow_scalar(-0.5)
    }

    /// Each element limited to `low..=high`.
    pub fn clamp(&self, low: f64, high: f64) -> TensorResult<Tensor> {
        self.maximum_scalar(low)?.minimum_scalar(high)
    }

    /// Hyperbolic tangent.
    pub fn tanh(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Tanh)
    }

    /// Logistic sigmoid.
    pub fn sigmoid(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Sigmoid)
    }

    /// `max(x, 0)`.
    pub fn relu(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Relu)
    }

    /// GELU with the tanh approximation.
    pub fn gelu(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Gelu)
    }

    /// `x * sigmoid(x)`.
    pub fn silu(&self) -> TensorResult<Tensor> {
        self.unary(UnaryOp::Silu)
    }

    /// Elementwise `==`.
    pub fn eq(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.compare(CompareOp::Eq, rhs)
    }

    /// Elementwise `!=`.
    pub fn ne(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.compare(CompareOp::Ne, rhs)
    }

    /// Elementwise `<`.
    pub fn lt(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.compare(CompareOp::Lt, rhs)
    }

    /// Elementwise `<=`.
    pub fn le(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.compare(CompareOp::Le, rhs)
    }

    /// Elementwise `>`.
    pub fn gt(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.compare(CompareOp::Gt, rhs)
    }

    /// Elementwise `>=`.
    pub fn ge(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        self.compare(CompareOp::Ge, rhs)
    }

    /// True when the tensor holds a floating point dtype.
    pub fn is_float(&self) -> bool {
        matches!(
            self.dtype,
            DType::F16 | DType::BF16 | DType::F32 | DType::F64
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::tensor::TensorError;

    fn t(data: &[f32], dims: &[usize]) -> Tensor {
        Tensor::from_slice(data, dims, &Device::cpu()).unwrap()
    }

    #[test]
    fn binary_broadcasts_and_matches_numina() {
        let a = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let b = t(&[10.0, 20.0, 30.0], &[3]);
        let sum = a.add(&b).unwrap();
        assert_eq!(sum.dims(), [2, 3]);
        assert_eq!(
            sum.to_vec::<f32>().unwrap(),
            [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
        );
        let direct = cpu::mul(&a, &b).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(a.mul(&b).unwrap().to_vec::<f32>().unwrap(), direct);
        let col = t(&[1.0, 2.0], &[2, 1]);
        let diff = a.sub(&col).unwrap();
        assert_eq!(
            diff.to_vec::<f32>().unwrap(),
            [0.0, 1.0, 2.0, 2.0, 3.0, 4.0]
        );
        let s = a.mul_scalar(2.0).unwrap().add_scalar(1.0).unwrap();
        assert_eq!(s.to_vec::<f32>().unwrap(), [3.0, 5.0, 7.0, 9.0, 11.0, 13.0]);
        let m = a.maximum_scalar(3.5).unwrap();
        assert_eq!(m.to_vec::<f32>().unwrap(), [3.5, 3.5, 3.5, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn unary_compare_and_where() {
        let a = t(&[-1.0, 0.0, 2.0], &[3]);
        assert_eq!(a.relu().unwrap().to_vec::<f32>().unwrap(), [0.0, 0.0, 2.0]);
        assert_eq!(
            a.neg().unwrap().abs().unwrap().to_vec::<f32>().unwrap(),
            [1.0, 0.0, 2.0]
        );
        let sig = a.sigmoid().unwrap().to_vec::<f32>().unwrap();
        assert!((sig[1] - 0.5).abs() < 1e-6);
        let mask = a.gt(&t(&[0.0], &[1])).unwrap();
        assert_eq!(mask.dtype(), DType::Bool);
        let picked = mask.select(&a, &t(&[9.0], &[1])).unwrap();
        assert_eq!(picked.to_vec::<f32>().unwrap(), [9.0, 9.0, 2.0]);
    }

    #[test]
    fn mismatches_are_typed() {
        let a = t(&[1.0, 2.0], &[2]);
        let ints = Tensor::from_slice(&[1i32, 2], &[2], &Device::cpu()).unwrap();
        assert!(matches!(
            a.add(&ints),
            Err(TensorError::DTypeMismatch { op: "binary", .. })
        ));
        assert!(a.add(&t(&[1.0, 2.0, 3.0], &[3])).is_err());
    }
}
