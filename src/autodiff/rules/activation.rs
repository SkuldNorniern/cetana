use numina::cpu::UnaryOp;

use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::MathOp;
use crate::trace::Op;

impl Var {
    fn unary(&self, op: UnaryOp) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.unary(op)?;
        Var::recorded(Op::Unary(op), &[self], vec![x], vec![value], None)
    }

    /// Negation.
    pub fn neg(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Neg)
    }

    /// Absolute value; the subgradient at zero is zero.
    pub fn abs(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Abs)
    }

    /// `e^x`.
    pub fn exp(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Exp)
    }

    /// Natural logarithm.
    pub fn log(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Log)
    }

    /// Square root.
    pub fn sqrt(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Sqrt)
    }

    /// Sine.
    pub fn sin(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Sin)
    }

    /// Cosine.
    pub fn cos(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Cos)
    }

    /// Reciprocal square root, `x^-0.5`.
    pub fn rsqrt(&self) -> AutodiffResult<Var> {
        self.pow_scalar(-0.5)
    }

    /// Each element limited to `low..=high`; the gradient is zero outside and splits
    /// evenly at a bound.
    pub fn clamp(&self, low: f64, high: f64) -> AutodiffResult<Var> {
        self.maximum_scalar(low)?.minimum_scalar(high)
    }

    /// Hyperbolic tangent.
    pub fn tanh(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Tanh)
    }

    /// Logistic sigmoid.
    pub fn sigmoid(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Sigmoid)
    }

    /// `max(x, 0)`; the subgradient at zero is zero.
    pub fn relu(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Relu)
    }

    /// GELU with the tanh approximation.
    pub fn gelu(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Gelu)
    }

    /// `x * sigmoid(x)`.
    pub fn silu(&self) -> AutodiffResult<Var> {
        self.unary(UnaryOp::Silu)
    }

    /// Elementwise `op`.
    pub fn math(&self, op: MathOp) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.math(op)?;
        Var::recorded(Op::Math(op), &[self], vec![x], vec![value], None)
    }

    /// `atan2(self, x)` with broadcasting.
    pub fn atan2(&self, x: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), x.value());
        let value = a.atan2(&b)?;
        Var::recorded(Op::Atan2, &[self, x], vec![a, b], vec![value], None)
    }

    /// Gauss error function.
    pub fn erf(&self) -> AutodiffResult<Var> {
        self.math(MathOp::Erf)
    }

    /// Complementary error function.
    pub fn erfc(&self) -> AutodiffResult<Var> {
        self.math(MathOp::Erfc)
    }

    /// GELU with the exact normal CDF.
    pub fn gelu_erf(&self) -> AutodiffResult<Var> {
        self.math(MathOp::GeluErf)
    }

    /// `ln(1 + x)`.
    pub fn log1p(&self) -> AutodiffResult<Var> {
        self.math(MathOp::Log1p)
    }

    /// `e^x - 1`.
    pub fn expm1(&self) -> AutodiffResult<Var> {
        self.math(MathOp::Expm1)
    }

    /// Sign of each element; the gradient is zero.
    pub fn sign(&self) -> AutodiffResult<Var> {
        self.math(MathOp::Sign)
    }

    /// Floor; the gradient is zero.
    pub fn floor(&self) -> AutodiffResult<Var> {
        self.math(MathOp::Floor)
    }

    /// Ceiling; the gradient is zero.
    pub fn ceil(&self) -> AutodiffResult<Var> {
        self.math(MathOp::Ceil)
    }

    /// Nearest integer, ties to even; the gradient is zero.
    pub fn round(&self) -> AutodiffResult<Var> {
        self.math(MathOp::Round)
    }

    /// Each element limited to the matching elements of `low` and `high`.
    pub fn clamp_tensor(&self, low: &Var, high: &Var) -> AutodiffResult<Var> {
        self.maximum(low)?.minimum(high)
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, check_numeric_device, input};
    use crate::autodiff::functional::layer_norm;

    #[test]
    fn unary_rules_match_finite_differences() {
        let x = [input(&[2, 4], 11, 0.3, 1.8)];
        let y = [input(&[2, 4], 12, -1.8, 1.8)];
        check_numeric(&|v| v[0].exp(), &x, 1e-5);
        check_numeric(&|v| v[0].log(), &x, 1e-5);
        check_numeric(&|v| v[0].sqrt(), &x, 1e-5);
        check_numeric(&|v| v[0].neg()?.abs(), &x, 1e-6);
        check_numeric(&|v| v[0].tanh(), &y, 1e-5);
        check_numeric(&|v| v[0].sigmoid(), &y, 1e-5);
        check_numeric(&|v| v[0].gelu(), &y, 1e-5);
        check_numeric(&|v| v[0].silu(), &y, 1e-5);
        check_numeric(&|v| v[0].relu(), &y, 1e-6);
        check_numeric(&|v| v[0].abs(), &y, 1e-6);
        check_numeric(&|v| v[0].sin()?.add(&v[0].cos()?), &y, 1e-5);
        check_numeric(&|v| v[0].rsqrt(), &x, 1e-5);
        check_numeric(&|v| v[0].clamp(-0.7, 1.1), &y, 1e-6);
    }

    #[test]
    fn unary_rules_agree_on_device() {
        let y = [input(&[3, 5], 13, -2.0, 2.0)];
        let chain = |v: &[Var]| {
            v[0].gelu()?
                .silu()?
                .tanh()?
                .sigmoid()?
                .relu()?
                .add(&v[0].abs()?)?
                .exp()?
                .add(&v[0].sin()?.mul(&v[0].cos()?)?.clamp(-0.4, 0.4)?)
        };
        check_device(&chain, &y, DType::F32, 1e-3);
        check_device(&chain, &y, DType::BF16, 6e-2);
    }

    #[test]
    fn f64_gradients_match_finite_differences_on_device() {
        let x = [
            input(&[3, 4], 31, -1.5, 1.5),
            input(&[4, 5], 32, -1.0, 1.0),
            input(&[5], 33, -0.5, 0.5),
        ];
        let net = |v: &[Var]| {
            v[0].matmul(&v[1])?
                .add(&v[2])?
                .gelu()?
                .tanh()?
                .add(&v[0].matmul(&v[1])?.sigmoid()?)?
                .softmax(1)?
                .log()?
                .add(&v[0].matmul(&v[1])?.silu()?.exp()?)
        };
        check_numeric_device(&net, &x, 1e-6);
        let norm = [
            input(&[3, 4], 34, -1.5, 1.5),
            input(&[4], 35, 0.5, 1.5),
            input(&[4], 36, -0.5, 0.5),
        ];
        check_numeric_device(&|v| layer_norm(&v[0], &v[1], &v[2], 1e-5), &norm, 1e-6);
    }

    #[test]
    fn math_rules_match_finite_differences() {
        let y = [input(&[2, 4], 21, -1.8, 1.8)];
        let x = [input(&[2, 4], 22, 0.2, 1.5)];
        check_numeric(&|v| v[0].erf(), &y, 1e-6);
        check_numeric(&|v| v[0].erfc(), &y, 1e-6);
        check_numeric(&|v| v[0].gelu_erf(), &y, 1e-6);
        check_numeric(&|v| v[0].log1p(), &x, 1e-6);
        check_numeric(&|v| v[0].expm1(), &y, 1e-6);
        check_numeric(&|v| v[0].mul(&v[0].sign()?.add(&v[0].floor()?)?), &x, 1e-6);
        let yx = [input(&[2, 3], 23, -1.5, 1.5), input(&[3], 24, -1.5, 1.5)];
        check_numeric(&|v| v[0].atan2(&v[1]), &yx, 1e-6);
        let chain = |v: &[Var]| {
            v[0].erf()?
                .add(&v[0].gelu_erf()?)?
                .add(&v[0].erfc()?)?
                .add(&v[0].expm1()?)?
                .add(&v[0].abs()?.log1p()?)?
                .atan2(&v[0].exp()?)
        };
        check_device(&chain, &y, DType::F32, 1e-4);
        check_device(&chain, &y, DType::BF16, 6e-2);
        check_device(&chain, &y, DType::F16, 1e-2);
    }
}
