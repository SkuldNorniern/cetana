use numina::cpu::UnaryOp;

use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::trace::vjp::activation::unary_vjp;
impl Var {
    fn unary(&self, op: UnaryOp) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.unary(op)?;
        let saved = value.clone();
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(unary_vjp(op, &x, &saved, g)?)])
        }))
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
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::Var;
    use crate::autodiff::check::{check_device, check_numeric, input};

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
}
