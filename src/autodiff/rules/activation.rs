use numina::cpu::UnaryOp;

use super::scalar_like;
use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::{Tensor, TensorError, TensorResult};

fn silu_slope(x: &Tensor) -> TensorResult<Tensor> {
    let s = x.sigmoid()?;
    let tail = x.mul(&s.neg()?.add_scalar(1.0)?)?.add_scalar(1.0)?;
    s.mul(&tail)
}

/// Gradient of `op(x)` with respect to `x` given the output gradient `g`; `out` is the
/// forward result.
pub(crate) fn unary_vjp(op: UnaryOp, x: &Tensor, out: &Tensor, g: &Tensor) -> TensorResult<Tensor> {
    match op {
        UnaryOp::Neg => g.neg(),
        UnaryOp::Abs => {
            let zero = scalar_like(x, 0.0)?;
            let up = x.gt(&zero)?.where_(g, &zero)?;
            let down = x.lt(&zero)?.where_(g, &zero)?;
            up.sub(&down)
        }
        UnaryOp::Exp => g.mul(out),
        UnaryOp::Log => g.div(x),
        UnaryOp::Sqrt => g.div(&out.mul_scalar(2.0)?),
        UnaryOp::Tanh => g.mul(&out.mul(out)?.neg()?.add_scalar(1.0)?),
        UnaryOp::Sigmoid => g.mul(&out.mul(&out.neg()?.add_scalar(1.0)?)?),
        UnaryOp::Relu => {
            let zero = scalar_like(x, 0.0)?;
            x.gt(&zero)?.where_(g, &zero)
        }
        UnaryOp::Gelu => x.gelu_backward(g),
        UnaryOp::Silu => g.mul(&silu_slope(x)?),
        _ => Err(TensorError::NotDifferentiable { op: "unary" }),
    }
}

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
                .exp()
        };
        check_device(&chain, &y, DType::F32, 1e-3);
        check_device(&chain, &y, DType::BF16, 6e-2);
    }
}
