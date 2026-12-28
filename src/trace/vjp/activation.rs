use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};

use numina::cpu::UnaryOp;

use super::{scalar_like, when};
use crate::tensor::{MathOp, Tensor, TensorError, TensorResult};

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
            let up = x.gt(&zero)?.select(g, &zero)?;
            let down = x.lt(&zero)?.select(g, &zero)?;
            up.sub(&down)
        }
        UnaryOp::Exp => g.mul(out),
        UnaryOp::Log => g.div(x),
        UnaryOp::Sqrt => g.div(&out.mul_scalar(2.0)?),
        UnaryOp::Sin => g.mul(&x.cos()?),
        UnaryOp::Cos => g.mul(&x.sin()?.neg()?),
        UnaryOp::Tanh => g.mul(&out.mul(out)?.neg()?.add_scalar(1.0)?),
        UnaryOp::Sigmoid => g.mul(&out.mul(&out.neg()?.add_scalar(1.0)?)?),
        UnaryOp::Relu => {
            let zero = scalar_like(x, 0.0)?;
            x.gt(&zero)?.select(g, &zero)
        }
        UnaryOp::Gelu => x.gelu_backward(g),
        UnaryOp::Silu => g.mul(&silu_slope(x)?),
        _ => Err(TensorError::NotDifferentiable { op: "unary" }),
    }
}

/// Gradient of `x.math(op)` with respect to `x`.
pub(crate) fn math_vjp(op: MathOp, x: &Tensor, out: &Tensor, g: &Tensor) -> TensorResult<Tensor> {
    let bell = |scale: f64| x.mul(x)?.mul_scalar(-scale)?.exp();
    match op {
        MathOp::Erf => g.mul(&bell(1.0)?.mul_scalar(FRAC_2_SQRT_PI)?),
        MathOp::Erfc => g.mul(&bell(1.0)?.mul_scalar(-FRAC_2_SQRT_PI)?),
        MathOp::GeluErf => {
            let cdf = x.mul_scalar(-FRAC_1_SQRT_2)?.erfc()?.mul_scalar(0.5)?;
            let pdf = bell(0.5)?.mul_scalar(FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * 0.5)?;
            g.mul(&cdf.add(&x.mul(&pdf)?)?)
        }
        MathOp::Log1p => g.div(&x.add_scalar(1.0)?),
        MathOp::Expm1 => g.mul(&out.add_scalar(1.0)?),
        MathOp::Softplus => g.mul(&x.sigmoid()?),
        MathOp::Sign | MathOp::Floor | MathOp::Ceil | MathOp::Round => {
            Tensor::zeros(x.dims(), x.dtype(), &x.device())
        }
    }
}

/// Gradients of `y.atan2(x)` with respect to `y` and `x`.
pub(crate) fn atan2_vjp(
    y: &Tensor,
    x: &Tensor,
    g: &Tensor,
    need: [bool; 2],
) -> TensorResult<Vec<Option<Tensor>>> {
    let scaled = g.div(&x.mul(x)?.add(&y.mul(y)?)?)?;
    Ok(vec![
        when(need[0], || scaled.mul(x))?,
        when(need[1], || scaled.mul(y)?.neg())?,
    ])
}
