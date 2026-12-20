use numina::cpu::UnaryOp;

use super::scalar_like;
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
        UnaryOp::Sin => g.mul(&x.cos()?),
        UnaryOp::Cos => g.mul(&x.sin()?.neg()?),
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
