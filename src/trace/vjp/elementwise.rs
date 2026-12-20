use numina::cpu::BinaryOp;

use super::{scalar_like, when};
use crate::tensor::{Tensor, TensorError, TensorResult};

/// Share of `grad` that goes to the left operand of a max-like pick: all where
/// `wins`, half where the operands tie.
fn pick_share(grad: &Tensor, wins: &Tensor, ties: &Tensor) -> TensorResult<Tensor> {
    let zero = scalar_like(grad, 0.0)?;
    let half = grad.mul_scalar(0.5)?;
    wins.where_(grad, &ties.where_(&half, &zero)?)
}

/// Gradients of `op(a, b)` with respect to `a` and `b` given the output gradient `g`;
/// `out` is the forward result.
pub(crate) fn binary_vjp(
    op: BinaryOp,
    a: &Tensor,
    b: &Tensor,
    out: &Tensor,
    g: &Tensor,
    need: [bool; 2],
) -> TensorResult<Vec<Option<Tensor>>> {
    let [need_a, need_b] = need;
    Ok(match op {
        BinaryOp::Add => vec![Some(g.clone()), Some(g.clone())],
        BinaryOp::Sub => vec![Some(g.clone()), when(need_b, || g.neg())?],
        BinaryOp::Mul => vec![when(need_a, || g.mul(b))?, when(need_b, || g.mul(a))?],
        BinaryOp::Div => vec![
            when(need_a, || g.div(b))?,
            when(need_b, || g.mul(out)?.div(b)?.neg())?,
        ],
        BinaryOp::Pow => vec![
            when(need_a, || g.mul(b)?.mul(&a.pow(&b.sub_scalar(1.0)?)?))?,
            when(need_b, || g.mul(out)?.mul(&a.log()?))?,
        ],
        BinaryOp::Maximum => {
            let ties = a.eq(b)?;
            vec![
                when(need_a, || pick_share(g, &a.gt(b)?, &ties))?,
                when(need_b, || pick_share(g, &a.lt(b)?, &ties))?,
            ]
        }
        BinaryOp::Minimum => {
            let ties = a.eq(b)?;
            vec![
                when(need_a, || pick_share(g, &a.lt(b)?, &ties))?,
                when(need_b, || pick_share(g, &a.gt(b)?, &ties))?,
            ]
        }
        _ => return Err(TensorError::NotDifferentiable { op: "binary" }),
    })
}

/// Gradient of `op(a, s)` with respect to `a`.
pub(crate) fn binary_scalar_vjp(
    op: BinaryOp,
    a: &Tensor,
    s: f64,
    g: &Tensor,
) -> TensorResult<Tensor> {
    match op {
        BinaryOp::Add | BinaryOp::Sub => Ok(g.clone()),
        BinaryOp::Mul => g.mul_scalar(s),
        BinaryOp::Div => g.div_scalar(s),
        BinaryOp::Pow => g.mul(&a.pow_scalar(s - 1.0)?.mul_scalar(s)?),
        BinaryOp::Maximum => {
            let at = scalar_like(a, s)?;
            pick_share(g, &a.gt(&at)?, &a.eq(&at)?)
        }
        BinaryOp::Minimum => {
            let at = scalar_like(a, s)?;
            pick_share(g, &a.lt(&at)?, &a.eq(&at)?)
        }
        _ => Err(TensorError::NotDifferentiable {
            op: "binary_scalar",
        }),
    }
}

/// Gradients of `mask.where_(on_true, on_false)` with respect to the two branches.
pub(crate) fn where_vjp(
    mask: &Tensor,
    g: &Tensor,
    need: [bool; 2],
) -> TensorResult<Vec<Option<Tensor>>> {
    let zero = scalar_like(g, 0.0)?;
    Ok(vec![
        when(need[0], || mask.where_(g, &zero))?,
        when(need[1], || mask.where_(&zero, g))?,
    ])
}
