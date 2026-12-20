use numina::cpu::BinaryOp;

use super::{scalar_like, when};
use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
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

impl Var {
    fn binary(&self, op: BinaryOp, rhs: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), rhs.value());
        let value = a.binary(op, &b)?;
        let saved = value.clone();
        let need = [self.requires_grad(), rhs.requires_grad()];
        Ok(Var::from_op(value, &[self, rhs], move |g| {
            Ok(binary_vjp(op, &a, &b, &saved, g, need)?)
        }))
    }

    fn binary_scalar(&self, op: BinaryOp, s: f64) -> AutodiffResult<Var> {
        let a = self.value();
        let value = a.binary_scalar(op, s)?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(binary_scalar_vjp(op, &a, s, g)?)])
        }))
    }

    /// Sum with broadcasting.
    pub fn add(&self, rhs: &Var) -> AutodiffResult<Var> {
        self.binary(BinaryOp::Add, rhs)
    }

    /// Difference with broadcasting.
    pub fn sub(&self, rhs: &Var) -> AutodiffResult<Var> {
        self.binary(BinaryOp::Sub, rhs)
    }

    /// Product with broadcasting.
    pub fn mul(&self, rhs: &Var) -> AutodiffResult<Var> {
        self.binary(BinaryOp::Mul, rhs)
    }

    /// Quotient with broadcasting.
    pub fn div(&self, rhs: &Var) -> AutodiffResult<Var> {
        self.binary(BinaryOp::Div, rhs)
    }

    /// Add a scalar.
    pub fn add_scalar(&self, s: f64) -> AutodiffResult<Var> {
        self.binary_scalar(BinaryOp::Add, s)
    }

    /// Subtract a scalar.
    pub fn sub_scalar(&self, s: f64) -> AutodiffResult<Var> {
        self.binary_scalar(BinaryOp::Sub, s)
    }

    /// Multiply by a scalar.
    pub fn mul_scalar(&self, s: f64) -> AutodiffResult<Var> {
        self.binary_scalar(BinaryOp::Mul, s)
    }

    /// Divide by a scalar.
    pub fn div_scalar(&self, s: f64) -> AutodiffResult<Var> {
        self.binary_scalar(BinaryOp::Div, s)
    }

    /// Each element to the power of the matching element of `rhs`.
    pub fn pow(&self, rhs: &Var) -> AutodiffResult<Var> {
        self.binary(BinaryOp::Pow, rhs)
    }

    /// Each element to the power `s`.
    pub fn pow_scalar(&self, s: f64) -> AutodiffResult<Var> {
        self.binary_scalar(BinaryOp::Pow, s)
    }

    /// Larger of each pair; ties split the gradient evenly.
    pub fn maximum(&self, rhs: &Var) -> AutodiffResult<Var> {
        self.binary(BinaryOp::Maximum, rhs)
    }

    /// Smaller of each pair; ties split the gradient evenly.
    pub fn minimum(&self, rhs: &Var) -> AutodiffResult<Var> {
        self.binary(BinaryOp::Minimum, rhs)
    }

    /// Larger of each element and a scalar.
    pub fn maximum_scalar(&self, s: f64) -> AutodiffResult<Var> {
        self.binary_scalar(BinaryOp::Maximum, s)
    }

    /// Smaller of each element and a scalar.
    pub fn minimum_scalar(&self, s: f64) -> AutodiffResult<Var> {
        self.binary_scalar(BinaryOp::Minimum, s)
    }

    /// Elements of `on_true` where `mask` is set, else of `on_false`; the mask gets no
    /// gradient.
    pub fn where_(mask: &Tensor, on_true: &Var, on_false: &Var) -> AutodiffResult<Var> {
        let value = mask.where_(&on_true.value(), &on_false.value())?;
        let mask = mask.clone();
        let need = [on_true.requires_grad(), on_false.requires_grad()];
        Ok(Var::from_op(value, &[on_true, on_false], move |g| {
            Ok(where_vjp(&mask, g, need)?)
        }))
    }

    /// `value` with the scalar `fill` where the bool `mask` is true; the filled elements
    /// get no gradient.
    pub fn masked_fill(&self, mask: &Tensor, fill: f64) -> AutodiffResult<Var> {
        let fill = Var::new(scalar_like(&self.value(), fill)?);
        Var::where_(mask, &fill, self)
    }

    /// Lower triangle of the last two dimensions, the rest zero.
    pub fn tril(&self, diagonal: isize) -> AutodiffResult<Var> {
        self.triangle(diagonal, true)
    }

    /// Upper triangle of the last two dimensions, the rest zero.
    pub fn triu(&self, diagonal: isize) -> AutodiffResult<Var> {
        self.triangle(diagonal, false)
    }

    fn triangle(&self, diagonal: isize, lower: bool) -> AutodiffResult<Var> {
        let dims = self.dims();
        let rank = dims.len();
        let (rows, cols) = if rank >= 2 {
            (dims[rank - 2], dims[rank - 1])
        } else {
            (1, dims.first().copied().unwrap_or(1))
        };
        let keep = Tensor::triangle_mask(rows, cols, diagonal, lower, &self.device())?;
        let zero = Var::new(scalar_like(&self.value(), 0.0)?);
        Var::where_(&keep, self, &zero)
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::check::{check_device, check_numeric, input, tensor};
    use crate::autodiff::var::Var;
    use crate::device::Device;
    use crate::tensor::Tensor;

    #[test]
    fn power_and_extremum_match_finite_differences() {
        let a = input(&[2, 3], 4, 0.5, 2.0);
        let b = input(&[3], 5, 0.5, 1.5);
        let ab = [a, b];
        check_numeric(&|v| v[0].pow(&v[1]), &ab, 1e-5);
        check_numeric(&|v| v[0].pow_scalar(2.5), &ab[..1], 1e-5);
        check_numeric(&|v| v[0].maximum(&v[1]), &ab, 1e-6);
        check_numeric(&|v| v[0].minimum(&v[1]), &ab, 1e-6);
        check_numeric(&|v| v[0].maximum_scalar(1.1), &ab[..1], 1e-6);
        check_numeric(&|v| v[0].minimum_scalar(1.1), &ab[..1], 1e-6);
        let mask = tensor(&input(&[2, 3], 6, 0.0, 1.0), DType::F64, &Device::cpu())
            .gt(&tensor(
                &input(&[1], 7, 0.5, 0.5),
                DType::F64,
                &Device::cpu(),
            ))
            .unwrap();
        check_numeric(&|v| Var::where_(&mask, &v[0], &v[1]), &ab, 1e-6);
        check_device(
            &|v| v[0].pow(&v[1])?.maximum(&v[1])?.minimum_scalar(2.0),
            &ab,
            DType::F32,
            1e-3,
        );
    }

    #[test]
    fn masking_matches_finite_differences() {
        let x = [input(&[2, 3, 4], 9, -1.0, 1.0)];
        let cpu = Device::cpu();
        let mask = tensor(&input(&[3, 4], 10, 0.0, 1.0), DType::F32, &cpu)
            .gt(&tensor(&input(&[1], 7, 0.5, 0.5), DType::F32, &cpu))
            .unwrap();
        check_numeric(&|v| v[0].exp()?.masked_fill(&mask, -3.0), &x, 1e-6);
        check_numeric(&|v| v[0].exp()?.tril(0), &x, 1e-6);
        check_numeric(&|v| v[0].exp()?.triu(1), &x, 1e-6);
        let on_device = |v: &[Var]| {
            let keep = Tensor::triangle_mask(3, 4, 0, true, &v[0].device())?;
            v[0].exp()?.masked_fill(&keep, -3.0)?.tril(1)
        };
        check_device(&on_device, &x, DType::F32, 1e-4);
        let ones = Tensor::ones(&[3, 4], DType::F32, &cpu).unwrap();
        assert_eq!(
            ones.tril(0).unwrap().to_vec::<f32>().unwrap(),
            [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
        );
        assert_eq!(
            ones.triu(1).unwrap().to_vec::<f32>().unwrap(),
            [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn ties_split_the_gradient() {
        let x = Var::parameter(tensor(
            &input(&[3], 8, 1.0, 2.0),
            DType::F32,
            &Device::cpu(),
        ));
        x.maximum(&x)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [1.0; 3]);
        x.zero_grad();
        let at = x.value().to_vec::<f32>().unwrap()[1] as f64;
        x.minimum_scalar(at)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        let grad = x.grad().unwrap().to_vec::<f32>().unwrap();
        assert!(grad[1] == 0.5 && (grad[0] == 1.0 || grad[0] == 0.0));
    }
}
