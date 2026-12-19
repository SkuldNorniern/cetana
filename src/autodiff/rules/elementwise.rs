use super::{scalar_like, when};
use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::{Tensor, TensorResult};

/// Share of `grad` that goes to the left operand of a max-like pick: all where
/// `wins`, half where the operands tie.
fn pick_share(grad: &Tensor, wins: &Tensor, ties: &Tensor) -> TensorResult<Tensor> {
    let zero = scalar_like(grad, 0.0)?;
    let half = grad.mul_scalar(0.5)?;
    wins.where_(grad, &ties.where_(&half, &zero)?)
}

impl Var {
    /// Sum with broadcasting.
    pub fn add(&self, rhs: &Var) -> AutodiffResult<Var> {
        let value = self.value().add(&rhs.value())?;
        Ok(Var::from_op(value, &[self, rhs], |g| {
            Ok(vec![Some(g.clone()), Some(g.clone())])
        }))
    }

    /// Difference with broadcasting.
    pub fn sub(&self, rhs: &Var) -> AutodiffResult<Var> {
        let value = self.value().sub(&rhs.value())?;
        let need_rhs = rhs.requires_grad();
        Ok(Var::from_op(value, &[self, rhs], move |g| {
            Ok(vec![Some(g.clone()), when(need_rhs, || g.neg())?])
        }))
    }

    /// Product with broadcasting.
    pub fn mul(&self, rhs: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), rhs.value());
        let value = a.mul(&b)?;
        let (need_a, need_b) = (self.requires_grad(), rhs.requires_grad());
        Ok(Var::from_op(value, &[self, rhs], move |g| {
            Ok(vec![
                when(need_a, || g.mul(&b))?,
                when(need_b, || g.mul(&a))?,
            ])
        }))
    }

    /// Quotient with broadcasting.
    pub fn div(&self, rhs: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), rhs.value());
        let value = a.div(&b)?;
        let saved = value.clone();
        let (need_a, need_b) = (self.requires_grad(), rhs.requires_grad());
        Ok(Var::from_op(value, &[self, rhs], move |g| {
            Ok(vec![
                when(need_a, || g.div(&b))?,
                when(need_b, || g.mul(&saved)?.div(&b)?.neg())?,
            ])
        }))
    }

    /// Add a scalar.
    pub fn add_scalar(&self, s: f64) -> AutodiffResult<Var> {
        let value = self.value().add_scalar(s)?;
        Ok(Var::from_op(value, &[self], |g| Ok(vec![Some(g.clone())])))
    }

    /// Subtract a scalar.
    pub fn sub_scalar(&self, s: f64) -> AutodiffResult<Var> {
        let value = self.value().sub_scalar(s)?;
        Ok(Var::from_op(value, &[self], |g| Ok(vec![Some(g.clone())])))
    }

    /// Multiply by a scalar.
    pub fn mul_scalar(&self, s: f64) -> AutodiffResult<Var> {
        let value = self.value().mul_scalar(s)?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.mul_scalar(s)?)])
        }))
    }

    /// Divide by a scalar.
    pub fn div_scalar(&self, s: f64) -> AutodiffResult<Var> {
        let value = self.value().div_scalar(s)?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.div_scalar(s)?)])
        }))
    }

    /// Each element to the power of the matching element of `rhs`.
    pub fn pow(&self, rhs: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), rhs.value());
        let value = a.pow(&b)?;
        let saved = value.clone();
        let (need_a, need_b) = (self.requires_grad(), rhs.requires_grad());
        Ok(Var::from_op(value, &[self, rhs], move |g| {
            Ok(vec![
                when(need_a, || g.mul(&b)?.mul(&a.pow(&b.sub_scalar(1.0)?)?))?,
                when(need_b, || g.mul(&saved)?.mul(&a.log()?))?,
            ])
        }))
    }

    /// Each element to the power `s`.
    pub fn pow_scalar(&self, s: f64) -> AutodiffResult<Var> {
        let a = self.value();
        let value = a.pow_scalar(s)?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.mul(&a.pow_scalar(s - 1.0)?.mul_scalar(s)?)?)])
        }))
    }

    /// Larger of each pair; ties split the gradient evenly.
    pub fn maximum(&self, rhs: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), rhs.value());
        let value = a.maximum(&b)?;
        let (need_a, need_b) = (self.requires_grad(), rhs.requires_grad());
        Ok(Var::from_op(value, &[self, rhs], move |g| {
            let ties = a.eq(&b)?;
            Ok(vec![
                when(need_a, || pick_share(g, &a.gt(&b)?, &ties))?,
                when(need_b, || pick_share(g, &a.lt(&b)?, &ties))?,
            ])
        }))
    }

    /// Smaller of each pair; ties split the gradient evenly.
    pub fn minimum(&self, rhs: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), rhs.value());
        let value = a.minimum(&b)?;
        let (need_a, need_b) = (self.requires_grad(), rhs.requires_grad());
        Ok(Var::from_op(value, &[self, rhs], move |g| {
            let ties = a.eq(&b)?;
            Ok(vec![
                when(need_a, || pick_share(g, &a.lt(&b)?, &ties))?,
                when(need_b, || pick_share(g, &a.gt(&b)?, &ties))?,
            ])
        }))
    }

    /// Larger of each element and a scalar.
    pub fn maximum_scalar(&self, s: f64) -> AutodiffResult<Var> {
        let a = self.value();
        let value = a.maximum_scalar(s)?;
        Ok(Var::from_op(value, &[self], move |g| {
            let at = scalar_like(&a, s)?;
            Ok(vec![Some(pick_share(g, &a.gt(&at)?, &a.eq(&at)?)?)])
        }))
    }

    /// Smaller of each element and a scalar.
    pub fn minimum_scalar(&self, s: f64) -> AutodiffResult<Var> {
        let a = self.value();
        let value = a.minimum_scalar(s)?;
        Ok(Var::from_op(value, &[self], move |g| {
            let at = scalar_like(&a, s)?;
            Ok(vec![Some(pick_share(g, &a.lt(&at)?, &a.eq(&at)?)?)])
        }))
    }

    /// Elements of `on_true` where `mask` is set, else of `on_false`; the mask gets no
    /// gradient.
    pub fn where_(mask: &Tensor, on_true: &Var, on_false: &Var) -> AutodiffResult<Var> {
        let value = mask.where_(&on_true.value(), &on_false.value())?;
        let mask = mask.clone();
        let (need_true, need_false) = (on_true.requires_grad(), on_false.requires_grad());
        Ok(Var::from_op(value, &[on_true, on_false], move |g| {
            let zero = scalar_like(g, 0.0)?;
            Ok(vec![
                when(need_true, || mask.where_(g, &zero))?,
                when(need_false, || mask.where_(&zero, g))?,
            ])
        }))
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::check::{check_device, check_numeric, input, tensor};
    use crate::autodiff::var::Var;
    use crate::device::Device;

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
