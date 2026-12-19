use super::when;
use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;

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
}
