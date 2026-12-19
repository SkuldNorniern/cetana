use super::scalar_like;
use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::{Tensor, TensorResult};

const GELU_SCALE: f64 = 0.797_884_560_802_865_4;
const GELU_CUBIC: f64 = 0.044_715;

fn gelu_slope(x: &Tensor) -> TensorResult<Tensor> {
    let x2 = x.mul(x)?;
    let inner = x
        .add(&x2.mul(x)?.mul_scalar(GELU_CUBIC)?)?
        .mul_scalar(GELU_SCALE)?;
    let t = inner.tanh()?;
    let left = t.add_scalar(1.0)?.mul_scalar(0.5)?;
    let sech2 = t.mul(&t)?.neg()?.add_scalar(1.0)?;
    let poly = x2
        .mul_scalar(3.0 * GELU_CUBIC)?
        .add_scalar(1.0)?
        .mul_scalar(GELU_SCALE)?;
    let right = x.mul(&sech2)?.mul(&poly)?.mul_scalar(0.5)?;
    left.add(&right)
}

fn silu_slope(x: &Tensor) -> TensorResult<Tensor> {
    let s = x.sigmoid()?;
    let tail = x.mul(&s.neg()?.add_scalar(1.0)?)?.add_scalar(1.0)?;
    s.mul(&tail)
}

impl Var {
    /// Negation.
    pub fn neg(&self) -> AutodiffResult<Var> {
        let value = self.value().neg()?;
        Ok(Var::from_op(value, &[self], |g| Ok(vec![Some(g.neg()?)])))
    }

    /// Absolute value; the subgradient at zero is zero.
    pub fn abs(&self) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.abs()?;
        Ok(Var::from_op(value, &[self], move |g| {
            let zero = scalar_like(&x, 0.0)?;
            let up = x.gt(&zero)?.where_(g, &zero)?;
            let down = x.lt(&zero)?.where_(g, &zero)?;
            Ok(vec![Some(up.sub(&down)?)])
        }))
    }

    /// `e^x`.
    pub fn exp(&self) -> AutodiffResult<Var> {
        let value = self.value().exp()?;
        let saved = value.clone();
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.mul(&saved)?)])
        }))
    }

    /// Natural logarithm.
    pub fn log(&self) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.log()?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.div(&x)?)])
        }))
    }

    /// Square root.
    pub fn sqrt(&self) -> AutodiffResult<Var> {
        let value = self.value().sqrt()?;
        let saved = value.clone();
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.div(&saved.mul_scalar(2.0)?)?)])
        }))
    }

    /// Hyperbolic tangent.
    pub fn tanh(&self) -> AutodiffResult<Var> {
        let value = self.value().tanh()?;
        let saved = value.clone();
        Ok(Var::from_op(value, &[self], move |g| {
            let slope = saved.mul(&saved)?.neg()?.add_scalar(1.0)?;
            Ok(vec![Some(g.mul(&slope)?)])
        }))
    }

    /// Logistic sigmoid.
    pub fn sigmoid(&self) -> AutodiffResult<Var> {
        let value = self.value().sigmoid()?;
        let saved = value.clone();
        Ok(Var::from_op(value, &[self], move |g| {
            let slope = saved.mul(&saved.neg()?.add_scalar(1.0)?)?;
            Ok(vec![Some(g.mul(&slope)?)])
        }))
    }

    /// `max(x, 0)`; the subgradient at zero is zero.
    pub fn relu(&self) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.relu()?;
        Ok(Var::from_op(value, &[self], move |g| {
            let zero = scalar_like(&x, 0.0)?;
            Ok(vec![Some(x.gt(&zero)?.where_(g, &zero)?)])
        }))
    }

    /// GELU with the tanh approximation.
    pub fn gelu(&self) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.gelu()?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.mul(&gelu_slope(&x)?)?)])
        }))
    }

    /// `x * sigmoid(x)`.
    pub fn silu(&self) -> AutodiffResult<Var> {
        let x = self.value();
        let value = x.silu()?;
        Ok(Var::from_op(value, &[self], move |g| {
            Ok(vec![Some(g.mul(&silu_slope(&x)?)?)])
        }))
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
