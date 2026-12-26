use crate::autodiff::error::AutodiffResult;
use crate::autodiff::var::Var;
use crate::tensor::{Tensor, TensorError, identity_like};
use crate::trace::Op;

/// The results of a several-output factorization as one [`Var`] each.
fn each(op: Op, x: &Var, outs: Vec<Tensor>) -> AutodiffResult<Vec<Var>> {
    Var::recorded_each(op, &[x], vec![x.value()], outs)
}
impl Var {
    /// Matrix product over the last two dimensions with batch broadcasting.
    pub fn matmul(&self, rhs: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), rhs.value());
        if a.rank() < 2 || b.rank() < 2 {
            return Err(TensorError::MatmulShape {
                left: a.dims().to_vec(),
                right: b.dims().to_vec(),
            }
            .into());
        }
        let value = a.matmul(&b)?;
        Var::recorded(Op::Matmul, &[self, rhs], vec![a, b], vec![value], None)
    }
}

impl Var {
    /// Matrix product plus `bias` per output column, as one operation.
    pub fn matmul_bias(&self, rhs: &Var, bias: &Var) -> AutodiffResult<Var> {
        let (a, b) = (self.value(), rhs.value());
        let bias_value = bias.value();
        let value = a.matmul_bias(&b, &bias_value)?;
        Var::recorded(
            Op::MatmulBias,
            &[self, rhs, bias],
            vec![a, b, bias_value],
            vec![value],
            None,
        )
    }
}

impl Var {
    /// Lower Cholesky factor; see [`Tensor::cholesky`].
    pub fn cholesky(&self) -> AutodiffResult<Var> {
        let a = self.value();
        let value = a.cholesky()?;
        Var::recorded(Op::Cholesky, &[self], vec![a], vec![value], None)
    }

    /// `op(self)^-1 b` for triangular `self`; see [`Tensor::triangular_solve`].
    pub fn triangular_solve(
        &self,
        b: &Var,
        lower: bool,
        transpose: bool,
        unit_diagonal: bool,
    ) -> AutodiffResult<Var> {
        let (a, bv) = (self.value(), b.value());
        let value = a.triangular_solve(&bv, lower, transpose, unit_diagonal)?;
        let op = Op::TriangularSolve {
            lower,
            transpose,
            unit: unit_diagonal,
        };
        Var::recorded(op, &[self, b], vec![a, bv], vec![value], None)
    }

    /// `x` with `l l^T x = b` for the lower Cholesky factor `l = self`.
    pub fn cholesky_solve(&self, b: &Var) -> AutodiffResult<Var> {
        let y = self.triangular_solve(b, true, false, false)?;
        self.triangular_solve(&y, true, true, false)
    }

    /// `self^-1 b`; see [`Tensor::solve`].
    pub fn solve(&self, b: &Var) -> AutodiffResult<Var> {
        let (a, bv) = (self.value(), b.value());
        let value = a.solve(&bv)?;
        Var::recorded(Op::Solve, &[self, b], vec![a, bv], vec![value], None)
    }

    /// Inverse of each square matrix.
    pub fn inverse(&self) -> AutodiffResult<Var> {
        self.solve(&Var::new(identity_like(&self.value())?))
    }

    /// Sign of the determinant, without a gradient, and its log absolute value.
    pub fn slogdet(&self) -> AutodiffResult<(Tensor, Var)> {
        let (sign, logabs) = self.value().slogdet()?;
        let mut vars = each(Op::Slogdet, self, vec![sign.clone(), logabs])?;
        Ok((sign, vars.remove(1)))
    }

    /// Determinant of each square matrix.
    pub fn det(&self) -> AutodiffResult<Var> {
        let (sign, logabs) = self.slogdet()?;
        logabs.exp()?.mul(&Var::new(sign))
    }

    /// Reduced QR; see [`Tensor::qr`]. Gradients need at least as many rows as columns.
    pub fn qr(&self) -> AutodiffResult<(Var, Var)> {
        let (q, r) = self.value().qr()?;
        let mut vars = each(Op::Qr, self, vec![q, r])?.into_iter();
        match (vars.next(), vars.next()) {
            (Some(q), Some(r)) => Ok((q, r)),
            _ => Err(TensorError::NotDifferentiable { op: "qr" }.into()),
        }
    }

    /// Eigenvalues and eigenvectors of symmetric matrices; see [`Tensor::eigh`]. The
    /// gradient is infinite where eigenvalues repeat.
    pub fn eigh(&self) -> AutodiffResult<(Var, Var)> {
        let (w, v) = self.value().eigh()?;
        let mut vars = each(Op::Eigh, self, vec![w, v])?.into_iter();
        match (vars.next(), vars.next()) {
            (Some(w), Some(v)) => Ok((w, v)),
            _ => Err(TensorError::NotDifferentiable { op: "eigh" }.into()),
        }
    }

    /// Reduced SVD; see [`Tensor::svd`]. The gradient is infinite where singular values
    /// repeat or vanish.
    pub fn svd(&self) -> AutodiffResult<(Var, Var, Var)> {
        let (u, s, vh) = self.value().svd()?;
        let mut vars = each(Op::Svd, self, vec![u, s, vh])?.into_iter();
        match (vars.next(), vars.next(), vars.next()) {
            (Some(u), Some(s), Some(vh)) => Ok((u, s, vh)),
            _ => Err(TensorError::NotDifferentiable { op: "svd" }.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use crate::autodiff::check::{check_device, check_numeric, input};

    #[test]
    fn matmul_matches_finite_differences() {
        let plain = [input(&[3, 4], 41, -1.0, 1.0), input(&[4, 2], 42, -1.0, 1.0)];
        check_numeric(&|v| v[0].matmul(&v[1]), &plain, 1e-6);
        let batched = [
            input(&[2, 3, 4], 43, -1.0, 1.0),
            input(&[2, 4, 2], 44, -1.0, 1.0),
        ];
        check_numeric(&|v| v[0].matmul(&v[1]), &batched, 1e-6);
        let shared = [
            input(&[2, 3, 4], 45, -1.0, 1.0),
            input(&[4, 5], 46, -1.0, 1.0),
        ];
        check_numeric(&|v| v[0].matmul(&v[1]), &shared, 1e-6);
        let broadcast = [
            input(&[3, 4], 47, -1.0, 1.0),
            input(&[2, 4, 5], 48, -1.0, 1.0),
        ];
        check_numeric(&|v| v[0].matmul(&v[1]), &broadcast, 1e-6);
        check_numeric(&|v| v[0].transpose(0, 1)?.matmul(&v[0]), &plain[..1], 1e-6);
        let linear = [
            input(&[2, 3, 4], 53, -1.0, 1.0),
            input(&[5, 4], 54, -1.0, 1.0),
        ];
        check_numeric(&|v| v[0].matmul(&v[1].transpose(0, 1)?), &linear, 1e-6);
        let biased = [
            input(&[2, 3, 4], 57, -1.0, 1.0),
            input(&[5, 4], 58, -1.0, 1.0),
            input(&[5], 59, -1.0, 1.0),
        ];
        check_numeric(
            &|v| v[0].matmul_bias(&v[1].transpose(0, 1)?, &v[2]),
            &biased,
            1e-6,
        );
    }

    use crate::autodiff::error::AutodiffResult;
    use crate::autodiff::var::Var;
    use crate::tensor::identity_like;

    fn mt(v: &Var) -> AutodiffResult<Var> {
        let rank = v.dims().len();
        v.transpose(rank - 2, rank - 1)
    }

    fn shifted(v: &Var, by: f64) -> AutodiffResult<Var> {
        v.add(&Var::new(identity_like(&v.value())?.mul_scalar(by)?))
    }

    fn spd(v: &Var) -> AutodiffResult<Var> {
        shifted(&v.matmul(&mt(v)?)?, 2.0)
    }

    #[test]
    fn factorizations_match_finite_differences() {
        let square = [input(&[2, 3, 3], 70, -1.0, 1.0)];
        let pair = [
            input(&[2, 3, 3], 71, -1.0, 1.0),
            input(&[2, 3, 2], 72, -1.0, 1.0),
        ];
        check_numeric(&|v| spd(&v[0])?.cholesky(), &square, 1e-6);
        for code in 0..8 {
            let (lower, transpose, unit) = (code & 1 == 1, code & 2 == 2, code & 4 == 4);
            check_numeric(
                &|v| shifted(&v[0], 3.0)?.triangular_solve(&v[1], lower, transpose, unit),
                &pair,
                1e-6,
            );
        }
        check_numeric(
            &|v| spd(&v[0])?.cholesky()?.cholesky_solve(&v[1]),
            &pair,
            1e-6,
        );
        check_numeric(&|v| shifted(&v[0], 2.0)?.solve(&v[1]), &pair, 1e-6);
        check_numeric(&|v| shifted(&v[0], 2.0)?.inverse(), &square, 1e-6);
        check_numeric(&|v| v[0].neg()?.det(), &square, 1e-6);
        check_numeric(&|v| Ok(v[0].slogdet()?.1), &square, 1e-6);
        let tall = [input(&[2, 4, 3], 73, -1.0, 1.0)];
        check_numeric(&|v| Ok(v[0].qr()?.0), &tall, 1e-6);
        check_numeric(&|v| Ok(v[0].qr()?.1), &tall, 1e-6);
        let sym = |v: &Var| v.add(&mt(v)?);
        check_numeric(&|v| Ok(sym(&v[0])?.eigh()?.0), &square, 1e-6);
        check_numeric(&|v| Ok(sym(&v[0])?.eigh()?.1), &square, 1e-6);
        for x in [tall[0].clone(), input(&[2, 3, 4], 74, -1.0, 1.0)] {
            let x = [x];
            check_numeric(&|v| Ok(v[0].svd()?.0), &x, 1e-6);
            check_numeric(&|v| Ok(v[0].svd()?.1), &x, 1e-6);
            check_numeric(&|v| Ok(v[0].svd()?.2), &x, 1e-6);
            check_numeric(
                &|v| {
                    let (u, s, vh) = v[0].svd()?;
                    u.mul(&s.unsqueeze(1)?)?.matmul(&vh)?.mul(&v[0])
                },
                &x,
                1e-6,
            );
        }
    }

    #[test]
    fn factorization_gradients_agree_on_device() {
        let square = [input(&[2, 5, 5], 75, -1.0, 1.0)];
        let pair = [
            input(&[2, 5, 5], 76, -1.0, 1.0),
            input(&[2, 5, 3], 77, -1.0, 1.0),
        ];
        let f32 = DType::F32;
        check_device(&|v| spd(&v[0])?.cholesky(), &square, f32, 1e-3);
        check_device(
            &|v| shifted(&v[0], 3.0)?.triangular_solve(&v[1], true, true, false),
            &pair,
            f32,
            1e-3,
        );
        check_device(&|v| shifted(&v[0], 3.0)?.solve(&v[1]), &pair, f32, 1e-3);
        check_device(&|v| shifted(&v[0], 3.0)?.det(), &square, f32, 1e-3);
        let tall = [input(&[2, 6, 4], 78, -1.0, 1.0)];
        check_device(&|v| Ok(v[0].qr()?.0), &tall, f32, 1e-3);
        check_device(&|v| Ok(v[0].svd()?.2), &tall, f32, 1e-3);
        check_device(&|v| Ok(spd(&v[0])?.eigh()?.1), &square, f32, 1e-3);
    }

    #[test]
    fn matmul_agrees_on_device() {
        let batched = [
            input(&[2, 5, 7], 49, -1.0, 1.0),
            input(&[2, 7, 3], 50, -1.0, 1.0),
        ];
        check_device(&|v| v[0].matmul(&v[1]), &batched, DType::F32, 1e-3);
        let shared = [
            input(&[2, 5, 7], 51, -1.0, 1.0),
            input(&[7, 3], 52, -1.0, 1.0),
        ];
        check_device(&|v| v[0].matmul(&v[1]), &shared, DType::F32, 1e-3);
        check_device(&|v| v[0].matmul(&v[1]), &shared, DType::BF16, 5e-2);
        let linear = [
            input(&[2, 5, 7], 55, -1.0, 1.0),
            input(&[3, 7], 56, -1.0, 1.0),
        ];
        check_device(
            &|v| v[0].matmul(&v[1].transpose(0, 1)?),
            &linear,
            DType::F32,
            1e-3,
        );
        check_device(
            &|v| v[0].matmul(&v[1].transpose(0, 1)?),
            &linear,
            DType::BF16,
            5e-2,
        );
        let biased = [
            input(&[2, 5, 7], 60, -1.0, 1.0),
            input(&[3, 7], 61, -1.0, 1.0),
            input(&[3], 62, -1.0, 1.0),
        ];
        for dtype in [DType::F32, DType::BF16] {
            let tol = if dtype == DType::F32 { 1e-3 } else { 5e-2 };
            check_device(
                &|v| v[0].matmul_bias(&v[1].transpose(0, 1)?, &v[2]),
                &biased,
                dtype,
                tol,
            );
        }
        check_device(
            &|v| v[0].transpose(1, 2)?.matmul(&v[0]),
            &shared[..1],
            DType::F32,
            1e-3,
        );
    }
}
