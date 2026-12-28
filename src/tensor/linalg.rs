use numina::{DType, Element, NuminaError, cpu};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use super::factor::{self, Real};
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
use crate::device::Device;
#[cfg(feature = "gpu")]
use crate::kernels::FACTOR_MAX_DIM;
use crate::trace::{Op, pair, record, record_many, triple};

/// Batch shape and the `(rows, cols)` of the matrices in the last two axes of `t`, which
/// must be `F32` or `F64`.
fn matrices(op: &'static str, t: &Tensor) -> TensorResult<(Vec<usize>, usize, usize)> {
    match t.dtype() {
        DType::F32 | DType::F64 => {}
        dtype => return Err(NuminaError::UnsupportedDType { op, dtype }.into()),
    }
    let rank = t.rank();
    if rank < 2 {
        return Err(NuminaError::RankMismatch {
            expected: 2,
            got: rank,
        }
        .into());
    }
    let d = t.dims();
    Ok((d[..rank - 2].to_vec(), d[rank - 2], d[rank - 1]))
}

/// Batch count and side of the square matrices in `t`.
fn square(op: &'static str, t: &Tensor) -> TensorResult<(usize, usize)> {
    let (batch, m, n) = matrices(op, t)?;
    if m != n {
        return Err(TensorError::NotSquare {
            op,
            dims: t.dims().to_vec(),
        });
    }
    Ok((batch.iter().product(), n))
}

/// Batch count, side and right-hand column count of `a x = b` for square `a` and `b`
/// with the same batch shape.
fn system(op: &'static str, a: &Tensor, b: &Tensor) -> TensorResult<(usize, usize, usize)> {
    a.same_device(b)?;
    a.same_dtype(op, b)?;
    let (batch, n) = square(op, a)?;
    let (b_batch, rows, m) = matrices(op, b)?;
    if rows != n || b_batch != a.dims()[..a.rank() - 2] {
        return Err(TensorError::MatmulShape {
            left: a.dims().to_vec(),
            right: b.dims().to_vec(),
        });
    }
    Ok((batch, n, m))
}

#[cfg(feature = "gpu")]
fn fits(op: &'static str, n: usize) -> TensorResult<()> {
    if n > FACTOR_MAX_DIM {
        return Err(TensorError::MatrixTooLarge {
            op,
            n,
            max: FACTOR_MAX_DIM,
        });
    }
    Ok(())
}

fn host<T: Element>(data: Vec<T>, dims: &[usize]) -> TensorResult<Tensor> {
    Tensor::from_vec(data, dims, &Device::cpu())
}

/// `f` applied to each `size`-element matrix of `t` in turn, the results joined.
fn each<T: Real + Element>(
    t: &Tensor,
    size: usize,
    f: impl FnMut(&[T]) -> Vec<T>,
) -> TensorResult<Vec<T>> {
    let data = t.to_vec::<T>()?;
    Ok(data.chunks(size.max(1)).flat_map(f).collect())
}

fn cholesky_host<T: Real + Element>(a: &Tensor, n: usize) -> TensorResult<Tensor> {
    host(each(a, n * n, |m: &[T]| factor::cholesky(m, n))?, a.dims())
}

fn paired<T: Real + Element>(
    a: &Tensor,
    b: &Tensor,
    n: usize,
    m: usize,
    f: impl Fn(&[T], &[T]) -> Vec<T>,
) -> TensorResult<Tensor> {
    let rhs = b.to_vec::<T>()?;
    let mut parts = rhs.chunks((n * m).max(1));
    let out = each(a, n * n, |am| {
        parts.next().map(|bm| f(am, bm)).unwrap_or_default()
    })?;
    host(out, b.dims())
}

fn slogdet_host<T: Real + Element>(
    a: &Tensor,
    batch: usize,
    n: usize,
) -> TensorResult<(Tensor, Tensor)> {
    let (mut signs, mut logs) = (vec![T::ONE; batch], vec![T::ZERO; batch]);
    if n > 0 {
        let data = a.to_vec::<T>()?;
        for (i, m) in data.chunks(n * n).enumerate() {
            (signs[i], logs[i]) = factor::slogdet(m, n);
        }
    }
    let dims = &a.dims()[..a.rank() - 2];
    Ok((host(signs, dims)?, host(logs, dims)?))
}

fn qr_host<T: Real + Element>(a: &Tensor, m: usize, n: usize) -> TensorResult<(Tensor, Tensor)> {
    let k = m.min(n);
    let (mut qs, mut rs) = (Vec::new(), Vec::new());
    each(a, m * n, |x: &[T]| {
        let (q, r) = factor::qr(x, m, n);
        qs.extend(q);
        rs.extend(r);
        Vec::new()
    })?;
    let lead = &a.dims()[..a.rank() - 2];
    let with = |r: usize, c: usize| [lead, &[r, c]].concat();
    Ok((host(qs, &with(m, k))?, host(rs, &with(k, n))?))
}

fn eigh_host<T: Real + Element>(a: &Tensor, n: usize) -> TensorResult<(Tensor, Tensor)> {
    let (mut ws, mut vs) = (Vec::new(), Vec::new());
    each(a, n * n, |x: &[T]| {
        let (w, v) = factor::eigh(x, n);
        ws.extend(w);
        vs.extend(v);
        Vec::new()
    })?;
    let lead = &a.dims()[..a.rank() - 2];
    Ok((host(ws, &[lead, &[n]].concat())?, host(vs, a.dims())?))
}

fn svd_host<T: Real + Element>(
    a: &Tensor,
    m: usize,
    n: usize,
) -> TensorResult<(Tensor, Tensor, Tensor)> {
    let k = m.min(n);
    let (mut us, mut ss, mut vhs) = (Vec::new(), Vec::new(), Vec::new());
    each(a, m * n, |x: &[T]| {
        let (u, s, vh) = factor::svd(x, m, n);
        us.extend(u);
        ss.extend(s);
        vhs.extend(vh);
        Vec::new()
    })?;
    let lead = &a.dims()[..a.rank() - 2];
    let with = |tail: &[usize]| [lead, tail].concat();
    Ok((
        host(us, &with(&[m, k]))?,
        host(ss, &with(&[k]))?,
        host(vhs, &with(&[k, n]))?,
    ))
}

/// Identity matrices shaped like the square matrices of `t`.
pub(crate) fn identity_like(t: &Tensor) -> TensorResult<Tensor> {
    let n = t.dims()[t.rank() - 1];
    let eye: Vec<f64> = (0..n * n)
        .map(|i| if i / n == i % n { 1.0 } else { 0.0 })
        .collect();
    Tensor::from_vec(eye, &[n, n], &Device::cpu())?
        .to_dtype(t.dtype())?
        .to(&t.device())?
        .broadcast_to(t.dims())?
        .contiguous()
}

impl Tensor {
    /// Matrix product over the last two dimensions with batch broadcasting.
    pub fn matmul(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::Matmul,
            &[self, rhs],
            || {
                self.same_device(rhs)?;
                self.same_dtype("matmul", rhs)?;
                #[cfg(feature = "gpu")]
                if self.on_gpu() {
                    return super::gpu::matmul(self, rhs);
                }
                if let Some(out) = self.matmul_by_transposed(rhs)? {
                    return Ok(out);
                }
                Ok(Tensor::from_array(cpu::matmul(self, rhs)?))
            },
        )
    }

    /// `self @ rhs` on the host as `(rhs^T @ self^T)^T` when `rhs` is the transpose of a
    /// row-major `[n, k]` matrix and `self` has at most `n` rows, so the host gemm reads the
    /// matrix in place instead of copying it; each output sums the same products in the
    /// same order.
    fn matmul_by_transposed(&self, rhs: &Tensor) -> TensorResult<Option<Tensor>> {
        let (&[k, n], Some(&last)) = (rhs.dims(), self.dims().last()) else {
            return Ok(None);
        };
        let rows = self.numel() / k.max(1);
        let rt = rhs.transpose(0, 1)?;
        if last != k || self.rank() < 2 || rhs.is_contiguous() || !rt.is_contiguous() || rows > n {
            return Ok(None);
        }
        let lhs = self.reshape(&[rows, k])?.transpose(0, 1)?;
        let out = Tensor::from_array(cpu::matmul(&rt, &lhs)?).transpose(0, 1)?;
        let mut dims = self.dims().to_vec();
        if let Some(d) = dims.last_mut() {
            *d = n;
        }
        if dims.len() == 2 {
            return Ok(Some(out));
        }
        Ok(Some(out.reshape(&dims)?))
    }

    /// `self.matmul(rhs)` plus `bias`, shaped `[n]` for a product with `n` columns. On a
    /// device the sum happens inside the gemm before the result is rounded to the dtype,
    /// where `matmul` then `add` rounds twice.
    pub fn matmul_bias(&self, rhs: &Tensor, bias: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::MatmulBias,
            &[self, rhs, bias],
            || {
                self.same_device(rhs)?;
                self.same_device(bias)?;
                self.same_dtype("matmul_bias", rhs)?;
                self.same_dtype("matmul_bias", bias)?;
                let n = rhs.dims().last().copied().unwrap_or(0);
                if bias.dims() != [n] {
                    return Err(TensorError::MatmulShape {
                        left: rhs.dims().to_vec(),
                        right: bias.dims().to_vec(),
                    });
                }
                #[cfg(feature = "gpu")]
                if self.on_gpu() {
                    return super::gpu::matmul_bias(self, rhs, Some(bias));
                }
                self.matmul(rhs)?.add(bias)
            },
        )
    }
    /// Lower Cholesky factor `l` of each symmetric positive definite matrix in the last
    /// two axes, `a = l l^T`, read from the lower triangle. A matrix that is not positive
    /// definite gives NaN rather than an error.
    pub fn cholesky(&self) -> TensorResult<Tensor> {
        record(|| Op::Cholesky, &[self], || self.cholesky_run())
    }

    fn cholesky_run(&self) -> TensorResult<Tensor> {
        let op = "cholesky";
        let (batch, n) = square(op, self)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            fits(op, n)?;
            let a = dense(self)?;
            let ab = buffer(&a)?;
            return wrap(ab.gpu().cholesky_dev(ab, batch, n)?, self.dims());
        }
        let _ = batch;
        match self.dtype() {
            DType::F64 => cholesky_host::<f64>(self, n),
            _ => cholesky_host::<f32>(self, n),
        }
    }

    /// `x` with `op(a) x = b` for triangular `a = self`: lower when `lower`, else upper,
    /// `op(a) = a^T` when `transpose`, and ones assumed on the diagonal when
    /// `unit_diagonal`. Only that triangle of `a` is read; `b` shares the batch shape.
    pub fn triangular_solve(
        &self,
        b: &Tensor,
        lower: bool,
        transpose: bool,
        unit_diagonal: bool,
    ) -> TensorResult<Tensor> {
        record(
            || Op::TriangularSolve {
                lower,
                transpose,
                unit: unit_diagonal,
            },
            &[self, b],
            || self.triangular_solve_run(b, lower, transpose, unit_diagonal),
        )
    }

    fn triangular_solve_run(
        &self,
        b: &Tensor,
        lower: bool,
        transpose: bool,
        unit: bool,
    ) -> TensorResult<Tensor> {
        let op = "triangular_solve";
        let (batch, n, m) = system(op, self, b)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            fits(op, n)?;
            let (a, b) = (dense(self)?, dense(b)?);
            let (ab, bb) = (buffer(&a)?, buffer(&b)?);
            let x = ab
                .gpu()
                .triangular_solve_dev(ab, bb, batch, n, m, [lower, transpose, unit])?;
            return wrap(x, b.dims());
        }
        let _ = batch;
        match self.dtype() {
            DType::F64 => paired::<f64>(self, b, n, m, |a, b| {
                factor::triangular_solve(a, b, n, m, lower, transpose, unit)
            }),
            _ => paired::<f32>(self, b, n, m, |a, b| {
                factor::triangular_solve(a, b, n, m, lower, transpose, unit)
            }),
        }
    }

    /// `x` with `l l^T x = b` for the lower Cholesky factor `l = self`.
    pub fn cholesky_solve(&self, b: &Tensor) -> TensorResult<Tensor> {
        let y = self.triangular_solve(b, true, false, false)?;
        self.triangular_solve(&y, true, true, false)
    }

    /// `x` with `a x = b` for square `a = self` by LU with partial pivoting; `b` shares
    /// the batch shape. A singular `a` gives infinities or NaN rather than an error.
    pub fn solve(&self, b: &Tensor) -> TensorResult<Tensor> {
        record(|| Op::Solve, &[self, b], || self.solve_run(b))
    }

    fn solve_run(&self, b: &Tensor) -> TensorResult<Tensor> {
        let op = "solve";
        let (batch, n, m) = system(op, self, b)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            fits(op, n)?;
            let (a, b) = (dense(self)?, dense(b)?);
            let (ab, bb) = (buffer(&a)?, buffer(&b)?);
            return wrap(ab.gpu().lu_solve_dev(ab, bb, batch, n, m)?, b.dims());
        }
        let _ = batch;
        match self.dtype() {
            DType::F64 => paired::<f64>(self, b, n, m, |a, b| factor::solve(a, b, n, m)),
            _ => paired::<f32>(self, b, n, m, |a, b| factor::solve(a, b, n, m)),
        }
    }

    /// Inverse of each square matrix, as [`solve`](Tensor::solve) against the identity.
    pub fn inverse(&self) -> TensorResult<Tensor> {
        square("inverse", self)?;
        self.solve(&identity_like(self)?)
    }

    /// Sign, `-1`, `0` or `1`, and log of the absolute value of the determinant of each
    /// square matrix, shaped like the batch.
    pub fn slogdet(&self) -> TensorResult<(Tensor, Tensor)> {
        pair(record_many(
            || Op::Slogdet,
            &[self],
            || {
                let (sign, logabs) = self.slogdet_run()?;
                Ok(vec![sign, logabs])
            },
        )?)
    }

    fn slogdet_run(&self) -> TensorResult<(Tensor, Tensor)> {
        let op = "slogdet";
        let (batch, n) = square(op, self)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            fits(op, n)?;
            let a = dense(self)?;
            let ab = buffer(&a)?;
            let (sign, logabs) = ab.gpu().slogdet_dev(ab, batch, n)?;
            let dims = &self.dims()[..self.rank() - 2];
            return Ok((wrap(sign, dims)?, wrap(logabs, dims)?));
        }
        match self.dtype() {
            DType::F64 => slogdet_host::<f64>(self, batch, n),
            _ => slogdet_host::<f32>(self, batch, n),
        }
    }

    /// Determinant of each square matrix, `sign * exp(logabsdet)` of
    /// [`slogdet`](Tensor::slogdet).
    pub fn det(&self) -> TensorResult<Tensor> {
        let (sign, logabs) = self.slogdet()?;
        sign.mul(&logabs.exp()?)
    }

    /// Reduced QR of each `m x n` matrix by Householder reflections: `q`, `m x k`, with
    /// orthonormal columns and upper triangular `r`, `k x n`, with a non-negative
    /// diagonal, `k = min(m, n)`.
    pub fn qr(&self) -> TensorResult<(Tensor, Tensor)> {
        pair(record_many(
            || Op::Qr,
            &[self],
            || {
                let (q, r) = self.qr_run()?;
                Ok(vec![q, r])
            },
        )?)
    }

    fn qr_run(&self) -> TensorResult<(Tensor, Tensor)> {
        let op = "qr";
        let (lead, m, n) = matrices(op, self)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            fits(op, m.max(n))?;
            let a = dense(self)?;
            let ab = buffer(&a)?;
            let (q, r) = ab.gpu().qr_dev(ab, lead.iter().product(), m, n)?;
            let k = m.min(n);
            let with = |r: usize, c: usize| [&lead[..], &[r, c]].concat();
            return Ok((wrap(q, &with(m, k))?, wrap(r, &with(k, n))?));
        }
        let _ = lead;
        match self.dtype() {
            DType::F64 => qr_host::<f64>(self, m, n),
            _ => qr_host::<f32>(self, m, n),
        }
    }

    /// Eigenvalues in ascending order and orthonormal eigenvector columns of each
    /// symmetric matrix, read from its lower triangle, by cyclic Jacobi rotations; each
    /// eigenvector has its largest-magnitude entry positive.
    pub fn eigh(&self) -> TensorResult<(Tensor, Tensor)> {
        pair(record_many(
            || Op::Eigh,
            &[self],
            || {
                let (w, v) = self.eigh_run()?;
                Ok(vec![w, v])
            },
        )?)
    }

    fn eigh_run(&self) -> TensorResult<(Tensor, Tensor)> {
        let op = "eigh";
        let (batch, n) = square(op, self)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            fits(op, n)?;
            let a = dense(self)?;
            let ab = buffer(&a)?;
            let (w, v) = ab.gpu().eigh_dev(ab, batch, n)?;
            let lead = &self.dims()[..self.rank() - 2];
            return Ok((wrap(w, &[lead, &[n]].concat())?, wrap(v, self.dims())?));
        }
        let _ = batch;
        match self.dtype() {
            DType::F64 => eigh_host::<f64>(self, n),
            _ => eigh_host::<f32>(self, n),
        }
    }

    /// Reduced SVD of each `m x n` matrix by one-sided Jacobi: `u`, `m x k`, the singular
    /// values in descending order, `k`, and `vh`, `k x n`, with `a = u diag(s) vh` and
    /// `k = min(m, n)`; each column of `u` has its largest-magnitude entry positive
    /// when `m >= n`, else each row of `vh`.
    pub fn svd(&self) -> TensorResult<(Tensor, Tensor, Tensor)> {
        triple(record_many(
            || Op::Svd,
            &[self],
            || {
                let (u, s, vh) = self.svd_run()?;
                Ok(vec![u, s, vh])
            },
        )?)
    }

    fn svd_run(&self) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let op = "svd";
        let (lead, m, n) = matrices(op, self)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            fits(op, m.max(n))?;
            let batch = lead.iter().product();
            let tall = |a: &Tensor, m: usize, n: usize| -> TensorResult<[Tensor; 3]> {
                let a = dense(a)?;
                let ab = buffer(&a)?;
                let (u, s, vh) = ab.gpu().svd_dev(ab, batch, m, n)?;
                let with = |tail: &[usize]| [&lead[..], tail].concat();
                Ok([
                    wrap(u, &with(&[m, n]))?,
                    wrap(s, &with(&[n]))?,
                    wrap(vh, &with(&[n, n]))?,
                ])
            };
            if m >= n {
                let [u, s, vh] = tall(self, m, n)?;
                return Ok((u, s, vh));
            }
            let flipped = self.transpose(self.rank() - 2, self.rank() - 1)?;
            let [u, s, vh] = tall(&flipped, n, m)?;
            let swap = |t: &Tensor| t.transpose(t.rank() - 2, t.rank() - 1)?.contiguous();
            return Ok((swap(&vh)?, s, swap(&u)?));
        }
        let _ = lead;
        match self.dtype() {
            DType::F64 => svd_host::<f64>(self, m, n),
            _ => svd_host::<f32>(self, m, n),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::*;
    use crate::autodiff::check::{gpu, values};
    use crate::device::Device;
    use crate::trace::check::{assert_near, host64};
    use crate::trace::{TraceResult, flat_vmap};
    use numina::DType;

    fn rand(dims: &[usize], seed: u64, dtype: DType) -> Tensor {
        let n = dims.iter().product();
        Tensor::from_vec(values(n, seed, -1.0, 1.0), dims, &Device::cpu())
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    }

    fn mt(t: &Tensor) -> Tensor {
        t.transpose(t.rank() - 2, t.rank() - 1).unwrap()
    }

    fn spd(dims: &[usize], seed: u64, dtype: DType) -> Tensor {
        let x = rand(dims, seed, dtype);
        let shift = identity_like(&x)
            .unwrap()
            .mul_scalar(dims[dims.len() - 1] as f64);
        x.matmul(&mt(&x)).unwrap().add(&shift.unwrap()).unwrap()
    }

    fn dominant(dims: &[usize], seed: u64, dtype: DType) -> Tensor {
        let x = rand(dims, seed, dtype);
        let shift = identity_like(&x).unwrap().mul_scalar(3.0).unwrap();
        x.add(&shift).unwrap()
    }

    fn near(got: &Tensor, want: &Tensor, tol: f64) {
        assert_near(from_ref(got), from_ref(want), tol);
    }

    fn diag(v: &Tensor) -> Tensor {
        let n = v.dims()[v.rank() - 1];
        let eye = identity_like(&Tensor::zeros(&[n, n], v.dtype(), &v.device()).unwrap());
        v.unsqueeze(v.rank()).unwrap().mul(&eye.unwrap()).unwrap()
    }

    fn triangular(a: &Tensor, lower: bool, unit: bool) -> Tensor {
        let edge = isize::from(unit);
        let part = if lower {
            a.tril(-edge).unwrap()
        } else {
            a.triu(edge).unwrap()
        };
        if unit {
            part.add(&identity_like(a).unwrap()).unwrap()
        } else {
            part
        }
    }

    #[test]
    fn transposed_weight_products_match_dense_ones() {
        let cpu = Device::cpu();
        let make = |dims: &[usize], seed: u64| {
            let n = dims.iter().product();
            let data: Vec<f32> = values(n, seed, -1.0, 1.0)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            Tensor::from_vec(data, dims, &cpu).unwrap()
        };
        let w = make(&[300, 70], 1);
        let wt = w.transpose(0, 1).unwrap();
        let dense = wt.contiguous().unwrap();
        for dims in [vec![1, 70], vec![2, 3, 70], vec![301, 70]] {
            let x = make(&dims, 2);
            let got = x.matmul(&wt).unwrap().to_vec::<f32>().unwrap();
            let want = x.matmul(&dense).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn factorizations_reconstruct_their_input() {
        let cpu = Device::cpu();
        for (dtype, tol) in [(DType::F64, 1e-10), (DType::F32, 2e-4)] {
            let a = spd(&[2, 5, 5], 1, dtype);
            let b = rand(&[2, 5, 3], 2, dtype);
            let l = a.cholesky().unwrap();
            near(&l.matmul(&mt(&l)).unwrap(), &a, tol);
            assert!(host64(&l.triu(1).unwrap()).iter().all(|&v| v == 0.0));
            near(&a.matmul(&l.cholesky_solve(&b).unwrap()).unwrap(), &b, tol);
            let g = dominant(&[2, 5, 5], 3, dtype);
            for code in 0..8 {
                let (lower, transpose, unit) = (code & 1 == 1, code & 2 == 2, code & 4 == 4);
                let x = g.triangular_solve(&b, lower, transpose, unit).unwrap();
                let t = triangular(&g, lower, unit);
                let t = if transpose { mt(&t) } else { t };
                near(&t.matmul(&x).unwrap(), &b, tol);
            }
            let x = g.solve(&b).unwrap();
            near(&g.matmul(&x).unwrap(), &b, tol);
            let inv = g.inverse().unwrap();
            near(&g.matmul(&inv).unwrap(), &identity_like(&g).unwrap(), tol);
            let (sign, logabs) = a.slogdet().unwrap();
            let diagonal = l.mul(&identity_like(&l).unwrap()).unwrap().sum(&[2], false);
            let log_diag = diagonal.unwrap().log().unwrap().sum(&[1], false).unwrap();
            near(&sign, &Tensor::ones(&[2], dtype, &cpu).unwrap(), 0.0);
            near(&logabs, &log_diag.mul_scalar(2.0).unwrap(), tol);
            let swap = [0.0, 2.0, 3.0, 1.0, 2.0, 1.0, 3.0, 1.0, 1.0];
            let swap = Tensor::from_slice(&swap, &[3, 3], &cpu).unwrap();
            let det = swap.to_dtype(dtype).unwrap().det().unwrap();
            assert!((host64(&det)[0] + 11.0).abs() < tol * 10.0);
            let singular = Tensor::ones(&[3, 3], dtype, &cpu).unwrap();
            let (sign, logabs) = singular.slogdet().unwrap();
            assert_eq!(host64(&sign), [0.0]);
            assert_eq!(host64(&logabs), [f64::NEG_INFINITY]);
            for dims in [[2, 5, 3], [2, 3, 5]] {
                let x = rand(&dims, 4, dtype);
                let k = dims[1].min(dims[2]);
                let (q, r) = x.qr().unwrap();
                near(&q.matmul(&r).unwrap(), &x, tol);
                let eye = identity_like(&Tensor::zeros(&[2, k, k], dtype, &cpu).unwrap());
                near(&mt(&q).matmul(&q).unwrap(), &eye.unwrap(), tol);
                near(&r, &r.triu(0).unwrap(), 0.0);
                let (u, s, vh) = x.svd().unwrap();
                assert_eq!(s.dims(), [2, k]);
                near(&u.matmul(&diag(&s)).unwrap().matmul(&vh).unwrap(), &x, tol);
                let sv = host64(&s);
                assert!(sv.chunks(k).all(|r| r.windows(2).all(|w| w[0] >= w[1])));
            }
            let (w, v) = a.eigh().unwrap();
            near(
                &v.matmul(&diag(&w)).unwrap().matmul(&mt(&v)).unwrap(),
                &a,
                tol,
            );
            let wv = host64(&w);
            assert!(wv.chunks(5).all(|r| r.windows(2).all(|w| w[0] <= w[1])));
        }
    }

    #[test]
    fn bad_operands_give_typed_errors() {
        let cpu = Device::cpu();
        let half = rand(&[3, 3], 5, DType::BF16);
        assert!(matches!(
            half.cholesky(),
            Err(TensorError::Numina(NuminaError::UnsupportedDType { .. }))
        ));
        let wide = rand(&[2, 3], 6, DType::F32);
        assert!(matches!(
            wide.solve(&wide),
            Err(TensorError::NotSquare { .. })
        ));
        assert!(matches!(wide.eigh(), Err(TensorError::NotSquare { .. })));
        let a = dominant(&[2, 3, 3], 7, DType::F32);
        let b = rand(&[3, 3, 1], 8, DType::F32);
        assert!(matches!(a.solve(&b), Err(TensorError::MatmulShape { .. })));
        let vector = Tensor::ones(&[3], DType::F32, &cpu).unwrap();
        assert!(vector.qr().is_err());
    }

    #[test]
    fn vmap_batches_factorizations() {
        let a = dominant(&[3, 4, 4], 9, DType::F64);
        let b = rand(&[3, 4, 2], 10, DType::F64);
        let f = |v: &[Tensor]| -> TraceResult<Vec<Tensor>> {
            let l = v[0].matmul(&mt(&v[0]))?.cholesky()?;
            let (_, logabs) = v[0].slogdet()?;
            Ok(vec![l.cholesky_solve(&v[1])?, v[0].solve(&v[1])?, logabs])
        };
        let mapped = flat_vmap(f, &[Some(0), Some(0)], &[0, 0, 0]);
        let got = mapped(&[a.clone(), b.clone()]).unwrap();
        let want = f(&[a, b]).unwrap();
        assert_near(&got, &want, 1e-10);
    }

    #[test]
    fn device_factorizations_match_host() {
        let Some(device) = gpu() else { return };
        for (dtype, tol) in [(DType::F32, 2e-3), (DType::F64, 1e-10)] {
            for (batch, n) in [(3, 1), (2, 7), (1, 64)] {
                let a = spd(&[batch, n, n], 11, dtype);
                let g = dominant(&[batch, n, n], 12, dtype);
                let b = rand(&[batch, n, 3], 13, dtype);
                let on = |t: &Tensor| t.to(&device).unwrap();
                let (da, dg, db) = (on(&a), on(&g), on(&b));
                near(&da.cholesky().unwrap(), &a.cholesky().unwrap(), tol);
                for code in 0..8 {
                    let (lower, transpose, unit) = (code & 1 == 1, code & 2 == 2, code & 4 == 4);
                    near(
                        &dg.triangular_solve(&db, lower, transpose, unit).unwrap(),
                        &g.triangular_solve(&b, lower, transpose, unit).unwrap(),
                        tol,
                    );
                }
                near(&dg.solve(&db).unwrap(), &g.solve(&b).unwrap(), tol);
                near(&dg.inverse().unwrap(), &g.inverse().unwrap(), tol);
                let swapped = mt(&g);
                near(
                    &on(&swapped).solve(&db).unwrap(),
                    &swapped.solve(&b).unwrap(),
                    tol,
                );
                let (ds, dl) = dg.neg().unwrap().slogdet().unwrap();
                let (hs, hl) = g.neg().unwrap().slogdet().unwrap();
                near(&ds, &hs, 0.0);
                near(&dl, &hl, tol);
            }
            let singular = Tensor::ones(&[1, 3, 3], dtype, &device).unwrap();
            let (sign, logabs) = singular.slogdet().unwrap();
            assert_eq!(host64(&sign), [0.0]);
            assert_eq!(host64(&logabs), [f64::NEG_INFINITY]);
            let big = Tensor::zeros(&[65, 65], dtype, &device).unwrap();
            assert!(matches!(
                big.cholesky(),
                Err(TensorError::MatrixTooLarge { .. })
            ));
            for dims in [[2, 6, 4], [2, 4, 6], [1, 64, 64]] {
                let x = rand(&dims, 14, dtype);
                let dx = x.to(&device).unwrap();
                let (q, r) = x.qr().unwrap();
                let (dq, dr) = dx.qr().unwrap();
                near(&dq, &q, tol);
                near(&dr, &r, tol);
                let (u, s, vh) = x.svd().unwrap();
                let (du, ds, dvh) = dx.svd().unwrap();
                near(&ds, &s, tol);
                near(&du, &u, tol);
                near(&dvh, &vh, tol);
            }
            for n in [1, 6, 64] {
                let a = spd(&[2, n, n], 15, dtype);
                let (w, v) = a.eigh().unwrap();
                let (dw, dv) = a.to(&device).unwrap().eigh().unwrap();
                near(&dw, &w, tol);
                near(&dv, &v, tol);
            }
        }
    }

    #[test]
    fn matmul_broadcasts_batches() {
        let cpu = Device::cpu();
        let a = Tensor::from_slice(
            &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[2, 2, 2],
            &cpu,
        )
        .unwrap();
        let eye = Tensor::from_slice(&[0.0f32, 1.0, 1.0, 0.0], &[2, 2], &cpu).unwrap();
        let out = a.matmul(&eye).unwrap();
        assert_eq!(out.dims(), [2, 2, 2]);
        assert_eq!(
            out.to_vec::<f32>().unwrap(),
            [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0]
        );
        let b = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 2.0], &[1, 2, 2], &cpu).unwrap();
        let out = a.matmul(&b).unwrap();
        assert_eq!(
            out.to_vec::<f32>().unwrap(),
            [1.0, 4.0, 3.0, 8.0, 5.0, 12.0, 7.0, 16.0]
        );
        let direct = cpu::matmul(&a, &b).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(out.to_vec::<f32>().unwrap(), direct);
        assert!(
            a.matmul(&Tensor::zeros(&[3, 2], DType::F32, &cpu).unwrap())
                .is_err()
        );
    }
}
