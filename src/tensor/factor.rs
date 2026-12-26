use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Float type the host factorizations run in.
pub(super) trait Real:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    const EPS: Self;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn ln(self) -> Self;
    fn neg_infinity() -> Self;
}

impl Real for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    const EPS: f32 = f32::EPSILON;
    fn sqrt(self) -> f32 {
        f32::sqrt(self)
    }
    fn abs(self) -> f32 {
        f32::abs(self)
    }
    fn ln(self) -> f32 {
        f32::ln(self)
    }
    fn neg_infinity() -> f32 {
        f32::NEG_INFINITY
    }
}

impl Real for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    const EPS: f64 = f64::EPSILON;
    fn sqrt(self) -> f64 {
        f64::sqrt(self)
    }
    fn abs(self) -> f64 {
        f64::abs(self)
    }
    fn ln(self) -> f64 {
        f64::ln(self)
    }
    fn neg_infinity() -> f64 {
        f64::NEG_INFINITY
    }
}

const SWEEPS: usize = 64;

/// Lower Cholesky factor of the `n x n` matrix `a` read from its lower triangle.
pub(super) fn cholesky<T: Real>(a: &[T], n: usize) -> Vec<T> {
    let mut l = vec![T::ZERO; n * n];
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d = d - l[j * n + k] * l[j * n + k];
        }
        let d = d.sqrt();
        l[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s = s - l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = s / d;
        }
    }
    l
}

/// `x` with `op(a) x = b` for triangular `a`, `n x n`, and `b`, `n x m`; `op` transposes
/// when `transpose`, and the diagonal counts as ones when `unit`.
pub(super) fn triangular_solve<T: Real>(
    a: &[T],
    b: &[T],
    n: usize,
    m: usize,
    lower: bool,
    transpose: bool,
    unit: bool,
) -> Vec<T> {
    let at = |i: usize, j: usize| {
        if transpose {
            a[j * n + i]
        } else {
            a[i * n + j]
        }
    };
    let mut x = b.to_vec();
    let forward = lower != transpose;
    for step in 0..n {
        let i = if forward { step } else { n - 1 - step };
        let done: Vec<usize> = if forward {
            (0..i).collect()
        } else {
            (i + 1..n).collect()
        };
        for c in 0..m {
            let mut s = x[i * m + c];
            for &j in &done {
                s = s - at(i, j) * x[j * m + c];
            }
            x[i * m + c] = if unit { s } else { s / at(i, i) };
        }
    }
    x
}

/// LU factors of `a` with partial pivoting, unit lower below the diagonal and upper on
/// and above it, and the source row of each row.
pub(super) fn lu<T: Real>(a: &[T], n: usize) -> (Vec<T>, Vec<usize>) {
    let mut f = a.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut p = k;
        for i in k + 1..n {
            if f[i * n + k].abs() > f[p * n + k].abs() {
                p = i;
            }
        }
        if p != k {
            for j in 0..n {
                f.swap(k * n + j, p * n + j);
            }
            perm.swap(k, p);
        }
        let d = f[k * n + k];
        for i in k + 1..n {
            let factor = f[i * n + k] / d;
            f[i * n + k] = factor;
            for j in k + 1..n {
                f[i * n + j] = f[i * n + j] - factor * f[k * n + j];
            }
        }
    }
    (f, perm)
}

/// `x` with `a x = b` for `a`, `n x n`, and `b`, `n x m`.
pub(super) fn solve<T: Real>(a: &[T], b: &[T], n: usize, m: usize) -> Vec<T> {
    let (f, perm) = lu(a, n);
    let mut pb = Vec::with_capacity(n * m);
    for &row in &perm {
        pb.extend_from_slice(&b[row * m..(row + 1) * m]);
    }
    let y = triangular_solve(&f, &pb, n, m, true, false, true);
    triangular_solve(&f, &y, n, m, false, false, false)
}

/// Sign and log of the absolute value of the determinant of `a`.
pub(super) fn slogdet<T: Real>(a: &[T], n: usize) -> (T, T) {
    let (f, perm) = lu(a, n);
    let mut sign = T::ONE;
    let mut log = T::ZERO;
    let mut seen = vec![false; n];
    for start in 0..n {
        let mut i = start;
        let mut len = 0;
        while !seen[i] {
            seen[i] = true;
            i = perm[i];
            len += 1;
        }
        if len % 2 == 0 && len > 0 {
            sign = -sign;
        }
    }
    for k in 0..n {
        let d = f[k * n + k];
        if d == T::ZERO {
            return (T::ZERO, T::neg_infinity());
        }
        if d < T::ZERO {
            sign = -sign;
        }
        log = log + d.abs().ln();
    }
    (sign, log)
}

/// Reduced QR of `a`, `m x n`, by Householder reflections: `q`, `m x k`, with orthonormal
/// columns and upper `r`, `k x n`, with a non-negative diagonal, `k = min(m, n)`.
pub(super) fn qr<T: Real>(a: &[T], m: usize, n: usize) -> (Vec<T>, Vec<T>) {
    let k = m.min(n);
    let mut w = a.to_vec();
    let mut vs: Vec<Vec<T>> = Vec::with_capacity(k);
    for j in 0..k {
        let mut norm = T::ZERO;
        for i in j..m {
            norm = norm + w[i * n + j] * w[i * n + j];
        }
        let norm = norm.sqrt();
        let x0 = w[j * n + j];
        let alpha = if x0 < T::ZERO { norm } else { -norm };
        let mut v: Vec<T> = (j..m).map(|i| w[i * n + j]).collect();
        v[0] = v[0] - alpha;
        let mut vv = T::ZERO;
        for &e in &v {
            vv = vv + e * e;
        }
        if vv > T::ZERO {
            for c in j..n {
                let mut s = T::ZERO;
                for (t, &e) in v.iter().enumerate() {
                    s = s + e * w[(j + t) * n + c];
                }
                let s = (s + s) / vv;
                for (t, &e) in v.iter().enumerate() {
                    w[(j + t) * n + c] = w[(j + t) * n + c] - s * e;
                }
            }
        }
        vs.push(if vv > T::ZERO { v } else { Vec::new() });
    }
    let mut q = vec![T::ZERO; m * k];
    for i in 0..k {
        q[i * k + i] = T::ONE;
    }
    for j in (0..k).rev() {
        let v = &vs[j];
        if v.is_empty() {
            continue;
        }
        let vv = v.iter().fold(T::ZERO, |s, &e| s + e * e);
        for c in 0..k {
            let mut s = T::ZERO;
            for (t, &e) in v.iter().enumerate() {
                s = s + e * q[(j + t) * k + c];
            }
            let s = (s + s) / vv;
            for (t, &e) in v.iter().enumerate() {
                q[(j + t) * k + c] = q[(j + t) * k + c] - s * e;
            }
        }
    }
    let mut r = vec![T::ZERO; k * n];
    for i in 0..k {
        for c in i..n {
            r[i * n + c] = w[i * n + c];
        }
    }
    for i in 0..k {
        if r[i * n + i] < T::ZERO {
            for c in i..n {
                r[i * n + c] = -r[i * n + c];
            }
            for row in 0..m {
                q[row * k + i] = -q[row * k + i];
            }
        }
    }
    (q, r)
}

/// Flip each column of `v`, `rows x cols`, so its largest-magnitude entry is positive, and
/// the same column of `w`, `w_rows x cols`, along with it.
fn orient<T: Real>(v: &mut [T], rows: usize, cols: usize, w: &mut [T], w_rows: usize) {
    for c in 0..cols {
        let mut big = 0;
        for r in 1..rows {
            if v[r * cols + c].abs() > v[big * cols + c].abs() {
                big = r;
            }
        }
        if rows > 0 && v[big * cols + c] < T::ZERO {
            for r in 0..rows {
                v[r * cols + c] = -v[r * cols + c];
            }
            for r in 0..w_rows {
                w[r * cols + c] = -w[r * cols + c];
            }
        }
    }
}

/// Plane rotation `(c, s)` that zeroes the off-diagonal entry of `[[app, apq], [apq, aqq]]`.
fn rotation<T: Real>(app: T, aqq: T, apq: T) -> (T, T) {
    let two = T::ONE + T::ONE;
    let tau = (aqq - app) / (two * apq);
    let root = (T::ONE + tau * tau).sqrt();
    let t = if tau < T::ZERO {
        -T::ONE / (-tau + root)
    } else {
        T::ONE / (tau + root)
    };
    let c = T::ONE / (T::ONE + t * t).sqrt();
    (c, t * c)
}

/// Eigenvalues in ascending order and orthonormal eigenvector columns of the symmetric
/// `n x n` matrix read from the lower triangle of `a`, by cyclic Jacobi rotations.
pub(super) fn eigh<T: Real>(a: &[T], n: usize) -> (Vec<T>, Vec<T>) {
    let mut s = vec![T::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            s[i * n + j] = a[i * n + j];
            s[j * n + i] = a[i * n + j];
        }
    }
    let mut v = vec![T::ZERO; n * n];
    for i in 0..n {
        v[i * n + i] = T::ONE;
    }
    for _ in 0..SWEEPS {
        let mut off = T::ZERO;
        let mut total = T::ZERO;
        for i in 0..n {
            for j in 0..n {
                let e = s[i * n + j] * s[i * n + j];
                total = total + e;
                if i != j {
                    off = off + e;
                }
            }
        }
        if off <= T::EPS * T::EPS * total {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = s[p * n + q];
                if apq == T::ZERO {
                    continue;
                }
                let (c, sn) = rotation(s[p * n + p], s[q * n + q], apq);
                for k in 0..n {
                    let (kp, kq) = (s[k * n + p], s[k * n + q]);
                    s[k * n + p] = c * kp - sn * kq;
                    s[k * n + q] = sn * kp + c * kq;
                }
                for k in 0..n {
                    let (pk, qk) = (s[p * n + k], s[q * n + k]);
                    s[p * n + k] = c * pk - sn * qk;
                    s[q * n + k] = sn * pk + c * qk;
                }
                for k in 0..n {
                    let (kp, kq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * kp - sn * kq;
                    v[k * n + q] = sn * kp + c * kq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| {
        s[x * n + x]
            .partial_cmp(&s[y * n + y])
            .unwrap_or(Ordering::Equal)
    });
    let w: Vec<T> = order.iter().map(|&i| s[i * n + i]).collect();
    let mut sorted = vec![T::ZERO; n * n];
    for r in 0..n {
        for (c, &from) in order.iter().enumerate() {
            sorted[r * n + c] = v[r * n + from];
        }
    }
    orient(&mut sorted, n, n, &mut [], 0);
    (w, sorted)
}

/// Reduced SVD of `a`, `m x n` with `m >= n`, by one-sided Jacobi: `u`, `m x n`, the
/// descending singular values and `v`, `n x n`, with `a = u diag(s) v^T`.
fn svd_tall<T: Real>(a: &[T], m: usize, n: usize) -> (Vec<T>, Vec<T>, Vec<T>) {
    let mut u = a.to_vec();
    let mut v = vec![T::ZERO; n * n];
    for i in 0..n {
        v[i * n + i] = T::ONE;
    }
    for _ in 0..SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (mut alpha, mut beta, mut gamma) = (T::ZERO, T::ZERO, T::ZERO);
                for i in 0..m {
                    let (up, uq) = (u[i * n + p], u[i * n + q]);
                    alpha = alpha + up * up;
                    beta = beta + uq * uq;
                    gamma = gamma + up * uq;
                }
                if gamma.abs() <= T::EPS * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let (c, s) = rotation(alpha, beta, gamma);
                for i in 0..m {
                    let (up, uq) = (u[i * n + p], u[i * n + q]);
                    u[i * n + p] = c * up - s * uq;
                    u[i * n + q] = s * up + c * uq;
                }
                for i in 0..n {
                    let (vp, vq) = (v[i * n + p], v[i * n + q]);
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let norms: Vec<T> = (0..n)
        .map(|c| {
            (0..m)
                .fold(T::ZERO, |s, i| s + u[i * n + c] * u[i * n + c])
                .sqrt()
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| norms[y].partial_cmp(&norms[x]).unwrap_or(Ordering::Equal));
    let s: Vec<T> = order.iter().map(|&c| norms[c]).collect();
    let mut us = vec![T::ZERO; m * n];
    let mut vs = vec![T::ZERO; n * n];
    for (c, &from) in order.iter().enumerate() {
        let norm = norms[from];
        for i in 0..m {
            us[i * n + c] = if norm > T::ZERO {
                u[i * n + from] / norm
            } else {
                T::ZERO
            };
        }
        for i in 0..n {
            vs[i * n + c] = v[i * n + from];
        }
    }
    orient(&mut us, m, n, &mut vs, n);
    (us, s, vs)
}

/// Reduced SVD of `a`, `m x n`: `u`, `m x k`, the descending singular values and `vh`,
/// `k x n`, with `a = u diag(s) vh` and `k = min(m, n)`.
pub(super) fn svd<T: Real>(a: &[T], m: usize, n: usize) -> (Vec<T>, Vec<T>, Vec<T>) {
    let k = m.min(n);
    if m >= n {
        let (u, s, v) = svd_tall(a, m, n);
        let mut vh = vec![T::ZERO; k * n];
        for i in 0..k {
            for j in 0..n {
                vh[i * n + j] = v[j * n + i];
            }
        }
        return (u, s, vh);
    }
    let mut at = vec![T::ZERO; n * m];
    for i in 0..m {
        for j in 0..n {
            at[j * m + i] = a[i * n + j];
        }
    }
    let (ut, s, vt) = svd_tall(&at, n, m);
    let mut vh = vec![T::ZERO; k * n];
    for i in 0..k {
        for j in 0..n {
            vh[i * n + j] = ut[j * k + i];
        }
    }
    (vt, s, vh)
}
