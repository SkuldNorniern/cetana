use numina::DType;
use zengpu::hal::Scalar;

use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};

/// Largest matrix side the one-workgroup factorization kernels hold in shared memory.
pub(crate) const FACTOR_MAX_DIM: usize = 64;

const SLOTS: usize = FACTOR_MAX_DIM * FACTOR_MAX_DIM;

const SWEEPS: usize = 64;

const PUSH: &str = "push P { n: u32, m: u32, nn: u32, nm: u32 }\n";

fn load(ty: &str, src: &str) -> String {
    format!(
        "shared s: array<{ty}, {SLOTS}>
let g = group_id().x
let lane = local_id().x
let base = g * p.nn
let chunks = (p.nn + 255u32) / 256u32
for c in 0..chunks {{
let e = lane + c * 256u32
if e < p.nn {{
s[e] = {src}[base + e]
}}
}}
barrier()
"
    )
}

const ELIMINATE: &str = "let rest = p.n - k - 1u32
let lo = k + 1u32
let rc = (rest + 255u32) / 256u32
for c in 0..rc {
let i = lo + lane + c * 256u32
if i < p.n {
s[i * p.n + k] = s[i * p.n + k] / d
}
}
barrier()
let tri = rest * rest
let tc = (tri + 255u32) / 256u32
for c in 0..tc {
let e = lane + c * 256u32
if e < tri {
let i = lo + e / rest
let j = lo + e % rest
";

fn cholesky_source(ty: &str) -> String {
    format!(
        "{PUSH}@workgroup_size(256)
kernel cholesky(a: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
{load}for k in 0..p.n {{
if lane == 0u32 {{
s[k * p.n + k] = sqrt(s[k * p.n + k])
}}
barrier()
let d = s[k * p.n + k]
{ELIMINATE}if j <= i {{
s[i * p.n + j] = s[i * p.n + j] - s[i * p.n + k] * s[j * p.n + k]
}}
}}
}}
barrier()
}}
for c in 0..chunks {{
let e = lane + c * 256u32
if e < p.nn {{
let zero: {ty} = 0.0
out[base + e] = select(e % p.n <= e / p.n, s[e], zero)
}}
}}
}}
",
        load = load(ty, "a")
    )
}

/// Statements that substitute through one column `col` of `b` into `out`, with rows
/// visited in order when `forward`, reading `op(a)[i][j]` as `{elem}`.
fn substitute(forward: bool, elem: impl Fn(&str, &str) -> String, unit: bool, rhs: &str) -> String {
    let (row, dep) = if forward {
        ("step", "t")
    } else {
        ("p.n - 1u32 - step", "p.n - 1u32 - t")
    };
    let finish = if unit {
        "acc".to_owned()
    } else {
        format!("acc / {}", elem("i", "i"))
    };
    format!(
        "for step in 0..p.n {{
let i = {row}
let acc = {rhs}
for t in 0..step {{
let j = {dep}
acc = acc - {e} * out[bb + j * p.m + col]
}}
out[bb + i * p.m + col] = {finish}
}}
",
        e = elem("i", "j")
    )
}

fn columns(body: &str) -> String {
    format!(
        "let bb = g * p.nm
let cc = (p.m + 255u32) / 256u32
for c in 0..cc {{
let col = lane + c * 256u32
if col < p.m {{
{body}}}
}}
"
    )
}

fn triangular_source(ty: &str, lower: bool, transpose: bool, unit: bool) -> String {
    let elem = move |i: &str, j: &str| {
        if transpose {
            format!("s[{j} * p.n + {i}]")
        } else {
            format!("s[{i} * p.n + {j}]")
        }
    };
    let body = substitute(lower != transpose, elem, unit, "b[bb + i * p.m + col]");
    format!(
        "{PUSH}@workgroup_size(256)
kernel triangular_solve(a: device buffer<{ty}>, b: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
{load}{cols}}}
",
        load = load(ty, "a"),
        cols = columns(&body)
    )
}

fn lu_source(ty: &str, det: bool) -> String {
    let (args, track, finish) = if det {
        (
            format!("sign: device mut buffer<{ty}>, logabs: device mut buffer<{ty}>"),
            format!(
                "if lane == 0u32 {{
let flip: {ty} = -1.0
let zero: {ty} = 0.0
let one: {ty} = 1.0
st[0] = st[0] * select(d < zero, flip, one)
st[1] = st[1] + log(abs(d))
st[2] = select(d == zero, one, st[2])
}}
"
            ),
            format!(
                "if lane == 0u32 {{
let zero: {ty} = 0.0
let none = st[2] > zero
sign[g] = select(none, zero, st[0])
logabs[g] = select(none, {ty}(bitcast_f32(4286578688u32)), st[1])
}}
"
            ),
        )
    } else {
        let forward = substitute(
            true,
            |i, j| format!("s[{i} * p.n + {j}]"),
            true,
            "b[bb + perm[i] * p.m + col]",
        );
        let backward = substitute(
            false,
            |i, j| format!("s[{i} * p.n + {j}]"),
            false,
            "out[bb + i * p.m + col]",
        );
        (
            format!("b: device buffer<{ty}>, out: device mut buffer<{ty}>"),
            String::new(),
            columns(&format!("{forward}{backward}")),
        )
    };
    let name = if det { "slogdet" } else { "lu_solve" };
    format!(
        "{PUSH}@workgroup_size(256)
kernel {name}(a: device buffer<{ty}>, {args}, p: P, id: global_id) {{
shared perm: array<u32, {FACTOR_MAX_DIM}>
shared pv: array<u32, 1>
shared st: array<{ty}, 3>
{load}if lane < p.n {{
perm[lane] = lane
}}
if lane == 0u32 {{
st[0] = 1.0
st[1] = 0.0
st[2] = 0.0
}}
let wide = (p.n + 255u32) / 256u32
barrier()
for k in 0..p.n {{
if lane == 0u32 {{
let best = k
let big = abs(s[k * p.n + k])
let lo = k + 1u32
for i in lo..p.n {{
let v = abs(s[i * p.n + k])
if v > big {{
big = v
best = i
}}
}}
pv[0] = best
if best != k {{
let t = perm[k]
perm[k] = perm[best]
perm[best] = t
st[0] = -st[0]
}}
}}
barrier()
let piv = pv[0]
if piv != k {{
for c in 0..wide {{
let j = lane + c * 256u32
if j < p.n {{
let t = s[k * p.n + j]
s[k * p.n + j] = s[piv * p.n + j]
s[piv * p.n + j] = t
}}
}}
}}
barrier()
let d = s[k * p.n + k]
{track}{ELIMINATE}s[i * p.n + j] = s[i * p.n + j] - s[i * p.n + k] * s[k * p.n + j]
}}
}}
barrier()
}}
{finish}}}
",
        load = load(ty, "a")
    )
}

fn factor_type(dtype: DType) -> DeviceResult<&'static str> {
    match dtype {
        DType::F32 => Ok("f32"),
        DType::F64 => Ok("f64"),
        _ => Err(DeviceError::UnsupportedDType { dtype }),
    }
}

fn u32_of(op: &'static str, v: usize) -> DeviceResult<Scalar> {
    u32::try_from(v)
        .map(Scalar::U32)
        .map_err(|_| DeviceError::SizeOverflow { op })
}

/// Push constants and group count for `batch` matrices `n x n` and right sides `n x m`.
fn shape(
    op: &'static str,
    a: &DeviceBuffer,
    batch: usize,
    n: usize,
    m: usize,
) -> DeviceResult<([Scalar; 4], u32)> {
    let nn = n * n;
    if n > FACTOR_MAX_DIM || batch.checked_mul(nn) != Some(a.len()) {
        return Err(DeviceError::InvalidShape { op });
    }
    let nm = n.checked_mul(m).ok_or(DeviceError::SizeOverflow { op })?;
    batch
        .checked_mul(nm)
        .filter(|&t| t <= u32::MAX as usize)
        .ok_or(DeviceError::SizeOverflow { op })?;
    let groups = u32::try_from(batch).map_err(|_| DeviceError::SizeOverflow { op })?;
    Ok((
        [
            u32_of(op, n)?,
            u32_of(op, m)?,
            u32_of(op, nn)?,
            u32_of(op, nm)?,
        ],
        groups,
    ))
}

impl Gpu {
    /// Lower Cholesky factors of `batch` matrices `n x n`, read from their lower triangles.
    pub(crate) fn cholesky_dev(
        &self,
        a: &DeviceBuffer,
        batch: usize,
        n: usize,
    ) -> DeviceResult<DeviceBuffer> {
        let ty = factor_type(a.dtype())?;
        let (args, groups) = shape("cholesky", a, batch, n, 0)?;
        let out = self.alloc_dev_dtype(a.len(), a.dtype())?;
        if a.is_empty() {
            return Ok(out);
        }
        self.launch_groups(
            Kernel::new("cholesky", ty),
            || Ok(cholesky_source(ty)),
            &[a, &out],
            &args,
            groups,
        )?;
        Ok(out)
    }

    /// `x` with `op(a) x = b` for `batch` triangular `a`, `n x n`, and `b`, `n x m`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn triangular_solve_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        batch: usize,
        n: usize,
        m: usize,
        [lower, transpose, unit]: [bool; 3],
    ) -> DeviceResult<DeviceBuffer> {
        let op = "triangular_solve";
        let ty = factor_type(a.dtype())?;
        expect_dtype(op, b.dtype(), a.dtype())?;
        let (args, groups) = shape(op, a, batch, n, m)?;
        if batch * n * m != b.len() {
            return Err(DeviceError::InvalidShape { op });
        }
        let out = self.alloc_dev_dtype(b.len(), b.dtype())?;
        if b.is_empty() {
            return Ok(out);
        }
        let variant = u64::from(lower) | u64::from(transpose) << 1 | u64::from(unit) << 2;
        self.launch_groups(
            Kernel::new(op, ty).with(variant),
            || Ok(triangular_source(ty, lower, transpose, unit)),
            &[a, b, &out],
            &args,
            groups,
        )?;
        Ok(out)
    }

    /// `x` with `a x = b` for `batch` matrices `a`, `n x n`, and `b`, `n x m`, by LU
    /// with partial pivoting.
    pub(crate) fn lu_solve_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        batch: usize,
        n: usize,
        m: usize,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "solve";
        let ty = factor_type(a.dtype())?;
        expect_dtype(op, b.dtype(), a.dtype())?;
        let (args, groups) = shape(op, a, batch, n, m)?;
        if batch * n * m != b.len() {
            return Err(DeviceError::InvalidShape { op });
        }
        let out = self.alloc_dev_dtype(b.len(), b.dtype())?;
        if b.is_empty() {
            return Ok(out);
        }
        self.launch_groups(
            Kernel::new("lu_solve", ty),
            || Ok(lu_source(ty, false)),
            &[a, b, &out],
            &args,
            groups,
        )?;
        Ok(out)
    }

    /// Sign and log absolute determinant of `batch` matrices `n x n`.
    pub(crate) fn slogdet_dev(
        &self,
        a: &DeviceBuffer,
        batch: usize,
        n: usize,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let ty = factor_type(a.dtype())?;
        let (args, groups) = shape("slogdet", a, batch, n, 0)?;
        let sign = self.alloc_dev_dtype(batch, a.dtype())?;
        let logabs = self.alloc_dev_dtype(batch, a.dtype())?;
        if batch == 0 {
            return Ok((sign, logabs));
        }
        self.launch_groups(
            Kernel::new("slogdet", ty),
            || Ok(lu_source(ty, true)),
            &[a, &sign, &logabs],
            &args,
            groups,
        )?;
        Ok((sign, logabs))
    }
}

fn rotate(ty: &str) -> String {
    format!(
        "let two: {ty} = 2.0
let one: {ty} = 1.0
let tau = (bb - aa) / (two * ab)
let root = sqrt(one + tau * tau)
let t = select(tau < 0.0, -one / (root - tau), one / (tau + root))
let c = one / sqrt(one + t * t)
let sn = t * c
"
    )
}

/// Statements that rank lane `lane < p.n` by `key` in `{order}` with ties by position,
/// into `ord`.
fn rank(key: &str, order: &str) -> String {
    format!(
        "if lane < p.n {{
let mine = {key}[lane]
let at = 0u32
for j in 0..p.n {{
let other = {key}[j]
if other {order} mine || (other == mine && j < lane) {{
at = at + 1u32
}}
}}
ord[at] = lane
}}
barrier()
"
    )
}

fn eigh_source(ty: &str) -> String {
    let rank = rank("d", "<");
    let rotate = rotate(ty);
    format!(
        "push P {{ n: u32, nn: u32, tol: f32 }}
@workgroup_size(256)
kernel eigh(a: device buffer<{ty}>, w: device mut buffer<{ty}>, vecs: device mut buffer<{ty}>, scratch: device mut buffer<{ty}>, p: P, id: global_id) {{
shared s: array<{ty}, {SLOTS}>
shared d: array<{ty}, {FACTOR_MAX_DIM}>
shared ord: array<u32, {FACTOR_MAX_DIM}>
let g = group_id().x
let lane = local_id().x
let base = g * p.nn
let chunks = (p.nn + 255u32) / 256u32
let zero: {ty} = 0.0
let unit: {ty} = 1.0
for c in 0..chunks {{
let e = lane + c * 256u32
if e < p.nn {{
let i = e / p.n
let j = e % p.n
s[e] = a[base + select(j <= i, e, j * p.n + i)]
}}
}}
if lane < p.n {{
for k in 0..p.n {{
scratch[base + lane * p.n + k] = select(k == lane, unit, zero)
}}
}}
barrier()
let active = 1u32
for sweep in 0..{SWEEPS}u32 {{
if active == 1u32 {{
for pp in 0..p.n {{
let lo = pp + 1u32
for q in lo..p.n {{
let apq = s[pp * p.n + q]
let turn = apq != zero
let ab = select(turn, apq, unit)
let aa = s[pp * p.n + pp]
let bb = s[q * p.n + q]
{rotate}let c = select(turn, c, unit)
let sn = select(turn, sn, zero)
barrier()
if lane < p.n {{
let kp = s[lane * p.n + pp]
let kq = s[lane * p.n + q]
s[lane * p.n + pp] = c * kp - sn * kq
s[lane * p.n + q] = sn * kp + c * kq
let row = base + lane * p.n
let vp = scratch[row + pp]
let vq = scratch[row + q]
scratch[row + pp] = c * vp - sn * vq
scratch[row + q] = sn * vp + c * vq
}}
barrier()
if lane < p.n {{
let pk = s[pp * p.n + lane]
let qk = s[q * p.n + lane]
s[pp * p.n + lane] = c * pk - sn * qk
s[q * p.n + lane] = sn * pk + c * qk
}}
barrier()
}}
}}
}}
let off: {ty} = 0.0
let total: {ty} = 0.0
for c in 0..chunks {{
let e = lane + c * 256u32
if e < p.nn {{
let x = s[e] * s[e]
total = total + x
if e / p.n != e % p.n {{
off = off + x
}}
}}
}}
let offs = workgroup_reduce_add(off)
let tots = workgroup_reduce_add(total)
if offs <= {ty}(p.tol) * tots {{
active = 0u32
}}
}}
if lane < p.n {{
d[lane] = s[lane * p.n + lane]
}}
barrier()
if lane < p.n {{
for k in 0..p.n {{
s[lane * p.n + k] = scratch[base + lane * p.n + k]
}}
}}
barrier()
{rank}if lane < p.n {{
let col = ord[lane]
let big = 0u32
for r in 0..p.n {{
if abs(s[r * p.n + col]) > abs(s[big * p.n + col]) {{
big = r
}}
}}
let flip = select(s[big * p.n + col] < zero, -unit, unit)
w[g * p.n + lane] = d[col]
for r in 0..p.n {{
vecs[base + r * p.n + lane] = s[r * p.n + col] * flip
}}
}}
}}
"
    )
}

fn svd_source(ty: &str) -> String {
    let rank = rank("nrm", ">");
    let rotate = rotate(ty);
    format!(
        "push P {{ m: u32, n: u32, mn: u32, nn: u32, tol: f32 }}
@workgroup_size(256)
kernel svd(a: device buffer<{ty}>, u: device mut buffer<{ty}>, sv: device mut buffer<{ty}>, vh: device mut buffer<{ty}>, scratch: device mut buffer<{ty}>, p: P, id: global_id) {{
shared w: array<{ty}, {SLOTS}>
shared nrm: array<{ty}, {FACTOR_MAX_DIM}>
shared flips: array<{ty}, {FACTOR_MAX_DIM}>
shared ord: array<u32, {FACTOR_MAX_DIM}>
let g = group_id().x
let lane = local_id().x
let base = g * p.mn
let vb = g * p.nn
let chunks = (p.mn + 255u32) / 256u32
let zero: {ty} = 0.0
let unit: {ty} = 1.0
for c in 0..chunks {{
let e = lane + c * 256u32
if e < p.mn {{
w[e] = a[base + e]
}}
}}
if lane < p.n {{
for k in 0..p.n {{
scratch[vb + lane * p.n + k] = select(k == lane, unit, zero)
}}
}}
barrier()
let active = 1u32
for sweep in 0..{SWEEPS}u32 {{
if active == 1u32 {{
let rotated = 0u32
for pp in 0..p.n {{
let lo = pp + 1u32
for q in lo..p.n {{
let up: {ty} = 0.0
let uq: {ty} = 0.0
if lane < p.m {{
up = w[lane * p.n + pp]
uq = w[lane * p.n + q]
}}
let aa = workgroup_reduce_add(up * up)
let bb = workgroup_reduce_add(uq * uq)
let ab = workgroup_reduce_add(up * uq)
if abs(ab) > {ty}(p.tol) * sqrt(aa * bb) {{
rotated = 1u32
{rotate}if lane < p.m {{
w[lane * p.n + pp] = c * up - sn * uq
w[lane * p.n + q] = sn * up + c * uq
}}
if lane < p.n {{
let row = vb + lane * p.n
let vp = scratch[row + pp]
let vq = scratch[row + q]
scratch[row + pp] = c * vp - sn * vq
scratch[row + q] = sn * vp + c * vq
}}
}}
}}
}}
active = rotated
}}
}}
barrier()
if lane < p.n {{
let acc: {ty} = 0.0
for i in 0..p.m {{
acc = acc + w[i * p.n + lane] * w[i * p.n + lane]
}}
nrm[lane] = sqrt(acc)
}}
barrier()
{rank}if lane < p.n {{
let col = ord[lane]
let big = 0u32
for i in 0..p.m {{
if abs(w[i * p.n + col]) > abs(w[big * p.n + col]) {{
big = i
}}
}}
flips[lane] = select(w[big * p.n + col] < zero, -unit, unit)
sv[g * p.n + lane] = nrm[col]
}}
barrier()
if lane < p.m {{
for r in 0..p.n {{
let col = ord[r]
let norm = nrm[col]
let safe = select(norm > zero, norm, unit)
u[base + lane * p.n + r] = select(norm > zero, w[lane * p.n + col] / safe, zero) * flips[r]
}}
}}
if lane < p.n {{
for r in 0..p.n {{
vh[vb + r * p.n + lane] = scratch[vb + lane * p.n + ord[r]] * flips[r]
}}
}}
}}
"
    )
}

fn qr_source(ty: &str) -> String {
    format!(
        "push P {{ m: u32, n: u32, k: u32, mn: u32 }}
@workgroup_size(256)
kernel qr(a: device buffer<{ty}>, q: device mut buffer<{ty}>, r: device mut buffer<{ty}>, p: P, id: global_id) {{
shared w: array<{ty}, {SLOTS}>
shared vec: array<{ty}, {FACTOR_MAX_DIM}>
shared v0s: array<{ty}, {FACTOR_MAX_DIM}>
shared vvs: array<{ty}, {FACTOR_MAX_DIM}>
let g = group_id().x
let lane = local_id().x
let base = g * p.mn
let chunks = (p.mn + 255u32) / 256u32
let zero: {ty} = 0.0
let unit: {ty} = 1.0
for c in 0..chunks {{
let e = lane + c * 256u32
if e < p.mn {{
w[e] = a[base + e]
}}
}}
barrier()
for j in 0..p.k {{
let mine = lane >= j && lane < p.m
let x: {ty} = 0.0
if mine {{
x = w[lane * p.n + j]
}}
let nsq = workgroup_reduce_add(x * x)
let norm = sqrt(nsq)
let x0 = w[j * p.n + j]
let alpha = select(x0 < zero, norm, -norm)
let vi = select(lane == j, x0 - alpha, x)
let vv = workgroup_reduce_add(vi * vi)
if mine {{
vec[lane] = vi
}}
if lane == 0u32 {{
v0s[j] = x0 - alpha
vvs[j] = vv
}}
barrier()
if vv > zero && lane >= j && lane < p.n {{
let acc: {ty} = 0.0
for i in j..p.m {{
acc = acc + vec[i] * w[i * p.n + lane]
}}
let f = (acc + acc) / vv
for i in j..p.m {{
w[i * p.n + lane] = w[i * p.n + lane] - f * vec[i]
}}
}}
barrier()
if lane > j && lane < p.m {{
w[lane * p.n + j] = vec[lane]
}}
barrier()
}}
let kn = p.k * p.n
let rc = (kn + 255u32) / 256u32
for c in 0..rc {{
let e = lane + c * 256u32
if e < kn {{
let i = e / p.n
let col = e % p.n
let flip = select(w[i * p.n + i] < zero, -unit, unit)
r[g * kn + e] = select(col >= i, w[i * p.n + col] * flip, zero)
}}
}}
if lane < p.k {{
let qb = g * p.m * p.k
for i in 0..p.m {{
q[qb + i * p.k + lane] = select(i == lane, unit, zero)
}}
for t in 0..p.k {{
let j = p.k - 1u32 - t
let vv = vvs[j]
if vv > zero {{
let v0 = v0s[j]
let lo = j + 1u32
let acc: {ty} = v0 * q[qb + j * p.k + lane]
for i in lo..p.m {{
acc = acc + w[i * p.n + j] * q[qb + i * p.k + lane]
}}
let f = (acc + acc) / vv
q[qb + j * p.k + lane] = q[qb + j * p.k + lane] - f * v0
for i in lo..p.m {{
q[qb + i * p.k + lane] = q[qb + i * p.k + lane] - f * w[i * p.n + j]
}}
}}
}}
let flip = select(w[lane * p.n + lane] < zero, -unit, unit)
for i in 0..p.m {{
q[qb + i * p.k + lane] = q[qb + i * p.k + lane] * flip
}}
}}
}}
"
    )
}

fn sizes(op: &'static str, values: &[usize]) -> DeviceResult<Vec<Scalar>> {
    values.iter().map(|&v| u32_of(op, v)).collect()
}

impl Gpu {
    /// Ascending eigenvalues and eigenvector columns of `batch` symmetric matrices
    /// `n x n`, read from their lower triangles, by cyclic Jacobi rotations.
    pub(crate) fn eigh_dev(
        &self,
        a: &DeviceBuffer,
        batch: usize,
        n: usize,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "eigh";
        let dtype = a.dtype();
        let ty = factor_type(dtype)?;
        let (_, groups) = shape(op, a, batch, n, 0)?;
        let w = self.alloc_dev_dtype(batch * n, dtype)?;
        let vecs = self.alloc_dev_dtype(a.len(), dtype)?;
        if a.is_empty() {
            return Ok((w, vecs));
        }
        let scratch = self.alloc_dev_dtype(a.len(), dtype)?;
        let eps = epsilon(dtype);
        let mut args = sizes(op, &[n, n * n])?;
        args.push(Scalar::F32((eps * eps) as f32));
        self.launch_groups(
            Kernel::new(op, ty),
            || Ok(eigh_source(ty)),
            &[a, &w, &vecs, &scratch],
            &args,
            groups,
        )?;
        Ok((w, vecs))
    }

    /// `u`, `m x n`, descending singular values and `vh`, `n x n`, of `batch` matrices
    /// `m x n` with `m >= n`, by one-sided Jacobi.
    pub(crate) fn svd_dev(
        &self,
        a: &DeviceBuffer,
        batch: usize,
        m: usize,
        n: usize,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer, DeviceBuffer)> {
        let op = "svd";
        let dtype = a.dtype();
        let ty = factor_type(dtype)?;
        if m < n || m > FACTOR_MAX_DIM || batch.checked_mul(m * n) != Some(a.len()) {
            return Err(DeviceError::InvalidShape { op });
        }
        let groups = u32::try_from(batch).map_err(|_| DeviceError::SizeOverflow { op })?;
        let u = self.alloc_dev_dtype(a.len(), dtype)?;
        let s = self.alloc_dev_dtype(batch * n, dtype)?;
        let vh = self.alloc_dev_dtype(batch * n * n, dtype)?;
        if a.is_empty() {
            return Ok((u, s, vh));
        }
        let scratch = self.alloc_dev_dtype(batch * n * n, dtype)?;
        let mut args = sizes(op, &[m, n, m * n, n * n])?;
        args.push(Scalar::F32(epsilon(dtype) as f32));
        self.launch_groups(
            Kernel::new(op, ty),
            || Ok(svd_source(ty)),
            &[a, &u, &s, &vh, &scratch],
            &args,
            groups,
        )?;
        Ok((u, s, vh))
    }

    /// Reduced `q`, `m x k`, and `r`, `k x n`, of `batch` matrices `m x n` by Householder
    /// reflections, with `k = min(m, n)` and a non-negative diagonal in `r`.
    pub(crate) fn qr_dev(
        &self,
        a: &DeviceBuffer,
        batch: usize,
        m: usize,
        n: usize,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "qr";
        let dtype = a.dtype();
        let ty = factor_type(dtype)?;
        let k = m.min(n);
        if m > FACTOR_MAX_DIM || n > FACTOR_MAX_DIM || batch.checked_mul(m * n) != Some(a.len()) {
            return Err(DeviceError::InvalidShape { op });
        }
        let groups = u32::try_from(batch).map_err(|_| DeviceError::SizeOverflow { op })?;
        let q = self.alloc_dev_dtype(batch * m * k, dtype)?;
        let r = self.alloc_dev_dtype(batch * k * n, dtype)?;
        if k == 0 || batch == 0 {
            return Ok((q, r));
        }
        self.launch_groups(
            Kernel::new(op, ty),
            || Ok(qr_source(ty)),
            &[a, &q, &r],
            &sizes(op, &[m, n, k, m * n])?,
            groups,
        )?;
        Ok((q, r))
    }
}

fn epsilon(dtype: DType) -> f64 {
    if dtype == DType::F64 {
        f64::EPSILON
    } else {
        f64::from(f32::EPSILON)
    }
}
