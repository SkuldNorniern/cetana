use numina::DType;
use zengpu::Scalar;

use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};

/// Largest matrix side the one-workgroup factorization kernels hold in shared memory.
pub(crate) const FACTOR_MAX_DIM: usize = 64;

const SLOTS: usize = FACTOR_MAX_DIM * FACTOR_MAX_DIM;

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
