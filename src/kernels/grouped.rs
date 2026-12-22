use super::launch::count;
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};

const TILE: usize = 64;
const MAX_GROUPS_Y: usize = 65535;

/// Code giving `{n}`, the group holding row `row`: the last `g < groups` with
/// `offs[g] <= row`.
fn group_of(n: &str, row: &str) -> String {
    format!(
        "let {n}_a: u32 = 0u32
let {n}_b: u32 = p.groups
for {n}_it in 0..32u32 {{
let {n}_m = ({n}_a + {n}_b) / 2u32
let {n}_go = {n}_a + 1u32 < {n}_b
let {n}_le = {off} <= {row}
{n}_b = select({n}_go && {n}_le, {n}_b, select({n}_go, {n}_m, {n}_b))
{n}_a = select({n}_go && {n}_le, {n}_m, {n}_a)
}}
let {n} = {n}_a
",
        off = offset(&format!("{n}_m")),
    )
}

fn offset(at: &str) -> String {
    format!("min(select(offs[{at}] < i32(0u32), 0u32, u32(offs[{at}])), p.m)")
}

fn forward_source(ty: &str) -> String {
    format!(
        "push P {{ m: u32, k: u32, n: u32, groups: u32, w_off: u32, w_sg: u32, w_sk: u32, w_sn: u32 }}
@workgroup_size(256)
kernel grouped_mm(x: device buffer<{ty}>, w: device buffer<{ty}>, offs: device buffer<i32>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
shared xs: array<f32, 1024>
shared ws: array<f32, 1024>
let tid = local_id().x
let tx = tid % 16u32
let ty = tid / 16u32
let r0 = group_id().y * 64u32
let c0 = group_id().x * 64u32
let acc: array<f32, 16>
let rlast = min(r0 + 64u32, p.m) - 1u32
{first}{last}for gi in 0..(max(g1, g0) + 1u32 - g0) {{
let g = g0 + gi
let lo = max({lo}, r0)
let hi = min({hi}, r0 + 64u32)
if lo < hi {{
for kt in 0..((p.k + 15u32) / 16u32) {{
let k0 = kt * 16u32
for l in 0..4u32 {{
let idx = tid + l * 256u32
let rr = idx / 16u32
let kk = idx - rr * 16u32
let row = r0 + rr
let kc = k0 + kk
let xv: f32 = 0.0
if row >= lo && row < hi && kc < p.k {{
xv = x[row * p.k + kc]
}}
xs[idx] = xv
let kw = idx / 64u32
let cc = idx - kw * 64u32
let kr = k0 + kw
let col = c0 + cc
let wv: f32 = 0.0
if kr < p.k && col < p.n {{
wv = w[p.w_off + g * p.w_sg + kr * p.w_sk + col * p.w_sn]
}}
ws[idx] = wv
}}
barrier()
for kk in 0..16u32 {{
for i in 0..4u32 {{
let a = xs[(ty * 4u32 + i) * 16u32 + kk]
for j in 0..4u32 {{
acc[i * 4u32 + j] = acc[i * 4u32 + j] + a * ws[kk * 64u32 + tx * 4u32 + j]
}}
}}
}}
barrier()
}}
}}
}}
for i in 0..4u32 {{
let row = r0 + ty * 4u32 + i
for j in 0..4u32 {{
let col = c0 + tx * 4u32 + j
if row < p.m && col < p.n {{
out[row * p.n + col] = acc[i * 4u32 + j]
}}
}}
}}
}}
",
        first = group_of("g0", "r0"),
        last = group_of("g1", "rlast"),
        lo = offset("g"),
        hi = offset("g + 1u32"),
    )
}

fn weight_source(ty: &str) -> String {
    format!(
        "push P {{ m: u32, k: u32, n: u32, groups: u32, k_tiles: u32 }}
@workgroup_size(256)
kernel grouped_mm_weight(x: device buffer<{ty}>, dy: device buffer<{ty}>, offs: device buffer<i32>, dw: device mut buffer<{ty}>, p: P, id: global_id) {{
shared xs: array<f32, 1024>
shared ds: array<f32, 1024>
let tid = local_id().x
let tx = tid % 16u32
let ty = tid / 16u32
let g = group_id().y / p.k_tiles
let k0 = (group_id().y - g * p.k_tiles) * 64u32
let c0 = group_id().x * 64u32
let lo = {lo}
let hi = max(lo, {hi})
let acc: array<f32, 16>
for st in 0..((hi - lo + 15u32) / 16u32) {{
let m0 = lo + st * 16u32
for l in 0..4u32 {{
let idx = tid + l * 256u32
let mm = idx / 64u32
let cc = idx - mm * 64u32
let row = m0 + mm
let xv: f32 = 0.0
let dv: f32 = 0.0
if row < hi {{
if k0 + cc < p.k {{
xv = x[row * p.k + k0 + cc]
}}
if c0 + cc < p.n {{
dv = dy[row * p.n + c0 + cc]
}}
}}
xs[idx] = xv
ds[idx] = dv
}}
barrier()
for mm in 0..16u32 {{
for i in 0..4u32 {{
let a = xs[mm * 64u32 + ty * 4u32 + i]
for j in 0..4u32 {{
acc[i * 4u32 + j] = acc[i * 4u32 + j] + a * ds[mm * 64u32 + tx * 4u32 + j]
}}
}}
}}
barrier()
}}
for i in 0..4u32 {{
let kr = k0 + ty * 4u32 + i
for j in 0..4u32 {{
let col = c0 + tx * 4u32 + j
if kr < p.k && col < p.n {{
dw[(g * p.k + kr) * p.n + col] = acc[i * 4u32 + j]
}}
}}
}}
}}
",
        lo = offset("g"),
        hi = offset("g + 1u32"),
    )
}

/// Where a `[groups, k, n]` weight lives in its buffer: its first element and the strides
/// of its three axes.
#[derive(Clone, Copy)]
pub(crate) struct GroupedWeight<'a> {
    pub buf: &'a DeviceBuffer,
    pub offset: usize,
    pub strides: [usize; 3],
}

fn tiles(op: &'static str, n: usize) -> DeviceResult<u32> {
    u32::try_from(n.div_ceil(TILE)).map_err(|_| DeviceError::SizeOverflow { op })
}

impl Gpu {
    /// `out[r] = x[r] @ w[g]` for every row `r` of the dense `[m, k]` `x` with
    /// `offsets[g] <= r < offsets[g + 1]`, in one launch; rows outside every group are zero.
    /// `offsets` is an `I32` `[groups + 1]`.
    pub(crate) fn grouped_matmul_dev(
        &self,
        x: &DeviceBuffer,
        w: &GroupedWeight<'_>,
        offsets: &DeviceBuffer,
        [m, k, n]: [usize; 3],
    ) -> DeviceResult<DeviceBuffer> {
        let op = "grouped_matmul";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, w.buf.dtype(), dtype)?;
        expect_dtype(op, offsets.dtype(), numina::DType::I32)?;
        let groups = offsets
            .len()
            .checked_sub(1)
            .ok_or(DeviceError::InvalidShape { op })?;
        let bad = || DeviceError::InvalidShape { op };
        let reach = (groups.max(1) - 1)
            .checked_mul(w.strides[0])
            .zip(k.saturating_sub(1).checked_mul(w.strides[1]))
            .zip(n.saturating_sub(1).checked_mul(w.strides[2]))
            .and_then(|((a, b), c)| a.checked_add(b)?.checked_add(c)?.checked_add(w.offset));
        let fits32 = |v: usize| u32::try_from(v).is_ok();
        if x.len() != m * k
            || reach.is_none_or(|r| (groups > 0 && k * n > 0 && r >= w.buf.len()) || !fits32(r))
            || !fits32(m * k.max(n))
        {
            return Err(bad());
        }
        if m.div_ceil(TILE) > MAX_GROUPS_Y {
            return Err(bad());
        }
        let out = self.alloc_dev_dtype(m * n, dtype)?;
        if m * n == 0 {
            return Ok(out);
        }
        if groups == 0 || k == 0 {
            self.zero_dev(&out)?;
            return Ok(out);
        }
        let scalars = [
            count(op, m)?,
            count(op, k)?,
            count(op, n)?,
            count(op, groups)?,
            count(op, w.offset)?,
            count(op, w.strides[0])?,
            count(op, w.strides[1])?,
            count(op, w.strides[2])?,
        ];
        self.launch_sized(
            Kernel::new("grouped_mm", ty),
            || Ok(forward_source(ty)),
            256,
            &[x, w.buf, offsets, &out],
            &scalars,
            [tiles(op, n)?, tiles(op, m)?, 1],
        )?;
        Ok(out)
    }

    /// `dw[g] = x[rows of g]^T @ dy[rows of g]` for the groups of
    /// [`Gpu::grouped_matmul_dev`], a dense `[groups, k, n]`.
    pub(crate) fn grouped_matmul_weight_dev(
        &self,
        x: &DeviceBuffer,
        dy: &DeviceBuffer,
        offsets: &DeviceBuffer,
        [m, k, n]: [usize; 3],
    ) -> DeviceResult<DeviceBuffer> {
        let op = "grouped_matmul_weight";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(op, dy.dtype(), dtype)?;
        expect_dtype(op, offsets.dtype(), numina::DType::I32)?;
        let groups = offsets
            .len()
            .checked_sub(1)
            .ok_or(DeviceError::InvalidShape { op })?;
        let total = groups
            .checked_mul(k)
            .and_then(|v| v.checked_mul(n))
            .ok_or(DeviceError::SizeOverflow { op })?;
        if x.len() != m * k || dy.len() != m * n || u32::try_from(total.max(m * k.max(n))).is_err()
        {
            return Err(DeviceError::InvalidShape { op });
        }
        let dw = self.alloc_dev_dtype(total, dtype)?;
        if total == 0 {
            return Ok(dw);
        }
        let k_tiles = k.div_ceil(TILE);
        let scalars = [
            count(op, m)?,
            count(op, k)?,
            count(op, n)?,
            count(op, groups)?,
            count(op, k_tiles)?,
        ];
        if groups * k_tiles > MAX_GROUPS_Y {
            return Err(DeviceError::InvalidShape { op });
        }
        let rows = (groups * k_tiles) as u32;
        self.launch_sized(
            Kernel::new("grouped_mm_weight", ty),
            || Ok(weight_source(ty)),
            256,
            &[x, dy, offsets, &dw],
            &scalars,
            [tiles(op, n)?, rows, 1],
        )?;
        Ok(dw)
    }
}
