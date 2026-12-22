use std::fmt::Write;

use numina::DType;
use zengpu::Scalar;

use super::launch::{count, groups_for};
use super::random::philox_rounds;
use super::walk::float_buffer;
use crate::device::{
    DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype, expect_len,
};

const BLOCK: u32 = 128;
const MAX_GROUPS_X: usize = 65535;

/// Scalars of one [`Gpu::row_adagrad_dev`] step. `rounding` holds the Philox seed and
/// offset when `bf16` weights round stochastically.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowAdagradScalars {
    pub lr: f32,
    pub eps: f32,
    pub l2: f32,
    pub rounding: Option<(u64, u64)>,
}

/// Sum of one column of row `row`'s run of sorted entries `at..end` into `gv`, plus the L2
/// term.
const ROW_SUM: &str = "let gv: f32 = 0.0
for k in at..end {
gv = gv + g[u32(order[k]) * p.dim + j]
}
gv = gv + p.l2 * weight[base + j]
";

fn source(ty: &str, rounding: bool) -> String {
    let mut s = format!(
        "push P {{ n: u32, dim: u32, rows: u32, gx: u32, lr: f32, eps: f32, l2: f32, inv_dim: f32, s0: u32, s1: u32, o0: u32, o1: u32 }}
@workgroup_size({BLOCK})
kernel row_adagrad(weight: device mut buffer<{ty}>, acc: device mut buffer<f32>, keys: device buffer<i32>, order: device buffer<i32>, g: device buffer<f32>, p: P, id: global_id) {{
let at = group_id().y * p.gx + group_id().x
let lane = local_id().x
if at < p.n {{
let row = keys[at]
let prev = keys[select(at > 0u32, at - 1u32, 0u32)]
let head = at == 0u32 || prev != row
if head && row >= 0 && row < i32(p.rows) {{
let lo: u32 = at + 1u32
let hi: u32 = p.n
for probe in 0..32 {{
if lo < hi {{
let mid = (lo + hi) / 2u32
if keys[mid] == row {{
lo = mid + 1u32
}} else {{
hi = mid
}}
}}
}}
let end = lo
let base = u32(row) * p.dim
let old = acc[u32(row)]
let chunks = (p.dim + {BLOCK}u32 - 1u32) / {BLOCK}u32
let q: f32 = 0.0
for c in 0..chunks {{
let j = lane + c * {BLOCK}u32
if j < p.dim {{
{ROW_SUM}q = q + gv * gv
}}
}}
let total = old + workgroup_reduce_add(q) * p.inv_dim
let den = sqrt(total) + p.eps
for cc in 0..chunks {{
let j = lane + cc * {BLOCK}u32
if j < p.dim {{
{ROW_SUM}let next = weight[base + j] - gv / den * p.lr
"
    );
    if rounding {
        s.push_str(
            "let e = base + j
let t = e / 4u32
let k0: u32 = p.s0
let k1: u32 = p.s1
let c2: u32 = p.o0
let c3: u32 = p.o1
",
        );
        philox_rounds(&mut s);
        let _ = writeln!(
            s,
            "let lane4 = e - t * 4u32
let word = select(lane4 == 0u32, w0, select(lane4 == 1u32, w1, select(lane4 == 2u32, w2, w3)))
weight[e] = bitcast_f32((bitcast_u32(next) + (word & 65535u32)) & 4294901760u32)"
        );
    } else {
        s.push_str("weight[base + j] = next\n");
    }
    s.push_str(
        "}
}
if lane == 0u32 {
acc[u32(row)] = total
}
}
}
}
",
    );
    s
}

const COALESCE: &str = "push P { total: u32, n: u32, dim: u32 }
@workgroup_size(256)
kernel row_coalesce(keys: device buffer<i32>, order: device buffer<i32>, g: device buffer<f32>, rows: device mut buffer<i32>, out: device mut buffer<f32>, p: P, id: global_id) {
let e = id.x
if e < p.total {
let at = e / p.dim
let j = e - at * p.dim
let row = keys[at]
let prev = keys[select(at > 0u32, at - 1u32, 0u32)]
let head = (at == 0u32 || prev != row) && row >= 0
let s: f32 = 0.0
if head {
let lo: u32 = at + 1u32
let hi: u32 = p.n
for probe in 0..32 {
if lo < hi {
let mid = (lo + hi) / 2u32
if keys[mid] == row {
lo = mid + 1u32
} else {
hi = mid
}
}
}
for k in at..lo {
s = s + g[u32(order[k]) * p.dim + j]
}
}
out[e] = s
if j == 0u32 {
rows[at] = select(head, row, row - row - 1)
}
}
}
";

impl Gpu {
    /// Rows `keys`, sorted ascending with the position each came from in `order`, and their
    /// `f32` `values` rows summed per run: entry `i` of the result holds row `keys[i]` and
    /// the run's sum where a run of equal non-negative rows starts, and row `-1` with zeros
    /// elsewhere. Sums run in sorted order.
    pub(crate) fn row_coalesce_dev(
        &self,
        keys: &DeviceBuffer,
        order: &DeviceBuffer,
        values: &DeviceBuffer,
        dim: usize,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "row_coalesce";
        expect_dtype(op, keys.dtype(), DType::I32)?;
        expect_dtype(op, order.dtype(), DType::I32)?;
        expect_dtype(op, values.dtype(), DType::F32)?;
        let n = keys.len();
        expect_len(op, order.len(), n)?;
        let total = n.checked_mul(dim).ok_or(DeviceError::SizeOverflow { op })?;
        expect_len(op, values.len(), total)?;
        let rows = self.alloc_dev_dtype(n, DType::I32)?;
        let out = self.alloc_dev_dtype(total, DType::F32)?;
        if total == 0 {
            return Ok((rows, out));
        }
        self.launch_groups(
            Kernel::new("row_coalesce", "f32"),
            || Ok(COALESCE.to_owned()),
            &[keys, order, values, &rows, &out],
            &[count(op, total)?, count(op, n)?, count(op, dim)?],
            groups_for(op, total)?,
        )?;
        Ok((rows, out))
    }

    /// One row-wise Adagrad step on the rows named in `keys`, sorted ascending with the
    /// position each came from in `order`: the first entry of each run of equal rows sums
    /// the run's `f32` `values` rows, adds the L2 term, raises `acc[row]` by the mean square
    /// and updates the row of `weight`, a `[rows, dim]` buffer, in place. Rows outside the
    /// table are skipped. Each row is written by one workgroup, so the result does not
    /// depend on scheduling.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn row_adagrad_dev(
        &self,
        weight: &DeviceBuffer,
        acc: &DeviceBuffer,
        keys: &DeviceBuffer,
        order: &DeviceBuffer,
        values: &DeviceBuffer,
        dim: usize,
        s: RowAdagradScalars,
    ) -> DeviceResult<()> {
        let op = "row_adagrad";
        let ty = float_buffer(weight.dtype()).ok_or(DeviceError::UnsupportedDType {
            dtype: weight.dtype(),
        })?;
        expect_dtype(op, acc.dtype(), DType::F32)?;
        expect_dtype(op, keys.dtype(), DType::I32)?;
        expect_dtype(op, order.dtype(), DType::I32)?;
        expect_dtype(op, values.dtype(), DType::F32)?;
        let n = keys.len();
        let rows = acc.len();
        expect_len(op, order.len(), n)?;
        expect_len(op, weight.len(), rows.saturating_mul(dim))?;
        expect_len(op, values.len(), n.saturating_mul(dim))?;
        if n == 0 || dim == 0 {
            return Ok(());
        }
        let rounding = match s.rounding {
            Some(key) if weight.dtype() == DType::BF16 => Some(key),
            _ => None,
        };
        let (seed, offset) = rounding.unwrap_or((0, 0));
        let gx = n.min(MAX_GROUPS_X);
        let gy = n.div_ceil(gx);
        if gy > MAX_GROUPS_X || i32::try_from(rows).is_err() {
            return Err(DeviceError::SizeOverflow { op });
        }
        let scalars = [
            count(op, n)?,
            count(op, dim)?,
            count(op, rows)?,
            count(op, gx)?,
            Scalar::F32(s.lr),
            Scalar::F32(s.eps),
            Scalar::F32(s.l2),
            Scalar::F32(1.0 / dim as f32),
            Scalar::U32(seed as u32),
            Scalar::U32((seed >> 32) as u32),
            Scalar::U32(offset as u32),
            Scalar::U32((offset >> 32) as u32),
        ];
        count(op, weight.len())?;
        count(op, values.len())?;
        weight.note_write();
        acc.note_write();
        self.launch_sized(
            Kernel::new("row_adagrad", ty).with(u64::from(rounding.is_some())),
            || Ok(source(ty, rounding.is_some())),
            BLOCK,
            &[weight, acc, keys, order, values],
            &scalars,
            [gx as u32, gy as u32, 1],
        )
    }
}
