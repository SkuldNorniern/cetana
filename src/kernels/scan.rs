use zengpu::hal::Scalar;

use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};
use crate::tensor::ScanOp;

const BLOCK: usize = 256;
const SMALL_ROW: usize = 64;

fn fold(kind: ScanOp) -> (&'static str, &'static str) {
    match kind {
        ScanOp::Sum => ("0.0", "acc + v"),
        ScanOp::Prod => ("1.0", "acc * v"),
    }
}

fn emit(scan: bool) -> &'static str {
    if scan { "out[r * p.n + j] = acc\n" } else { "" }
}

fn small_source(kind: ScanOp, ty: &str, scan: bool) -> String {
    let (init, update) = fold(kind);
    let last = if scan { "" } else { "out[r] = acc\n" };
    format!(
        "push P {{ rows: u32, n: u32, base: u32, chunk: u32 }}\n@workgroup_size(256)\nkernel scan_small(x: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet r = id.x\nif r < p.rows {{\nlet row = p.base + r * p.n\nlet acc: f32 = {init}\nfor j in 0..p.n {{\nlet v = x[row + j]\nacc = {update}\n{}}}\n{last}}}\n}}\n",
        emit(scan)
    )
}

fn group_source(kind: ScanOp, ty: &str, scan: bool) -> String {
    let (init, update) = fold(kind);
    let (finish, second) = if scan {
        (
            "",
            format!(
                "let acc: f32 = part[lane]\nfor k in 0..len {{\nlet j = start + k\nlet v = x[row + j]\nacc = {update}\n{}}}\n",
                emit(true)
            ),
        )
    } else {
        ("out[r] = acc\n", String::new())
    };
    format!(
        "push P {{ rows: u32, n: u32, base: u32, chunk: u32 }}\n@workgroup_size(256)\nkernel scan_rows(x: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nshared part: array<f32, 256>\nlet r = group_id().x\nlet lane = local_id().x\nlet row = p.base + r * p.n\nlet start = min(lane * p.chunk, p.n)\nlet len = min(start + p.chunk, p.n) - start\nlet own: f32 = {init}\nfor k in 0..len {{\nlet v = x[row + start + k]\nlet acc = own\nown = {update}\n}}\npart[lane] = own\nbarrier()\nif lane == 0u32 {{\nlet acc: f32 = {init}\nfor k in 0..256u32 {{\nlet v = part[k]\npart[k] = acc\nacc = {update}\n}}\n{finish}}}\nbarrier()\n{second}}}\n"
    )
}

impl Gpu {
    /// Running `kind` along each of `rows` rows of `n` elements from element `base` of
    /// `x` when `scan`, else one total per row.
    pub(crate) fn scan_rows_dev(
        &self,
        kind: ScanOp,
        x: &DeviceBuffer,
        base: usize,
        rows: usize,
        n: usize,
        scan: bool,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "scan";
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let total = rows
            .checked_mul(n)
            .ok_or(DeviceError::SizeOverflow { op })?;
        if total
            .checked_add(base)
            .is_none_or(|end| end > x.len() || end > u32::MAX as usize)
        {
            return Err(DeviceError::InvalidShape { op });
        }
        if !scan && n == 0 {
            let identity = match kind {
                ScanOp::Sum => 0.0,
                ScanOp::Prod => 1.0,
            };
            return self.fill_dev(rows, identity, dtype);
        }
        let out = self.alloc_dev_dtype(if scan { total } else { rows }, dtype)?;
        if total == 0 {
            return Ok(out);
        }
        let fit = |v: usize| {
            u32::try_from(v)
                .map(Scalar::U32)
                .map_err(|_| DeviceError::SizeOverflow { op })
        };
        let chunk = n.div_ceil(BLOCK);
        let args = [fit(rows)?, fit(n)?, fit(base)?, fit(chunk)?];
        let variant = (kind as u64) << 1 | u64::from(scan);
        if n <= SMALL_ROW {
            self.launch_groups(
                Kernel::new("scan_small", ty).with(variant),
                || Ok(small_source(kind, ty, scan)),
                &[x, &out],
                &args,
                u32::try_from(rows.div_ceil(BLOCK))
                    .map_err(|_| DeviceError::SizeOverflow { op })?,
            )?;
        } else {
            self.launch_groups(
                Kernel::new("scan_rows", ty).with(variant),
                || Ok(group_source(kind, ty, scan)),
                &[x, &out],
                &args,
                u32::try_from(rows).map_err(|_| DeviceError::SizeOverflow { op })?,
            )?;
        }
        Ok(out)
    }
}
