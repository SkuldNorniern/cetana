use numina::DType;
use zengpu::{Bindings, Scalar};

use super::double::{compute_buffer, kernel_text};
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

const BLOCK: usize = 256;
const OUTER_LANES: usize = 16;
const OUTER_BLOCK: usize = 32 * OUTER_LANES;
const SMALL_ROW: usize = 32;
const TARGET_GROUPS: usize = 1024;
const MIN_SPLIT: usize = 2048;
const NEG_INF: &str = "bitcast_f32(4286578688u32)";
const POS_INF: &str = "bitcast_f32(2139095040u32)";
const NAN: &str = "bitcast_f32(2143289344u32)";

/// Reduction applied across the trailing axis of a row-major matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReduceKind {
    Sum,
    Mean,
    Max,
    Min,
}

struct Fold {
    init: &'static str,
    update: &'static str,
    nan_flag: bool,
}

fn fold(kind: ReduceKind) -> Fold {
    match kind {
        ReduceKind::Sum | ReduceKind::Mean => Fold {
            init: "0.0",
            update: "acc = acc + v",
            nan_flag: false,
        },
        ReduceKind::Max => Fold {
            init: NEG_INF,
            update: "acc = select(v > acc, v, acc)",
            nan_flag: true,
        },
        ReduceKind::Min => Fold {
            init: POS_INF,
            update: "acc = select(v < acc, v, acc)",
            nan_flag: true,
        },
    }
}

fn scan(kind: ReduceKind) -> String {
    let f = fold(kind);
    let mut s = format!("let acc: f32 = {}\n", f.init);
    if f.nan_flag {
        s.push_str("let nan: f32 = 0.0\n");
    }
    s
}

fn step(kind: ReduceKind) -> String {
    let f = fold(kind);
    let mut s = format!("let v = x[idx]\n{}\n", f.update);
    if f.nan_flag {
        s.push_str("nan = select(isnan(v), 1.0, nan)\n");
    }
    s
}

fn finish(kind: ReduceKind, whole: bool) -> String {
    match kind {
        ReduceKind::Sum | ReduceKind::Mean => {
            let divide = if kind == ReduceKind::Mean && whole {
                " / p.denom"
            } else {
                ""
            };
            format!("let total = workgroup_reduce_add(acc)\nlet result = total{divide}\n")
        }
        ReduceKind::Max => format!(
            "let top = workgroup_reduce_max(acc)\nlet bad = workgroup_reduce_max(nan)\nlet result = select(bad > 0.5, {NAN}, top)\n"
        ),
        ReduceKind::Min => format!(
            "let low = workgroup_reduce_min(acc)\nlet bad = workgroup_reduce_max(nan)\nlet result = select(bad > 0.5, {NAN}, low)\n"
        ),
    }
}

const PUSH: &str = "push P { rows: u32, n: u32, base: u32, splits: u32, chunk: u32, denom: f32 }\n";

fn group_source(kind: ReduceKind, input: &str, output: &str, whole: bool) -> String {
    format!(
        "{PUSH}@workgroup_size(256)\nkernel reduce_rows(x: device buffer<{input}>, out: device mut buffer<{output}>, p: P, id: global_id) {{\nlet g = group_id().x\nlet r = g / p.splits\nlet s = g - r * p.splits\nlet lane = local_id().x\nlet start = s * p.chunk\nlet stop = min(start + p.chunk, p.n)\nlet row = p.base + r * p.n\n{}let chunks = (stop - start + 255u32) / 256u32\nfor c in 0..chunks {{\nlet j = start + lane + c * 256u32\nif j < stop {{\nlet idx = row + j\n{}}}\n}}\n{}if lane == 0u32 {{\nout[g] = result\n}}\n}}\n",
        scan(kind),
        step(kind),
        finish(kind, whole)
    )
}

fn small_source(kind: ReduceKind, ty: &str) -> String {
    let result = match kind {
        ReduceKind::Sum => "acc",
        ReduceKind::Mean => "acc / p.denom",
        ReduceKind::Max | ReduceKind::Min => "select(nan > 0.5, bitcast_f32(2143289344u32), acc)",
    };
    format!(
        "{PUSH}@workgroup_size(256)\nkernel reduce_small(x: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet r = id.x\nif r < p.rows {{\n{}let row = p.base + r * p.n\nfor j in 0..p.n {{\nlet idx = row + j\n{}}}\nout[r] = {result}\n}}\n}}\n",
        scan(kind),
        step(kind)
    )
}

fn arg_source(largest: bool, ty: &str) -> String {
    let (init, better, pick) = if largest {
        (NEG_INF, "v > bv", "workgroup_reduce_max(bv)")
    } else {
        (POS_INF, "v < bv", "workgroup_reduce_min(bv)")
    };
    format!(
        "{PUSH}@workgroup_size(256)\nkernel arg_rows(x: device buffer<{ty}>, out: device mut buffer<u32>, p: P, id: global_id) {{\nlet r = group_id().x\nlet lane = local_id().x\nlet row = p.base + r * p.n\nlet chunks = (p.n + 255u32) / 256u32\nlet bv: f32 = {init}\nlet bi: u32 = 4294967295u32\nfor c in 0..chunks {{\nlet j = lane + c * 256u32\nif j < p.n {{\nlet v = x[row + j]\nlet take = bi == 4294967295u32 || (isnan(v) && bv == bv) || {better}\nif take {{\nbv = v\nbi = j\n}}\n}}\n}}\nlet first_nan = workgroup_reduce_min(select(isnan(bv), bi, 4294967295u32))\nlet best = {pick}\nlet first_best = workgroup_reduce_min(select(bv == best, bi, 4294967295u32))\nif lane == 0u32 {{\nout[2u32 * r] = select(first_nan != 4294967295u32, first_nan, first_best)\nout[2u32 * r + 1u32] = 0u32\n}}\n}}\n"
    )
}

fn outer_source(kind: ReduceKind, ty: &str) -> String {
    let f = fold(kind);
    let result = match kind {
        ReduceKind::Sum => "acc",
        ReduceKind::Mean => "acc / p.denom",
        ReduceKind::Max | ReduceKind::Min => "select(nan > 0.5, bitcast_f32(2143289344u32), acc)",
    };
    let extra_nan = if f.nan_flag {
        ""
    } else {
        "let nan: f32 = 0.0\n"
    };
    format!(
        "push P {{ rows: u32, n: u32, base: u32, denom: f32 }}
@workgroup_size({OUTER_BLOCK})
kernel reduce_outer(x: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{
shared sa: array<f32, {OUTER_BLOCK}>
shared sn: array<f32, {OUTER_BLOCK}>
let lane = local_id().x
let tx = lane % 32u32
let ty = lane / 32u32
let col = group_id().x * 32u32 + tx
{scan}{extra_nan}let steps = (p.rows + {lanes_m1}u32 - ty) / {OUTER_LANES}u32
if col < p.n {{
for k in 0..steps {{
let idx = p.base + (ty + k * {OUTER_LANES}u32) * p.n + col
{step}}}
}}
sa[lane] = acc
sn[lane] = nan
barrier()
if ty == 0u32 && col < p.n {{
acc = sa[tx]
nan = sn[tx]
for k in 1..{OUTER_LANES}u32 {{
let v = sa[tx + 32u32 * k]
{update}
nan = select(sn[tx + 32u32 * k] > 0.5, 1.0, nan)
}}
out[col] = {result}
}}
}}
",
        scan = scan(kind),
        step = step(kind),
        update = f.update,
        lanes_m1 = OUTER_LANES - 1,
    )
}

fn accumulator(dtype: DType) -> DType {
    if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

/// Element count the `mean` kernels divide by: `f32` for the single-precision kernels, an
/// exact `u32` for `f64`.
fn denom(dtype: DType, count: usize) -> Scalar {
    if dtype == DType::F64 {
        Scalar::U32(count as u32)
    } else {
        Scalar::F32(count as f32)
    }
}

impl Gpu {
    /// Reduce over the leading axis of `rows` by `n` elements starting at `base` of `x`,
    /// giving one value per column without moving the data.
    pub(crate) fn reduce_outer_dev(
        &self,
        kind: ReduceKind,
        x: &DeviceBuffer,
        base: usize,
        rows: usize,
        n: usize,
    ) -> DeviceResult<DeviceBuffer> {
        let dtype = x.dtype();
        let ty = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let needed = rows.checked_mul(n).and_then(|e| e.checked_add(base));
        if needed.is_none_or(|end| end > x.len() || end > u32::MAX as usize)
            || (rows == 0 && matches!(kind, ReduceKind::Max | ReduceKind::Min) && n != 0)
        {
            return Err(DeviceError::InvalidShape { op: "reduce" });
        }
        let out = self.alloc_dev_dtype(n, dtype)?;
        if n == 0 {
            return Ok(out);
        }
        let scalars = [
            Scalar::U32(rows as u32),
            Scalar::U32(n as u32),
            Scalar::U32(base as u32),
            denom(dtype, rows),
        ];
        let groups = u32::try_from(n.div_ceil(32))
            .map_err(|_| DeviceError::SizeOverflow { op: "reduce" })?;
        self.launch_sized(
            Kernel::new("reduce_outer", ty).with(kind as u64),
            || Ok(kernel_text(ty, outer_source(kind, ty))),
            OUTER_BLOCK as u32,
            &[x, &out],
            &scalars,
            [groups, 1, 1],
        )?;
        Ok(out)
    }

    fn run_rows(
        &self,
        key: Kernel,
        source: impl FnOnce() -> DeviceResult<String>,
        buffers: [&DeviceBuffer; 2],
        grid: usize,
        scalars: [Scalar; 6],
        small: bool,
    ) -> DeviceResult<()> {
        let pipeline = self.pipeline_text(key, source, [BLOCK as u32, 1, 1])?;
        let indices = [buffers[0].buf.index(), buffers[1].buf.index()];
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &scalars,
        };
        let groups = if small { grid.div_ceil(BLOCK) } else { grid };
        let groups =
            u32::try_from(groups).map_err(|_| DeviceError::SizeOverflow { op: "reduce" })?;
        self.dispatch_profiled(pipeline, bindings, [groups, 1, 1])
    }

    /// Reduce each of `rows` rows of `n` elements starting at element `base` of `x`.
    pub(crate) fn reduce_rows_dev(
        &self,
        kind: ReduceKind,
        x: &DeviceBuffer,
        base: usize,
        rows: usize,
        n: usize,
    ) -> DeviceResult<DeviceBuffer> {
        let dtype = x.dtype();
        let ty = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let too_big = |_| DeviceError::SizeOverflow { op: "reduce" };
        let needed = rows.checked_mul(n).and_then(|e| e.checked_add(base));
        if needed.is_none_or(|end| end > x.len() || end > u32::MAX as usize) {
            return Err(DeviceError::InvalidShape { op: "reduce" });
        }
        if n == 0 && matches!(kind, ReduceKind::Max | ReduceKind::Min) && rows != 0 {
            return Err(DeviceError::InvalidShape { op: "reduce" });
        }
        let out = self.alloc_dev_dtype(rows, dtype)?;
        if rows == 0 {
            return Ok(out);
        }
        let scalar = |splits: usize,
                      chunk: usize,
                      n: usize,
                      base: usize,
                      rows: usize|
         -> DeviceResult<[Scalar; 6]> {
            let u = |v: usize| u32::try_from(v).map(Scalar::U32).map_err(too_big);
            Ok([
                u(rows)?,
                u(n)?,
                u(base)?,
                u(splits)?,
                u(chunk)?,
                denom(dtype, n),
            ])
        };
        if n <= SMALL_ROW {
            let key = Kernel::new("reduce_small", ty).with(kind as u64);
            let mut args = scalar(1, n, n, base, rows)?;
            args[5] = denom(dtype, n);
            self.run_rows(
                key,
                || Ok(kernel_text(ty, small_source(kind, ty))),
                [x, &out],
                rows,
                args,
                true,
            )?;
            return Ok(out);
        }
        let wanted = (TARGET_GROUPS / rows).max(1).min(n.div_ceil(MIN_SPLIT));
        let chunk = n.div_ceil(wanted).next_multiple_of(BLOCK);
        let splits = n.div_ceil(chunk);
        if splits == 1 {
            let key = Kernel::new("reduce_rows_whole", ty)
                .alt(ty)
                .with(kind as u64);
            let args = scalar(1, n, n, base, rows)?;
            let source = || Ok(kernel_text(ty, group_source(kind, ty, ty, true)));
            self.run_rows(key, source, [x, &out], rows, args, false)?;
            return Ok(out);
        }
        let partial = self.alloc_dev_dtype(rows * splits, accumulator(dtype))?;
        let key = Kernel::new("reduce_rows_part", ty)
            .alt("f32")
            .with(kind as u64);
        let source = || Ok(kernel_text(ty, group_source(kind, ty, "f32", false)));
        let mut args = scalar(splits, chunk, n, base, rows)?;
        args[5] = denom(dtype, n);
        self.run_rows(key, source, [x, &partial], rows * splits, args, false)?;
        let key = Kernel::new("reduce_rows_whole", "f32")
            .alt(ty)
            .with(kind as u64);
        let source = || Ok(kernel_text(ty, group_source(kind, "f32", ty, true)));
        let mut args = scalar(1, splits, splits, 0, rows)?;
        args[5] = denom(dtype, n);
        self.run_rows(key, source, [&partial, &out], rows, args, false)?;
        Ok(out)
    }

    /// Index of the first extreme of each row, as an `i64` buffer.
    pub(crate) fn arg_rows_dev(
        &self,
        largest: bool,
        x: &DeviceBuffer,
        base: usize,
        rows: usize,
        n: usize,
    ) -> DeviceResult<DeviceBuffer> {
        let dtype = x.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let needed = rows.checked_mul(n).and_then(|e| e.checked_add(base));
        if needed.is_none_or(|end| end > x.len() || end > u32::MAX as usize)
            || (n == 0 && rows != 0)
        {
            return Err(DeviceError::InvalidShape { op: "arg_reduce" });
        }
        let out = self.alloc_dev_dtype(rows, DType::I64)?;
        if rows == 0 {
            return Ok(out);
        }
        let u = |v: usize| Scalar::U32(v as u32);
        let args = [u(rows), u(n), u(base), u(1), u(n), Scalar::F32(1.0)];
        let key = Kernel::new("arg_rows", ty).with(u64::from(largest));
        self.run_rows(
            key,
            || Ok(arg_source(largest, ty)),
            [x, &out],
            rows,
            args,
            false,
        )?;
        Ok(out)
    }
}
