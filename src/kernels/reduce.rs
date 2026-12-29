use numina::DType;
use zengpu::hal::{Bindings, Scalar};

use super::element::{compute_buffer, computed, stored, typed};
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, Source};

mod kernels;

use kernels::{ARG_ROWS, OUTER, ROWS, SMALL};

const BLOCK: usize = 256;
/// Threads that share a column in [`OUTER`].
const OUTER_LANES: u32 = 16;
const SMALL_ROW: usize = 32;
const TARGET_GROUPS: usize = 1024;
const MIN_SPLIT: usize = 2048;

/// Reduction applied across the trailing axis of a row-major matrix. The kernels know the kinds
/// by number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReduceKind {
    Sum = 0,
    Mean = 1,
    Max = 2,
    Min = 3,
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
            Scalar::U32(rows as u32),
        ];
        let groups = u32::try_from(n.div_ceil(32))
            .map_err(|_| DeviceError::SizeOverflow { op: "reduce" })?;
        self.launch_grid(
            Kernel::new("reduce_outer", ty).with(kind as u64),
            || {
                Ok(typed(OUTER, dtype)
                    .with("KIND", kind as u32)
                    .with("LANES", OUTER_LANES))
            },
            &[x, &out],
            &scalars,
            [groups, 1, 1],
        )?;
        Ok(out)
    }

    fn run_rows<S: Into<Source>>(
        &self,
        key: Kernel,
        source: impl FnOnce() -> DeviceResult<S>,
        buffers: [&DeviceBuffer; 2],
        grid: usize,
        scalars: [Scalar; 6],
        small: bool,
    ) -> DeviceResult<()> {
        let pipeline = self.pipeline(key, source)?;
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
        let count = u32::try_from(n).map_err(too_big)?;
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
                Scalar::U32(count),
            ])
        };
        if n <= SMALL_ROW {
            let key = Kernel::new("reduce_small", ty).with(kind as u64);
            let args = scalar(1, n, n, base, rows)?;
            self.run_rows(
                key,
                || Ok(typed(SMALL, dtype).with("KIND", kind as u32)),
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
        let acc = computed(dtype);
        let pass = |from: DType, to: DType, whole: bool| {
            typed(ROWS, from)
                .with("OUT", stored(to))
                .with("KIND", kind as u32)
                .with("WHOLE", u32::from(whole))
        };
        if splits == 1 {
            let key = Kernel::new("reduce_rows_whole", ty)
                .alt(ty)
                .with(kind as u64);
            let args = scalar(1, n, n, base, rows)?;
            let source = || Ok(pass(dtype, dtype, true));
            self.run_rows(key, source, [x, &out], rows, args, false)?;
            return Ok(out);
        }
        let partial = self.alloc_dev_dtype(rows * splits, acc)?;
        let key = Kernel::new("reduce_rows_part", ty)
            .alt("f32")
            .with(kind as u64);
        let source = || Ok(pass(dtype, acc, false));
        let args = scalar(splits, chunk, n, base, rows)?;
        self.run_rows(key, source, [x, &partial], rows * splits, args, false)?;
        let key = Kernel::new("reduce_rows_whole", "f32")
            .alt(ty)
            .with(kind as u64);
        let source = || Ok(pass(acc, dtype, true));
        let args = scalar(1, splits, splits, 0, rows)?;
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
        let args = [u(rows), u(n), u(base), u(1), u(n), u(1)];
        let key = Kernel::new("arg_rows", ty).with(u64::from(largest));
        self.run_rows(
            key,
            || {
                Ok(ARG_ROWS
                    .with("T", stored(dtype))
                    .with("LARGEST", u32::from(largest)))
            },
            [x, &out],
            rows,
            args,
            false,
        )?;
        Ok(out)
    }
}
