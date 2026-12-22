use std::fmt::Write;

use numina::DType;
use zengpu::{Bindings, Scalar};

use super::launch::{count, groups_for};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Inline, Kernel, MAX_BINDINGS};

pub(crate) const MAX_RANK: usize = 8;
const BLOCK: u32 = 256;
const META_LEN: usize = MAX_RANK * (MAX_OPERANDS + 1) + MAX_OPERANDS;

/// ZSL buffer element type for dtypes the float kernels compute in `f32`.
pub(crate) fn float_buffer(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::F32 => Some("f32"),
        DType::BF16 => Some("bf16"),
        DType::F16 => Some("f16"),
        _ => None,
    }
}

/// One strided operand of a [`Walk`]: element strides over the walk shape plus a start offset.
#[derive(Clone)]
pub(crate) struct Operand<'a> {
    pub buf: &'a DeviceBuffer,
    pub strides: &'a [isize],
    pub offset: isize,
}

/// See [`Walk::tiled`].
pub(crate) struct Tiled {
    pub batch: usize,
    pub rows: usize,
    pub cols: usize,
    pub offset: isize,
    pub batch_stride: isize,
    pub col_stride: isize,
}

/// Most operands one walk reads: fused kernels take up to 13 inputs.
const MAX_OPERANDS: usize = 16;

/// Row-major traversal of `shape` that reads each operand through its own strides.
pub(crate) struct Walk {
    shape: [usize; MAX_RANK],
    rank: usize,
    strides: [[isize; MAX_RANK]; MAX_OPERANDS],
    offsets: [isize; MAX_OPERANDS],
    operands: usize,
    pub(crate) numel: usize,
}

fn reach(shape: &[usize], strides: &[isize], offset: isize) -> Option<(isize, isize)> {
    let (mut low, mut high) = (offset, offset);
    for (&extent, &stride) in shape.iter().zip(strides) {
        let span = isize::try_from(extent - 1).ok()?.checked_mul(stride)?;
        if span < 0 {
            low = low.checked_add(span)?;
        } else {
            high = high.checked_add(span)?;
        }
    }
    Some((low, high))
}

impl Walk {
    /// Validate every operand against its buffer, then drop unit dimensions and merge
    /// dimensions that all operands walk contiguously.
    pub(crate) fn new(
        op: &'static str,
        shape: &[usize],
        operands: &[Operand<'_>],
    ) -> DeviceResult<Walk> {
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(DeviceError::SizeOverflow { op })?;
        if numel > i32::MAX as usize {
            return Err(DeviceError::SizeOverflow { op });
        }
        if operands.len() > MAX_OPERANDS {
            return Err(DeviceError::InvalidShape { op });
        }
        for operand in operands {
            if operand.strides.len() != shape.len() {
                return Err(DeviceError::InvalidShape { op });
            }
            if numel == 0 {
                continue;
            }
            let (low, high) = reach(shape, operand.strides, operand.offset)
                .ok_or(DeviceError::SizeOverflow { op })?;
            if low < 0 || high as usize >= operand.buf.len() {
                return Err(DeviceError::InvalidShape { op });
            }
        }
        let mut walk = Walk {
            shape: [1; MAX_RANK],
            rank: 0,
            strides: [[0; MAX_RANK]; MAX_OPERANDS],
            offsets: [0; MAX_OPERANDS],
            operands: operands.len(),
            numel,
        };
        for (offset, operand) in walk.offsets.iter_mut().zip(operands) {
            *offset = operand.offset;
        }
        for (d, &extent) in shape.iter().enumerate() {
            if extent == 1 {
                continue;
            }
            let merge = walk.rank > 0
                && operands.iter().enumerate().all(|(k, operand)| {
                    Some(walk.strides[k][walk.rank - 1])
                        == operand.strides[d].checked_mul(extent as isize)
                });
            if merge {
                walk.shape[walk.rank - 1] *= extent;
                for (k, operand) in operands.iter().enumerate() {
                    walk.strides[k][walk.rank - 1] = operand.strides[d];
                }
            } else {
                if walk.rank == MAX_RANK {
                    return Err(DeviceError::InvalidShape { op });
                }
                walk.shape[walk.rank] = extent;
                for (k, operand) in operands.iter().enumerate() {
                    walk.strides[k][walk.rank] = operand.strides[d];
                }
                walk.rank += 1;
            }
        }
        if walk.rank == 0 {
            walk.rank = 1;
        }
        Ok(walk)
    }

    /// Shape of a copy that reads unit-stride along the second-to-last axis and strided
    /// along the last, which a shared-memory tile turns into coalesced reads and writes.
    pub(crate) fn tiled(&self) -> Option<Tiled> {
        if self.operands != 1 {
            return None;
        }
        let strides = &self.strides[0];
        let rank = self.rank;
        if !(2..=3).contains(&rank) || strides[rank - 2] != 1 || strides[rank - 1] == 1 {
            return None;
        }
        let (batch, batch_stride) = if rank == 3 {
            (self.shape[0], strides[0])
        } else {
            (1, 0)
        };
        Some(Tiled {
            batch,
            rows: self.shape[rank - 2],
            cols: self.shape[rank - 1],
            offset: self.offsets[0],
            batch_stride,
            col_stride: strides[rank - 1],
        })
    }

    fn meta(&self, op: &'static str) -> DeviceResult<Inline<i32, META_LEN>> {
        let fit = |v: isize| i32::try_from(v).map_err(|_| DeviceError::SizeOverflow { op });
        let mut meta = Inline::new(0);
        for &extent in &self.shape {
            meta.push(op, fit(extent as isize)?)?;
        }
        for strides in &self.strides[..self.operands] {
            for &stride in &strides[..self.rank] {
                meta.push(op, fit(stride)?)?;
            }
            for _ in self.rank..MAX_RANK {
                meta.push(op, 0)?;
            }
        }
        for &offset in &self.offsets[..self.operands] {
            meta.push(op, fit(offset)?)?;
        }
        Ok(meta)
    }

    fn rank(&self) -> u32 {
        self.rank as u32
    }
}

/// ZSL lines that turn `i` into one element offset `o<k>` per operand.
pub(crate) fn walk_source(operands: usize) -> String {
    let mut s = String::from("let rem = i\n");
    for k in 0..operands {
        let at = MAX_RANK * (operands + 1) + k;
        let _ = writeln!(s, "let o{k} = meta[{at}u32]");
    }
    s.push_str("for k in 0..p.rank {\nlet d = p.rank - 1u32 - k\nlet sh = u32(meta[d])\nlet c = i32(rem % sh)\nrem = rem / sh\n");
    for k in 0..operands {
        let at = MAX_RANK * (k + 1);
        let _ = writeln!(s, "o{k} = o{k} + c * meta[{at}u32 + d]");
    }
    s.push_str("}\n");
    s
}

impl Gpu {
    /// Run a text kernel over `walk.numel` threads. Buffers bind in order: `meta`, then
    /// `buffers`; scalars follow `n` and `rank`.
    pub(crate) fn launch_walk(
        &self,
        op: &'static str,
        key: Kernel,
        source: impl FnOnce() -> DeviceResult<String>,
        walk: &Walk,
        buffers: &[&DeviceBuffer],
        scalars: &[Scalar],
    ) -> DeviceResult<()> {
        let meta = walk.meta(op)?;
        let (meta, _keep) = self.meta_buffer(meta.as_slice())?;
        let mut indices = Inline::<u32, MAX_BINDINGS>::new(0);
        indices.push(op, meta.index())?;
        indices.extend(op, buffers.iter().map(|b| b.buf.index()))?;
        let mut push = Inline::<Scalar, MAX_BINDINGS>::new(Scalar::U32(0));
        push.push(op, count(op, walk.numel)?)?;
        push.push(op, Scalar::U32(walk.rank()))?;
        push.extend(op, scalars.iter().copied())?;
        let pipeline = self.pipeline_text(key, source, [BLOCK, 1, 1])?;
        let bindings = Bindings {
            buffers: indices.as_slice(),
            textures: &[],
            images: &[],
            scalars: push.as_slice(),
        };
        let grid = groups_for(op, walk.numel)?;
        self.dispatch_profiled(pipeline, bindings, [grid, 1, 1])
    }
}
