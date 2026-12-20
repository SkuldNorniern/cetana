use std::fmt::Write;

use numina::DType;
use zengpu::{Bindings, Scalar};

use super::launch::{count, groups_for};
use crate::device::{DeviceBuffer, DeviceError, Gpu, Result};

pub(crate) const MAX_RANK: usize = 8;
const BLOCK: u32 = 256;

/// ZSL buffer element type for dtypes the float kernels compute in `f32`.
pub(crate) fn float_buffer(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::F32 => Some("f32"),
        DType::BF16 => Some("bf16"),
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

/// Row-major traversal of `shape` that reads each operand through its own strides.
pub(crate) struct Walk {
    shape: Vec<usize>,
    strides: Vec<Vec<isize>>,
    offsets: Vec<isize>,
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
    pub(crate) fn new(op: &'static str, shape: &[usize], operands: &[Operand<'_>]) -> Result<Walk> {
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(DeviceError::SizeOverflow { op })?;
        if numel > i32::MAX as usize {
            return Err(DeviceError::SizeOverflow { op });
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
        let mut dims: Vec<usize> = Vec::new();
        let mut strides: Vec<Vec<isize>> = vec![Vec::new(); operands.len()];
        for (d, &extent) in shape.iter().enumerate() {
            if extent == 1 {
                continue;
            }
            let merge = !dims.is_empty()
                && operands.iter().enumerate().all(|(k, operand)| {
                    strides[k].last().copied() == operand.strides[d].checked_mul(extent as isize)
                });
            if merge {
                if let Some(last) = dims.last_mut() {
                    *last *= extent;
                }
                for (k, operand) in operands.iter().enumerate() {
                    if let Some(last) = strides[k].last_mut() {
                        *last = operand.strides[d];
                    }
                }
            } else {
                dims.push(extent);
                for (k, operand) in operands.iter().enumerate() {
                    strides[k].push(operand.strides[d]);
                }
            }
        }
        if dims.is_empty() {
            dims.push(1);
            strides.iter_mut().for_each(|s| s.push(0));
        }
        if dims.len() > MAX_RANK {
            return Err(DeviceError::InvalidShape { op });
        }
        Ok(Walk {
            shape: dims,
            strides,
            offsets: operands.iter().map(|o| o.offset).collect(),
            numel,
        })
    }

    /// Shape of a copy that reads unit-stride along the second-to-last axis and strided
    /// along the last, which a shared-memory tile turns into coalesced reads and writes.
    pub(crate) fn tiled(&self) -> Option<Tiled> {
        let [strides] = self.strides.as_slice() else {
            return None;
        };
        let rank = self.shape.len();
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

    fn meta(&self, op: &'static str) -> Result<Vec<i32>> {
        let fit = |v: isize| i32::try_from(v).map_err(|_| DeviceError::SizeOverflow { op });
        let mut meta = vec![1i32; MAX_RANK];
        for (slot, &extent) in meta.iter_mut().zip(&self.shape) {
            *slot = fit(extent as isize)?;
        }
        for strides in &self.strides {
            let start = meta.len();
            meta.resize(start + MAX_RANK, 0);
            for (slot, &stride) in meta[start..].iter_mut().zip(strides) {
                *slot = fit(stride)?;
            }
        }
        for &offset in &self.offsets {
            meta.push(fit(offset)?);
        }
        Ok(meta)
    }

    fn rank(&self) -> u32 {
        self.shape.len() as u32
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
        name: &str,
        source: &str,
        walk: &Walk,
        buffers: &[&DeviceBuffer],
        scalars: &[Scalar],
    ) -> Result<()> {
        let (meta, _keep) = self.meta_buffer(&walk.meta(op)?)?;
        let mut indices = vec![meta.index()];
        indices.extend(buffers.iter().map(|b| b.buf.index()));
        let mut push = vec![count(op, walk.numel)?, Scalar::U32(walk.rank())];
        push.extend_from_slice(scalars);
        let pipeline = self.pipeline_text(name, source, [BLOCK, 1, 1])?;
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &push,
        };
        let grid = groups_for(op, walk.numel)?;
        self.dispatch_profiled(pipeline, bindings, [grid, 1, 1])
    }
}
