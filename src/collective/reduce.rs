use numina::{BFloat16, DType};

use super::error::{CollectiveError, Result};

/// Element-wise combination applied across ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

/// Element width in bytes for the dtypes collectives carry.
pub(super) fn width(dtype: DType) -> Result<usize> {
    match dtype {
        DType::F32 | DType::I32 => Ok(4),
        DType::BF16 => Ok(2),
        DType::I64 => Ok(8),
        dtype => Err(CollectiveError::UnsupportedDType { dtype }),
    }
}

pub(super) fn check_reduce(op: ReduceOp, dtype: DType) -> Result<()> {
    width(dtype)?;
    match (op, dtype) {
        (ReduceOp::Mean, DType::I32 | DType::I64) => {
            Err(CollectiveError::UnsupportedReduce { op, dtype })
        }
        _ => Ok(()),
    }
}

/// Dtype that partial sums travel and accumulate in.
pub(super) fn wire_dtype(dtype: DType) -> DType {
    if dtype == DType::BF16 {
        DType::F32
    } else {
        dtype
    }
}

/// Replace `out` with the f32 widening of the bf16 `bytes`.
pub(super) fn widen_bf16(bytes: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(bytes.len() * 2);
    for pair in bytes.chunks_exact(2) {
        let value = BFloat16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32();
        out.extend_from_slice(&value.to_le_bytes());
    }
}

/// Write the bf16 rounding of the f32 `bytes` into `out`, which holds half as many bytes.
pub(super) fn narrow_bf16(bytes: &[u8], out: &mut [u8]) {
    for (quad, pair) in bytes.chunks_exact(4).zip(out.chunks_exact_mut(2)) {
        let value = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
        pair.copy_from_slice(&BFloat16::from_f32(value).to_bits().to_le_bytes());
    }
}

fn fmax(a: f32, b: f32) -> f32 {
    if b > a || b.is_nan() { b } else { a }
}

fn fmin(a: f32, b: f32) -> f32 {
    if b < a || b.is_nan() { b } else { a }
}

fn fold<const N: usize, T: Copy>(
    dst: &mut [u8],
    src: &[u8],
    decode: impl Fn([u8; N]) -> T,
    encode: impl Fn(T) -> [u8; N],
    combine: impl Fn(T, T) -> T,
) {
    for (d, s) in dst.chunks_exact_mut(N).zip(src.chunks_exact(N)) {
        let mut a = [0u8; N];
        let mut b = [0u8; N];
        a.copy_from_slice(d);
        b.copy_from_slice(s);
        d.copy_from_slice(&encode(combine(decode(a), decode(b))));
    }
}

/// `dst = dst op src` over equal-length little-endian buffers of a wire dtype.
pub(super) fn combine_bytes(dst: &mut [u8], src: &[u8], dtype: DType, op: ReduceOp) -> Result<()> {
    if dst.len() != src.len() {
        return Err(CollectiveError::LengthMismatch {
            expected: dst.len(),
            got: src.len(),
        });
    }
    match (dtype, op) {
        (DType::F32, ReduceOp::Sum | ReduceOp::Mean) => {
            fold(dst, src, f32::from_le_bytes, f32::to_le_bytes, |a, b| a + b)
        }
        (DType::F32, ReduceOp::Max) => fold(dst, src, f32::from_le_bytes, f32::to_le_bytes, fmax),
        (DType::F32, ReduceOp::Min) => fold(dst, src, f32::from_le_bytes, f32::to_le_bytes, fmin),
        (DType::I32, ReduceOp::Sum) => fold(
            dst,
            src,
            i32::from_le_bytes,
            i32::to_le_bytes,
            i32::wrapping_add,
        ),
        (DType::I32, ReduceOp::Max) => {
            fold(dst, src, i32::from_le_bytes, i32::to_le_bytes, i32::max)
        }
        (DType::I32, ReduceOp::Min) => {
            fold(dst, src, i32::from_le_bytes, i32::to_le_bytes, i32::min)
        }
        (DType::I64, ReduceOp::Sum) => fold(
            dst,
            src,
            i64::from_le_bytes,
            i64::to_le_bytes,
            i64::wrapping_add,
        ),
        (DType::I64, ReduceOp::Max) => {
            fold(dst, src, i64::from_le_bytes, i64::to_le_bytes, i64::max)
        }
        (DType::I64, ReduceOp::Min) => {
            fold(dst, src, i64::from_le_bytes, i64::to_le_bytes, i64::min)
        }
        (dtype, op) => return Err(CollectiveError::UnsupportedReduce { op, dtype }),
    }
    Ok(())
}

/// Divide an f32 buffer by `world_size` in place.
pub(super) fn scale_mean_f32(bytes: &mut [u8], world_size: usize) {
    let divisor = world_size as f32;
    for chunk in bytes.chunks_exact_mut(4) {
        let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) / divisor;
        chunk.copy_from_slice(&value.to_le_bytes());
    }
}

/// Element range `[start, end)` of chunk `index` when `len` elements split over `parts`.
pub(super) fn chunk_bounds(len: usize, parts: usize, index: usize) -> (usize, usize) {
    let at = |i: usize| (len as u128 * i as u128 / parts as u128) as usize;
    (at(index), at(index + 1))
}
