use numina::DType;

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

fn bf16_to_f32(pair: &[u8]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16)
}

/// Round to nearest even like `BFloat16::from_f32`, without branching so loops vectorize.
fn f32_to_bf16(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16;
    let quiet = (bits >> 16) | 0x0040;
    let out = if value.is_nan() { quiet } else { rounded };
    (out as u16).to_le_bytes()
}

/// Replace `out` with the f32 widening of the bf16 `bytes`.
pub(super) fn widen_bf16(bytes: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.resize(bytes.len() * 2, 0);
    for (pair, quad) in bytes.chunks_exact(2).zip(out.chunks_exact_mut(4)) {
        quad.copy_from_slice(&bf16_to_f32(pair).to_le_bytes());
    }
}

/// Write the bf16 rounding of the f32 `bytes` into `out`, which holds half as many bytes.
pub(super) fn narrow_bf16(bytes: &[u8], out: &mut [u8]) {
    for (quad, pair) in bytes.chunks_exact(4).zip(out.chunks_exact_mut(2)) {
        let value = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
        pair.copy_from_slice(&f32_to_bf16(value));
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

/// `dst = dst op src` over bf16 buffers, computed in f32 and rounded once. `Mean` is the
/// mean of two ranks, so it halves the sum before rounding.
fn fold_bf16(dst: &mut [u8], src: &[u8], op: ReduceOp) {
    match op {
        ReduceOp::Sum => fold_bf16_with(dst, src, |a, b| a + b),
        ReduceOp::Mean => fold_bf16_with(dst, src, |a, b| (a + b) * 0.5),
        ReduceOp::Max => fold_bf16_with(dst, src, fmax),
        ReduceOp::Min => fold_bf16_with(dst, src, fmin),
    }
}

fn fold_bf16_with(dst: &mut [u8], src: &[u8], combine: impl Fn(f32, f32) -> f32) {
    for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
        d.copy_from_slice(&f32_to_bf16(combine(bf16_to_f32(d), bf16_to_f32(s))));
    }
}

/// `dst = dst op src` over equal-length little-endian buffers of a wire dtype. A bf16 wire
/// only exists between two ranks.
pub(super) fn combine_bytes(dst: &mut [u8], src: &[u8], dtype: DType, op: ReduceOp) -> Result<()> {
    if dst.len() != src.len() {
        return Err(CollectiveError::LengthMismatch {
            expected: dst.len(),
            got: src.len(),
        });
    }
    match (dtype, op) {
        (DType::BF16, op) => fold_bf16(dst, src, op),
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

#[cfg(test)]
mod tests {
    use numina::BFloat16;

    use super::*;

    #[test]
    fn bf16_rounding_matches_numina() {
        let mut state = 0x9e37_79b9_u32;
        let mut samples = vec![
            0,
            0x8000_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0x7f80_0001,
        ];
        for tie in 0..64u32 {
            samples.push(0x3f80_8000 + (tie << 16));
            samples.push(0x3f80_7fff + (tie << 16));
            samples.push(0x3f80_8001 + (tie << 16));
            samples.push(0x7f7f_8000 + (tie << 12));
        }
        for _ in 0..100_000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            samples.push(state);
        }
        for bits in samples {
            let value = f32::from_bits(bits);
            let want = BFloat16::from_f32(value).to_bits().to_le_bytes();
            assert_eq!(f32_to_bf16(value), want, "bits {bits:#010x}");
        }
    }

    #[test]
    fn two_rank_bf16_sum_rounds_once() {
        let pack =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|&v| f32_to_bf16(v)).collect() };
        let mut dst = pack(&[1.0, 3.0, -2.0, 1.0]);
        let src = pack(&[1.0 / 128.0, 5.0, 1.0, f32::NAN]);
        combine_bytes(&mut dst, &src, DType::BF16, ReduceOp::Mean).unwrap();
        let got: Vec<f32> = dst.chunks_exact(2).map(bf16_to_f32).collect();
        assert_eq!(&got[..3], &[0.503_906_25, 4.0, -0.5]);
        assert!(got[3].is_nan());
    }
}
