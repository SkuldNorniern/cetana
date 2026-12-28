use numina::{DType, NuminaError};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::gpu::{buffer, dense, wrap};
use crate::device::Device;
use crate::trace::{Op, record};

/// A wrapping operation of [`Tensor::int_binary`] on the bits of `I64` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntOp {
    /// Product modulo `2^64`.
    WrappingMul,
    /// Bitwise exclusive or.
    Xor,
    /// Shift right filling with zeros, by the low six bits of the right operand.
    ShiftRight,
    /// Remainder with the sign of the divisor, as `torch.remainder`; zero for a zero
    /// divisor.
    Rem,
    /// Remainder of the values read as unsigned 64-bit integers; zero for a zero divisor.
    RemUnsigned,
}

impl IntOp {
    pub(crate) fn apply(self, a: i64, b: i64) -> i64 {
        match self {
            IntOp::WrappingMul => a.wrapping_mul(b),
            IntOp::Xor => a ^ b,
            IntOp::ShiftRight => ((a as u64) >> (b & 63)) as i64,
            IntOp::Rem | IntOp::RemUnsigned if b == 0 => 0,
            IntOp::RemUnsigned => ((a as u64) % (b as u64)) as i64,
            IntOp::Rem => {
                let r = a.wrapping_rem(b);
                if r != 0 && (r < 0) != (b < 0) {
                    r.wrapping_add(b)
                } else {
                    r
                }
            }
        }
    }
}

impl Tensor {
    /// `op` of each element of this `I64` tensor with the matching element of `rhs`, an
    /// `I64` tensor of the same shape or of one element. For hashing ids on the device;
    /// it has no gradient.
    pub fn int_binary(&self, op: IntOp, rhs: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::IntBinary(op),
            &[self, rhs],
            || self.int_binary_run(op, rhs),
        )
    }

    fn int_binary_run(&self, op: IntOp, rhs: &Tensor) -> TensorResult<Tensor> {
        for t in [self, rhs] {
            if t.dtype() != DType::I64 {
                return Err(TensorError::IndexDType {
                    op: "int_binary",
                    dtype: t.dtype(),
                });
            }
        }
        if rhs.dims() != self.dims() && rhs.numel() != 1 {
            return Err(TensorError::Numina(NuminaError::InvalidOperand {
                op: "int_binary",
            }));
        }
        self.same_device(rhs)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            let (a, b) = (dense(self)?, dense(rhs)?);
            let ab = buffer(&a)?;
            let out = ab.gpu().int_binary_dev(op, ab, buffer(&b)?)?;
            return wrap(out, self.dims());
        }
        let a = self.to_vec::<i64>()?;
        let b = rhs.to_vec::<i64>()?;
        let out: Vec<i64> = if b.len() == a.len() {
            a.iter().zip(&b).map(|(&x, &y)| op.apply(x, y)).collect()
        } else {
            a.iter().map(|&x| op.apply(x, b[0])).collect()
        };
        Tensor::from_vec(out, self.dims(), &Device::cpu())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::gpu;

    fn mix(seed: u64) -> i64 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as i64
    }

    #[test]
    fn int_ops_match_reference_and_device() {
        let cases = [
            (IntOp::WrappingMul, i64::MAX, 3, i64::MAX.wrapping_mul(3)),
            (IntOp::Xor, -1, 0x0F0F, !0x0F0F),
            (IntOp::ShiftRight, -1, 60, 15),
            (IntOp::ShiftRight, -8, 64, -8),
            (IntOp::Rem, -7, 3, 2),
            (IntOp::Rem, 7, -3, -2),
            (IntOp::Rem, -7, -3, -1),
            (IntOp::Rem, i64::MIN, -1, 0),
            (IntOp::Rem, 5, 0, 0),
            (
                IntOp::RemUnsigned,
                -1,
                1_000_000_007,
                (u64::MAX % 1_000_000_007) as i64,
            ),
            (IntOp::RemUnsigned, 5, -1, 5),
        ];
        for (op, a, b, want) in cases {
            assert_eq!(op.apply(a, b), want, "{op:?} {a} {b}");
        }
        let cpu = Device::cpu();
        let mut a: Vec<i64> = (0..509).map(mix).collect();
        let mut b: Vec<i64> = (0..509).map(|i| mix(1000 + i)).collect();
        a.extend([i64::MIN, i64::MAX, -1, 0, 12, -12, i64::MIN]);
        b.extend([-1, i64::MIN, 7, 0, -5, 5, 3]);
        for (i, v) in b.iter_mut().enumerate().take(200) {
            *v = (*v).rem_euclid(1 << (i % 40 + 1)) - (i as i64 % 3);
        }
        let n = a.len();
        let host = |v: &[i64]| Tensor::from_slice(v, &[n], &cpu).unwrap();
        let scalar = Tensor::from_slice(&[0x9E37_79B9_7F4A_7C15u64 as i64], &[1], &cpu).unwrap();
        let ops = [
            IntOp::WrappingMul,
            IntOp::Xor,
            IntOp::ShiftRight,
            IntOp::Rem,
            IntOp::RemUnsigned,
        ];
        for op in ops {
            let got = host(&a).int_binary(op, &host(&b)).unwrap();
            let got = got.to_vec::<i64>().unwrap();
            assert!((0..n).all(|i| got[i] == op.apply(a[i], b[i])));
        }
        let Some(device) = gpu() else { return };
        for op in ops {
            for rhs in [host(&b), scalar.clone()] {
                let want = host(&a).int_binary(op, &rhs).unwrap();
                let got = host(&a)
                    .to(&device)
                    .unwrap()
                    .int_binary(op, &rhs.to(&device).unwrap())
                    .unwrap();
                let got = got.to(&cpu).unwrap().to_vec::<i64>().unwrap();
                assert_eq!(got, want.to_vec::<i64>().unwrap(), "{op:?}");
            }
        }
    }
}
