use numina::DType;

use super::launch::{count, groups_for};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};
use crate::tensor::IntOp;

const MUL: &str = "let al = a0 & 65535u32
let ah = a0 >> 16u32
let bl = b0 & 65535u32
let bh = b0 >> 16u32
let p0 = al * bl
let p1 = al * bh
let p2 = ah * bl
let mid = (p0 >> 16u32) + (p1 & 65535u32) + (p2 & 65535u32)
let r0 = (p0 & 65535u32) | (mid << 16u32)
let r1 = ah * bh + (p1 >> 16u32) + (p2 >> 16u32) + (mid >> 16u32) + a0 * b1 + a1 * b0
";

const XOR: &str = "let r0 = a0 ^ b0
let r1 = a1 ^ b1
";

const SHIFT: &str = "let s = b0 & 63u32
let r0: u32 = a0
let r1: u32 = a1
if s >= 32u32 {
r0 = a1 >> (s - 32u32)
r1 = 0u32
} else {
if s > 0u32 {
r0 = (a0 >> s) | (a1 << (32u32 - s))
r1 = a1 >> s
}
}
";

/// `m = x mod y` for the unsigned 64-bit `x` and `y` by binary long division.
const LONG_DIVISION: &str = "let m0: u32 = 0u32
let m1: u32 = 0u32
for k in 0..64 {
let bit = 63u32 - u32(k)
let xb: u32 = 0u32
if bit >= 32u32 {
xb = (x1 >> (bit - 32u32)) & 1u32
} else {
xb = (x0 >> bit) & 1u32
}
m1 = (m1 << 1u32) | (m0 >> 31u32)
m0 = (m0 << 1u32) | xb
if m1 > y1 || (m1 == y1 && m0 >= y0) {
let borrow = select(m0 < y0, 1u32, 0u32)
m0 = m0 - y0
m1 = m1 - y1 - borrow
}
}
";

/// The signs of `a` and `b`, and their magnitudes `x` and `y`.
const MAGNITUDES: &str = "let an = a1 >> 31u32
let bn = b1 >> 31u32
let x0: u32 = a0
let x1: u32 = a1
if an == 1u32 {
x0 = (a0 ^ 4294967295u32) + 1u32
x1 = (a1 ^ 4294967295u32) + select(x0 == 0u32, 1u32, 0u32)
}
let y0: u32 = b0
let y1: u32 = b1
if bn == 1u32 {
y0 = (b0 ^ 4294967295u32) + 1u32
y1 = (b1 ^ 4294967295u32) + select(y0 == 0u32, 1u32, 0u32)
}
";

/// Turns `|a| mod |b|` into the remainder with the sign of the divisor.
const SIGNED: &str = "if an != bn && (m0 != 0u32 || m1 != 0u32) {
let borrow = select(y0 < m0, 1u32, 0u32)
m0 = y0 - m0
m1 = y1 - m1 - borrow
}
if bn == 1u32 {
m0 = (m0 ^ 4294967295u32) + 1u32
m1 = (m1 ^ 4294967295u32) + select(m0 == 0u32, 1u32, 0u32)
}
";

const UNSIGNED: &str = "let x0 = a0
let x1 = a1
let y0 = b0
let y1 = b1
";

/// Zero for a zero divisor.
const RESULT: &str = "let zero = y0 == 0u32 && y1 == 0u32
let r0 = select(zero, 0u32, m0)
let r1 = select(zero, 0u32, m1)
";

fn source(op: IntOp) -> String {
    let body = match op {
        IntOp::WrappingMul => MUL,
        IntOp::Xor => XOR,
        IntOp::ShiftRight => SHIFT,
        IntOp::Rem => &format!("{MAGNITUDES}{LONG_DIVISION}{SIGNED}{RESULT}"),
        IntOp::RemUnsigned => &format!("{UNSIGNED}{LONG_DIVISION}{RESULT}"),
    };
    format!(
        "push P {{ n: u32, rs: u32 }}
@workgroup_size(256)
kernel int_binary(a: device buffer<u32>, b: device buffer<u32>, out: device mut buffer<u32>, p: P, id: global_id) {{
let i = id.x
if i < p.n {{
let j = i * p.rs
let a0 = a[2u32 * i]
let a1 = a[2u32 * i + 1u32]
let b0 = b[2u32 * j]
let b1 = b[2u32 * j + 1u32]
{body}out[2u32 * i] = r0
out[2u32 * i + 1u32] = r1
}}
}}
"
    )
}

impl Gpu {
    /// `op` of each element of the `I64` buffer `a` with the matching element of `b`, or
    /// with its only element when it holds one.
    pub(crate) fn int_binary_dev(
        &self,
        op: IntOp,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
    ) -> DeviceResult<DeviceBuffer> {
        let name = "int_binary";
        expect_dtype(name, a.dtype(), DType::I64)?;
        expect_dtype(name, b.dtype(), DType::I64)?;
        let n = a.len();
        if b.len() != n && b.len() != 1 {
            return Err(DeviceError::InvalidShape { op: name });
        }
        let out = self.alloc_dev_dtype(n, DType::I64)?;
        if n == 0 {
            return Ok(out);
        }
        self.launch_groups(
            Kernel::new("int_binary", "u32").with(op as u64),
            || Ok(source(op)),
            &[a, b, &out],
            &[count(name, n)?, count(name, usize::from(b.len() == n))?],
            groups_for(name, n)?,
        )?;
        Ok(out)
    }
}
