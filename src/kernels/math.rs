use numina::DType;
use std::slice;

use super::element::compute_buffer;
use super::walk::{Operand, Walk, float_buffer, walk_source};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};
use crate::tensor::{FloatClass, MathOp};

const ERFC_ABS: &str = "let z = abs(x)
let t = 1.0 / (1.0 + 0.5 * z)
let q = 0.27886807 + t * (0.0 - 1.13520398 + t * (1.48851587 + t * (0.0 - 0.82215223 + t * 0.17087277)))
let r = t * exp(0.0 - z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (0.0 - 0.18628806 + t * q)))))
";

const ERF_SMALL: &str = "let x2 = x * x
let s = x * 1.1283791670955126 * (1.0 + x2 * (0.0 - 0.3333333333 + x2 * (0.1 + x2 * (0.0 - 0.0238095238 + x2 * (0.0046296296 + x2 * (0.0 - 0.0007575758))))))
";

fn erf_body(arg: &str) -> String {
    format!(
        "let x = {arg}\n{ERFC_ABS}{ERF_SMALL}let e = select(abs(x) < 0.5, s, select(x >= 0.0, 1.0 - r, r - 1.0))\n"
    )
}

fn body(op: MathOp) -> String {
    match op {
        MathOp::Erf => format!("{}let y = e\n", erf_body("v")),
        MathOp::Erfc => format!(
            "let x = v\n{ERFC_ABS}let y = select(x >= 0.0, r, 2.0 - r)\n"
        ),
        MathOp::GeluErf => format!(
            "{}let y = 0.5 * v * (1.0 + e)\n",
            erf_body("v * 0.7071067811865476")
        ),
        MathOp::Log1p => "let u = 1.0 + v\nlet near = select(u == 1.0, v, log(u) * v / (u - 1.0))\nlet y = select(abs(v) < 0.5, near, log(u))\n".into(),
        MathOp::Expm1 => "let u = exp(v)\nlet near = select(u == 1.0, v, (u - 1.0) * v / log(u))\nlet y = select(abs(v) < 0.5, near, u - 1.0)\n".into(),
        MathOp::Sign => "let y = select(v > 0.0, 1.0, select(v < 0.0, 0.0 - 1.0, v))\n".into(),
        MathOp::Floor => "let y = floor(v)\n".into(),
        MathOp::Ceil => "let y = ceil(v)\n".into(),
        MathOp::Round => "let y = round_even(v)\n".into(),
        MathOp::Softplus => "let u = exp(0.0 - abs(v))\nlet w = 1.0 + u\nlet l = select(w == 1.0, u, log(w) * u / (w - 1.0))\nlet y = max(v, 0.0) + l\n".into(),
    }
}

/// The erf family is a single-precision rational fit, so it has no `f64` kernel.
pub(crate) fn has_double_form(op: MathOp) -> bool {
    !matches!(op, MathOp::Erf | MathOp::Erfc | MathOp::GeluErf)
}

fn class_test(class: FloatClass) -> &'static str {
    match class {
        FloatClass::Nan => "isnan(v)",
        FloatClass::Inf => "isinf(v)",
        FloatClass::Finite => "isfinite(v)",
    }
}

impl Gpu {
    /// `op` over every element of the view `shape` of `a`.
    pub(crate) fn math_dev(
        &self,
        op: MathOp,
        shape: &[usize],
        a: Operand<'_>,
    ) -> DeviceResult<DeviceBuffer> {
        let name = "math";
        let dtype = a.buf.dtype();
        let ty = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        if dtype == DType::F64 && !has_double_form(op) {
            return Err(DeviceError::UnsupportedDType { dtype });
        }
        let walk = Walk::new(name, shape, slice::from_ref(&a))?;
        let out = self.alloc_dev_dtype(walk.numel, dtype)?;
        if walk.numel != 0 {
            let source = || {
                Ok(format!(
                    "push P {{ n: u32, rank: u32 }}\n@workgroup_size(256)\nkernel math(meta: device buffer<i32>, a: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}let v = a[u32(o0)]\n{}out[i] = y\n}}\n}}\n",
                    walk_source(1),
                    body(op)
                ))
            };
            let key = Kernel::new("math", ty).with(op as u64);
            self.launch_walk(name, key, source, &walk, &[a.buf, &out], &[])?;
        }
        Ok(out)
    }

    /// Bool buffer marking the elements of `a` in `class`.
    pub(crate) fn classify_dev(
        &self,
        class: FloatClass,
        shape: &[usize],
        a: Operand<'_>,
    ) -> DeviceResult<DeviceBuffer> {
        let name = "classify";
        let dtype = a.buf.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let walk = Walk::new(name, shape, slice::from_ref(&a))?;
        let out = self.alloc_dev_dtype(walk.numel, DType::Bool)?;
        if walk.numel != 0 {
            let source = || {
                Ok(format!(
                    "push P {{ n: u32, rank: u32 }}\n@workgroup_size(256)\nkernel classify(meta: device buffer<i32>, a: device buffer<{ty}>, out: device mut buffer<u8>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}let v = a[u32(o0)]\nout[i] = select({}, 1u, 0u)\n}}\n}}\n",
                    walk_source(1),
                    class_test(class)
                ))
            };
            let key = Kernel::new("classify", ty).with(class as u64);
            self.launch_walk(name, key, source, &walk, &[a.buf, &out], &[])?;
        }
        Ok(out)
    }

    /// `atan2(y, x)` over the broadcast `shape`.
    pub(crate) fn atan2_dev(
        &self,
        shape: &[usize],
        y: Operand<'_>,
        x: Operand<'_>,
    ) -> DeviceResult<DeviceBuffer> {
        let name = "atan2";
        let dtype = y.buf.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(name, x.buf.dtype(), dtype)?;
        let walk = Walk::new(name, shape, &[y.clone(), x.clone()])?;
        let out = self.alloc_dev_dtype(walk.numel, dtype)?;
        if walk.numel != 0 {
            let source = || {
                Ok(format!(
                    "push P {{ n: u32, rank: u32 }}\n@workgroup_size(256)\nkernel atan2_k(meta: device buffer<i32>, a: device buffer<{ty}>, b: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}let y = a[u32(o0)]\nlet x = b[u32(o1)]\nlet axis = select(bitcast_u32(x) >= 2147483648u32, 3.141592653589793, 0.0)\nlet r = select(y == 0.0 && x == 0.0, axis, atan2(y, x))\nout[i] = bitcast_f32((bitcast_u32(r) & 2147483647u32) | (bitcast_u32(y) & 2147483648u32))\n}}\n}}\n",
                    walk_source(2)
                ))
            };
            self.launch_walk(
                name,
                Kernel::new("atan2", ty),
                source,
                &walk,
                &[y.buf, x.buf, &out],
                &[],
            )?;
        }
        Ok(out)
    }
}
