use numina::cpu::UnaryOp;
use std::slice;

use super::double::{compute_buffer, kernel_text};
use super::walk::{Operand, Walk, walk_source};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

pub(super) fn expression(op: UnaryOp) -> DeviceResult<&'static str> {
    Ok(match op {
        UnaryOp::Neg => "-x",
        UnaryOp::Abs => "abs(x)",
        UnaryOp::Sin => "sin(x)",
        UnaryOp::Cos => "cos(x)",
        UnaryOp::Exp => "exp(x)",
        UnaryOp::Log => "log(x)",
        UnaryOp::Sqrt => "sqrt(x)",
        UnaryOp::Tanh => "tanh(x)",
        UnaryOp::Sigmoid => "1.0 / (1.0 + exp(0.0 - x))",
        UnaryOp::Relu => "select(x < 0.0, 0.0, x)",
        UnaryOp::Gelu => "0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))",
        UnaryOp::Silu => "x / (1.0 + exp(0.0 - x))",
        _ => return Err(DeviceError::NoKernelForOp { op: "unary" }),
    })
}

impl Gpu {
    /// `op` over every element of the view `shape` of `a`.
    pub(crate) fn unary_dev(
        &self,
        op: UnaryOp,
        shape: &[usize],
        a: Operand<'_>,
    ) -> DeviceResult<DeviceBuffer> {
        let name = "unary";
        let dtype = a.buf.dtype();
        let ty = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let expr = expression(op)?;
        let walk = Walk::new(name, shape, slice::from_ref(&a))?;
        let out = self.alloc_dev_dtype(walk.numel, dtype)?;
        if walk.numel != 0 {
            let source = || {
                Ok(kernel_text(
                    ty,
                    format!(
                        "push P {{ n: u32, rank: u32 }}\n@workgroup_size(256)\nkernel unary(meta: device buffer<i32>, a: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}let x = a[u32(o0)]\nout[i] = {expr}\n}}\n}}\n",
                        walk_source(1)
                    ),
                ))
            };
            let key = Kernel::new("unary", ty).with(op as u64);
            self.launch_walk(name, key, source, &walk, &[a.buf, &out], &[])?;
        }
        Ok(out)
    }
}
