use numina::DType;
use numina::cpu::BinaryOp;
use std::slice;
use zengpu::hal::Scalar;

use super::element::compute_buffer;
use super::walk::{Operand, Walk, walk_source};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

pub(super) fn expression(op: BinaryOp) -> DeviceResult<&'static str> {
    Ok(match op {
        BinaryOp::Add => "x + y",
        BinaryOp::Sub => "x - y",
        BinaryOp::Mul => "x * y",
        BinaryOp::Div => "x / y",
        BinaryOp::Pow => "pow(x, y)",
        // A NaN on either side makes the sum NaN.
        BinaryOp::Maximum => "select(isnan(x) || isnan(y), x + y, select(x > y, x, y))",
        BinaryOp::Minimum => "select(isnan(x) || isnan(y), x + y, select(x < y, x, y))",
        _ => return Err(DeviceError::NoKernelForOp { op: "binary" }),
    })
}

fn source(op: BinaryOp, ty: &str, scalar: bool) -> DeviceResult<String> {
    let (extra, rhs, buffers, walk) = if scalar {
        let rhs = if ty == "f64" { "f64(p.s)" } else { "p.s" };
        (", s: f32", rhs, String::new(), walk_source(1))
    } else {
        let buffers = format!("b: device buffer<{ty}>, ");
        ("", "b[u32(o1)]", buffers, walk_source(2))
    };
    let expr = expression(op)?;
    Ok(format!(
        "push P {{ n: u32, rank: u32{extra} }}\n@workgroup_size(256)\nkernel binary(meta: device buffer<i32>, a: device buffer<{ty}>, {buffers}out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{walk}let x = a[u32(o0)]\nlet y = {rhs}\nout[i] = {expr}\n}}\n}}\n"
    ))
}

impl Gpu {
    /// `op` over the broadcast `shape`, each side read through its own strides.
    pub(crate) fn binary_dev(
        &self,
        op: BinaryOp,
        shape: &[usize],
        a: Operand<'_>,
        b: Operand<'_>,
    ) -> DeviceResult<DeviceBuffer> {
        let name = "binary";
        let ty = compute_buffer(a.buf.dtype()).ok_or(DeviceError::UnsupportedDType {
            dtype: a.buf.dtype(),
        })?;
        let walk = Walk::new(name, shape, &[a.clone(), b.clone()])?;
        let out = self.alloc_dev_dtype(walk.numel, a.buf.dtype())?;
        if walk.numel != 0 {
            self.launch_walk(
                name,
                Kernel::new("binary", ty).with(op as u64),
                || source(op, ty, false),
                &walk,
                &[a.buf, b.buf, &out],
                &[],
            )?;
        }
        Ok(out)
    }

    /// `op` between each element of `a` and `scalar`.
    pub(crate) fn binary_scalar_dev(
        &self,
        op: BinaryOp,
        shape: &[usize],
        a: Operand<'_>,
        scalar: f32,
    ) -> DeviceResult<DeviceBuffer> {
        let name = "binary_scalar";
        let dtype: DType = a.buf.dtype();
        let ty = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let walk = Walk::new(name, shape, slice::from_ref(&a))?;
        let out = self.alloc_dev_dtype(walk.numel, dtype)?;
        if walk.numel != 0 {
            self.launch_walk(
                name,
                Kernel::new("binary_scalar", ty).with(op as u64),
                || source(op, ty, true),
                &walk,
                &[a.buf, &out],
                &[Scalar::F32(scalar)],
            )?;
        }
        Ok(out)
    }
}
