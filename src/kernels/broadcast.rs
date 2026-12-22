use numina::DType;
use numina::cpu::BinaryOp;
use std::slice;
use zengpu::Scalar;

use super::double::{compute_buffer, kernel_text};
use super::walk::{Operand, Walk, walk_source};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

const NAN_BITS: &str = "bitcast_f32(2143289344u32)";

pub(super) fn expression(op: BinaryOp) -> DeviceResult<String> {
    Ok(match op {
        BinaryOp::Add => "x + y".into(),
        BinaryOp::Sub => "x - y".into(),
        BinaryOp::Mul => "x * y".into(),
        BinaryOp::Div => "x / y".into(),
        BinaryOp::Pow => "pow(x, y)".into(),
        BinaryOp::Maximum => {
            format!("select(isnan(x) || isnan(y), {NAN_BITS}, select(x > y, x, y))")
        }
        BinaryOp::Minimum => {
            format!("select(isnan(x) || isnan(y), {NAN_BITS}, select(x < y, x, y))")
        }
        _ => return Err(DeviceError::NoKernelForOp { op: "binary" }),
    })
}

fn source(op: BinaryOp, ty: &str, scalar: bool) -> DeviceResult<String> {
    let (extra, rhs, buffers, walk) = if scalar {
        (", s: f32", "p.s", "", walk_source(1))
    } else {
        ("", "b[u32(o1)]", "b: device buffer<{ty}>, ", walk_source(2))
    };
    let buffers = buffers.replace("{ty}", ty);
    let expr = expression(op)?;
    Ok(kernel_text(
        ty,
        format!(
            "push P {{ n: u32, rank: u32{extra} }}\n@workgroup_size(256)\nkernel binary(meta: device buffer<i32>, a: device buffer<{ty}>, {buffers}out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{walk}let x = a[u32(o0)]\nlet y = {rhs}\nout[i] = {expr}\n}}\n}}\n"
        ),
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
