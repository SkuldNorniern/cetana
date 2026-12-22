use numina::DType;
use numina::cpu::CompareOp;

use super::double::{compute_buffer, kernel_text};
use super::walk::{Operand, Walk, walk_source};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};

pub(super) fn symbol(op: CompareOp) -> DeviceResult<&'static str> {
    Ok(match op {
        CompareOp::Eq => "==",
        CompareOp::Ne => "!=",
        CompareOp::Lt => "<",
        CompareOp::Le => "<=",
        CompareOp::Gt => ">",
        CompareOp::Ge => ">=",
        _ => return Err(DeviceError::NoKernelForOp { op: "compare" }),
    })
}

impl Gpu {
    /// Bool buffer with `a op b` over the broadcast `shape`.
    pub(crate) fn compare_dev(
        &self,
        op: CompareOp,
        shape: &[usize],
        a: Operand<'_>,
        b: Operand<'_>,
    ) -> DeviceResult<DeviceBuffer> {
        let name = "compare";
        let dtype = a.buf.dtype();
        let ty = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(name, b.buf.dtype(), dtype)?;
        let walk = Walk::new(name, shape, &[a.clone(), b.clone()])?;
        let out = self.alloc_dev_dtype(walk.numel, DType::Bool)?;
        if walk.numel != 0 {
            let source = || {
                Ok(kernel_text(
                    ty,
                    format!(
                        "push P {{ n: u32, rank: u32 }}\n@workgroup_size(256)\nkernel compare(meta: device buffer<i32>, a: device buffer<{ty}>, b: device buffer<{ty}>, out: device mut buffer<u8>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}let x = a[u32(o0)]\nlet y = b[u32(o1)]\nout[i] = select(x {} y, 1u, 0u)\n}}\n}}\n",
                        walk_source(2),
                        symbol(op)?
                    ),
                ))
            };
            let key = Kernel::new("compare", ty).with(op as u64);
            self.launch_walk(name, key, source, &walk, &[a.buf, b.buf, &out], &[])?;
        }
        Ok(out)
    }

    /// Elements of `on_true` where `mask` is set, else of `on_false`, over the broadcast `shape`.
    pub(crate) fn where_dev(
        &self,
        shape: &[usize],
        mask: Operand<'_>,
        on_true: Operand<'_>,
        on_false: Operand<'_>,
    ) -> DeviceResult<DeviceBuffer> {
        let name = "where";
        let dtype = on_true.buf.dtype();
        let ty = compute_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(name, on_false.buf.dtype(), dtype)?;
        expect_dtype(name, mask.buf.dtype(), DType::Bool)?;
        let walk = Walk::new(
            name,
            shape,
            &[mask.clone(), on_true.clone(), on_false.clone()],
        )?;
        let out = self.alloc_dev_dtype(walk.numel, dtype)?;
        if walk.numel != 0 {
            let source = || {
                Ok(format!(
                    "push P {{ n: u32, rank: u32 }}\n@workgroup_size(256)\nkernel where_k(meta: device buffer<i32>, m: device buffer<u8>, a: device buffer<{ty}>, b: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}let x = a[u32(o1)]\nlet y = b[u32(o2)]\nout[i] = select(m[u32(o0)] != 0u, x, y)\n}}\n}}\n",
                    walk_source(3)
                ))
            };
            self.launch_walk(
                name,
                Kernel::new("where", ty),
                source,
                &walk,
                &[mask.buf, on_true.buf, on_false.buf, &out],
                &[],
            )?;
        }
        Ok(out)
    }
}
