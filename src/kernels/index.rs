use numina::DType;
use zengpu::Scalar;

use super::walk::{Operand, Walk, float_buffer, walk_source};
use crate::device::{DeviceBuffer, DeviceError, Gpu, Result, expect_dtype};

fn word(op: &'static str, value: isize) -> Result<Scalar> {
    let value = i32::try_from(value).map_err(|_| DeviceError::SizeOverflow { op })?;
    Ok(Scalar::U32(value as u32))
}

impl Gpu {
    /// `out[i] = src[.. index[i] ..]` over the shape of `index`, where `src` reads through
    /// strides that are zero along the gathered axis. Indices outside `0..len` read zero.
    pub(crate) fn gather_dev(
        &self,
        shape: &[usize],
        index: Operand<'_>,
        src: Operand<'_>,
        axis_stride: isize,
        len: usize,
    ) -> Result<DeviceBuffer> {
        let name = "gather";
        let dtype = src.buf.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(name, index.buf.dtype(), DType::I32)?;
        let walk = Walk::new(name, shape, &[index.clone(), src.clone()])?;
        let out = self.alloc_dev_dtype(walk.numel, dtype)?;
        if walk.numel != 0 {
            let source = format!(
                "push P {{ n: u32, rank: u32, stride: u32, len: u32 }}\n@workgroup_size(256)\nkernel gather(meta: device buffer<i32>, idx: device buffer<i32>, src: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}let j = idx[u32(o0)]\nlet ok = j >= 0 && j < i32(p.len)\nlet at = select(ok, o1 + j * bitcast_i32(p.stride), o1)\nlet v = src[u32(at)]\nout[i] = select(ok, v, 0.0)\n}}\n}}\n",
                walk_source(2)
            );
            let key = format!("gather_{ty}");
            let scalars = [word(name, axis_stride)?, Scalar::U32(len as u32)];
            self.launch_walk(
                name,
                &key,
                &source,
                &walk,
                &[index.buf, src.buf, &out],
                &scalars,
            )?;
        }
        Ok(out)
    }
}
