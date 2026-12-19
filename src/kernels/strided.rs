use numina::DType;

use super::walk::{Operand, Walk, walk_source};
use crate::device::{DeviceBuffer, DeviceError, Gpu, Result};

fn copy_source(dtype: DType) -> Option<String> {
    let (ty, words) = match dtype {
        DType::F32 | DType::I32 => ("u32", 1),
        DType::BF16 => ("bf16", 1),
        DType::Bool | DType::U8 => ("u8", 1),
        DType::I64 => ("u32", 2),
        _ => return None,
    };
    let body = if words == 1 {
        "out[i] = x[u32(o0)]\n".to_owned()
    } else {
        "out[2u32 * i] = x[2u32 * u32(o0)]\nout[2u32 * i + 1u32] = x[2u32 * u32(o0) + 1u32]\n"
            .to_owned()
    };
    Some(format!(
        "push P {{ n: u32, rank: u32 }}\n@workgroup_size(256)\nkernel strided_copy(meta: device buffer<i32>, x: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}{body}}}\n}}\n",
        walk_source(1)
    ))
}

impl Gpu {
    /// Row-major copy of the view `shape`/`strides`/`offset` over `x`.
    pub fn strided_copy_dev(
        &self,
        x: &DeviceBuffer,
        shape: &[usize],
        strides: &[isize],
        offset: isize,
    ) -> Result<DeviceBuffer> {
        let op = "strided_copy";
        let source =
            copy_source(x.dtype).ok_or(DeviceError::UnsupportedDType { dtype: x.dtype })?;
        let walk = Walk::new(
            op,
            shape,
            &[Operand {
                buf: x,
                strides,
                offset,
            }],
        )?;
        let out = self.alloc_dev_dtype(walk.numel, x.dtype)?;
        if walk.numel != 0 {
            let name = format!("strided_copy_{:?}", x.dtype);
            self.launch_walk(op, &name, &source, &walk, &[x, &out], &[])?;
        }
        Ok(out)
    }
}
