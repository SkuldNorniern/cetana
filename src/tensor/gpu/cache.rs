use numina::Layout;

use super::{float_dtype, operand};
use crate::tensor::{Tensor, TensorResult};

pub(in crate::tensor) fn write_slice(
    target: &Tensor,
    values: &Tensor,
    window: &Layout,
) -> TensorResult<()> {
    float_dtype("write_slice_", target.dtype)?;
    let out = operand(target, window)?;
    let target_buf = out.buf;
    let gpu = out.buf.gpu();
    gpu.copy_into_dev(values.dims(), operand(values, &values.layout)?, out)?;
    target_buf.note_write();
    Ok(())
}
