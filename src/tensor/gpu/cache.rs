use numina::Layout;

use super::{buffer, float_dtype, operand};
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

/// Like [`write_slice`] with `window` moved `index[0]` entries along `axis`, `index` read on
/// the device.
pub(in crate::tensor) fn write_slice_at(
    target: &Tensor,
    values: &Tensor,
    window: &Layout,
    axis: usize,
    index: &Tensor,
) -> TensorResult<()> {
    float_dtype("write_slice_at_", target.dtype)?;
    let out = operand(target, window)?;
    let target_buf = out.buf;
    let gpu = out.buf.gpu();
    let stride = target.layout.strides()[axis];
    let limit = target.dims()[axis] - values.dims()[axis];
    gpu.copy_into_at_dev(
        values.dims(),
        operand(values, &values.layout)?,
        out,
        buffer(index)?,
        stride,
        limit,
    )?;
    target_buf.note_write();
    Ok(())
}
