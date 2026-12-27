use super::{buffer, dense, is_dense, wrap};
use crate::kernels::RowAdagradScalars;
use crate::tensor::row_update::RowAdagradStep;
use crate::tensor::{Tensor, TensorResult};

/// Writable dense storage for `t`, copying a view or storage another tensor holds first.
fn owned(t: &mut Tensor) -> TensorResult<()> {
    if !is_dense(t, buffer(t)?) || t.storage_holders() > 1 {
        *t = t.copy()?;
    }
    Ok(())
}

/// [`Tensor::row_adagrad_`] on the device: rows are sorted there and one workgroup
/// updates each distinct row, without reading anything back.
pub(in crate::tensor) fn row_adagrad(
    w: &mut Tensor,
    acc: &mut Tensor,
    rows: &Tensor,
    values: &Tensor,
    dim: usize,
    step: &RowAdagradStep,
) -> TensorResult<()> {
    owned(w)?;
    owned(acc)?;
    let (rows, values) = (dense(rows)?, dense(values)?);
    let rows_buf = buffer(&rows)?;
    let gpu = rows_buf.gpu();
    let (keys, order) = gpu.sort_rows_dev(rows_buf, 0, 1, rows.numel(), false)?;
    let scalars = RowAdagradScalars {
        lr: step.lr as f32,
        eps: step.eps as f32,
        l2: step.weight_decay as f32,
        rounding: step.rounding,
    };
    gpu.row_adagrad_dev(
        buffer(w)?,
        buffer(acc)?,
        &keys,
        &order,
        buffer(&values)?,
        dim,
        scalars,
    )?;
    Ok(())
}

/// [`coalesce_rows`](crate::tensor::coalesce_rows) on the device, without reading anything
/// back.
pub(in crate::tensor) fn coalesce_rows(
    rows: &Tensor,
    values: &Tensor,
    dim: usize,
) -> TensorResult<(Tensor, Tensor)> {
    let (rows, values) = (dense(rows)?, dense(values)?);
    let rows_buf = buffer(&rows)?;
    let n = rows.numel();
    let gpu = rows_buf.gpu();
    let (keys, order) = gpu.sort_rows_dev(rows_buf, 0, 1, n, false)?;
    let (merged, sums) = gpu.row_coalesce_dev(&keys, &order, buffer(&values)?, dim)?;
    Ok((wrap(merged, &[n])?, wrap(sums, &[n, dim])?))
}
