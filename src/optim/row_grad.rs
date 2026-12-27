use numina::{DType, NdArray};

use super::error::{OptimError, OptimResult};
use crate::tensor::{Tensor, TensorError, coalesce_rows};

/// Gradient of a table as a list of rows: row `rows[i]` receives `values[i]`. Rows may
/// repeat and are summed by whoever applies the gradient; a negative row stands for an
/// entry that gives no gradient. `rows` is `I32 [n]` and `values` is `F32 [n, dim]` on one
/// device.
#[derive(Debug, Clone)]
pub struct RowGrad {
    rows: Tensor,
    values: Tensor,
}

impl RowGrad {
    pub fn new(rows: Tensor, values: Tensor) -> OptimResult<RowGrad> {
        if rows.dtype() != DType::I32 {
            return Err(TensorError::IndexDType {
                op: "row_grad",
                dtype: rows.dtype(),
            }
            .into());
        }
        if values.dtype() != DType::F32 {
            return Err(TensorError::DTypeMismatch {
                op: "row_grad",
                left: DType::F32,
                right: values.dtype(),
            }
            .into());
        }
        if rows.device() != values.device() {
            return Err(TensorError::DeviceMismatch {
                left: rows.location(),
                right: values.location(),
            }
            .into());
        }
        let n = rows.numel();
        if rows.rank() != 1 || values.rank() != 2 || values.dims()[0] != n {
            return Err(OptimError::RowGradShape {
                rows: rows.dims().to_vec(),
                values: values.dims().to_vec(),
            });
        }
        Ok(RowGrad { rows, values })
    }

    /// `I32 [n]` rows.
    pub fn rows(&self) -> &Tensor {
        &self.rows
    }

    /// `F32 [n, dim]` values, one per entry of [`rows`](Self::rows).
    pub fn values(&self) -> &Tensor {
        &self.values
    }

    /// The same gradient with each row's entries summed into one, still as many entries
    /// long: rows ascend, and the entries a row's sum replaced become row `-1` with zeros.
    /// Runs on the device without reading back.
    pub fn coalesce(&self) -> OptimResult<RowGrad> {
        let (rows, values) = coalesce_rows(&self.rows, &self.values)?;
        Ok(RowGrad { rows, values })
    }

    /// The same rows with `values` in place of the current ones.
    pub(crate) fn with_values(&self, values: Tensor) -> OptimResult<RowGrad> {
        RowGrad::new(self.rows.clone(), values)
    }
}
