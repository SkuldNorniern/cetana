use std::sync::PoisonError;

use numina::{DType, NdArray};

use super::error::{AutodiffError, AutodiffResult};
use super::var::Var;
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
    pub fn new(rows: Tensor, values: Tensor) -> AutodiffResult<RowGrad> {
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
            return Err(AutodiffError::ShapeMismatch {
                expected: vec![n, values.dims().last().copied().unwrap_or(0)],
                got: values.dims().to_vec(),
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
    pub fn coalesce(&self) -> AutodiffResult<RowGrad> {
        let (rows, values) = coalesce_rows(&self.rows, &self.values)?;
        Ok(RowGrad { rows, values })
    }

    /// The same rows with `values` in place of the current ones.
    pub(crate) fn with_values(&self, values: Tensor) -> AutodiffResult<RowGrad> {
        RowGrad::new(self.rows.clone(), values)
    }

    /// Entries of both lists, `self` first.
    pub(crate) fn concat(&self, other: &RowGrad) -> AutodiffResult<RowGrad> {
        if self.values.dims()[1] != other.values.dims()[1] {
            return Err(AutodiffError::ShapeMismatch {
                expected: self.values.dims().to_vec(),
                got: other.values.dims().to_vec(),
            });
        }
        RowGrad::new(
            Tensor::cat0(&[self.rows.clone(), other.rows.clone()])?,
            Tensor::cat0(&[self.values.clone(), other.values.clone()])?,
        )
    }
}

impl Var {
    /// Row-list gradient accumulated on this leaf by sparse lookups such as
    /// [`embedding_sparse`](super::functional::embedding_sparse). Hooks set with
    /// [`on_grad_ready`](Var::on_grad_ready) do not fire for it.
    pub fn row_grad(&self) -> Option<RowGrad> {
        self.0
            .rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Replace the row-list gradient.
    pub fn set_row_grad(&self, grad: Option<RowGrad>) {
        *self.0.rows.lock().unwrap_or_else(PoisonError::into_inner) = grad;
    }

    /// Append `grad` to this leaf's row-list gradient. A leaf holds either a dense or a
    /// row-list gradient, never both.
    pub(crate) fn accumulate_row_grad(&self, grad: RowGrad) -> AutodiffResult<()> {
        let dense = self.0.grad.lock().unwrap_or_else(PoisonError::into_inner);
        if dense.is_some() {
            return Err(AutodiffError::MixedGrad);
        }
        let dims = self.dims();
        let width = dims.iter().skip(1).product::<usize>();
        if dims.is_empty() || grad.values.dims()[1] != width {
            return Err(AutodiffError::ShapeMismatch {
                expected: vec![grad.rows.numel(), width],
                got: grad.values.dims().to_vec(),
            });
        }
        let device = self.device();
        let grad = if grad.rows.device() == device {
            grad
        } else {
            RowGrad::new(grad.rows.to(&device)?, grad.values.to(&device)?)?
        };
        let mut slot = self.0.rows.lock().unwrap_or_else(PoisonError::into_inner);
        let next = match slot.take() {
            Some(total) => total.concat(&grad)?,
            None => grad,
        };
        *slot = Some(next);
        drop(dense);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    #[test]
    fn row_grads_append_and_refuse_a_dense_neighbour() {
        let cpu = Device::cpu();
        let w = Var::parameter(Tensor::zeros(&[4, 2], DType::F32, &cpu).unwrap());
        let part = |rows: &[i32], values: &[f32]| {
            RowGrad::new(
                Tensor::from_slice(rows, &[rows.len()], &cpu).unwrap(),
                Tensor::from_slice(values, &[rows.len(), 2], &cpu).unwrap(),
            )
            .unwrap()
        };
        w.accumulate_row_grad(part(&[3, 1], &[1.0, 2.0, 3.0, 4.0]))
            .unwrap();
        w.accumulate_row_grad(part(&[3], &[5.0, 6.0])).unwrap();
        let grad = w.row_grad().unwrap();
        assert_eq!(grad.rows().to_vec::<i32>().unwrap(), [3, 1, 3]);
        assert_eq!(grad.values().dims(), [3, 2]);
        assert!(matches!(
            w.accumulate_grad(Tensor::ones(&[4, 2], DType::F32, &cpu).unwrap()),
            Err(AutodiffError::MixedGrad)
        ));
        w.zero_grad();
        assert!(w.row_grad().is_none());
        w.accumulate_grad(Tensor::ones(&[4, 2], DType::F32, &cpu).unwrap())
            .unwrap();
        assert!(matches!(
            w.accumulate_row_grad(part(&[0], &[1.0, 1.0])),
            Err(AutodiffError::MixedGrad)
        ));
        assert!(
            RowGrad::new(
                Tensor::from_slice(&[0i32], &[1], &cpu).unwrap(),
                Tensor::zeros(&[2, 2], DType::F32, &cpu).unwrap(),
            )
            .is_err()
        );
    }
}
