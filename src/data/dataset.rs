use super::error::{DataError, DataResult};
use super::sample::{Field, Sample};
use crate::tensor::Tensor;

/// An indexable collection of samples. `get` runs on loader worker threads.
pub trait Dataset: Send + Sync {
    fn len(&self) -> usize;

    fn get(&self, index: usize) -> DataResult<Sample>;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Tensors held in host memory that share a leading dimension; sample `i` is row `i` of each.
pub struct TensorDataset {
    fields: Vec<Field>,
    rows: usize,
}

impl TensorDataset {
    pub fn new(tensors: &[Tensor]) -> DataResult<TensorDataset> {
        let mut fields = Vec::with_capacity(tensors.len());
        let mut rows = None;
        for (i, tensor) in tensors.iter().enumerate() {
            let dims = tensor.dims();
            let lead = dims
                .first()
                .copied()
                .ok_or(DataError::ScalarField { field: i })?;
            let expected = *rows.get_or_insert(lead);
            if lead != expected {
                return Err(DataError::LeadingDim {
                    field: i,
                    rows: lead,
                    expected,
                });
            }
            fields.push(Field::from_bytes(tensor.dtype(), dims, tensor.to_bytes()?)?);
        }
        let rows = rows.ok_or(DataError::EmptyDataset)?;
        Ok(TensorDataset { fields, rows })
    }
}

impl Dataset for TensorDataset {
    fn len(&self) -> usize {
        self.rows
    }

    fn get(&self, index: usize) -> DataResult<Sample> {
        if index >= self.rows {
            return Err(DataError::IndexOutOfRange {
                index,
                len: self.rows,
            });
        }
        let mut out = Vec::with_capacity(self.fields.len());
        for field in &self.fields {
            let row = field.bytes().len() / self.rows.max(1);
            let bytes = field.bytes()[index * row..(index + 1) * row].to_vec();
            out.push(Field::from_bytes(
                field.dtype(),
                field.shape().get(1..).unwrap_or(&[]),
                bytes,
            )?);
        }
        Ok(Sample(out))
    }
}
