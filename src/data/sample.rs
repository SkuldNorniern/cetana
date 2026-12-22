use numina::{DType, Element, as_bytes};

use super::error::{DataError, DataResult};
use crate::tensor::Tensor;

/// One array of a sample on the host: little-endian row-major bytes with a dtype and shape.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    dtype: DType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn numel(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
}

impl Field {
    pub fn new<T: Element>(data: &[T], shape: &[usize]) -> DataResult<Field> {
        Field::from_bytes(T::DTYPE, shape, as_bytes(data).to_vec())
    }

    pub fn from_bytes(dtype: DType, shape: &[usize], bytes: Vec<u8>) -> DataResult<Field> {
        let expected = numel(shape).and_then(|n| dtype.byte_len(n).ok());
        if expected != Some(bytes.len()) {
            return Err(DataError::FieldBytes {
                dtype,
                shape: shape.to_vec(),
                got: bytes.len(),
            });
        }
        Ok(Field {
            dtype,
            shape: shape.to_vec(),
            bytes,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// What a dataset returns for one index: its fields in a fixed order.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample(pub Vec<Field>);

/// The tensors of one batch, on the loader's device; field `i` of every sample is stacked into
/// `tensors[i]` with a leading batch dimension.
pub struct Batch {
    pub tensors: Vec<Tensor>,
}

impl Batch {
    pub fn into_array<const N: usize>(self) -> DataResult<[Tensor; N]> {
        let got = self.tensors.len();
        self.tensors
            .try_into()
            .map_err(|_| DataError::FieldCount { expected: N, got })
    }
}

/// Stack `samples` field by field; every sample must have the same fields.
pub(super) fn stack(samples: &[Sample]) -> DataResult<Vec<Field>> {
    let Some(first) = samples.first() else {
        return Err(DataError::EmptyDataset);
    };
    let mut out = Vec::with_capacity(first.0.len());
    for (i, head) in first.0.iter().enumerate() {
        let mut bytes = Vec::with_capacity(head.bytes.len() * samples.len());
        for sample in samples {
            let Some(field) = sample.0.get(i).filter(|_| sample.0.len() == first.0.len()) else {
                return Err(DataError::FieldCount {
                    expected: first.0.len(),
                    got: sample.0.len(),
                });
            };
            if field.dtype != head.dtype || field.shape != head.shape {
                return Err(DataError::FieldMismatch {
                    field: i,
                    dtype: head.dtype,
                    shape: head.shape.clone(),
                    other_dtype: field.dtype,
                    other_shape: field.shape.clone(),
                });
            }
            bytes.extend_from_slice(&field.bytes);
        }
        let mut shape = Vec::with_capacity(head.shape.len() + 1);
        shape.push(samples.len());
        shape.extend_from_slice(&head.shape);
        out.push(Field {
            dtype: head.dtype,
            shape,
            bytes,
        });
    }
    Ok(out)
}
