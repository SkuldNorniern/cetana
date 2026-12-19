//! Serialization and deserialization of tensors (shape + dtype + raw bytes).

use super::*;
// Implement serialization for HostTensor
impl<T: TensorElement> Serialize for HostTensor<T> {
    fn serialize(&self) -> Vec<u8> {
        let mut bytes = Vec::new();

        // Serialize shape
        let shape_len = self.shape().len() as u32;
        bytes.extend_from_slice(&shape_len.to_le_bytes());

        for &dim in self.shape() {
            bytes.extend_from_slice(&(dim as u32).to_le_bytes());
        }

        // Serialize data
        bytes.extend_from_slice(&self.data_bytes());

        bytes
    }
}

impl<T: TensorElement> Deserialize for HostTensor<T> {
    fn deserialize(bytes: &[u8]) -> MlResult<Self> {
        let mut cursor = 0;

        // Read shape length
        if bytes.len() < 4 {
            return Err("Invalid tensor data".into());
        }
        let shape_len = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        cursor += 4;

        // Read shape
        let mut shape = Vec::with_capacity(shape_len);
        for _ in 0..shape_len {
            if cursor + 4 > bytes.len() {
                return Err("Invalid tensor data".into());
            }
            let dim = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
            shape.push(dim);
            cursor += 4;
        }

        let count = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let Some(count) = count else {
            return Err("Invalid tensor data".into());
        };
        let data = numina::Shape::new(vec![count])
            .and_then(|flat| numina::Array::from_bytes(T::DTYPE, flat, &bytes[cursor..]))
            .and_then(|array| array.to_vec::<T>())
            .map_err(|_| MlError::from("Invalid tensor data"))?;

        HostTensor::new_from_vec(data, &shape)
    }
}
