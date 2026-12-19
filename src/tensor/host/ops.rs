//! Element-wise and linear algebra ops: add, sub, mul, div, matmul, exp, etc.

use super::*;
use std::{
    cmp::Ordering,
    ops::{Add, Div, Mul, Neg, Sub},
};

impl<T: TensorElement> HostTensor<T> {
    /// Checks whether two tensors have the same shape.
    ///
    /// # Arguments
    /// * `other` - HostTensor to compare shapes with.
    ///
    /// # Errors
    /// Returns an error if the shapes do not match.
    pub fn chk_shape(&self, other: &HostTensor<T>) -> MlResult<()> {
        if self.shape != other.shape {
            return Err(MlError::HostTensorError(HostTensorError::InvalidShape {
                expected: self.shape.clone(),
                got: other.shape.clone(),
            }));
        }
        Ok(())
    }

    /// Adds two tensors element-wise.
    ///
    /// Supports matrix + vector broadcasting for shapes `[m, n]` and `[n]`.
    ///
    /// # Arguments
    /// * `other` - HostTensor to add.
    ///
    /// # Errors
    /// Returns an error if shapes are incompatible.
    pub fn add(&self, other: &HostTensor<T>) -> MlResult<HostTensor<T>>
    where
        T::Accum: Add<Output = T::Accum>,
    {
        if self.shape.len() == 2 && other.shape.len() == 1 && self.shape[1] == other.shape[0] {
            // Special case for matrix + vector broadcasting
            let (batch_size, features) = (self.shape[0], self.shape[1]);
            let mut result = Vec::with_capacity(self.data.len());
            result.resize(self.data.len(), T::zero());

            for i in 0..batch_size {
                for j in 0..features {
                    let idx = i * features + j;
                    let left = self.data.as_ref()[idx].to_accum();
                    let right = other.data.as_ref()[j].to_accum();
                    result[idx] = T::from_accum(left + right);
                }
            }
            return HostTensor::from_vec(result, &self.shape, self.get_backend());
        }

        match self.chk_shape(other) {
            Err(e) => Err(e),
            _ => HostTensor::from_vec(
                self.map_binary(other, |a, b| a + b),
                &self.shape,
                self.get_backend(),
            ),
        }
    }

    /// Adds a scalar to each element in the tensor.
    ///
    /// # Arguments
    /// * `scalar` - Scalar value to add.
    pub fn add_scalar(&self, scalar: f32) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
        T::Accum: Add<Output = T::Accum>,
    {
        let scalar = T::accum_from_f32(scalar);
        let result = self.map_unary(|x| x + scalar);
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Subtracts two tensors element-wise.
    ///
    /// Supports matrix - vector broadcasting for shapes `[m, n]` and `[n]`.
    ///
    /// # Arguments
    /// * `other` - HostTensor to subtract.
    ///
    /// # Errors
    /// Returns an error if shapes are incompatible.
    pub fn sub(&self, other: &HostTensor<T>) -> MlResult<HostTensor<T>>
    where
        T::Accum: Sub<Output = T::Accum>,
    {
        if self.shape.len() == 2 && other.shape.len() == 1 && self.shape[1] == other.shape[0] {
            let mut result = Vec::with_capacity(self.data.len());
            result.resize(self.data.len(), T::zero());
            let (batch_size, features) = (self.shape[0], self.shape[1]);

            for i in 0..batch_size {
                for j in 0..features {
                    let idx = i * features + j;
                    let left = self.data.as_ref()[idx].to_accum();
                    let right = other.data.as_ref()[j].to_accum();
                    result[idx] = T::from_accum(left - right);
                }
            }
            return HostTensor::from_vec(result, &self.shape, self.get_backend());
        }

        match self.chk_shape(other) {
            Err(e) => Err(e),
            _ => HostTensor::from_vec(
                self.map_binary(other, |a, b| a - b),
                &self.shape,
                self.get_backend(),
            ),
        }
    }

    /// Subtracts a scalar from each element in the tensor.
    ///
    /// # Arguments
    /// * `scalar` - Scalar value to subtract.
    pub fn sub_scalar(&self, scalar: f32) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
        T::Accum: Sub<Output = T::Accum>,
    {
        let scalar = T::accum_from_f32(scalar);
        let result = self.map_unary(|x| x - scalar);
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Subtracts each element in the tensor from a scalar.
    ///
    /// # Arguments
    /// * `scalar` - Scalar value to subtract from.
    pub fn scalar_sub(&self, scalar: f32) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
        T::Accum: Sub<Output = T::Accum>,
    {
        let scalar = T::accum_from_f32(scalar);
        let result = self.map_unary(|x| scalar - x);
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Multiplies two tensors element-wise.
    ///
    /// # Arguments
    /// * `other` - HostTensor to multiply with.
    ///
    /// # Errors
    /// Returns an error if shapes are incompatible.
    pub fn mul(&self, other: &HostTensor<T>) -> MlResult<HostTensor<T>>
    where
        T::Accum: Mul<Output = T::Accum>,
    {
        match self.chk_shape(other) {
            Err(e) => Err(e),
            _ => HostTensor::from_vec(
                self.map_binary(other, |a, b| a * b),
                &self.shape,
                self.get_backend(),
            ),
        }
    }

    /// Multiplies each element in the tensor by a scalar.
    ///
    /// # Arguments
    /// * `scalar` - Scalar value to multiply by.
    pub fn mul_scalar(&self, scalar: f32) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
        T::Accum: Mul<Output = T::Accum>,
    {
        let scalar = T::accum_from_f32(scalar);
        let result = self.map_unary(|x| x * scalar);
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Divides two tensors element-wise.
    ///
    /// # Arguments
    /// * `other` - HostTensor to divide by.
    ///
    /// # Errors
    /// Returns an error if shapes are incompatible.
    pub fn div(&self, other: &HostTensor<T>) -> MlResult<HostTensor<T>>
    where
        T::Accum: Div<Output = T::Accum>,
    {
        match self.chk_shape(other) {
            Err(e) => Err(e),
            _ => HostTensor::from_vec(
                self.map_binary(other, |a, b| a / b),
                &self.shape,
                self.get_backend(),
            ),
        }
    }

    /// Divides each element in the tensor by a scalar.
    ///
    /// # Arguments
    /// * `scalar` - Scalar value to divide by.
    pub fn div_scalar(&self, scalar: f32) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
        T::Accum: Div<Output = T::Accum>,
    {
        let scalar = T::accum_from_f32(scalar);
        let result = self.map_unary(|x| x / scalar);
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Divides a scalar by each element in the tensor.
    ///
    /// # Arguments
    /// * `scalar` - Scalar value to divide by.
    pub fn scalar_div(&self, scalar: f32) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
        T::Accum: Div<Output = T::Accum>,
    {
        let scalar = T::accum_from_f32(scalar);
        let result = self.map_unary(|x| scalar / x);
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Negates each element in the tensor.
    pub fn neg(&self) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
        T::Accum: Neg<Output = T::Accum>,
    {
        let result = self.map_unary(|x| -x);
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Applies the exponential function to each element in the tensor.
    pub fn exp(&self) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
    {
        let result = self.map_unary(|x| T::exp(x));
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Raises each element in the tensor to a power.
    ///
    /// # Arguments
    /// * `power` - Power to raise each element to.
    pub fn pow(&self, power: f32) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
    {
        let result = self.map_unary(|x| T::powf(x, power));
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Raises each element in the tensor to a power.
    ///
    /// # Arguments
    /// * `exponent` - Power to raise each element to.
    pub fn pow_scalar(&self, exponent: f32) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
    {
        let result = self.map_unary(|x| T::powf(x, exponent));
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Raises a scalar to the power of each element in the tensor.
    ///
    /// # Arguments
    /// * `scalar` - Scalar base value.
    pub fn scalar_pow(&self, scalar: f32) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
        T::Accum: Mul<Output = T::Accum> + PartialEq + Default,
    {
        let base = T::accum_from_f32(scalar);
        let result = self.map_unary(|x| {
            if x == T::Accum::default() {
                T::Accum::default()
            } else {
                let exp = x;
                // Use exp/ln: base^exp = exp(ln(base) * exp)
                T::exp(T::ln(base) * exp)
            }
        });
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Takes the square root of each element in the tensor.
    pub fn sqrt(&self) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
    {
        let result = self.map_unary(|x| T::sqrt(x));
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Squares each element of the tensor.
    ///
    /// # Returns
    /// A new tensor with each element squared.
    ///
    /// # Examples
    /// ```
    /// use cetana::tensor::HostTensor;
    ///
    /// let a = HostTensor::new(vec![vec![-2.0, 1.0, 0.5]]).unwrap();
    /// let b = a.square().unwrap();
    /// assert_eq!(b.data(), &[4.0, 1.0, 0.25]);
    /// ```
    pub fn square(&self) -> MlResult<Self>
    where
        T::Accum: Mul<Output = T::Accum>,
    {
        let result = self.map_unary(|x| x * x);
        Self::from_vec(result, &self.shape, self.get_backend())
    }

    /// Applies the natural logarithm to each element in the tensor.
    pub fn log(&self) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
    {
        let result = self.map_unary(|x| T::ln(x));
        HostTensor::from_vec(result, &self.shape, self.get_backend())
    }

    /// Performs matrix multiplication between two tensors.
    ///
    /// Supports vector-vector, matrix-vector, vector-matrix, matrix-matrix, and
    /// batched matrix multiplication with broadcasted batch dimensions.
    ///
    /// # Arguments
    /// * `other` - HostTensor to multiply with.
    ///
    /// # Errors
    /// Returns an error if the shapes are incompatible or if either tensor is empty.
    pub fn matmul(&self, other: &HostTensor<T>) -> MlResult<HostTensor<T>>
    where
        T::Accum: Add<Output = T::Accum> + Mul<Output = T::Accum> + Default + Copy,
    {
        let left = self.data.as_ref();
        let right = other.data.as_ref();

        if left.is_empty() || right.is_empty() {
            return Err(MlError::HostTensorError(HostTensorError::EmptyTensor));
        }

        let a = self.shape.len();
        let b = other.shape.len();

        match (a, b) {
            (1, 1) => {
                self.chk_shape(other)?;
                let sum = left
                    .iter()
                    .zip(right.iter())
                    .fold(T::Accum::default(), |acc, (&a, &b)| {
                        acc + a.to_accum() * b.to_accum()
                    });
                HostTensor::from_vec(vec![T::from_accum(sum)], &[], self.get_backend())
            }
            (2, 1) => {
                if self.shape[1] != other.shape[0] {
                    return Err(MlError::HostTensorError(
                        HostTensorError::MatrixMultiplicationError {
                            left_shape: self.shape.clone(),
                            right_shape: other.shape.clone(),
                        },
                    ));
                }
                let m = self.shape[0];
                let k = self.shape[1];
                let mut result = vec![T::zero(); m];

                for i in 0..m {
                    let mut sum = T::Accum::default();
                    for j in 0..k {
                        sum = sum + left[i * k + j].to_accum() * right[j].to_accum();
                    }
                    result[i] = T::from_accum(sum);
                }
                HostTensor::from_vec(result, &[m], self.get_backend())
            }
            (1, 2) => {
                if self.shape[0] != other.shape[0] {
                    return Err(MlError::HostTensorError(
                        HostTensorError::MatrixMultiplicationError {
                            left_shape: self.shape.clone(),
                            right_shape: other.shape.clone(),
                        },
                    ));
                }
                let k = self.shape[0];
                let n = other.shape[1];
                let mut result = vec![T::zero(); n];

                for j in 0..n {
                    let mut sum = T::Accum::default();
                    for i in 0..k {
                        sum = sum + left[i].to_accum() * right[i * n + j].to_accum();
                    }
                    result[j] = T::from_accum(sum);
                }
                HostTensor::from_vec(result, &[n], self.get_backend())
            }
            (a, b) => {
                let batch_size = if a > 2 {
                    self.shape[..a - 2].iter().product()
                } else {
                    1
                };
                let m = self.shape[a - 2];
                let k = self.shape[a - 1];
                let n = other.shape[b - 1];

                if k != other.shape[b - 2] {
                    return Err(MlError::HostTensorError(
                        HostTensorError::MatrixMultiplicationError {
                            left_shape: self.shape.clone(),
                            right_shape: other.shape.clone(),
                        },
                    ));
                }

                let other_batch_size = if b > 2 {
                    other.shape[..b - 2].iter().product()
                } else {
                    1
                };

                let output_batch_size = if batch_size == 1 {
                    other_batch_size
                } else if other_batch_size == 1 {
                    batch_size
                } else if batch_size == other_batch_size {
                    batch_size
                } else {
                    return Err(MlError::HostTensorError(
                        HostTensorError::MatrixMultiplicationError {
                            left_shape: self.shape.clone(),
                            right_shape: other.shape.clone(),
                        },
                    ));
                };

                let mut result = vec![T::zero(); output_batch_size * m * n];

                for batch in 0..output_batch_size {
                    let batch1 = if batch_size == 1 { 0 } else { batch };
                    let batch2 = if other_batch_size == 1 { 0 } else { batch };

                    let start1 = batch1 * m * k;
                    let start2 = batch2 * k * n;
                    let result_start = batch * m * n;

                    for i in 0..m {
                        for j in 0..n {
                            let mut sum = T::Accum::default();
                            for l in 0..k {
                                sum = sum
                                    + left[start1 + i * k + l].to_accum()
                                        * right[start2 + l * n + j].to_accum();
                            }
                            result[result_start + i * n + j] = T::from_accum(sum);
                        }
                    }
                }

                let mut output_shape = Vec::new();
                if a > 2 || b > 2 {
                    if batch_size > 1 {
                        output_shape.extend_from_slice(&self.shape[..a - 2]);
                    } else {
                        output_shape.extend_from_slice(&other.shape[..b - 2]);
                    }
                }
                output_shape.push(m);
                output_shape.push(n);

                HostTensor::from_vec(result, &output_shape, self.get_backend())
            }
        }
    }

    /// Compares each element to a scalar.
    ///
    /// # Arguments
    /// * `scalar` - Scalar value to compare against.
    ///
    /// # Returns
    /// A tensor with 1.0 where elements are equal to `scalar`, otherwise 0.0.
    pub fn eq_scalar(&self, scalar: f32) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
        T::Accum: PartialEq,
    {
        let scalar = T::accum_from_f32(scalar);
        let data: Vec<T> = self
            .data
            .iter()
            .map(|&x| {
                if x.to_accum() == scalar {
                    T::one()
                } else {
                    T::zero()
                }
            })
            .collect();
        HostTensor::from_vec(data, &self.shape, self.get_backend())
    }

    /// Returns the k largest elements along the last dimension.
    ///
    /// # Arguments
    /// * `k` - Number of top elements to return.
    /// * `sorted` - Whether to return the elements in sorted order.
    ///
    /// # Returns
    /// A tuple of two tensors (values, indices) containing the top k values and their indices.
    ///
    /// # Errors
    /// Returns an error if `k` is 0 or larger than the last dimension.
    pub fn topk(&self, k: usize, sorted: bool) -> MlResult<(HostTensor<T>, HostTensor<f32>)>
    where
        T::Accum: PartialOrd + Copy,
    {
        if k == 0 {
            return Err(MlError::HostTensorError(
                HostTensorError::InvalidOperation {
                    op: "topk",
                    reason: "k must be greater than 0".to_string(),
                },
            ));
        }

        let last_dim = self.shape.len() - 1;
        let last_dim_size = self.shape[last_dim];

        if k > last_dim_size {
            return Err(MlError::HostTensorError(
                HostTensorError::InvalidOperation {
                    op: "topk",
                    reason: format!(
                        "k ({}) cannot be larger than last dimension size ({})",
                        k, last_dim_size
                    ),
                },
            ));
        }

        // Calculate the number of slices
        let slice_size = last_dim_size;
        let num_slices: usize = self.shape[..last_dim].iter().product();

        // Prepare output tensors
        let mut values = Vec::with_capacity(num_slices * k);
        let mut indices = Vec::with_capacity(num_slices * k);

        // Process each slice
        for slice_idx in 0..num_slices {
            let start_idx = slice_idx * slice_size;
            let end_idx = start_idx + slice_size;
            let slice_data = &self.data[start_idx..end_idx];

            // Create (value, index) pairs for sorting
            let mut pairs: Vec<(T::Accum, usize, T)> = slice_data
                .iter()
                .copied()
                .enumerate()
                .map(|(i, v)| (v.to_accum(), i, v))
                .collect();

            // Sort by value in descending order
            pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

            // Take top k elements
            let top_k = &pairs[..k];

            // If not sorted, restore original order
            let mut selected = top_k.to_vec();
            if !sorted {
                selected.sort_by_key(|pair| pair.1);
            }

            // Split into values and indices (convert indices to f32)
            values.extend(selected.iter().map(|pair| pair.2));
            indices.extend(selected.iter().map(|pair| pair.1 as f32));
        }

        // Create new shape for output tensors
        let mut new_shape = self.shape.clone();
        new_shape[last_dim] = k;

        Ok((
            HostTensor::from_vec(values, &new_shape, self.get_backend())?,
            HostTensor::<f32>::from_vec(indices, &new_shape, self.get_backend())?,
        ))
    }

    /// Computes the absolute value of each element.
    ///
    /// # Returns
    /// A new tensor with the absolute values of each element
    ///
    /// # Example
    /// ```
    /// use cetana::tensor::HostTensor;
    ///
    /// let a = HostTensor::new(vec![vec![-1.0, 2.0, -3.0]]).unwrap();
    /// let b = a.abs().unwrap();
    /// assert_eq!(b.data(), &[1.0, 2.0, 3.0]);
    /// ```
    pub fn abs(&self) -> MlResult<HostTensor<T>>
    where
        T: FloatElement,
    {
        let data = self.map_unary(|x| T::abs(x));
        HostTensor::from_vec(data, &self.shape, self.get_backend())
    }

    /// Returns the maximum value of all elements in the tensor.
    /// If `dim` is specified, returns maximum values along the given dimension.
    ///
    /// # Arguments
    /// * `dim` - Optional dimension along which to find maximum values.
    /// * `keepdim` - Whether to retain the reduced dimension.
    ///
    /// # Returns
    /// If `dim` is None, returns a tensor with a single maximum value.
    /// If `dim` is specified, returns a tuple of (values, indices).
    ///
    /// # Errors
    /// Returns an error if the tensor is empty or if `dim` is out of range.
    ///
    /// # Example
    /// ```
    /// use cetana::tensor::HostTensor;
    ///
    /// let a = HostTensor::new(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
    ///
    /// // Global maximum
    /// let max_all = a.mat_max(None, false).unwrap();
    /// assert_eq!(max_all.0.data(), &[6.0]);
    ///
    /// // Maximum along dimension 0
    /// let (max_dim0, indices) = a.mat_max(Some(0), true).unwrap();
    /// assert_eq!(max_dim0.shape(), &[1, 3]);
    /// ```
    pub fn mat_max(
        &self,
        dim: Option<i32>,
        keepdim: bool,
    ) -> MlResult<(HostTensor<T>, Option<HostTensor<f32>>)>
    where
        T::Accum: PartialOrd + Copy,
    {
        match dim {
            None => {
                // Find global maximum
                let (first, rest) = self
                    .data
                    .split_first()
                    .ok_or(MlError::HostTensorError(HostTensorError::EmptyTensor))?;
                let mut max_val = *first;
                let mut max_acc = first.to_accum();
                for &val in rest {
                    let acc = val.to_accum();
                    if acc > max_acc {
                        max_acc = acc;
                        max_val = val;
                    }
                }
                Ok((
                    HostTensor::from_vec(vec![max_val], &[1], self.get_backend())?,
                    None,
                ))
            }
            Some(d) => {
                let dim = if d < 0 {
                    (self.shape.len() as i32 + d) as usize
                } else {
                    d as usize
                };

                if dim >= self.shape.len() {
                    return Err(MlError::HostTensorError(HostTensorError::InvalidAxis {
                        axis: dim,
                        shape: self.shape.clone(),
                    }));
                }

                let mut new_shape = self.shape.clone();
                if !keepdim {
                    new_shape.remove(dim);
                } else {
                    new_shape[dim] = 1;
                }

                let stride: usize = self.shape[dim + 1..].iter().product();
                let outer_stride: usize = self.shape[dim..].iter().product();
                let outer_dims: usize = self.shape[..dim].iter().product();
                let dim_size = self.shape[dim];

                if dim_size == 0 {
                    return Err(MlError::HostTensorError(HostTensorError::EmptyTensor));
                }

                let mut max_values = Vec::with_capacity(self.data.len() / dim_size);
                let mut max_indices = Vec::with_capacity(self.data.len() / dim_size);

                for i in 0..outer_dims {
                    for j in 0..stride {
                        let idx0 = i * outer_stride + j;
                        let mut max_val = self.data[idx0];
                        let mut max_acc = max_val.to_accum();
                        let mut max_idx = 0;

                        for k in 1..dim_size {
                            let idx = i * outer_stride + k * stride + j;
                            let val = self.data[idx];
                            let acc = val.to_accum();
                            if acc > max_acc {
                                max_acc = acc;
                                max_val = val;
                                max_idx = k;
                            }
                        }

                        max_values.push(max_val);
                        max_indices.push(max_idx as f32);
                    }
                }

                Ok((
                    HostTensor::from_vec(max_values, &new_shape, self.get_backend())?,
                    Some(HostTensor::<f32>::from_vec(
                        max_indices,
                        &new_shape,
                        self.get_backend(),
                    )?),
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_topk() -> MlResult<()> {
        // Test 1: Basic 1D tensor
        let tensor = HostTensor::new_from_vec(vec![1.0, 4.0, 3.0, 2.0, 5.0], &[5])?;
        let (values, indices) = tensor.topk(3, true)?;
        assert_eq!(values.data(), &[5.0, 4.0, 3.0]);
        assert_eq!(indices.data(), &[4.0, 1.0, 2.0]);

        // Test 2: 2D tensor
        let tensor = HostTensor::new_from_vec(
            vec![1.0, 4.0, 3.0, 2.0, 5.0, 2.0, 3.0, 1.0, 4.0, 5.0],
            &[2, 5],
        )?;
        let (values, indices) = tensor.topk(2, true)?;
        assert_eq!(values.shape(), &[2, 2]);
        assert_eq!(values.data(), &[5.0, 4.0, 5.0, 4.0]);
        assert_eq!(indices.data(), &[4.0, 1.0, 4.0, 3.0]);

        // Test 3: Unsorted output
        let tensor = HostTensor::new_from_vec(vec![1.0, 4.0, 3.0, 2.0, 5.0], &[5])?;
        let (values, indices) = tensor.topk(3, false)?;
        assert_eq!(values.data(), &[4.0, 3.0, 5.0]);
        assert_eq!(indices.data(), &[1.0, 2.0, 4.0]);

        Ok(())
    }
    #[test]
    fn test_max() -> MlResult<()> {
        // Test global maximum
        let a = HostTensor::new(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]])?;
        let (max_all, _) = a.mat_max(None, false)?;
        assert_eq!(max_all.data(), &[6.0]);

        // Test maximum along dimension 0
        let (max_dim0, indices0) = a.mat_max(Some(0), true)?;
        assert_eq!(max_dim0.shape(), &[1, 3]);
        assert_eq!(max_dim0.data(), &[4.0, 5.0, 6.0]);
        assert_eq!(indices0.unwrap().data(), &[1.0, 1.0, 1.0]);

        // Test maximum along dimension 1
        let (max_dim1, indices1) = a.mat_max(Some(1), true)?;
        assert_eq!(max_dim1.shape(), &[2, 1]);
        assert_eq!(max_dim1.data(), &[3.0, 6.0]);
        assert_eq!(indices1.unwrap().data(), &[2.0, 2.0]);

        // Test maximum with negative dimension
        let (max_neg, indices_neg) = a.mat_max(Some(-1), true)?;
        assert_eq!(max_neg.data(), &[3.0, 6.0]);
        assert_eq!(indices_neg.unwrap().data(), &[2.0, 2.0]);

        Ok(())
    }

    #[test]
    fn test_matmul_2d_2d() -> MlResult<()> {
        // Case 1: 2D * 2D Matrix Multiplication
        let a = HostTensor::new_from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
        let b = HostTensor::new_from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2])?;
        let c = a.matmul(&b)?;

        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.data(), &[58.0, 64.0, 139.0, 154.0]);
        Ok(())
    }

    #[test]
    fn test_matmul_1d_2d() -> MlResult<()> {
        // Case 2: 1D * 2D (Vector-Matrix Multiplication)
        let a = HostTensor::new_from_vec(vec![1.0, 2.0, 3.0], &[3])?;
        let b = HostTensor::new_from_vec(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[3, 2])?;
        let c = a.matmul(&b)?;

        assert_eq!(c.shape(), &[2]);
        assert_eq!(c.data(), &[40.0, 46.0]);
        Ok(())
    }

    #[test]
    fn test_matmul_2d_1d() -> MlResult<()> {
        // Case 3: 2D * 1D (Matrix-Vector Multiplication)
        let a = HostTensor::new_from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
        let b = HostTensor::new_from_vec(vec![7.0, 8.0, 9.0], &[3])?;
        let c = a.matmul(&b)?;

        assert_eq!(c.shape(), &[2]);
        assert_eq!(c.data(), &[50.0, 122.0]);
        Ok(())
    }

    #[test]
    fn test_matmul_3d_3d() -> MlResult<()> {
        // Case 4: 3D * 3D (Batch Matrix Multiplication)
        let a = HostTensor::new_from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2])?;
        let b = HostTensor::new_from_vec(
            vec![9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
            &[2, 2, 2],
        )?;
        let c = a.matmul(&b)?;

        assert_eq!(c.shape(), &[2, 2, 2]);
        assert_eq!(
            c.data(),
            &[31.0, 34.0, 71.0, 78.0, 155.0, 166.0, 211.0, 226.0]
        );
        Ok(())
    }

    #[test]
    fn test_matmul_invalid_shapes() -> MlResult<()> {
        // Test incompatible shapes
        let a = HostTensor::new_from_vec(vec![1.0, 2.0, 3.0], &[3])?;
        let b = HostTensor::new_from_vec(vec![4.0, 5.0], &[2])?;

        // This should return an error since the shapes are incompatible
        assert!(a.matmul(&b).is_err());

        // Test incompatible batch dimensions
        let a = HostTensor::new_from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?;
        let b = HostTensor::new_from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2])?;

        // This should return an error since the batch dimensions don't match
        assert!(a.matmul(&b).is_err());

        Ok(())
    }

    #[test]
    fn test_matmul_1x1() -> MlResult<()> {
        // Case 5: 1x1 Matrix Multiplication
        let a = HostTensor::new_from_vec(vec![2.0], &[1, 1])?;
        let b = HostTensor::new_from_vec(vec![3.0], &[1, 1])?;
        let c = a.matmul(&b)?;

        assert_eq!(c.shape(), &[1, 1]);
        assert_eq!(c.data(), &[6.0]);
        Ok(())
    }

    #[test]
    fn test_matmul_1d_1d() -> MlResult<()> {
        // Case 6: 1D * 1D (Dot Product)
        let a = HostTensor::new_from_vec(vec![1.0, 2.0, 3.0], &[3])?;
        let b = HostTensor::new_from_vec(vec![4.0, 5.0, 6.0], &[3])?;
        let c = a.matmul(&b)?;

        // assert_eq!(c.shape(), &[]); // scalar output
        assert_eq!(c.data(), &[32.0]); // 1*4 + 2*5 + 3*6 = 32
        Ok(())
    }

    #[test]
    fn test_matmul_3d_2d_broadcasting() -> MlResult<()> {
        // Case 7: 3D * 2D Broadcasting
        let a = HostTensor::new_from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2])?;
        let b = HostTensor::new_from_vec(vec![9.0, 10.0, 11.0, 12.0], &[2, 2])?;
        let c = a.matmul(&b)?;

        assert_eq!(c.shape(), &[2, 2, 2]);
        assert_eq!(
            c.data(),
            &[31.0, 34.0, 71.0, 78.0, 111.0, 122.0, 151.0, 166.0]
        );
        Ok(())
    }

    #[test]
    fn test_matmul_4d_4d() -> MlResult<()> {
        // Case 8: 4D * 4D Batch Matrix Multiplication
        let a = HostTensor::new_from_vec(
            vec![
                1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0,
            ],
            &[2, 2, 2, 2],
        )?;
        let b = HostTensor::new_from_vec(
            vec![
                5.0, 6.0, 7.0, 8.0, 5.0, 6.0, 7.0, 8.0, 5.0, 6.0, 7.0, 8.0, 5.0, 6.0, 7.0, 8.0,
            ],
            &[2, 2, 2, 2],
        )?;
        let c = a.matmul(&b)?;

        assert_eq!(c.shape(), &[2, 2, 2, 2]);
        let expected = vec![
            19.0, 22.0, 43.0, 50.0, 19.0, 22.0, 43.0, 50.0, 19.0, 22.0, 43.0, 50.0, 19.0, 22.0,
            43.0, 50.0,
        ];
        assert_eq!(c.data(), &expected);
        Ok(())
    }

    #[test]
    fn test_matmul_empty() -> MlResult<()> {
        // Case 9: Empty Matrix Multiplication
        let a: HostTensor<f32> = HostTensor::new_from_vec(vec![], &[0, 2])?;
        let b: HostTensor<f32> = HostTensor::new_from_vec(vec![], &[2, 0])?;

        // This should return an error for empty tensors
        assert!(a.matmul(&b).is_err());
        Ok(())
    }

    #[test]
    fn test_matmul_broadcast_batch_dims() -> MlResult<()> {
        // Case 10: Broadcasting with Different Batch Dimensions
        let a = HostTensor::new_from_vec(vec![1.0, 2.0, 3.0, 4.0], &[1, 2, 2])?;
        let b = HostTensor::new_from_vec(
            vec![5.0, 6.0, 7.0, 8.0, 5.0, 6.0, 7.0, 8.0, 5.0, 6.0, 7.0, 8.0],
            &[3, 1, 2, 2],
        )?;
        let c = a.matmul(&b)?;

        assert_eq!(c.shape(), &[3, 1, 2, 2]);
        let expected = vec![
            19.0, 22.0, 43.0, 50.0, 19.0, 22.0, 43.0, 50.0, 19.0, 22.0, 43.0, 50.0,
        ];
        assert_eq!(c.data(), &expected);
        Ok(())
    }
}
