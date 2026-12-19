use numina::cpu;

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::trace::{Op, record};

impl Tensor {
    /// Matrix product over the last two dimensions with batch broadcasting.
    pub fn matmul(&self, rhs: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::Matmul,
            &[self, rhs],
            || {
                self.same_device(rhs)?;
                self.same_dtype("matmul", rhs)?;
                #[cfg(feature = "gpu")]
                if self.on_gpu() {
                    return super::kernel::matmul(self, rhs);
                }
                Ok(Tensor::from_array(cpu::matmul(self, rhs)?))
            },
        )
    }

    /// `self.matmul(rhs)` plus `bias`, shaped `[n]` for a product with `n` columns. On a
    /// device the sum happens inside the gemm before the result is rounded to the dtype,
    /// where `matmul` then `add` rounds twice.
    pub fn matmul_bias(&self, rhs: &Tensor, bias: &Tensor) -> TensorResult<Tensor> {
        record(
            || Op::MatmulBias,
            &[self, rhs, bias],
            || {
                self.same_device(rhs)?;
                self.same_device(bias)?;
                self.same_dtype("matmul_bias", rhs)?;
                self.same_dtype("matmul_bias", bias)?;
                let n = rhs.dims().last().copied().unwrap_or(0);
                if bias.dims() != [n] {
                    return Err(TensorError::MatmulShape {
                        left: rhs.dims().to_vec(),
                        right: bias.dims().to_vec(),
                    });
                }
                #[cfg(feature = "gpu")]
                if self.on_gpu() {
                    return super::kernel::matmul_bias(self, rhs, Some(bias));
                }
                self.matmul(rhs)?.add(bias)
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use numina::DType;

    #[test]
    fn matmul_broadcasts_batches() {
        let cpu = Device::cpu();
        let a = Tensor::from_slice(
            &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[2, 2, 2],
            &cpu,
        )
        .unwrap();
        let eye = Tensor::from_slice(&[0.0f32, 1.0, 1.0, 0.0], &[2, 2], &cpu).unwrap();
        let out = a.matmul(&eye).unwrap();
        assert_eq!(out.dims(), [2, 2, 2]);
        assert_eq!(
            out.to_vec::<f32>().unwrap(),
            [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0]
        );
        let b = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 2.0], &[1, 2, 2], &cpu).unwrap();
        let out = a.matmul(&b).unwrap();
        assert_eq!(
            out.to_vec::<f32>().unwrap(),
            [1.0, 4.0, 3.0, 8.0, 5.0, 12.0, 7.0, 16.0]
        );
        let direct = cpu::matmul(&a, &b).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(out.to_vec::<f32>().unwrap(), direct);
        assert!(
            a.matmul(&Tensor::zeros(&[3, 2], DType::F32, &cpu).unwrap())
                .is_err()
        );
    }
}
