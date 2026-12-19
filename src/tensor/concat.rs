use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::trace::{Op, record};

impl Tensor {
    /// Join `parts` along dimension 0. They must share dtype, device and trailing dimensions.
    pub fn cat0(parts: &[Tensor]) -> TensorResult<Tensor> {
        record(
            || Op::Cat0,
            &parts.iter().collect::<Vec<&Tensor>>(),
            || Self::cat0_run(parts),
        )
    }

    fn cat0_run(parts: &[Tensor]) -> TensorResult<Tensor> {
        let first = parts.first().ok_or(TensorError::EmptyConcat)?;
        let mut dims = first.dims().to_vec();
        if dims.is_empty() {
            return Err(TensorError::ConcatShape {
                first: dims,
                other: Vec::new(),
            });
        }
        let mut rows = 0;
        for part in parts {
            first.same_device(part)?;
            first.same_dtype("cat0", part)?;
            if part.rank() != first.rank() || part.dims()[1..] != first.dims()[1..] {
                return Err(TensorError::ConcatShape {
                    first: first.dims().to_vec(),
                    other: part.dims().to_vec(),
                });
            }
            rows += part.dims()[0];
        }
        dims[0] = rows;
        #[cfg(feature = "gpu")]
        if first.on_gpu() {
            return super::kernel::cat0(parts, &dims);
        }
        let width = first.dtype().byte_len(1)?;
        let total: usize = dims.iter().product();
        let mut bytes = vec![0u8; total * width];
        let mut at = 0;
        for part in parts {
            let end = at + part.numel() * width;
            part.read_into(&mut bytes[at..end])?;
            at = end;
        }
        Tensor::from_bytes(first.dtype(), &dims, &bytes, &first.device())
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;

    fn rows(values: &[f32], cols: usize, device: &Device) -> Tensor {
        Tensor::from_slice(values, &[values.len() / cols, cols], device).unwrap()
    }

    fn check(device: &Device) {
        let a = rows(&[1.0, 2.0, 3.0, 4.0], 2, device);
        let b = rows(&[5.0, 6.0], 2, device);
        let empty = Tensor::zeros(&[0, 2], DType::F32, device).unwrap();
        let joined = Tensor::cat0(&[a.clone(), empty, b.clone()]).unwrap();
        assert_eq!(joined.dims(), [3, 2]);
        assert_eq!(
            joined.to_vec::<f32>().unwrap(),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        let view = a.narrow(0, 1, 1).unwrap();
        let tail = Tensor::cat0(&[b.clone(), view]).unwrap();
        assert_eq!(tail.to_vec::<f32>().unwrap(), [5.0, 6.0, 3.0, 4.0]);
        let wide = rows(&[1.0, 2.0, 3.0], 3, device);
        assert!(matches!(
            Tensor::cat0(&[a, wide]),
            Err(TensorError::ConcatShape { .. })
        ));
        assert!(matches!(Tensor::cat0(&[]), Err(TensorError::EmptyConcat)));
    }

    #[test]
    fn cat0_joins_rows_on_cpu() {
        check(&Device::cpu());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn cat0_joins_rows_on_gpu() {
        use crate::device::devices;
        let Some(info) = devices().into_iter().next() else {
            println!("skipping: no adapter");
            return;
        };
        if let Ok(gpu) = Device::gpu(info.ordinal) {
            check(&gpu);
        }
    }
}
