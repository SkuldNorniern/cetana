use numina::NuminaError;

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::trace::{Op, record};

impl Tensor {
    /// Join `parts` along dimension 0. They must share dtype, device and trailing dimensions.
    pub(crate) fn cat0(parts: &[Tensor]) -> TensorResult<Tensor> {
        record(
            || Op::Cat0,
            &parts.iter().collect::<Vec<&Tensor>>(),
            || Self::cat0_run(parts),
        )
    }

    /// Join `parts` along `axis`. They must share dtype, device and every other dimension.
    pub fn cat(parts: &[Tensor], axis: usize) -> TensorResult<Tensor> {
        let first = parts.first().ok_or(TensorError::EmptyConcat)?;
        if axis >= first.rank() {
            return Err(NuminaError::AxisOutOfRange {
                axis,
                rank: first.rank(),
            }
            .into());
        }
        if axis == 0 {
            return Self::cat0(parts);
        }
        let mut dims = first.dims().to_vec();
        let mut ranges = Vec::with_capacity(parts.len());
        let mut at = 0;
        for part in parts {
            let same = part.rank() == first.rank()
                && (0..part.rank()).all(|d| d == axis || part.dims()[d] == first.dims()[d]);
            if !same {
                return Err(TensorError::ConcatShape {
                    first: first.dims().to_vec(),
                    other: part.dims().to_vec(),
                });
            }
            ranges.push((at, at + part.dims()[axis]));
            at += part.dims()[axis];
        }
        dims[axis] = at;
        Self::scatter_slices(parts, &dims, axis, &ranges)
    }

    /// Stack `parts` of equal shape along a new `axis`.
    pub fn stack(parts: &[Tensor], axis: usize) -> TensorResult<Tensor> {
        let lifted = parts
            .iter()
            .map(|part| part.unsqueeze(axis))
            .collect::<TensorResult<Vec<Tensor>>>()?;
        Self::cat(&lifted, axis)
    }

    /// Views of consecutive pieces of `sizes` along `axis`; the sizes must add up to the
    /// extent of the axis.
    pub fn split(&self, sizes: &[usize], axis: usize) -> TensorResult<Vec<Tensor>> {
        let extent = *self.dims().get(axis).ok_or(NuminaError::AxisOutOfRange {
            axis,
            rank: self.rank(),
        })?;
        if sizes.iter().sum::<usize>() != extent {
            return Err(NuminaError::ShapeMismatch {
                expected: vec![extent],
                got: sizes.to_vec(),
            }
            .into());
        }
        let mut at = 0;
        sizes
            .iter()
            .map(|&len| {
                let piece = self.narrow(at, len, axis);
                at += len;
                piece
            })
            .collect()
    }

    /// Views of `chunks` pieces along `axis`, each `ceil(extent / chunks)` long except a
    /// shorter last one; fewer pieces come back when the axis is short.
    pub fn chunk(&self, chunks: usize, axis: usize) -> TensorResult<Vec<Tensor>> {
        let extent = *self.dims().get(axis).ok_or(NuminaError::AxisOutOfRange {
            axis,
            rank: self.rank(),
        })?;
        self.split(&chunk_sizes(extent, chunks), axis)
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
            return super::gpu::cat0(parts, &dims);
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

pub(crate) fn chunk_sizes(extent: usize, chunks: usize) -> Vec<usize> {
    let size = extent.div_ceil(chunks.max(1)).max(1);
    let mut sizes = vec![size; extent / size];
    if extent % size != 0 {
        sizes.push(extent % size);
    }
    sizes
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
        let view = a.narrow(1, 1, 0).unwrap();
        let tail = Tensor::cat0(&[b.clone(), view]).unwrap();
        assert_eq!(tail.to_vec::<f32>().unwrap(), [5.0, 6.0, 3.0, 4.0]);
        let turned = a.transpose(0, 1).unwrap();
        let many: Vec<Tensor> = (0..13)
            .map(|k| match k % 3 {
                0 => a.narrow(1, 1, 0).unwrap(),
                1 => turned.clone(),
                _ => b.clone(),
            })
            .collect();
        let want: Vec<f32> = (0..13)
            .flat_map(|k| match k % 3 {
                0 => vec![3.0, 4.0],
                1 => vec![1.0, 3.0, 2.0, 4.0],
                _ => vec![5.0, 6.0],
            })
            .collect();
        assert_eq!(Tensor::cat0(&many).unwrap().to_vec::<f32>().unwrap(), want);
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
