use numina::{NuminaError, Shape};

use super::dense::Tensor;
use super::error::TensorResult;

impl Tensor {
    /// View with another shape; copies only when the strides cannot express it.
    pub fn reshape(&self, shape: &[usize]) -> TensorResult<Tensor> {
        let shape = Shape::try_from(shape)?;
        match self.layout.reshape(shape.clone()) {
            Ok(layout) => Ok(self.view_of(layout)),
            Err(NuminaError::NotContiguous) => self.contiguous()?.reshape(shape.dims()),
            Err(error) => Err(error.into()),
        }
    }

    /// View with dimensions reordered.
    pub fn permute(&self, perm: &[usize]) -> TensorResult<Tensor> {
        Ok(self.view_of(self.layout.permute(perm)?))
    }

    /// View with two dimensions swapped.
    pub fn transpose(&self, a: usize, b: usize) -> TensorResult<Tensor> {
        Ok(self.view_of(self.layout.transpose(a, b)?))
    }

    /// View of `start..end` with `step` along `axis`.
    pub fn slice(
        &self,
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> TensorResult<Tensor> {
        Ok(self.view_of(self.layout.slice(axis, start, end, step)?))
    }

    /// View of `len` elements from `start` along `axis`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> TensorResult<Tensor> {
        let end = start.saturating_add(len);
        self.slice(axis, start, end, 1)
    }

    /// View broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> TensorResult<Tensor> {
        let shape = Shape::try_from(shape)?;
        Ok(self.view_of(self.layout.broadcast_to(&shape)?))
    }

    /// View with an extent-1 dimension inserted at `axis`.
    pub fn unsqueeze(&self, axis: usize) -> TensorResult<Tensor> {
        Ok(self.view_of(self.layout.unsqueeze(axis)?))
    }

    /// View without the extent-1 dimension at `axis`.
    pub fn squeeze(&self, axis: usize) -> TensorResult<Tensor> {
        Ok(self.view_of(self.layout.squeeze(axis)?))
    }

    /// This tensor when row-major without gaps, otherwise a row-major copy.
    pub fn contiguous(&self) -> TensorResult<Tensor> {
        if self.is_contiguous() && self.numel() != 0 {
            return Ok(self.clone());
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::kernel::contiguous(self);
        }
        Ok(Tensor::from_array(self.to_host_array()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    fn iota(dims: &[usize]) -> Tensor {
        let n: usize = dims.iter().product();
        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        Tensor::from_vec(data, dims, &Device::cpu()).unwrap()
    }

    #[test]
    fn views_share_storage_until_copy_is_needed() {
        let t = iota(&[2, 3]);
        let p = t.transpose(0, 1).unwrap();
        assert!(p.shares_storage(&t) && !p.is_contiguous());
        assert_eq!(p.to_vec::<f32>().unwrap(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        let n = t.narrow(1, 1, 2).unwrap();
        assert!(n.shares_storage(&t));
        assert_eq!(n.to_vec::<f32>().unwrap(), [1.0, 2.0, 4.0, 5.0]);
        let r = t.reshape(&[3, 2]).unwrap();
        assert!(r.shares_storage(&t));
        let r = p.reshape(&[6]).unwrap();
        assert!(!r.shares_storage(&t) && r.is_contiguous());
        assert_eq!(r.to_vec::<f32>().unwrap(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        let b = iota(&[3])
            .unsqueeze(0)
            .unwrap()
            .broadcast_to(&[2, 3])
            .unwrap();
        assert_eq!(b.to_vec::<f32>().unwrap(), [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]);
        assert_eq!(b.unsqueeze(2).unwrap().squeeze(2).unwrap().dims(), [2, 3]);
        assert!(t.reshape(&[4]).is_err());
        let c = p.contiguous().unwrap();
        assert!(c.is_contiguous() && c.layout().offset() == 0);
    }
}
