use numina::cpu;

use super::dense::Tensor;
use super::error::TensorResult;

impl Tensor {
    fn reject_on_gpu(&self, op: &'static str) -> TensorResult<()> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return Err(super::kernel::unsupported(op, self.dtype));
        }
        let _ = op;
        Ok(())
    }

    /// Sum over `axes`.
    pub fn sum(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        self.reject_on_gpu("sum")?;
        Ok(Tensor::from_array(cpu::sum(self, axes, keepdim)?))
    }

    /// Mean over `axes`.
    pub fn mean(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        self.reject_on_gpu("mean")?;
        Ok(Tensor::from_array(cpu::mean(self, axes, keepdim)?))
    }

    /// Maximum over `axes`.
    pub fn max(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        self.reject_on_gpu("max")?;
        Ok(Tensor::from_array(cpu::max(self, axes, keepdim)?))
    }

    /// Minimum over `axes`.
    pub fn min(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        self.reject_on_gpu("min")?;
        Ok(Tensor::from_array(cpu::min(self, axes, keepdim)?))
    }

    /// Index of the maximum along `axis`.
    pub fn argmax(&self, axis: usize, keepdim: bool) -> TensorResult<Tensor> {
        self.reject_on_gpu("argmax")?;
        Ok(Tensor::from_array(cpu::argmax(self, axis, keepdim)?))
    }

    /// Index of the minimum along `axis`.
    pub fn argmin(&self, axis: usize, keepdim: bool) -> TensorResult<Tensor> {
        self.reject_on_gpu("argmin")?;
        Ok(Tensor::from_array(cpu::argmin(self, axis, keepdim)?))
    }

    /// Softmax along `axis`.
    pub fn softmax(&self, axis: usize) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::kernel::softmax(self, axis);
        }
        Ok(Tensor::from_array(cpu::softmax(self, axis)?))
    }

    /// Log-softmax along `axis`.
    pub fn log_softmax(&self, axis: usize) -> TensorResult<Tensor> {
        self.reject_on_gpu("log_softmax")?;
        Ok(Tensor::from_array(cpu::log_softmax(self, axis)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    #[test]
    fn reductions_and_softmax() {
        let a = Tensor::from_slice(&[1.0f32, 5.0, 3.0, 4.0, 2.0, 6.0], &[2, 3], &Device::cpu())
            .unwrap();
        assert_eq!(
            a.sum(&[1], false).unwrap().to_vec::<f32>().unwrap(),
            [9.0, 12.0]
        );
        let kept = a.sum(&[0], true).unwrap();
        assert_eq!(kept.dims(), [1, 3]);
        assert_eq!(kept.to_vec::<f32>().unwrap(), [5.0, 7.0, 9.0]);
        assert_eq!(a.sum(&[0, 1], false).unwrap().item::<f32>().unwrap(), 21.0);
        assert_eq!(
            a.mean(&[1], false).unwrap().to_vec::<f32>().unwrap(),
            [3.0, 4.0]
        );
        assert_eq!(
            a.max(&[1], false).unwrap().to_vec::<f32>().unwrap(),
            [5.0, 6.0]
        );
        assert_eq!(
            a.min(&[0], false).unwrap().to_vec::<f32>().unwrap(),
            [1.0, 2.0, 3.0]
        );
        let idx = a.argmax(1, true).unwrap();
        assert_eq!(idx.dims(), [2, 1]);
        let soft = a.softmax(1).unwrap().to_vec::<f32>().unwrap();
        assert!((soft[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let log = a
            .log_softmax(1)
            .unwrap()
            .exp()
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        for (x, y) in soft.iter().zip(&log) {
            assert!((x - y).abs() < 1e-6);
        }
    }
}
