use numina::cpu;

use super::dense::Tensor;
use super::error::TensorResult;
#[cfg(feature = "gpu")]
use crate::kernels::ReduceKind;
use crate::trace::{Op, ReduceOp, record};

impl Tensor {
    /// Sum of every element as a rank-0 value.
    pub fn sum_all(&self) -> TensorResult<Tensor> {
        let axes: Vec<usize> = (0..self.rank()).collect();
        self.sum(&axes, false)
    }

    /// Mean of every element as a rank-0 value.
    pub fn mean_all(&self) -> TensorResult<Tensor> {
        let axes: Vec<usize> = (0..self.rank()).collect();
        self.mean(&axes, false)
    }

    /// Sum over `axes`.
    pub fn sum(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        record(
            || Op::Reduce {
                kind: ReduceOp::Sum,
                axes: axes.to_vec(),
                keepdim,
            },
            &[self],
            || self.sum_run(axes, keepdim),
        )
    }

    fn sum_run(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::reduce(ReduceKind::Sum, self, axes, keepdim);
        }
        Ok(Tensor::from_array(cpu::sum(self, axes, keepdim)?))
    }

    /// Mean over `axes`.
    pub fn mean(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        record(
            || Op::Reduce {
                kind: ReduceOp::Mean,
                axes: axes.to_vec(),
                keepdim,
            },
            &[self],
            || self.mean_run(axes, keepdim),
        )
    }

    fn mean_run(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::reduce(ReduceKind::Mean, self, axes, keepdim);
        }
        Ok(Tensor::from_array(cpu::mean(self, axes, keepdim)?))
    }

    /// Maximum over `axes`.
    pub fn max(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        record(
            || Op::Reduce {
                kind: ReduceOp::Max,
                axes: axes.to_vec(),
                keepdim,
            },
            &[self],
            || self.max_run(axes, keepdim),
        )
    }

    fn max_run(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::reduce(ReduceKind::Max, self, axes, keepdim);
        }
        Ok(Tensor::from_array(cpu::max(self, axes, keepdim)?))
    }

    /// Minimum over `axes`.
    pub fn min(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        record(
            || Op::Reduce {
                kind: ReduceOp::Min,
                axes: axes.to_vec(),
                keepdim,
            },
            &[self],
            || self.min_run(axes, keepdim),
        )
    }

    fn min_run(&self, axes: &[usize], keepdim: bool) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::reduce(ReduceKind::Min, self, axes, keepdim);
        }
        Ok(Tensor::from_array(cpu::min(self, axes, keepdim)?))
    }

    /// Index of the maximum along `axis`.
    pub fn argmax(&self, axis: usize, keepdim: bool) -> TensorResult<Tensor> {
        record(
            || Op::ArgReduce {
                max: true,
                axis,
                keepdim,
            },
            &[self],
            || self.argmax_run(axis, keepdim),
        )
    }

    fn argmax_run(&self, axis: usize, keepdim: bool) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::arg_reduce(true, self, axis, keepdim);
        }
        Ok(Tensor::from_array(cpu::argmax(self, axis, keepdim)?))
    }

    /// Index of the minimum along `axis`.
    pub fn argmin(&self, axis: usize, keepdim: bool) -> TensorResult<Tensor> {
        record(
            || Op::ArgReduce {
                max: false,
                axis,
                keepdim,
            },
            &[self],
            || self.argmin_run(axis, keepdim),
        )
    }

    fn argmin_run(&self, axis: usize, keepdim: bool) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::arg_reduce(false, self, axis, keepdim);
        }
        Ok(Tensor::from_array(cpu::argmin(self, axis, keepdim)?))
    }

    /// Softmax along `axis`.
    pub fn softmax(&self, axis: usize) -> TensorResult<Tensor> {
        record(
            || Op::Softmax { axis, log: false },
            &[self],
            || self.softmax_run(axis),
        )
    }

    fn softmax_run(&self, axis: usize) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::softmax(self, axis, false);
        }
        Ok(Tensor::from_array(cpu::softmax(self, axis)?))
    }

    /// Log-softmax along `axis`.
    pub fn log_softmax(&self, axis: usize) -> TensorResult<Tensor> {
        record(
            || Op::Softmax { axis, log: true },
            &[self],
            || self.log_softmax_run(axis),
        )
    }

    fn log_softmax_run(&self, axis: usize) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::softmax(self, axis, true);
        }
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
