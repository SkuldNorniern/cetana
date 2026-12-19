use aporia::backend::Xoshiro256StarStar;
use aporia::{RandomBackend, Rng};
use numina::{Array, DType, Element, Shape};
use std::f64::consts::TAU;

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::device::Device;

impl Tensor {
    /// Copy `data` into a tensor of `shape` on `device`.
    pub fn from_slice<T: Element>(
        data: &[T],
        shape: &[usize],
        device: &Device,
    ) -> TensorResult<Tensor> {
        let array = Array::from_slice(Shape::try_from(shape)?, data)?;
        Tensor::from_array(array).to(device)
    }

    /// Move `data` into a tensor of `shape` on `device`.
    pub fn from_vec<T: Element>(
        data: Vec<T>,
        shape: &[usize],
        device: &Device,
    ) -> TensorResult<Tensor> {
        let array = Array::from_vec(Shape::try_from(shape)?, data)?;
        Tensor::from_array(array).to(device)
    }

    /// Zero-filled tensor.
    pub fn zeros(shape: &[usize], dtype: DType, device: &Device) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if matches!(device, Device::Gpu(_)) {
            return Tensor::full(shape, 0.0, dtype, device);
        }
        let array = Array::zeros(dtype, Shape::try_from(shape)?)?;
        Tensor::from_array(array).to(device)
    }

    /// Tensor of ones.
    pub fn ones(shape: &[usize], dtype: DType, device: &Device) -> TensorResult<Tensor> {
        Tensor::full(shape, 1.0, dtype, device)
    }

    /// Tensor filled with `value`, converted to `dtype`.
    pub fn full(
        shape: &[usize],
        value: f64,
        dtype: DType,
        device: &Device,
    ) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if let Device::Gpu(gpu) = device {
            Shape::try_from(shape)?;
            if let Some(filled) = super::kernel::full(gpu, shape, value, dtype)? {
                return Ok(filled);
            }
        }
        let shape = Shape::try_from(shape)?;
        let data = vec![value; shape.numel()];
        let array = Array::from_vec(shape, data)?.to_dtype(dtype)?;
        Tensor::from_array(array).to(device)
    }

    /// Values `start, start + step, ...` below `end` as a rank-1 tensor.
    pub fn arange(
        start: f64,
        end: f64,
        step: f64,
        dtype: DType,
        device: &Device,
    ) -> TensorResult<Tensor> {
        let count = ((end - start) / step).ceil();
        if !(step != 0.0 && count.is_finite() && count >= 0.0) {
            return Err(TensorError::InvalidRange { start, end, step });
        }
        let data: Vec<f64> = (0..count as usize)
            .map(|i| start + step * i as f64)
            .collect();
        let shape = Shape::try_from([data.len()])?;
        let array = Array::from_vec(shape, data)?.to_dtype(dtype)?;
        Tensor::from_array(array).to(device)
    }

    /// Uniform samples in `[0, 1)` from a generator seeded with `seed`.
    pub fn rand_uniform(
        shape: &[usize],
        dtype: DType,
        seed: u64,
        device: &Device,
    ) -> TensorResult<Tensor> {
        let mut rng = Rng::new(Xoshiro256StarStar::new(seed));
        Tensor::rand_uniform_with(shape, dtype, &mut rng, device)
    }

    /// Uniform samples in `[0, 1)` drawn from `rng`.
    pub fn rand_uniform_with<B: RandomBackend>(
        shape: &[usize],
        dtype: DType,
        rng: &mut Rng<B>,
        device: &Device,
    ) -> TensorResult<Tensor> {
        let shape = Shape::try_from(shape)?;
        let data: Vec<f64> = (0..shape.numel()).map(|_| rng.next_f64()).collect();
        let array = Array::from_vec(shape, data)?.to_dtype(dtype)?;
        Tensor::from_array(array).to(device)
    }

    /// Standard normal samples from a generator seeded with `seed`.
    pub fn randn(
        shape: &[usize],
        dtype: DType,
        seed: u64,
        device: &Device,
    ) -> TensorResult<Tensor> {
        let mut rng = Rng::new(Xoshiro256StarStar::new(seed));
        Tensor::randn_with(shape, dtype, &mut rng, device)
    }

    /// Standard normal samples drawn from `rng` with the Box-Muller transform.
    pub fn randn_with<B: RandomBackend>(
        shape: &[usize],
        dtype: DType,
        rng: &mut Rng<B>,
        device: &Device,
    ) -> TensorResult<Tensor> {
        let shape = Shape::try_from(shape)?;
        let numel = shape.numel();
        let mut data = Vec::with_capacity(numel + 1);
        while data.len() < numel {
            let radius = (-2.0 * (1.0 - rng.next_f64()).ln()).sqrt();
            let angle = TAU * rng.next_f64();
            data.push(radius * angle.cos());
            data.push(radius * angle.sin());
        }
        data.truncate(numel);
        let array = Array::from_vec(shape, data)?.to_dtype(dtype)?;
        Tensor::from_array(array).to(device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creation_values_and_errors() {
        let cpu = Device::cpu();
        let t = Tensor::arange(1.0, 2.0, 0.25, DType::F32, &cpu).unwrap();
        assert_eq!(t.to_vec::<f32>().unwrap(), [1.0, 1.25, 1.5, 1.75]);
        let t = Tensor::arange(0.0, 5.0, 2.0, DType::I32, &cpu).unwrap();
        assert_eq!(t.to_vec::<i32>().unwrap(), [0, 2, 4]);
        let t = Tensor::full(&[2, 2], 3.5, DType::F32, &cpu).unwrap();
        assert_eq!(t.to_vec::<f32>().unwrap(), [3.5; 4]);
        let t = Tensor::zeros(&[3], DType::U8, &cpu).unwrap();
        assert_eq!(t.to_vec::<u8>().unwrap(), [0, 0, 0]);
        assert!(matches!(
            Tensor::arange(0.0, 1.0, 0.0, DType::F32, &cpu),
            Err(TensorError::InvalidRange { .. })
        ));
        assert!(Tensor::from_slice(&[1.0f32, 2.0], &[3], &cpu).is_err());
    }

    #[test]
    fn random_is_seeded_and_bounded() {
        let cpu = Device::cpu();
        let a = Tensor::rand_uniform(&[64], DType::F32, 7, &cpu).unwrap();
        let b = Tensor::rand_uniform(&[64], DType::F32, 7, &cpu).unwrap();
        let c = Tensor::rand_uniform(&[64], DType::F32, 8, &cpu).unwrap();
        let (a, b, c) = (
            a.to_vec::<f32>().unwrap(),
            b.to_vec::<f32>().unwrap(),
            c.to_vec::<f32>().unwrap(),
        );
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.iter().all(|v| (0.0..1.0).contains(v)));
        let n = Tensor::randn(&[4001], DType::F32, 1, &cpu).unwrap();
        let n = n.to_vec::<f32>().unwrap();
        let mean = n.iter().sum::<f32>() / n.len() as f32;
        let var = n.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n.len() as f32;
        assert!(mean.abs() < 0.1 && (var - 1.0).abs() < 0.15);
    }
}
