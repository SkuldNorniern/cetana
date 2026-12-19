use super::error::NnResult;
use super::module::Module;
use crate::autodiff::Var;
use crate::device::Device;
use crate::tensor::Pool2dSpec;

/// Maximum over sliding windows of `[n, c, h, w]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxPool2d {
    spec: Pool2dSpec,
}

impl MaxPool2d {
    pub fn new(spec: Pool2dSpec) -> MaxPool2d {
        MaxPool2d { spec }
    }
}

/// Mean over sliding windows of `[n, c, h, w]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvgPool2d {
    spec: Pool2dSpec,
}

impl AvgPool2d {
    pub fn new(spec: Pool2dSpec) -> AvgPool2d {
        AvgPool2d { spec }
    }
}

/// Mean over a fixed grid of regions, giving `[n, c, out[0], out[1]]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptiveAvgPool2d {
    out: [usize; 2],
}

impl AdaptiveAvgPool2d {
    pub fn new(out: [usize; 2]) -> AdaptiveAvgPool2d {
        AdaptiveAvgPool2d { out }
    }
}

/// Collapse every axis after the first into one: `[n, ..]` to `[n, rest]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Flatten;

impl Module for MaxPool2d {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        Ok(x.max_pool2d(&self.spec)?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        Vec::new()
    }

    fn to(&mut self, _device: &Device) -> NnResult<()> {
        Ok(())
    }
}

impl Module for AvgPool2d {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        Ok(x.avg_pool2d(&self.spec)?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        Vec::new()
    }

    fn to(&mut self, _device: &Device) -> NnResult<()> {
        Ok(())
    }
}

impl Module for AdaptiveAvgPool2d {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        Ok(x.adaptive_avg_pool2d(self.out)?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        Vec::new()
    }

    fn to(&mut self, _device: &Device) -> NnResult<()> {
        Ok(())
    }
}

impl Module for Flatten {
    fn forward(&self, x: &Var) -> NnResult<Var> {
        let dims = x.dims();
        let rest = dims.iter().skip(1).product();
        Ok(x.reshape(&[dims.first().copied().unwrap_or(1), rest])?)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        Vec::new()
    }

    fn to(&mut self, _device: &Device) -> NnResult<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    #[test]
    fn layers_reshape_and_pool() {
        let cpu = Device::cpu();
        let data: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let x = Var::new(Tensor::from_vec(data, &[1, 2, 4, 4], &cpu).unwrap());
        let max = MaxPool2d::new(Pool2dSpec::new(2)).forward(&x).unwrap();
        assert_eq!(max.dims(), [1, 2, 2, 2]);
        assert_eq!(max.value().to_vec::<f32>().unwrap()[0], 5.0);
        let avg = AvgPool2d::new(Pool2dSpec::new(2)).forward(&x).unwrap();
        assert_eq!(avg.value().to_vec::<f32>().unwrap()[0], 2.5);
        let global = AdaptiveAvgPool2d::new([1, 1]).forward(&x).unwrap();
        assert_eq!(global.value().to_vec::<f32>().unwrap(), [7.5, 23.5]);
        assert_eq!(Flatten.forward(&max).unwrap().dims(), [1, 8]);
    }
}
