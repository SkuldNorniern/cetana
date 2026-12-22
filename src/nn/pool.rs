use super::error::NnResult;
use super::module::Module;
use crate::tensor::{Pool2dSpec, Tensor};
use crate::tree::{Tree, TreeResult};

/// Maximum over sliding windows of `[n, c, h, w]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxPool2d {
    pub spec: Pool2dSpec,
}

impl MaxPool2d {
    pub fn new(spec: Pool2dSpec) -> MaxPool2d {
        MaxPool2d { spec }
    }
}

/// Mean over sliding windows of `[n, c, h, w]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvgPool2d {
    pub spec: Pool2dSpec,
}

impl AvgPool2d {
    pub fn new(spec: Pool2dSpec) -> AvgPool2d {
        AvgPool2d { spec }
    }
}

/// Mean over a fixed grid of regions, giving `[n, c, out[0], out[1]]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptiveAvgPool2d {
    pub out: [usize; 2],
}

impl AdaptiveAvgPool2d {
    pub fn new(out: [usize; 2]) -> AdaptiveAvgPool2d {
        AdaptiveAvgPool2d { out }
    }
}

/// Collapse every axis after the first into one: `[n, ..]` to `[n, rest]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Flatten;

impl Tree for MaxPool2d {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<MaxPool2d> {
        Ok(*self)
    }

    fn names(&self, _: &str, _: &mut Vec<String>) {}
}

impl Tree for AvgPool2d {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<AvgPool2d> {
        Ok(*self)
    }

    fn names(&self, _: &str, _: &mut Vec<String>) {}
}

impl Tree for AdaptiveAvgPool2d {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<AdaptiveAvgPool2d> {
        Ok(*self)
    }

    fn names(&self, _: &str, _: &mut Vec<String>) {}
}

impl Tree for Flatten {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Flatten> {
        Ok(Flatten)
    }

    fn names(&self, _: &str, _: &mut Vec<String>) {}
}

impl Module for MaxPool2d {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        Ok(x.max_pool2d(&self.spec)?.0)
    }
}

impl Module for AvgPool2d {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        Ok(x.avg_pool2d(&self.spec)?)
    }
}

impl Module for AdaptiveAvgPool2d {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        Ok(x.adaptive_avg_pool2d(self.out)?)
    }
}

impl Module for Flatten {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        let dims = x.dims();
        let rest = dims.iter().skip(1).product();
        Ok(x.reshape(&[dims.first().copied().unwrap_or(1), rest])?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    #[test]
    fn layers_reshape_and_pool() {
        let cpu = Device::cpu();
        let data: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let x = Tensor::from_vec(data, &[1, 2, 4, 4], &cpu).unwrap();
        let max = MaxPool2d::new(Pool2dSpec::new(2)).forward(&x).unwrap();
        assert_eq!(max.dims(), [1, 2, 2, 2]);
        assert_eq!(max.to_vec::<f32>().unwrap()[0], 5.0);
        let avg = AvgPool2d::new(Pool2dSpec::new(2)).forward(&x).unwrap();
        assert_eq!(avg.to_vec::<f32>().unwrap()[0], 2.5);
        let global = AdaptiveAvgPool2d::new([1, 1]).forward(&x).unwrap();
        assert_eq!(global.to_vec::<f32>().unwrap(), [7.5, 23.5]);
        assert_eq!(Flatten.forward(&max).unwrap().dims(), [1, 8]);
    }
}
