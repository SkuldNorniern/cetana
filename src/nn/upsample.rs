use super::error::{NnError, NnResult};
use super::module::Module;
use crate::tensor::Tensor;
use crate::tree::{Tree, TreeResult};
use std::hash::{Hash, Hasher};

/// How [`Upsample`] fills new positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UpsampleMode {
    /// Repeat the nearest input element.
    Nearest,
    /// Bilinear interpolation with `align_corners = false`.
    Bilinear,
}

/// How [`Upsample`] picks the output size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UpsampleSize {
    /// Fixed output height and width.
    To([usize; 2]),
    /// Output size is the input size times these factors, rounded down.
    Scale([f64; 2]),
}

/// Resizes the spatial axes of `[n, c, h, w]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Upsample {
    pub size: UpsampleSize,
    pub mode: UpsampleMode,
}

impl Upsample {
    /// Resizer by `size` and `mode`.
    pub fn new(size: UpsampleSize, mode: UpsampleMode) -> Upsample {
        Upsample { size, mode }
    }
}

impl Tree for Upsample {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Upsample> {
        Ok(*self)
    }

    fn names(&self, _: &str, _: &mut Vec<String>) {}

    fn statics(&self, mut state: &mut dyn Hasher) {
        match self.size {
            UpsampleSize::To(size) => (false, size.map(|n| n as u64)).hash(&mut state),
            UpsampleSize::Scale(scale) => (true, scale.map(f64::to_bits)).hash(&mut state),
        }
        self.mode.hash(&mut state);
    }
}

impl Module for Upsample {
    fn forward(&self, x: &Tensor) -> NnResult<Tensor> {
        let dims = x.dims();
        if dims.len() != 4 {
            return Err(NnError::InvalidInput {
                module: "Upsample",
                dims: dims.to_vec(),
            });
        }
        let target = match self.size {
            UpsampleSize::To(size) => size,
            UpsampleSize::Scale([sh, sw]) => [
                (dims[2] as f64 * sh).floor() as usize,
                (dims[3] as f64 * sw).floor() as usize,
            ],
        };
        if target.contains(&0) {
            return Err(NnError::InvalidConfig {
                module: "Upsample",
                field: "size",
            });
        }
        Ok(match self.mode {
            UpsampleMode::Nearest => x.upsample_nearest2d(target)?,
            UpsampleMode::Bilinear => x.upsample_bilinear2d(target)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    #[test]
    fn scale_factor_sets_size_and_zero_size_is_rejected() {
        let x =
            Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 1, 2, 2], &Device::cpu()).unwrap();
        let up = Upsample::new(UpsampleSize::Scale([2.0, 2.0]), UpsampleMode::Nearest);
        let y = up.forward(&x).unwrap();
        assert_eq!(y.dims(), [1, 1, 4, 4]);
        assert_eq!(
            y.to_vec::<f32>().unwrap()[..8],
            [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0]
        );
        let bilinear = Upsample::new(UpsampleSize::To([3, 3]), UpsampleMode::Bilinear);
        assert_eq!(bilinear.forward(&x).unwrap().dims(), [1, 1, 3, 3]);
        let empty = Upsample::new(UpsampleSize::Scale([0.1, 1.0]), UpsampleMode::Nearest);
        assert!(matches!(
            empty.forward(&x),
            Err(NnError::InvalidConfig { .. })
        ));
    }
}
