use std::f64::consts::PI;
use std::hash::{Hash, Hasher};
use std::mem::discriminant;

use numina::DType;

use super::error::{NnError, NnResult};
use super::functional;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::tree::{Mapper, Tree, TreeResult};

/// How rotary frequencies are stretched for contexts longer than the model was trained on.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum RopeScaling {
    /// Frequencies as trained.
    Unscaled,
    /// Every frequency divided by `factor`, as positions divided by it.
    Linear { factor: f64 },
    /// Llama 3: low frequencies divided by `factor`, high ones kept, the band between
    /// blended.
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_position: usize,
    },
}

impl RopeScaling {
    fn apply(self, inv_freq: f64) -> f64 {
        match self {
            RopeScaling::Unscaled => inv_freq,
            RopeScaling::Linear { factor } => inv_freq / factor,
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position,
            } => {
                let old = original_max_position as f64;
                let wavelen = 2.0 * PI / inv_freq;
                if wavelen > old / low_freq_factor {
                    inv_freq / factor
                } else if wavelen < old / high_freq_factor {
                    inv_freq
                } else {
                    let smooth =
                        (old / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
                    (1.0 - smooth) * inv_freq / factor + smooth * inv_freq
                }
            }
        }
    }
}

/// Rotary position embedding in the half-split layout of Llama: feature `i` of the first
/// half of each head pairs with feature `i` of the second half and the pair turns by
/// `position * theta^(-2i / head_dim)`. The tables are constants, not leaves of the tree.
#[derive(Debug, Clone)]
pub struct Rope {
    /// Cosines `[max_seq, head_dim]` in the model dtype.
    cos: Tensor,
    /// Sines `[max_seq, head_dim]` in the model dtype.
    sin: Tensor,
    /// Frequencies `[1, 1, head_dim]` in `f32`.
    freqs: Tensor,
    theta: f64,
    scaling: RopeScaling,
}

/// Cosines and sines of one batch of positions, `[batch, time, head_dim]`, shared by every
/// layer of one forward pass.
#[derive(Debug, Clone)]
pub struct RopeAngles {
    pub cos: Tensor,
    pub sin: Tensor,
}

/// Options of a [`Rope`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeConfig {
    /// Base of the frequencies.
    pub theta: f64,
    pub scaling: RopeScaling,
}

impl Default for RopeConfig {
    fn default() -> Self {
        RopeConfig {
            theta: 10_000.0,
            scaling: RopeScaling::Unscaled,
        }
    }
}

impl Rope {
    /// Tables for positions below `max_seq` of heads `head_dim` wide, in `dtype`.
    pub fn new(
        head_dim: usize,
        max_seq: usize,
        config: RopeConfig,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Rope> {
        let RopeConfig { theta, scaling } = config;
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(NnError::OddRotaryDim { dim: head_dim });
        }
        let half = head_dim / 2;
        let freqs: Vec<f64> = (0..half)
            .map(|i| scaling.apply(theta.powf(-((2 * i) as f64) / head_dim as f64)))
            .collect();
        let mut cos = Vec::with_capacity(max_seq * head_dim);
        let mut sin = Vec::with_capacity(max_seq * head_dim);
        for pos in 0..max_seq {
            for _ in 0..2 {
                for f in &freqs {
                    let angle = (pos as f64 * f) as f32;
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
            }
        }
        let table = |data: Vec<f32>| -> NnResult<Tensor> {
            let host = Tensor::from_vec(data, &[max_seq, head_dim], &Device::cpu())?;
            Ok(host.to_dtype(dtype)?.to(device)?)
        };
        let both: Vec<f32> = freqs.iter().chain(&freqs).map(|&f| f as f32).collect();
        Ok(Rope {
            cos: table(cos)?,
            sin: table(sin)?,
            freqs: Tensor::from_vec(both, &[1, 1, head_dim], &Device::cpu())?.to(device)?,
            theta,
            scaling,
        })
    }

    /// Angles of the `I32` positions `[batch, time]`.
    pub fn angles(&self, positions: &Tensor) -> NnResult<RopeAngles> {
        Ok(RopeAngles {
            cos: functional::embedding(&self.cos, positions)?,
            sin: functional::embedding(&self.sin, positions)?,
        })
    }

    /// Angles of the `F32` positions `[batch, time]`, computed as `f32` products rather than
    /// read from the tables, so the positions may live on the device.
    pub fn angles_at(&self, positions: &Tensor) -> NnResult<RopeAngles> {
        let angle = positions.unsqueeze(2)?.mul(&self.freqs)?;
        let dtype = self.cos.dtype();
        Ok(RopeAngles {
            cos: angle.cos()?.to_dtype(dtype)?,
            sin: angle.sin()?.to_dtype(dtype)?,
        })
    }

    /// Rotate `x`, `[batch, time, heads, head_dim]`, by `angles`. On a device this is one
    /// fused kernel.
    pub fn rotate(&self, x: &Tensor, angles: &RopeAngles) -> NnResult<Tensor> {
        if x.device() != Device::cpu() {
            return Ok(x.rope(&angles.cos, &angles.sin)?);
        }
        let dims = x.dims();
        let head_dim = self.cos.dims().get(1).copied().unwrap_or(0);
        if dims.len() != 4 || dims[3] != head_dim {
            return Err(NnError::InvalidInput {
                module: "Rope",
                dims: dims.to_vec(),
            });
        }
        let half = head_dim / 2;
        let (lo, hi) = (x.narrow(0, half, 3)?, x.narrow(half, half, 3)?);
        let turned = Tensor::cat(&[hi.neg()?, lo], 3)?;
        let (cos, sin) = (angles.cos.unsqueeze(2)?, angles.sin.unsqueeze(2)?);
        Ok(x.mul(&cos)?.add(&turned.mul(&sin)?)?)
    }
}

impl Tree for Rope {
    fn fields(&self, _: &mut Mapper<'_>) -> TreeResult<Rope> {
        Ok(self.clone())
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.theta.to_bits().hash(&mut state);
        discriminant(&self.scaling).hash(&mut state);
        match self.scaling {
            RopeScaling::Unscaled => {}
            RopeScaling::Linear { factor } => factor.to_bits().hash(&mut state),
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position,
            } => {
                for value in [factor, low_freq_factor, high_freq_factor] {
                    value.to_bits().hash(&mut state);
                }
                original_max_position.hash(&mut state);
            }
        }
        self.cos.dims().hash(&mut state);
        self.cos.dtype().hash(&mut state);
        self.cos.device().location().hash(&mut state);
    }
}

impl Tree for RopeAngles {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<RopeAngles> {
        Ok(RopeAngles {
            cos: m.field("cos", &self.cos)?,
            sin: m.field("sin", &self.sin)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::hash::DefaultHasher;

    use super::*;
    use crate::nn::gpu_device;

    #[test]
    fn fused_device_rotation_matches_the_host() {
        let Some(gpu) = gpu_device() else { return };
        let cpu = Device::cpu();
        let dims = [2, 5, 3, 16];
        let data: Vec<f32> = (0..2 * 5 * 3 * 16)
            .map(|i| (i as f32 * 0.29).cos())
            .collect();
        let pos: Vec<i32> = (0..10).map(|i| (i * 7) % 23).collect();
        let run = |device: &Device| {
            let rope = Rope::new(
                16,
                24,
                RopeConfig {
                    theta: 100.0,
                    ..RopeConfig::default()
                },
                DType::F32,
                device,
            )
            .unwrap();
            let x = Tensor::from_vec(data.clone(), &dims, device).unwrap();
            let positions = Tensor::from_slice(&pos, &[2, 5], device).unwrap();
            let y = rope.rotate(&x, &rope.angles(&positions).unwrap()).unwrap();
            y.to(&Device::cpu()).unwrap().to_vec::<f32>().unwrap()
        };
        let (want, got) = (run(&cpu), run(&gpu));
        assert!(want.iter().zip(&got).all(|(w, g)| (w - g).abs() < 1e-5));
    }

    #[test]
    fn jit_key_follows_table_values_not_storage() {
        let key = |theta: f64, scaling: RopeScaling| {
            let rope = Rope::new(
                8,
                16,
                RopeConfig { theta, scaling },
                DType::F32,
                &Device::cpu(),
            )
            .unwrap();
            let mut state = DefaultHasher::new();
            rope.statics(&mut state);
            (state.finish(), rope)
        };
        let (first, _kept) = key(100.0, RopeScaling::Unscaled);
        assert_eq!(first, key(100.0, RopeScaling::Unscaled).0);
        assert_ne!(first, key(200.0, RopeScaling::Unscaled).0);
        assert_ne!(first, key(100.0, RopeScaling::Linear { factor: 2.0 }).0);
    }

    #[test]
    fn rotation_matches_complex_multiplication() {
        let cpu = Device::cpu();
        let (dim, theta) = (8, RopeConfig::default().theta);
        let rope = Rope::new(dim, 16, RopeConfig::default(), DType::F32, &cpu).unwrap();
        let data: Vec<f32> = (0..2 * dim).map(|i| (i as f32 * 0.37).sin()).collect();
        let x = Tensor::from_vec(data.clone(), &[1, 2, 1, dim], &cpu).unwrap();
        let positions = Tensor::from_slice(&[3i32, 11], &[1, 2], &cpu).unwrap();
        let got = rope.rotate(&x, &rope.angles(&positions).unwrap()).unwrap();
        let got = got.to_vec::<f32>().unwrap();
        for (t, pos) in [3.0f64, 11.0].iter().enumerate() {
            for i in 0..dim / 2 {
                let angle = pos * theta.powf(-((2 * i) as f64) / dim as f64);
                let (re, im) = (data[t * dim + i] as f64, data[t * dim + i + dim / 2] as f64);
                let want_re = re * angle.cos() - im * angle.sin();
                let want_im = re * angle.sin() + im * angle.cos();
                assert!((got[t * dim + i] as f64 - want_re).abs() < 1e-5);
                assert!((got[t * dim + i + dim / 2] as f64 - want_im).abs() < 1e-5);
            }
        }
    }
}
