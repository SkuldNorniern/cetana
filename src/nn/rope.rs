use std::f64::consts::PI;

use numina::DType;

use super::error::{NnError, NnResult};
use crate::autodiff::{Var, functional};
use crate::device::Device;
use crate::tensor::Tensor;

/// How rotary frequencies are stretched for contexts longer than the model was trained on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeScaling {
    /// Frequencies as trained.
    None,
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
            RopeScaling::None => inv_freq,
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
/// `position * theta^(-2i / head_dim)`.
#[derive(Debug)]
pub struct Rope {
    cos: Var,
    sin: Var,
    head_dim: usize,
}

/// Cosines and sines of one batch of positions, `[batch, 1, time, head_dim]`, shared by
/// every layer of one forward pass.
#[derive(Debug, Clone)]
pub struct RopeAngles {
    cos: Var,
    sin: Var,
}

impl Rope {
    /// Tables for positions below `max_seq` of heads `head_dim` wide, in `dtype`.
    pub fn new(
        head_dim: usize,
        max_seq: usize,
        theta: f64,
        scaling: RopeScaling,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Rope> {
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
        let table = |data: Vec<f32>| -> NnResult<Var> {
            let host = Tensor::from_vec(data, &[max_seq, head_dim], &Device::cpu())?;
            Ok(Var::new(host.to_dtype(dtype)?.to(device)?))
        };
        Ok(Rope {
            cos: table(cos)?,
            sin: table(sin)?,
            head_dim,
        })
    }

    /// Angles of the `I32` positions `[batch, time]`.
    pub fn angles(&self, positions: &Tensor) -> NnResult<RopeAngles> {
        let look = |table: &Var| -> NnResult<Var> {
            Ok(functional::embedding(table, positions)?.unsqueeze(1)?)
        };
        Ok(RopeAngles {
            cos: look(&self.cos)?,
            sin: look(&self.sin)?,
        })
    }

    /// Rotate `x`, `[batch, heads, time, head_dim]`, by `angles`.
    pub fn rotate(&self, x: &Var, angles: &RopeAngles) -> NnResult<Var> {
        let half = self.head_dim / 2;
        let last = x.dims().len() - 1;
        let (lo, hi) = (x.narrow(last, 0, half)?, x.narrow(last, half, half)?);
        let turned = Var::cat(&[hi.neg()?, lo], last)?;
        Ok(x.mul(&angles.cos)?.add(&turned.mul(&angles.sin)?)?)
    }

    /// Move the tables to `device`.
    pub fn to(&mut self, device: &Device) -> NnResult<()> {
        self.cos = Var::new(self.cos.value().to(device)?);
        self.sin = Var::new(self.sin.value().to(device)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_matches_complex_multiplication() {
        let cpu = Device::cpu();
        let (dim, theta) = (8, 10_000.0);
        let rope = Rope::new(dim, 16, theta, RopeScaling::None, DType::F32, &cpu).unwrap();
        let data: Vec<f32> = (0..2 * dim).map(|i| (i as f32 * 0.37).sin()).collect();
        let x = Var::new(Tensor::from_vec(data.clone(), &[1, 1, 2, dim], &cpu).unwrap());
        let positions = Tensor::from_slice(&[3i32, 11], &[1, 2], &cpu).unwrap();
        let got = rope.rotate(&x, &rope.angles(&positions).unwrap()).unwrap();
        let got = got.value().to_vec::<f32>().unwrap();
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
