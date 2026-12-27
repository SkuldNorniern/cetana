use std::f32::consts::TAU;

use numina::{Array, DType, Shape};

use super::dense::Tensor;
use super::error::{TensorError, TensorResult};
use crate::device::Device;
use crate::trace::{Op, record, recording};

/// What [`Tensor::random`] draws per element from the Philox4x32-10 stream.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum RandomKind {
    /// Uniform in `[0, 1)`.
    Uniform,
    /// Standard normal by the Box-Muller transform.
    Normal,
    /// `1 / (1 - p)` where a uniform draw is at least `p`, else zero.
    Mask { p: f32 },
}

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;
const UNIT: f32 = 1.0 / 16_777_216.0;
/// Second counter word of key derivation; draws keep it zero.
const FOLD_TAG: u32 = 0x464F_4C44;

fn mul_hi_lo(a: u32, b: u32) -> (u32, u32) {
    let product = u64::from(a) * u64::from(b);
    ((product >> 32) as u32, product as u32)
}

/// One Philox4x32-10 block.
pub(crate) fn philox4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let [mut c0, mut c1, mut c2, mut c3] = counter;
    let [mut k0, mut k1] = key;
    for _ in 0..10 {
        let (h0, l0) = mul_hi_lo(M0, c0);
        let (h1, l1) = mul_hi_lo(M1, c2);
        (c0, c1, c2, c3) = (h1 ^ c1 ^ k0, l1, h0 ^ c3 ^ k1, l0);
        k0 = k0.wrapping_add(W0);
        k1 = k1.wrapping_add(W1);
    }
    [c0, c1, c2, c3]
}

/// The words `[seed_lo, seed_hi, offset_lo, offset_hi]` of the key that folding `data`
/// into the key of `words` gives.
pub(crate) fn fold_words(words: [u32; 4], data: u32) -> [u32; 4] {
    let [s0, s1, o0, o1] = words;
    philox4x32_10([data, FOLD_TAG, o0, o1], [s0, s1])
}

pub(crate) fn mask_scale(p: f32) -> f32 {
    (1.0 / (1.0 - f64::from(p))) as f32
}

fn unit(word: u32) -> f32 {
    (word >> 8) as f32 * UNIT
}

fn reference(kind: RandomKind, len: usize, seed: u64, offset: u64) -> Vec<f32> {
    let key = [seed as u32, (seed >> 32) as u32];
    let mut out = Vec::with_capacity(len + 3);
    for block in 0..len.div_ceil(4) {
        let w = philox4x32_10([block as u32, 0, offset as u32, (offset >> 32) as u32], key);
        match kind {
            RandomKind::Uniform => out.extend(w.map(unit)),
            RandomKind::Mask { p } => {
                let scale = mask_scale(p);
                out.extend(w.map(|word| if unit(word) < p { 0.0 } else { scale }));
            }
            RandomKind::Normal => {
                for pair in [[w[0], w[1]], [w[2], w[3]]] {
                    let u = ((pair[0] >> 8) + 1) as f32 * UNIT;
                    let radius = (-2.0 * u.ln()).sqrt();
                    let angle = TAU * unit(pair[1]);
                    out.push(radius * angle.cos());
                    out.push(radius * angle.sin());
                }
            }
        }
    }
    out.truncate(len);
    out
}

fn key_words(key: &Tensor) -> TensorResult<[u32; 4]> {
    if key.dtype() != DType::I32 {
        return Err(TensorError::IndexDType {
            op: "random",
            dtype: key.dtype(),
        });
    }
    let words = key.to_vec::<i32>()?;
    match words[..] {
        [a, b, c, d] => Ok([a as u32, b as u32, c as u32, d as u32]),
        _ => Err(TensorError::ByteLength {
            expected: 16,
            got: words.len() * 4,
        }),
    }
}

fn host(
    kind: RandomKind,
    shape: &[usize],
    dtype: DType,
    seed: u64,
    offset: u64,
    device: &Device,
) -> TensorResult<Tensor> {
    let shape = Shape::try_from(shape)?;
    let data = reference(kind, shape.numel(), seed, offset);
    let array = Array::from_vec(shape, data)?.to_dtype(dtype)?;
    Tensor::from_array(array).to(device)
}

fn check_float(dtype: DType) -> TensorResult<()> {
    if matches!(dtype, DType::F32 | DType::F64 | DType::BF16 | DType::F16) {
        Ok(())
    } else {
        Err(TensorError::UnsupportedOnDevice {
            op: "random",
            dtype,
        })
    }
}

impl Tensor {
    /// Philox key as an `I32` tensor `[seed_lo, seed_hi, offset_lo, offset_hi]` on
    /// `device`. Pass it to [`Tensor::random`] as a function argument to draw new values on
    /// every call of a traced function.
    pub fn random_key(seed: u64, offset: u64, device: &Device) -> TensorResult<Tensor> {
        let words = [
            seed as u32 as i32,
            (seed >> 32) as u32 as i32,
            offset as u32 as i32,
            (offset >> 32) as u32 as i32,
        ];
        Tensor::from_slice(&words, &[4], device)
    }

    /// A new key that depends on `key` and `data` alone, on the device of `key`. Its
    /// stream is separate from the one of `key` and from those of other `data`, so one
    /// key serves a whole tree of consumers without counting seeds.
    pub fn random_fold_in(key: &Tensor, data: u32) -> TensorResult<Tensor> {
        record(
            || Op::FoldIn { data },
            &[key],
            || {
                #[cfg(feature = "gpu")]
                if key.on_gpu() {
                    return super::gpu::fold_in(key, data, FOLD_TAG);
                }
                let words = fold_words(key_words(key)?, data).map(|w| w as i32);
                Tensor::from_slice(&words, &[4], &key.device())
            },
        )
    }

    /// `n` separate keys derived from `key`; key `i` is
    /// [`random_fold_in(key, i)`](Tensor::random_fold_in).
    pub fn random_split(key: &Tensor, n: u32) -> TensorResult<Vec<Tensor>> {
        (0..n).map(|i| Tensor::random_fold_in(key, i)).collect()
    }

    /// Draws of `kind` from the Philox4x32-10 stream named by `key`, on the device of `key`.
    ///
    /// The values depend only on the key, so a traced function that takes the key as an
    /// argument gives fresh values for each key. CPU and GPU produce the same bits for
    /// uniform draws and masks; normal draws agree to float rounding.
    pub fn random(
        kind: RandomKind,
        shape: &[usize],
        dtype: DType,
        key: &Tensor,
    ) -> TensorResult<Tensor> {
        record(
            || Op::Random {
                kind,
                dims: shape.to_vec(),
                dtype,
            },
            &[key],
            || {
                check_float(dtype)?;
                #[cfg(feature = "gpu")]
                if key.on_gpu() {
                    return super::gpu::random(kind, shape, dtype, key);
                }
                let [s0, s1, o0, o1] = key_words(key)?;
                let seed = u64::from(s0) | u64::from(s1) << 32;
                let offset = u64::from(o0) | u64::from(o1) << 32;
                host(kind, shape, dtype, seed, offset, &key.device())
            },
        )
    }

    /// Like [`Tensor::random`] with the key given as numbers. Outside a trace nothing is
    /// uploaded; inside one the seed is captured as a constant of the graph.
    pub fn random_seeded(
        kind: RandomKind,
        shape: &[usize],
        dtype: DType,
        seed: u64,
        offset: u64,
        device: &Device,
    ) -> TensorResult<Tensor> {
        if recording() {
            let key = Tensor::random_key(seed, offset, device)?;
            return Tensor::random(kind, shape, dtype, &key);
        }
        check_float(dtype)?;
        #[cfg(feature = "gpu")]
        if let Device::Gpu(gpu) = device {
            return super::gpu::random_seeded(gpu, kind, shape, dtype, seed, offset);
        }
        host(kind, shape, dtype, seed, offset, device)
    }
}

impl Tensor {
    /// 0 or 1 per element, 1 with the probability that element of this float tensor holds,
    /// drawn from the stream of `key`; see [`Tensor::random_key`]. The draws have `f32`
    /// resolution, and the result has the dtype of `self`.
    pub fn bernoulli(&self, key: &Tensor) -> TensorResult<Tensor> {
        check_float(self.dtype())?;
        let draws = Tensor::random(RandomKind::Uniform, self.dims(), DType::F32, key)?;
        let full = |v: f64| Tensor::full(&[1], v, self.dtype(), &self.device());
        draws
            .lt(&self.to_dtype(DType::F32)?)?
            .select(&full(1.0)?, &full(0.0)?)
    }
}

/// `x` with the low 16 bits of its pattern raised by the low 16 bits of `word` and cleared.
fn dither_bf16(x: f32, word: u32) -> f32 {
    f32::from_bits(x.to_bits().wrapping_add(word & 0xFFFF) & 0xFFFF_0000)
}

impl Tensor {
    /// This `f32` tensor rounded to `bf16` stochastically: each value rounds away from zero
    /// with probability equal to the fraction of a `bf16` step it drops, from the Philox
    /// stream of `seed` and `offset`, so the rounding is unbiased on average. CPU and GPU give
    /// the same bits. Eager only.
    pub fn stochastic_round_bf16(&self, seed: u64, offset: u64) -> TensorResult<Tensor> {
        let op = "stochastic_round_bf16";
        if recording() {
            return Err(TensorError::NotTraceable { op });
        }
        if self.dtype() != DType::F32 {
            return Err(TensorError::UnsupportedOnDevice {
                op,
                dtype: self.dtype(),
            });
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::stochastic_round_bf16(self, seed, offset)?.to_dtype(DType::BF16);
        }
        let key = [seed as u32, (seed >> 32) as u32];
        let values = self.to_vec::<f32>()?;
        let mut out = Vec::with_capacity(values.len());
        for (block, chunk) in values.chunks(4).enumerate() {
            let words = philox4x32_10([block as u32, 0, offset as u32, (offset >> 32) as u32], key);
            out.extend(chunk.iter().zip(words).map(|(&x, w)| dither_bf16(x, w)));
        }
        let shape = Shape::try_from(self.dims())?;
        let array = Array::from_vec(shape, out)?.to_dtype(DType::BF16)?;
        Tensor::from_array(array).to(&self.device())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{TraceError, flat_jit};

    #[test]
    fn philox_matches_published_vectors() {
        assert_eq!(
            philox4x32_10([0, 0, 0, 0], [0, 0]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(
            philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
    }

    #[test]
    fn bernoulli_follows_probabilities_and_key() {
        let check = |device: &Device| {
            let p = Tensor::from_slice(&[0.0f32, 1.0, 0.25], &[3, 1], device)
                .unwrap()
                .broadcast_to(&[3, 4000])
                .unwrap();
            let key = Tensor::random_key(9, 0, device).unwrap();
            let draw = p.bernoulli(&key).unwrap().to_vec::<f32>().unwrap();
            assert!(draw[..4000].iter().all(|&v| v == 0.0));
            assert!(draw[4000..8000].iter().all(|&v| v == 1.0));
            let ones = draw[8000..].iter().filter(|&&v| v == 1.0).count();
            assert!(draw[8000..].iter().all(|&v| v == 0.0 || v == 1.0));
            assert!(ones.abs_diff(1000) < 150, "{ones}");
            draw
        };
        let _host = check(&Device::cpu());
        #[cfg(feature = "gpu")]
        if let Some(device) = gpu() {
            assert_eq!(check(&device), _host);
        }
    }

    #[test]
    fn traced_draws_follow_the_key_argument() {
        let cpu = Device::cpu();
        let masked = flat_jit(|inputs| {
            let mask = Tensor::random(RandomKind::Mask { p: 0.5 }, &[64], DType::F32, &inputs[1])?;
            Ok::<_, TraceError>(vec![inputs[0].mul(&mask)?])
        });
        let x = Tensor::ones(&[64], DType::F32, &cpu).unwrap();
        let run = |seed| {
            let key = Tensor::random_key(seed, 0, &cpu).unwrap();
            masked.call(&[x.clone(), key]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap()
        };
        let (a, b, again) = (run(1), run(2), run(1));
        assert_ne!(a, b);
        assert_eq!(a, again);
        let eager =
            Tensor::random_seeded(RandomKind::Mask { p: 0.5 }, &[64], DType::F32, 1, 0, &cpu);
        assert_eq!(a, eager.unwrap().to_vec::<f32>().unwrap());
        assert_eq!(masked.compiles(), 1);
    }

    #[test]
    fn folded_keys_are_distinct_and_traceable() {
        let check = |device: &Device| {
            let words = |key: &Tensor| key.to_vec::<i32>().unwrap();
            let key = Tensor::random_key(5, 7, device).unwrap();
            let mut keys = vec![words(&key)];
            for child in Tensor::random_split(&key, 3).unwrap() {
                keys.push(words(&child));
                keys.push(words(&Tensor::random_fold_in(&child, 0).unwrap()));
            }
            let mut sorted = keys.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), keys.len());
            let draws = |key: &Tensor| {
                let t = Tensor::random(RandomKind::Uniform, &[16], DType::F32, key);
                t.unwrap().to_vec::<f32>().unwrap()
            };
            let folded = Tensor::random_fold_in(&key, 0).unwrap();
            assert_ne!(draws(&key), draws(&folded));
            let traced = flat_jit(|inputs| {
                Ok::<_, TraceError>(vec![Tensor::random_fold_in(&inputs[0], 2)?])
            });
            assert_eq!(words(&traced.call(&[key]).unwrap()[0]), keys[5]);
            keys
        };
        let _host = check(&Device::cpu());
        #[cfg(feature = "gpu")]
        if let Some(device) = gpu() {
            assert_eq!(check(&device), _host);
        }
    }

    #[test]
    fn stochastic_bf16_rounding_is_unbiased() {
        let cpu = Device::cpu();
        let below = f32::from_bits(0x3F80_0000);
        let step = f32::from_bits(0x3F81_0000) - below;
        let x = below + 0.3 * step;
        let n = 1 << 14;
        let input = Tensor::full(&[n], f64::from(x), DType::F32, &cpu).unwrap();
        let rounded = input.stochastic_round_bf16(3, 0).unwrap();
        assert_eq!(rounded.dtype(), DType::BF16);
        let values = rounded
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(values.iter().all(|&v| v == below || v == below + step));
        let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
        assert!(
            (mean - f64::from(x)).abs() < 0.02 * f64::from(step),
            "{mean} vs {x}"
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_stochastic_bf16_rounding_matches_the_cpu() {
        let Some(device) = gpu() else { return };
        let cpu = Device::cpu();
        let x =
            Tensor::random_seeded(RandomKind::Normal, &[3, 1027], DType::F32, 5, 0, &cpu).unwrap();
        let want = x.stochastic_round_bf16(11, 1 << 33).unwrap();
        let got = x
            .to(&device)
            .unwrap()
            .stochastic_round_bf16(11, 1 << 33)
            .unwrap();
        assert_eq!(got.dtype(), DType::BF16);
        let bits = |t: Tensor| -> Vec<u32> {
            let wide = t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
            wide.into_iter().map(f32::to_bits).collect()
        };
        assert_eq!(bits(want), bits(got));
    }

    #[cfg(feature = "gpu")]
    fn gpu() -> Option<Device> {
        match Device::default_gpu() {
            Ok(device) => Some(device),
            Err(error) => {
                println!("skipping random gpu test: {error}");
                None
            }
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_draws_match_the_cpu_reference() {
        let Some(device) = gpu() else { return };
        let cpu = Device::cpu();
        let kinds = [
            (RandomKind::Uniform, 0.0),
            (RandomKind::Mask { p: 0.3 }, 0.0),
            (RandomKind::Normal, 2e-5),
        ];
        for (kind, tolerance) in kinds {
            for dims in [&[1usize][..], &[7], &[3, 1025]] {
                for (seed, offset) in [(7u64, 0u64), (u64::MAX - 1, 1 << 40)] {
                    let want = Tensor::random_seeded(kind, dims, DType::F32, seed, offset, &cpu)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    let got = Tensor::random_seeded(kind, dims, DType::F32, seed, offset, &device)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    let keyed = Tensor::random_key(seed, offset, &device).unwrap();
                    let keyed = Tensor::random(kind, dims, DType::F32, &keyed)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    assert_eq!(got, keyed);
                    for (a, b) in want.iter().zip(&got) {
                        assert!((a - b).abs() <= tolerance, "{kind:?} {a} vs {b}");
                    }
                }
            }
        }
        let a = Tensor::random_seeded(RandomKind::Uniform, &[64], DType::F32, 1, 0, &device)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let b = Tensor::random_seeded(RandomKind::Uniform, &[64], DType::F32, 1, 1, &device)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_ne!(a, b);
        assert!(a.iter().all(|v| (0.0..1.0).contains(v)));
    }
}
