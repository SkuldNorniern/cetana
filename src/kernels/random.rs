use std::fmt::Write;

use numina::DType;
use zengpu::hal::Scalar;

use super::launch::{count, groups_for};
use super::walk::float_buffer;
use crate::device::{CaptureFault, DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

/// What a Philox kernel writes per element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RandomMode {
    Uniform,
    Normal,
    /// `scale` where the uniform draw is at least `p`, else zero.
    Mask {
        p: f32,
        scale: f32,
    },
}

/// Where a Philox kernel reads its seed and offset from.
#[derive(Clone, Copy)]
pub(crate) enum RandomKey<'a> {
    Scalars { seed: u64, offset: u64 },
    Buffer(&'a DeviceBuffer),
}

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;

fn mul_hi(out: &mut String, name: &str, a: &str, m: u32) {
    let _ = writeln!(
        out,
        "let {name}_t = ({a} & 65535u32) * {}u32\n\
         let {name}_m = ({a} >> 16u32) * {}u32 + ({name}_t >> 16u32)\n\
         let {name}_n = ({a} & 65535u32) * {}u32 + ({name}_m & 65535u32)\n\
         let {name} = ({a} >> 16u32) * {}u32 + ({name}_m >> 16u32) + ({name}_n >> 16u32)",
        m & 0xFFFF,
        m & 0xFFFF,
        m >> 16,
        m >> 16,
    );
}

/// Philox4x32-10 of counter `[t, 0, c2, c3]` and key `[k0, k1]` into `w0..w3`.
pub(super) fn philox_rounds(s: &mut String) {
    philox_rounds_at(s, "t", "0u32");
}

/// [`philox_rounds`] with the first two counter words given as expressions.
fn philox_rounds_at(s: &mut String, first: &str, second: &str) {
    let _ = write!(
        s,
        "let c0: u32 = {first}\nlet c1: u32 = {second}\nfor r in 0..10 {{\n"
    );
    mul_hi(s, "h0", "c0", M0);
    mul_hi(s, "h1", "c2", M1);
    let _ = write!(s, "let l0 = c0 * {M0}u32\nlet l1 = c2 * {M1}u32\n");
    s.push_str(
        "let n0 = h1 ^ c1 ^ k0\nlet n2 = h0 ^ c3 ^ k1\nc0 = n0\nc1 = l1\nc2 = n2\nc3 = l0\nk0 = k0 + 2654435769u32\nk1 = k1 + 3144134277u32\n}\n",
    );
    s.push_str("let w0: u32 = c0\nlet w1: u32 = c1\nlet w2: u32 = c2\nlet w3: u32 = c3\n");
}

/// Adds the low 16 bits of one Philox word to each `f32` bit pattern and clears them, so
/// the result is a `bf16` value rounded away from zero with probability equal to the
/// dropped fraction.
fn dither_source() -> String {
    let mut s = String::from(
        "push P { n: u32, s0: u32, s1: u32, o0: u32, o1: u32 }
@workgroup_size(256)
kernel dither_bf16(x: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
let t = id.x
if t * 4u32 < p.n {
let k0: u32 = p.s0
let k1: u32 = p.s1
let c2: u32 = p.o0
let c3: u32 = p.o1
",
    );
    philox_rounds(&mut s);
    for lane in 0..4 {
        let _ = writeln!(
            s,
            "let i{lane} = t * 4u32 + {lane}u32\nif i{lane} < p.n {{\nout[i{lane}] = bitcast_f32((bitcast_u32(x[i{lane}]) + (w{lane} & 65535u32)) & 4294901760u32)\n}}"
        );
    }
    s.push_str("}\n}\n");
    s
}

/// The block of counter `[data, tag, key[2], key[3]]` as the four words of a new key.
fn fold_source() -> String {
    let mut s = String::from(
        "push P { data: u32, tag: u32 }
@workgroup_size(256)
kernel fold_key(key: device buffer<i32>, out: device mut buffer<i32>, p: P, id: global_id) {
if id.x == 0u32 {
let k0: u32 = u32(key[0])
let k1: u32 = u32(key[1])
let c2: u32 = u32(key[2])
let c3: u32 = u32(key[3])
",
    );
    philox_rounds_at(&mut s, "p.data", "p.tag");
    s.push_str("out[0] = i32(w0)\nout[1] = i32(w1)\nout[2] = i32(w2)\nout[3] = i32(w3)\n}\n}\n");
    s
}

fn random_source(ty: &str, mode: RandomMode, keyed: bool) -> String {
    let mut s = String::from(if keyed {
        "push P { n: u32, p: f32, scale: f32 }\n"
    } else {
        "push P { n: u32, p: f32, scale: f32, s0: u32, s1: u32, o0: u32, o1: u32 }\n"
    });
    s.push_str("@workgroup_size(256)\nkernel philox(");
    if keyed {
        s.push_str("key: device buffer<i32>, ");
    }
    let _ = write!(
        s,
        "out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet t = id.x\nif t * 4u32 < p.n {{\n"
    );
    if keyed {
        s.push_str(
            "let k0: u32 = u32(key[0])\nlet k1: u32 = u32(key[1])\nlet c2: u32 = u32(key[2])\nlet c3: u32 = u32(key[3])\n",
        );
    } else {
        s.push_str(
            "let k0: u32 = p.s0\nlet k1: u32 = p.s1\nlet c2: u32 = p.o0\nlet c3: u32 = p.o1\n",
        );
    }
    philox_rounds(&mut s);
    match mode {
        RandomMode::Uniform | RandomMode::Mask { .. } => {
            for lane in 0..4 {
                let draw = format!("f32(w{lane} >> 8u32) * 0.000000059604644775390625");
                let value = if matches!(mode, RandomMode::Mask { .. }) {
                    format!("select({draw} < p.p, 0.0, p.scale)")
                } else {
                    draw
                };
                let _ = writeln!(
                    s,
                    "if t * 4u32 + {lane}u32 < p.n {{\nout[t * 4u32 + {lane}u32] = {value}\n}}"
                );
            }
        }
        RandomMode::Normal => {
            for (pair, (a, b)) in [("w0", "w1"), ("w2", "w3")].into_iter().enumerate() {
                let lo = pair * 2;
                let _ = writeln!(
                    s,
                    "let u{pair} = f32(({a} >> 8u32) + 1u32) * 0.000000059604644775390625\n\
                     let v{pair} = f32({b} >> 8u32) * 0.000000059604644775390625\n\
                     let r{pair} = sqrt(-2.0 * log(u{pair}))\n\
                     let a{pair} = 6.2831855 * v{pair}\n\
                     if t * 4u32 + {lo}u32 < p.n {{\nout[t * 4u32 + {lo}u32] = r{pair} * cos(a{pair})\n}}\n\
                     if t * 4u32 + {hi}u32 < p.n {{\nout[t * 4u32 + {hi}u32] = r{pair} * sin(a{pair})\n}}",
                    hi = lo + 1,
                );
            }
        }
    }
    s.push_str("}\n}\n");
    s
}

fn mode_name(mode: RandomMode) -> &'static str {
    match mode {
        RandomMode::Uniform => "uniform",
        RandomMode::Normal => "normal",
        RandomMode::Mask { .. } => "mask",
    }
}

impl Gpu {
    /// `f32` values of `x` stochastically rounded to `bf16` precision, still stored as
    /// `f32`, with noise from the Philox stream of `seed` and `offset`.
    pub(crate) fn dither_bf16_dev(
        &self,
        x: &DeviceBuffer,
        seed: u64,
        offset: u64,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "stochastic_round";
        if x.dtype() != DType::F32 {
            return Err(DeviceError::UnsupportedDType { dtype: x.dtype() });
        }
        let len = x.len();
        let out = self.alloc_dev_dtype(len, DType::F32)?;
        if len == 0 {
            return Ok(out);
        }
        self.note_fault(CaptureFault::HostRandom);
        let scalars = [
            count(op, len)?,
            Scalar::U32(seed as u32),
            Scalar::U32((seed >> 32) as u32),
            Scalar::U32(offset as u32),
            Scalar::U32((offset >> 32) as u32),
        ];
        self.launch_groups(
            Kernel::new("dither_bf16", "f32"),
            || Ok(dither_source()),
            &[x, &out],
            &scalars,
            groups_for(op, len.div_ceil(4))?,
        )?;
        Ok(out)
    }

    /// The key at counter `[data, tag]` of the stream of `key`, four `i32` words.
    pub(crate) fn fold_key_dev(
        &self,
        key: &DeviceBuffer,
        data: u32,
        tag: u32,
    ) -> DeviceResult<DeviceBuffer> {
        if key.dtype() != DType::I32 || key.len() != 4 {
            return Err(DeviceError::InvalidShape { op: "fold_in" });
        }
        let out = self.alloc_dev_dtype(4, DType::I32)?;
        self.launch_groups(
            Kernel::new("fold_key", "i32"),
            || Ok(fold_source()),
            &[key, &out],
            &[Scalar::U32(data), Scalar::U32(tag)],
            1,
        )?;
        Ok(out)
    }

    /// `len` Philox4x32-10 draws of `mode` as `dtype`, generated on the device.
    pub(crate) fn random_dev(
        &self,
        mode: RandomMode,
        len: usize,
        dtype: DType,
        key: RandomKey<'_>,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "random";
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let out = self.alloc_dev_dtype(len, dtype)?;
        if len == 0 {
            return Ok(out);
        }
        let (p, scale) = match mode {
            RandomMode::Mask { p, scale } => (p, scale),
            _ => (0.0, 1.0),
        };
        let mut scalars = vec![count(op, len)?, Scalar::F32(p), Scalar::F32(scale)];
        let keyed = matches!(key, RandomKey::Buffer(_));
        let mut buffers = Vec::with_capacity(2);
        match key {
            RandomKey::Scalars { seed, offset } => {
                self.note_fault(CaptureFault::HostRandom);
                scalars.extend([
                    Scalar::U32(seed as u32),
                    Scalar::U32((seed >> 32) as u32),
                    Scalar::U32(offset as u32),
                    Scalar::U32((offset >> 32) as u32),
                ]);
            }
            RandomKey::Buffer(buf) => {
                if buf.dtype() != DType::I32 || buf.len() != 4 {
                    return Err(DeviceError::InvalidShape { op });
                }
                buffers.push(buf);
            }
        }
        buffers.push(&out);
        self.launch_groups(
            Kernel::new("philox", ty)
                .alt(mode_name(mode))
                .with(u64::from(keyed)),
            || Ok(random_source(ty, mode, keyed)),
            &buffers,
            &scalars,
            groups_for(op, len.div_ceil(4))?,
        )?;
        Ok(out)
    }
}
