use std::collections::hash_map::DefaultHasher;
use std::fmt::Write;
use std::hash::{Hash, Hasher};

use numina::DType;
use zengpu::hal::Scalar;

use super::broadcast::expression as binary_expression;
use super::compare::symbol;
use super::unary::expression as unary_expression;
use super::walk::{Operand, Walk, float_buffer, walk_source};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};
use crate::trace::{Fused, Step};

fn buffer_type(dtype: DType) -> DeviceResult<&'static str> {
    match dtype {
        DType::Bool => Ok("u8"),
        other => float_buffer(other).ok_or(DeviceError::UnsupportedDType { dtype: other }),
    }
}

/// `expr` with the identifiers `x` and `y` replaced by `a` and `b`.
fn substitute(expr: &str, a: &str, b: &str) -> String {
    let mut out = String::with_capacity(expr.len() + 8);
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        match word.as_str() {
            "x" => out.push_str(a),
            "y" => out.push_str(b),
            other => out.push_str(other),
        }
        word.clear();
    };
    for c in expr.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
            out.push(c);
        }
    }
    flush(&mut word, &mut out);
    out
}

const ROUND_BF16: &str = "let u{k} = bitcast_u32(t{k})\nlet r{k} = bitcast_f32((u{k} + 32767u32 + ((u{k} >> 16u32) & 1u32)) & 4294901760u32)\nlet v{k} = select(isnan(t{k}), t{k}, r{k})\n";

fn source(kernel: &Fused) -> DeviceResult<String> {
    let ty = buffer_type(kernel.dtype)?;
    let bf16 = kernel.dtype == DType::BF16;
    let scalars = kernel
        .steps
        .iter()
        .filter(|s| matches!(s, Step::BinaryScalar(..)))
        .count();
    let mut push = String::from("push P { n: u32, rank: u32");
    for k in 0..scalars {
        let _ = write!(push, ", s{k}: f32");
    }
    push.push_str(" }\n");
    let mut params = String::from("meta: device buffer<i32>");
    for (k, &dtype) in kernel.input_dtypes.iter().enumerate() {
        let _ = write!(params, ", a{k}: device buffer<{}>", buffer_type(dtype)?);
    }
    for (j, &step) in kernel.outputs.iter().enumerate() {
        let _ = write!(
            params,
            ", out{j}: device mut buffer<{}>",
            buffer_type(kernel.step_dtype(step))?
        );
    }
    let mut body = String::new();
    let mut scalar = 0;
    for (k, step) in kernel.steps.iter().enumerate() {
        let name = |i: usize| format!("v{i}");
        let float_result = |body: &mut String, expr: String| {
            if bf16 {
                let _ = writeln!(body, "let t{k} = {expr}");
                body.push_str(&ROUND_BF16.replace("{k}", &k.to_string()));
            } else {
                let _ = writeln!(body, "let v{k} = {expr}");
            }
        };
        match step {
            Step::Load(input) => {
                if kernel.input_dtypes.get(*input) == Some(&DType::Bool) {
                    let _ = writeln!(body, "let v{k} = a{input}[u32(o{input})] != 0u");
                } else {
                    let _ = writeln!(body, "let v{k} = a{input}[u32(o{input})]");
                }
            }
            Step::Binary(op, a, b) => {
                float_result(
                    &mut body,
                    substitute(binary_expression(*op)?, &name(*a), &name(*b)),
                );
            }
            Step::BinaryScalar(op, a, _) => {
                let expr = substitute(binary_expression(*op)?, &name(*a), &format!("p.s{scalar}"));
                scalar += 1;
                float_result(&mut body, expr);
            }
            Step::Unary(op, a) => {
                float_result(
                    &mut body,
                    substitute(unary_expression(*op)?, &name(*a), "y"),
                );
            }
            Step::Compare(op, a, b) => {
                let _ = writeln!(
                    body,
                    "let v{k} = {} {} {}",
                    name(*a),
                    symbol(*op)?,
                    name(*b)
                );
            }
            Step::Where(m, a, b) => {
                float_result(
                    &mut body,
                    format!("select({}, {}, {})", name(*m), name(*a), name(*b)),
                );
            }
        }
    }
    for (j, &step) in kernel.outputs.iter().enumerate() {
        if kernel.step_dtype(step) == DType::Bool {
            let _ = writeln!(body, "out{j}[i] = select(v{step}, 1u, 0u)");
        } else {
            let _ = writeln!(body, "out{j}[i] = v{step}");
        }
    }
    let _ = ty;
    Ok(format!(
        "{push}@workgroup_size(256)\nkernel fused({params}, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}{body}}}\n}}\n",
        walk_source(kernel.input_dtypes.len())
    ))
}

fn signature(kernel: &Fused) -> u64 {
    let mut hasher = DefaultHasher::new();
    (kernel.dtype as u32).hash(&mut hasher);
    for &dtype in &kernel.input_dtypes {
        (dtype as u32).hash(&mut hasher);
    }
    for step in &kernel.steps {
        match step {
            Step::Load(input) => (0u8, input).hash(&mut hasher),
            Step::Binary(op, a, b) => (1u8, *op as u32, a, b).hash(&mut hasher),
            Step::BinaryScalar(op, a, _) => (2u8, *op as u32, a).hash(&mut hasher),
            Step::Unary(op, a) => (3u8, *op as u32, a).hash(&mut hasher),
            Step::Compare(op, a, b) => (4u8, *op as u32, a, b).hash(&mut hasher),
            Step::Where(m, a, b) => (5u8, m, a, b).hash(&mut hasher),
        }
    }
    kernel.outputs.hash(&mut hasher);
    hasher.finish()
}

impl Gpu {
    /// Run `kernel` over `shape`, reading each input through its own strides, and return
    /// one dense buffer per result.
    pub(crate) fn fused_dev(
        &self,
        kernel: &Fused,
        shape: &[usize],
        inputs: &[Operand<'_>],
    ) -> DeviceResult<Vec<DeviceBuffer>> {
        let name = "fused";
        let walk = Walk::new(name, shape, inputs)?;
        let mut outs = Vec::with_capacity(kernel.outputs.len());
        for &step in &kernel.outputs {
            outs.push(self.alloc_dev_dtype(walk.numel, kernel.step_dtype(step))?);
        }
        if walk.numel != 0 {
            let key = Kernel::new("fused", "").with(signature(kernel));
            let mut buffers: Vec<&DeviceBuffer> = inputs.iter().map(|o| o.buf).collect();
            buffers.extend(outs.iter());
            let scalars: Vec<Scalar> = kernel
                .steps
                .iter()
                .filter_map(|s| match s {
                    Step::BinaryScalar(_, _, v) => Some(Scalar::F32(*v as f32)),
                    _ => None,
                })
                .collect();
            self.launch_walk(name, key, || source(kernel), &walk, &buffers, &scalars)?;
        }
        Ok(outs)
    }
}
