use numina::DType;
use zengpu::hal::{Bindings, Scalar};

use super::gemm::{Gemm, GemmBias};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

const MAX_ROWS: usize = 8;
const WAVES: usize = 8;

fn source(dtype: DType, rows: usize, bias: bool) -> String {
    let (ty, width) = match dtype {
        DType::BF16 => ("bf16", 8usize),
        _ => ("f32", 4usize),
    };
    let bias_param = if bias {
        format!("bias: device buffer<{ty}>, ")
    } else {
        String::new()
    };
    let bias_add = if bias {
        " + bias[p.bias_off + col * p.bias_st]"
    } else {
        ""
    };
    let mut unpack = String::new();
    for e in 0..width {
        let word = ["x", "y", "z", "w"][e / (width / 4)];
        let conv = |v: &str| match dtype {
            DType::BF16 if e % 2 == 0 => format!("bitcast_f32(({v}.{word} & 65535u32) << 16u32)"),
            DType::BF16 => format!("bitcast_f32({v}.{word} & 4294901760u32)"),
            _ => format!("bitcast_f32({v}.{word})"),
        };
        unpack.push_str(&format!("let bv{e} = {}\n", conv("bw")));
        for i in 0..rows {
            unpack.push_str(&format!(
                "let av{i}_{e} = {}\nacc{i} = acc{i} + av{i}_{e} * bv{e}\n",
                conv(&format!("aw{i}"))
            ));
        }
    }
    let mut decl = String::new();
    let mut loads = String::new();
    let mut store = String::new();
    for i in 0..rows {
        decl.push_str(&format!("let acc{i}: f32 = 0.0\n"));
        loads.push_str(&format!(
            "let aw{i} = a4[(a_base + {i}u32 * p.a_ld + kk) / {width}u32]\n"
        ));
        store.push_str(&format!(
            "let sum{i} = subgroup_reduce_add(acc{i})\nif lane == 0u32 && col < p.n {{\nc[(batch * p.m + {i}u32) * p.n + col] = sum{i}{bias_add}\n}}\n"
        ));
    }
    format!(
        "push P {{ m: u32, n: u32, k: u32, a_off: u32, a_s0: u32, a_ld: u32, b_off: u32, b_s0: u32, b_ld: u32, bias_off: u32, bias_st: u32 }}
@workgroup_size({threads})
kernel gemv(a4: device buffer<u32x4>, b4: device buffer<u32x4>, c: device mut buffer<{ty}>, {bias_param}p: P, id: global_id) {{
let tid = local_id().x
let wave = tid / 32u32
let lane = tid % 32u32
let batch = group_id().z
let col = min(group_id().x * {WAVES}u32 + wave, p.n - 1u32)
let a_base = p.a_off + batch * p.a_s0
let b_base = p.b_off + batch * p.b_s0 + col * p.b_ld
{decl}let chunks = (p.k + {span}u32 - 1u32) / {span}u32
for ch in 0..chunks {{
let kk = (ch * 32u32 + lane) * {width}u32
if kk < p.k {{
let bw = b4[(b_base + kk) / {width}u32]
{loads}{unpack}}}
}}
{store}}}
",
        threads = 32 * WAVES,
        span = 32 * width,
    )
}

impl Gpu {
    /// Whether [`Gpu::gemv_dev`] takes the product `shape` of `dtype` operands.
    pub(crate) fn gemv_fits(&self, shape: &Gemm, dtype: DType) -> bool {
        if dtype == DType::F16 {
            return false;
        }
        let width = if dtype == DType::BF16 { 8 } else { 4 };
        let Gemm { m, n, k, .. } = *shape;
        let aligned = |op: &super::gemm::GemmOperand, strides: usize| {
            op.offset % width == 0 && op.ld % width == 0 && strides % width == 0
        };
        shape.batch[1] == 1
            && !shape.a.transposed
            && shape.b.transposed
            && (1..=MAX_ROWS).contains(&m)
            && k % width == 0
            && k >= 4 * width
            && shape.b.batch_strides[1] == 0
            && aligned(&shape.a, shape.a.batch_strides[0])
            && aligned(&shape.b, shape.b.batch_strides[0])
            && self.bf16_fragment_kernels()
            && u32::try_from(m * n * shape.batch[0]).is_ok()
    }

    /// Product of at most [`MAX_ROWS`] rows of `a` with `b` stored transposed, as in a
    /// linear layer's decode step, with a wave per output column. Returns `false` and
    /// leaves `c` alone when the operands do not fit the kernel.
    pub(crate) fn gemv_dev(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        c: &DeviceBuffer,
        shape: &Gemm,
        bias: Option<GemmBias<'_>>,
    ) -> DeviceResult<bool> {
        let dtype = a.dtype();
        if !self.gemv_fits(shape, dtype) {
            return Ok(false);
        }
        let Gemm { m, n, k, .. } = *shape;
        let word = |v: usize| {
            u32::try_from(v)
                .map(Scalar::U32)
                .map_err(|_| DeviceError::SizeOverflow { op: "gemv" })
        };
        let tag = if dtype == DType::BF16 { "bf16" } else { "f32" };
        let pipeline = self.pipeline(
            Kernel::new("gemv", tag).with((m as u64) << 1 | u64::from(bias.is_some())),
            || Ok(source(dtype, m, bias.is_some())),
        )?;
        let scalars = [
            word(m)?,
            word(n)?,
            word(k)?,
            word(shape.a.offset)?,
            word(shape.a.batch_strides[0])?,
            word(shape.a.ld)?,
            word(shape.b.offset)?,
            word(shape.b.batch_strides[0])?,
            word(shape.b.ld)?,
            word(bias.map_or(0, |b| b.offset))?,
            word(bias.map_or(0, |b| b.stride))?,
        ];
        let mut indices = vec![a.buf.index(), b.buf.index(), c.buf.index()];
        indices.extend(bias.map(|bias| bias.buf.buf.index()));
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &scalars,
        };
        let grid = [
            u32::try_from(n.div_ceil(WAVES))
                .map_err(|_| DeviceError::SizeOverflow { op: "gemv" })?,
            1,
            u32::try_from(shape.batch[0]).map_err(|_| DeviceError::SizeOverflow { op: "gemv" })?,
        ];
        self.dispatch_profiled(pipeline, bindings, grid)?;
        Ok(true)
    }
}
