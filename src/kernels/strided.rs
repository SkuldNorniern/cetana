use numina::DType;

use zengpu::{Bindings, Scalar};

use super::launch::count;
use super::walk::{Operand, Tiled, Walk, walk_source};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

fn copy_layout(dtype: DType) -> Option<(&'static str, usize)> {
    match dtype {
        DType::F32 | DType::I32 => Some(("u32", 1)),
        DType::BF16 => Some(("bf16", 1)),
        DType::F16 => Some(("f16", 1)),
        DType::Bool | DType::U8 => Some(("u8", 1)),
        DType::I64 | DType::F64 => Some(("u32", 2)),
        _ => None,
    }
}

fn copy_source(ty: &str, words: usize) -> String {
    let body = if words == 1 {
        "out[i] = x[u32(o0)]\n".to_owned()
    } else {
        "out[2u32 * i] = x[2u32 * u32(o0)]\nout[2u32 * i + 1u32] = x[2u32 * u32(o0) + 1u32]\n"
            .to_owned()
    };
    format!(
        "push P {{ n: u32, rank: u32 }}\n@workgroup_size(256)\nkernel strided_copy(meta: device buffer<i32>, x: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}{body}}}\n}}\n",
        walk_source(1)
    )
}

const TILE: usize = 32;

fn tiled_source(ty: &str, shared: &str) -> String {
    format!(
        "push P {{ a: u32, b: u32, tiles_a: u32, tiles_b: u32, off: u32, sbt: u32, sb: u32 }}\n@workgroup_size(256)\nkernel tiled_copy(x: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nshared tile: array<{shared}, 1056>\nlet g = group_id().x\nlet per = p.tiles_a * p.tiles_b\nlet bt = g / per\nlet rest = g - bt * per\nlet ta = rest / p.tiles_b\nlet tb = rest - ta * p.tiles_b\nlet lane = local_id().x\nlet dx = lane % 32u32\nlet dy = lane / 32u32\nfor k in 0..4u32 {{\nlet row = dy + k * 8u32\nlet ai = ta * 32u32 + dx\nlet bi = tb * 32u32 + row\nif ai < p.a && bi < p.b {{\nlet src = bitcast_i32(p.off) + i32(bt) * bitcast_i32(p.sbt) + i32(ai) + i32(bi) * bitcast_i32(p.sb)\ntile[row * 33u32 + dx] = x[u32(src)]\n}}\n}}\nbarrier()\nfor k in 0..4u32 {{\nlet da = dy + k * 8u32\nlet ai = ta * 32u32 + da\nlet bi = tb * 32u32 + dx\nif ai < p.a && bi < p.b {{\nout[bt * p.a * p.b + ai * p.b + bi] = tile[dx * 33u32 + da]\n}}\n}}\n}}\n"
    )
}

impl Gpu {
    fn tiled_copy(&self, x: &DeviceBuffer, tiled: &Tiled) -> DeviceResult<Option<DeviceBuffer>> {
        let (ty, shared) = match x.dtype {
            DType::F32 | DType::I32 => ("u32", "u32"),
            DType::BF16 => ("bf16", "f32"),
            DType::F16 => ("f16", "f32"),
            _ => return Ok(None),
        };
        let op = "strided_copy";
        let tiles = |n: usize| n.div_ceil(TILE);
        let groups = tiled
            .batch
            .checked_mul(tiles(tiled.rows))
            .and_then(|g| g.checked_mul(tiles(tiled.cols)))
            .and_then(|g| u32::try_from(g).ok())
            .ok_or(DeviceError::SizeOverflow { op: "strided_copy" })?;
        let fit = |v: isize| {
            i32::try_from(v).map_err(|_| DeviceError::SizeOverflow { op: "strided_copy" })
        };
        let out = self.alloc_dev_dtype(tiled.batch * tiled.rows * tiled.cols, x.dtype)?;
        let pipeline = self.pipeline_text(
            Kernel::new("tiled_copy", ty).alt(shared),
            || Ok(tiled_source(ty, shared)),
            [256, 1, 1],
        )?;
        let indices = [x.buf.index(), out.buf.index()];
        let scalars = [
            count(op, tiled.rows)?,
            count(op, tiled.cols)?,
            count(op, tiles(tiled.rows))?,
            count(op, tiles(tiled.cols))?,
            Scalar::U32(fit(tiled.offset)? as u32),
            Scalar::U32(fit(tiled.batch_stride)? as u32),
            Scalar::U32(fit(tiled.col_stride)? as u32),
        ];
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars: &scalars,
        };
        self.dispatch_profiled(pipeline, bindings, [groups, 1, 1])?;
        Ok(Some(out))
    }

    /// Row-major copy of the view `shape`/`strides`/`offset` over `x`.
    pub(crate) fn strided_copy_dev(
        &self,
        x: &DeviceBuffer,
        shape: &[usize],
        strides: &[isize],
        offset: isize,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "strided_copy";
        let dtype = x.dtype;
        let (ty, words) = copy_layout(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        let source = || Ok(copy_source(ty, words));
        let walk = Walk::new(
            op,
            shape,
            &[Operand {
                buf: x,
                strides,
                offset,
            }],
        )?;
        if walk.numel != 0
            && let Some(tiled) = walk.tiled()
            && let Some(out) = self.tiled_copy(x, &tiled)?
        {
            return Ok(out);
        }
        let out = self.alloc_dev_dtype(walk.numel, x.dtype)?;
        if walk.numel != 0 {
            let key = Kernel::new("strided_copy", "").with(dtype as u64);
            self.launch_walk(op, key, source, &walk, &[x, &out], &[])?;
        }
        Ok(out)
    }
}
