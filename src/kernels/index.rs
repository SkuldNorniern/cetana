use numina::DType;
use zengpu::hal::Scalar;

use super::launch::count;
use super::walk::{Operand, Walk, float_buffer, walk_source};
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel, expect_dtype};

fn word(op: &'static str, value: isize) -> DeviceResult<Scalar> {
    let value = i32::try_from(value).map_err(|_| DeviceError::SizeOverflow { op })?;
    Ok(Scalar::U32(value as u32))
}

impl Gpu {
    /// `out[i] = src[.. index[i] ..]` over the shape of `index`, where `src` reads through
    /// strides that are zero along the gathered axis. Indices outside `0..len` read zero.
    pub(crate) fn gather_dev(
        &self,
        shape: &[usize],
        index: Operand<'_>,
        src: Operand<'_>,
        axis_stride: isize,
        len: usize,
    ) -> DeviceResult<DeviceBuffer> {
        let name = "gather";
        let dtype = src.buf.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(name, index.buf.dtype(), DType::I32)?;
        let walk = Walk::new(name, shape, &[index.clone(), src.clone()])?;
        let out = self.alloc_dev_dtype(walk.numel, dtype)?;
        if walk.numel != 0 {
            let source = || {
                Ok(format!(
                    "push P {{ n: u32, rank: u32, stride: u32, len: u32 }}\n@workgroup_size(256)\nkernel gather(meta: device buffer<i32>, idx: device buffer<i32>, src: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}let j = idx[u32(o0)]\nlet ok = j >= 0 && j < i32(p.len)\nlet at = select(ok, o1 + j * bitcast_i32(p.stride), o1)\nlet v = src[u32(at)]\nout[i] = select(ok, v, 0.0)\n}}\n}}\n",
                    walk_source(2)
                ))
            };
            let scalars = [word(name, axis_stride)?, count(name, len)?];
            self.launch_walk(
                name,
                Kernel::new("gather", ty),
                source,
                &walk,
                &[index.buf, src.buf, &out],
                &scalars,
            )?;
        }
        Ok(out)
    }

    /// Adds `values[i]` to `out[.. index[i] ..]` in a zeroed `f32` buffer `out`, which
    /// reads through strides that are zero along the scattered axis. Indices outside
    /// `0..len` are skipped.
    pub(crate) fn scatter_add_dev(
        &self,
        shape: &[usize],
        index: Operand<'_>,
        values: Operand<'_>,
        out: Operand<'_>,
        axis_stride: isize,
        len: usize,
    ) -> DeviceResult<()> {
        let name = "scatter_add";
        expect_dtype(name, index.buf.dtype(), DType::I32)?;
        expect_dtype(name, values.buf.dtype(), DType::F32)?;
        expect_dtype(name, out.buf.dtype(), DType::F32)?;
        let walk = Walk::new(name, shape, &[index.clone(), values.clone(), out.clone()])?;
        if walk.numel == 0 {
            return Ok(());
        }
        let source = || {
            Ok(format!(
                "push P {{ n: u32, rank: u32, stride: u32, len: u32 }}\n@workgroup_size(256)\nkernel scatter_add(meta: device buffer<i32>, idx: device buffer<i32>, g: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}let j = idx[u32(o0)]\nif j >= 0 && j < i32(p.len) {{\natomic_add(out, u32(o2 + j * bitcast_i32(p.stride)), g[u32(o1)])\n}}\n}}\n}}\n",
                walk_source(3)
            ))
        };
        let scalars = [word(name, axis_stride)?, count(name, len)?];
        self.launch_walk(
            name,
            Kernel::new("scatter_add", "f32"),
            source,
            &walk,
            &[index.buf, values.buf, out.buf],
            &scalars,
        )
    }

    /// Writes `values` through the strided view `out` of a buffer of the same float dtype.
    pub(crate) fn copy_into_dev(
        &self,
        shape: &[usize],
        values: Operand<'_>,
        out: Operand<'_>,
    ) -> DeviceResult<()> {
        let name = "copy_into";
        let dtype = values.buf.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(name, out.buf.dtype(), dtype)?;
        let walk = Walk::new(name, shape, &[values.clone(), out.clone()])?;
        if walk.numel == 0 {
            return Ok(());
        }
        let source = || {
            Ok(format!(
                "push P {{ n: u32, rank: u32 }}\n@workgroup_size(256)\nkernel copy_into(meta: device buffer<i32>, g: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}out[u32(o1)] = g[u32(o0)]\n}}\n}}\n",
                walk_source(2)
            ))
        };
        self.launch_walk(
            name,
            Kernel::new("copy_into", ty),
            source,
            &walk,
            &[values.buf, out.buf],
            &[],
        )
    }

    /// Writes `values` through the strided view `out`, moved `index[0]` steps of `stride`
    /// along one axis. Nothing is written when `index[0]` lies outside `0..=limit`.
    pub(crate) fn copy_into_at_dev(
        &self,
        shape: &[usize],
        values: Operand<'_>,
        out: Operand<'_>,
        index: &DeviceBuffer,
        stride: isize,
        limit: usize,
    ) -> DeviceResult<()> {
        let name = "copy_into_at";
        let dtype = values.buf.dtype();
        let ty = float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?;
        expect_dtype(name, out.buf.dtype(), dtype)?;
        expect_dtype(name, index.dtype(), DType::I32)?;
        if index.is_empty() {
            return Err(DeviceError::InvalidShape { op: name });
        }
        let walk = Walk::new(name, shape, &[values.clone(), out.clone()])?;
        if walk.numel == 0 {
            return Ok(());
        }
        let source = || {
            Ok(format!(
                "push P {{ n: u32, rank: u32, stride: u32, limit: u32 }}\n@workgroup_size(256)\nkernel copy_into_at(meta: device buffer<i32>, idx: device buffer<i32>, g: device buffer<{ty}>, out: device mut buffer<{ty}>, p: P, id: global_id) {{\nlet i = id.x\nif i < p.n {{\n{}let j = idx[0u32]\nif j >= 0 && j <= i32(p.limit) {{\nout[u32(o1 + j * bitcast_i32(p.stride))] = g[u32(o0)]\n}}\n}}\n}}\n",
                walk_source(2)
            ))
        };
        let scalars = [word(name, stride)?, count(name, limit)?];
        self.launch_walk(
            name,
            Kernel::new("copy_into_at", ty),
            source,
            &walk,
            &[index, values.buf, out.buf],
            &scalars,
        )
    }
}
