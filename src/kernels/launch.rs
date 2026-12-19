use zengpu::{Bindings, Scalar};

use crate::device::{DeviceBuffer, DeviceError, Gpu, Result};

pub(crate) const BLOCK: u32 = 256;

pub(crate) fn groups_for(op: &'static str, n: usize) -> Result<u32> {
    u32::try_from(n.div_ceil(BLOCK as usize)).map_err(|_| DeviceError::SizeOverflow { op })
}

pub(crate) fn count(op: &'static str, n: usize) -> Result<Scalar> {
    u32::try_from(n)
        .map(Scalar::U32)
        .map_err(|_| DeviceError::SizeOverflow { op })
}

impl Gpu {
    /// Like [`Gpu::launch_groups`] over a full `grid`.
    pub(crate) fn launch_grid(
        &self,
        key: &str,
        source: &str,
        buffers: &[&DeviceBuffer],
        scalars: &[Scalar],
        grid: [u32; 3],
    ) -> Result<()> {
        let pipeline = self.pipeline_text(key, source, [BLOCK, 1, 1])?;
        let indices: Vec<u32> = buffers.iter().map(|b| b.buf.index()).collect();
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars,
        };
        self.dispatch_profiled(pipeline, bindings, grid)
    }

    /// Run a text kernel with one workgroup of [`BLOCK`] threads per group over dense buffers.
    pub(crate) fn launch_groups(
        &self,
        key: &str,
        source: &str,
        buffers: &[&DeviceBuffer],
        scalars: &[Scalar],
        groups: u32,
    ) -> Result<()> {
        let pipeline = self.pipeline_text(key, source, [BLOCK, 1, 1])?;
        let indices: Vec<u32> = buffers.iter().map(|b| b.buf.index()).collect();
        let bindings = Bindings {
            buffers: &indices,
            textures: &[],
            images: &[],
            scalars,
        };
        self.dispatch_profiled(pipeline, bindings, [groups, 1, 1])
    }
}
