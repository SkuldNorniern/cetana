use zengpu::{Bindings, Scalar};

use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Inline, Kernel, MAX_BINDINGS};

pub(crate) const BLOCK: u32 = 256;

pub(crate) fn groups_for(op: &'static str, n: usize) -> DeviceResult<u32> {
    u32::try_from(n.div_ceil(BLOCK as usize)).map_err(|_| DeviceError::SizeOverflow { op })
}

pub(crate) fn count(op: &'static str, n: usize) -> DeviceResult<Scalar> {
    u32::try_from(n)
        .map(Scalar::U32)
        .map_err(|_| DeviceError::SizeOverflow { op })
}

impl Gpu {
    /// Like [`Gpu::launch_groups`] over a full `grid`. `source` runs only when `key` has no
    /// compiled pipeline yet.
    pub(crate) fn launch_grid(
        &self,
        key: Kernel,
        source: impl FnOnce() -> DeviceResult<String>,
        buffers: &[&DeviceBuffer],
        scalars: &[Scalar],
        grid: [u32; 3],
    ) -> DeviceResult<()> {
        self.launch_sized(key, source, BLOCK, buffers, scalars, grid)
    }

    /// Like [`Gpu::launch_grid`] with workgroups of `block` threads.
    pub(crate) fn launch_sized(
        &self,
        key: Kernel,
        source: impl FnOnce() -> DeviceResult<String>,
        block: u32,
        buffers: &[&DeviceBuffer],
        scalars: &[Scalar],
        grid: [u32; 3],
    ) -> DeviceResult<()> {
        let pipeline = self.pipeline_text(key, source, [block, 1, 1])?;
        let mut indices = Inline::<u32, MAX_BINDINGS>::new(0);
        indices.extend("launch", buffers.iter().map(|b| b.buf.index()))?;
        let bindings = Bindings {
            buffers: indices.as_slice(),
            textures: &[],
            images: &[],
            scalars,
        };
        self.dispatch_profiled(pipeline, bindings, grid)
    }

    /// Run a text kernel with one workgroup of [`BLOCK`] threads per group over dense buffers.
    pub(crate) fn launch_groups(
        &self,
        key: Kernel,
        source: impl FnOnce() -> DeviceResult<String>,
        buffers: &[&DeviceBuffer],
        scalars: &[Scalar],
        groups: u32,
    ) -> DeviceResult<()> {
        self.launch_grid(key, source, buffers, scalars, [groups, 1, 1])
    }
}
