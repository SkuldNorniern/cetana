use zengpu::hal::{Bindings, Scalar};

use crate::device::{
    DeviceBuffer, DeviceError, DeviceResult, Gpu, Inline, Kernel, MAX_BINDINGS, Source,
};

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
    pub(crate) fn launch_grid<S: Into<Source>>(
        &self,
        key: Kernel,
        source: impl FnOnce() -> DeviceResult<S>,
        buffers: &[&DeviceBuffer],
        scalars: &[Scalar],
        grid: [u32; 3],
    ) -> DeviceResult<()> {
        let pipeline = self.pipeline(key, source)?;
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

    /// Run a kernel with one workgroup of [`BLOCK`] threads per group over dense buffers.
    pub(crate) fn launch_groups<S: Into<Source>>(
        &self,
        key: Kernel,
        source: impl FnOnce() -> DeviceResult<S>,
        buffers: &[&DeviceBuffer],
        scalars: &[Scalar],
        groups: u32,
    ) -> DeviceResult<()> {
        self.launch_grid(key, source, buffers, scalars, [groups, 1, 1])
    }
}
