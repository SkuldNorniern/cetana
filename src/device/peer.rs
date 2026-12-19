use std::sync::Arc;

use zengpu::GpuDevice;

use super::{Device, DeviceBuffer, Gpu, Result};

impl Gpu {
    /// True when the backend can copy buffers between `other` and this device directly.
    pub fn can_peer(&self, other: &Gpu) -> bool {
        other
            .device
            .device_ordinal()
            .is_some_and(|ordinal| self.device.can_peer(ordinal))
    }

    /// Copy `src`, which lives on another device, into a new buffer here over the peer link.
    pub fn copy_from_peer(&self, src: &DeviceBuffer) -> Result<DeviceBuffer> {
        let dst = self.alloc_dev_dtype(src.len(), src.dtype())?;
        src.gpu().flush()?;
        self.flush()?;
        self.device.copy_from_peer(
            dst.buf,
            src.gpu().device_ref(),
            src.buf,
            src.byte_size as u64,
        )?;
        Ok(dst)
    }
}

impl Device {
    /// True when both are GPUs with a direct copy path between them.
    pub fn can_peer(&self, other: &Device) -> bool {
        match (self, other) {
            (Device::Gpu(a), Device::Gpu(b)) => !Arc::ptr_eq(a, b) && a.can_peer(b),
            _ => false,
        }
    }
}
