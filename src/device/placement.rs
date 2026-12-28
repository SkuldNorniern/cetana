use std::fmt::{Debug, Formatter, Result as FmtResult};
#[cfg(feature = "gpu")]
use std::sync::Arc;

use numina::{DeviceApi, Location};

#[cfg(feature = "gpu")]
use super::DeviceError;
#[cfg(feature = "gpu")]
use super::Gpu;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub backend: DeviceApi,
}

#[derive(Clone)]
pub enum Device {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu(Arc<Gpu>),
}

impl Device {
    pub fn cpu() -> Self {
        Device::Cpu
    }

    #[cfg(feature = "gpu")]
    pub fn gpu(ordinal: usize) -> Result<Self, DeviceError> {
        registry::open(None, ordinal).map(Device::Gpu)
    }

    /// The `ordinal`-th adapter of the backend `api`, whatever `CETANA_BACKEND` says, so one
    /// process can hold devices of several backends.
    #[cfg(feature = "gpu")]
    pub fn gpu_on(api: DeviceApi, ordinal: usize) -> Result<Self, DeviceError> {
        registry::open(Some(api), ordinal).map(Device::Gpu)
    }

    #[cfg(feature = "gpu")]
    pub fn default_gpu() -> Result<Self, DeviceError> {
        Self::gpu(0)
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self, Device::Cpu)
    }

    pub fn location(&self) -> Location {
        match self {
            Device::Cpu => Location::Host,
            #[cfg(feature = "gpu")]
            Device::Gpu(gpu) => Location::Device {
                api: gpu.api(),
                ordinal: gpu.ordinal() as u32,
            },
        }
    }
}

impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Device::Cpu, Device::Cpu) => true,
            #[cfg(feature = "gpu")]
            (Device::Gpu(a), Device::Gpu(b)) => Arc::ptr_eq(a, b),
            #[cfg(feature = "gpu")]
            _ => false,
        }
    }
}

impl Debug for Device {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Device::Cpu => write!(f, "Device::Cpu"),
            #[cfg(feature = "gpu")]
            Device::Gpu(gpu) => write!(f, "Device::Gpu({}:{})", gpu.api(), gpu.ordinal()),
        }
    }
}

pub fn devices() -> Vec<DeviceInfo> {
    #[cfg(feature = "gpu")]
    {
        super::adapter::infos()
    }
    #[cfg(not(feature = "gpu"))]
    {
        Vec::new()
    }
}

#[cfg(feature = "gpu")]
mod registry {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

    use numina::DeviceApi;

    use super::{DeviceError, Gpu};
    use crate::device::adapter::preferred_api;

    type Open = HashMap<(DeviceApi, usize), Weak<Gpu>>;

    static OPEN: OnceLock<Mutex<Open>> = OnceLock::new();

    pub(super) fn open(api: Option<DeviceApi>, ordinal: usize) -> Result<Arc<Gpu>, DeviceError> {
        let key = (
            match api {
                Some(api) => api,
                None => preferred_api()?,
            },
            ordinal,
        );
        let mut open = OPEN
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(gpu) = open.get(&key).and_then(Weak::upgrade) {
            return Ok(gpu);
        }
        let gpu = Gpu::with_adapter(Some(key.0), ordinal)?;
        open.insert(key, Arc::downgrade(&gpu));
        Ok(gpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_device_is_host() {
        assert_eq!(Device::cpu().location(), Location::Host);
        assert!(Device::cpu().is_cpu());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_devices_are_shared_per_ordinal() {
        let Some(info) = devices().into_iter().next() else {
            println!("skipping gpu_devices_are_shared_per_ordinal: no adapter");
            return;
        };
        let a = Device::gpu(info.ordinal).unwrap();
        let b = Device::default_gpu().unwrap();
        assert_eq!(a, b);
        assert_eq!(a, Device::gpu_on(info.backend, info.ordinal).unwrap());
        assert_eq!(
            a.location(),
            Location::Device {
                api: info.backend,
                ordinal: info.ordinal as u32
            }
        );
        assert!(matches!(
            Device::gpu(usize::MAX),
            Err(DeviceError::AdapterOutOfRange { .. })
        ));
    }
}
