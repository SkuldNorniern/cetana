use std::sync::{Arc, Mutex};
use std::collections::HashMap;

use zengpu::{BackendPreference, Instance};

use super::error::{DeviceError, Result};
use super::ZenEngine;

impl ZenEngine {
    pub fn new() -> Result<Self> {
        Self::with_adapter(0)
    }

    /// Open the `index`-th GPU adapter. Each engine owns one device; for multi-GPU,
    /// create one engine per adapter and drive them from separate threads.
    pub fn with_adapter(index: usize) -> Result<Self> {
        let (instance, backend) = build_instance()?;
        let adapters = instance.enumerate_adapters();
        if adapters.is_empty() {
            return Err(DeviceError::NoAdapter);
        }
        let adapter = adapters.get(index).ok_or(DeviceError::AdapterOutOfRange {
            index,
            found: adapters.len(),
        })?;
        let device_name = adapter.info().name.clone();
        let device = Arc::new(
            adapter.open(zengpu::DeviceRequest::default())?,
        );
        Ok(Self {
            device,
            instance,
            backend,
            device_name,
            pipelines: Mutex::new(HashMap::new()),
            pool: Mutex::new(HashMap::new()),
        })
    }

    /// Number of GPU adapters visible to the preferred backend.
    pub fn adapter_count() -> usize {
        build_instance()
            .map(|(instance, _)| instance.enumerate_adapters().len())
            .unwrap_or(0)
    }
}

fn build_instance() -> zengpu::Result<(Instance, BackendPreference)> {
    let b = Instance::builder();

    if let Ok(b) = b.try_hip() {
        return Ok((b.build(), BackendPreference::Hip));
    }

    let b = Instance::builder();
    if let Ok(b) = b.try_vulkan() {
        return Ok((b.build(), BackendPreference::Vulkan));
    }

    let b = Instance::builder();
    Ok((b.build(), BackendPreference::Auto))
}
