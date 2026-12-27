use std::collections::HashMap;
use std::env;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use numina::DeviceApi;
use zengpu::{BackendPreference, Instance};

use super::DeviceInfo;
use super::Gpu;
use super::error::{DeviceError, DeviceResult};
use super::gpu_time::GpuTimes;
use super::pool::PoolStats;

impl Gpu {
    /// A private context on the first adapter, apart from the one [`Device`](super::Device)
    /// shares, so a test sees only its own allocations.
    #[cfg(test)]
    pub(crate) fn new() -> DeviceResult<Arc<Self>> {
        Self::with_adapter(0)
    }

    /// Open the `index`-th GPU adapter. Only the [`Device`](super::Device) registry calls
    /// this, so each adapter has one context.
    pub(super) fn with_adapter(index: usize) -> DeviceResult<Arc<Self>> {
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
        let device = Arc::new(adapter.open(zengpu::DeviceRequest::default())?);
        let api = api_of(backend)?;
        let compute_units = device.limits().compute_units;
        Ok(Arc::new_cyclic(|me| Self {
            device,
            _instance: instance,
            backend,
            compute_units,
            api,
            ordinal: index,
            me: me.clone(),
            device_name,
            pipelines: Mutex::new(HashMap::default()),
            pipeline_keys: Mutex::new(HashMap::default()),
            pool: Mutex::new(HashMap::new()),
            metas: Mutex::new(HashMap::default()),
            split_counts: Mutex::new(None),
            pending: Mutex::new(Vec::new()),
            writes: Mutex::new(Vec::new()),
            queue: Mutex::new(Vec::new()),
            times: Mutex::new(GpuTimes::default()),
            host_slots: Mutex::new(Vec::new()),
            host_pinned: Mutex::new(HashMap::new()),
            holds: Mutex::new(HashMap::default()),
            holding: AtomicUsize::new(0),
            stats: PoolStats::default(),
        }))
    }

    /// Number of GPU adapters visible to the preferred backend.
    pub fn adapter_count() -> usize {
        build_instance()
            .map(|(instance, _)| instance.enumerate_adapters().len())
            .unwrap_or(0)
    }
}

fn api_of(backend: BackendPreference) -> DeviceResult<DeviceApi> {
    match backend {
        BackendPreference::Hip => Ok(DeviceApi::Hip),
        BackendPreference::Cuda => Ok(DeviceApi::Cuda),
        BackendPreference::Metal => Ok(DeviceApi::Metal),
        BackendPreference::Vulkan => Ok(DeviceApi::Vulkan),
        backend => Err(DeviceError::UnsupportedBackend { backend }),
    }
}

pub(super) fn infos() -> Vec<DeviceInfo> {
    let Ok((instance, backend)) = build_instance() else {
        return Vec::new();
    };
    let Ok(api) = api_of(backend) else {
        return Vec::new();
    };
    instance
        .enumerate_adapters()
        .iter()
        .enumerate()
        .map(|(ordinal, adapter)| DeviceInfo {
            ordinal,
            name: adapter.info().name.clone(),
            backend: api,
        })
        .collect()
}

/// First backend with a device: HIP, then CUDA (with the `cuda` feature), then Metal, then
/// Vulkan. `CETANA_BACKEND=hip|cuda|metal|vulkan` tries only that one.
fn build_instance() -> zengpu::Result<(Instance, BackendPreference)> {
    let wanted = env::var("CETANA_BACKEND").ok();
    let allowed = |name: &str| wanted.as_deref().is_none_or(|w| w == name);

    if allowed("hip") {
        let instance = Instance::builder().hip().build();
        if instance.unavailable().is_empty() {
            return Ok((instance, BackendPreference::Hip));
        }
    }

    #[cfg(feature = "cuda")]
    if allowed("cuda") {
        let instance = Instance::builder().cuda().build();
        if !instance.enumerate_adapters().is_empty() {
            return Ok((instance, BackendPreference::Cuda));
        }
    }

    if allowed("metal") {
        let instance = Instance::builder().metal().build();
        if !instance.enumerate_adapters().is_empty() {
            return Ok((instance, BackendPreference::Metal));
        }
    }

    if allowed("vulkan") {
        let instance = Instance::builder().vulkan().build();
        if instance.unavailable().is_empty() {
            return Ok((instance, BackendPreference::Vulkan));
        }
    }

    Ok((Instance::builder().build(), BackendPreference::Auto))
}
