use std::collections::HashMap;
use std::env;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex, OnceLock};

use numina::DeviceApi;
use zengpu::{BackendPreference, DeviceRef, Instance};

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
        Self::with_adapter(None, 0)
    }

    /// Open the `index`-th adapter of `api`, or of the preferred backend when `None`. Only
    /// the [`Device`](super::Device) registry calls this, so each adapter has one context.
    pub(super) fn with_adapter(api: Option<DeviceApi>, index: usize) -> DeviceResult<Arc<Self>> {
        let (instance, backend) = build_instance(api)?;
        let found = api_of(backend)?;
        if api.is_some_and(|api| api != found) {
            return Err(DeviceError::NoAdapter);
        }
        let adapters = instance.enumerate_adapters();
        if adapters.is_empty() {
            return Err(DeviceError::NoAdapter);
        }
        let adapter = adapters.get(index).ok_or(DeviceError::AdapterOutOfRange {
            index,
            found: adapters.len(),
        })?;
        let device_name = adapter.info().name.clone();
        let device = Arc::clone(adapter.open_default()?.shared());
        let api = found;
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
        build_instance(None)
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

/// The preferred backend, as [`build_instance`] picks it on first call.
pub(super) fn preferred_api() -> DeviceResult<DeviceApi> {
    static PREFERRED: OnceLock<Option<DeviceApi>> = OnceLock::new();
    PREFERRED
        .get_or_init(|| {
            build_instance(None)
                .ok()
                .and_then(|(_, backend)| api_of(backend).ok())
        })
        .ok_or(DeviceError::NoAdapter)
}

pub(super) fn infos() -> Vec<DeviceInfo> {
    let Ok((instance, backend)) = build_instance(None) else {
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
/// Vulkan. `CETANA_BACKEND=hip|cuda|metal|vulkan` tries only that one, and so does `api`,
/// over the variable.
fn build_instance(api: Option<DeviceApi>) -> zengpu::Result<(Instance, BackendPreference)> {
    let from_env = env::var("CETANA_BACKEND").ok();
    let wanted = match api {
        Some(DeviceApi::Hip) => Some("hip"),
        Some(DeviceApi::Cuda) => Some("cuda"),
        Some(DeviceApi::Metal) => Some("metal"),
        Some(DeviceApi::Vulkan) => Some("vulkan"),
        Some(_) => Some(""),
        None => from_env.as_deref(),
    };
    let allowed = |name: &str| wanted.is_none_or(|w| w == name);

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
