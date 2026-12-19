use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use zengpu::{
    BackendPreference, Bindings, BufferDesc, BufferUsage, ComputePipelineDesc, Instance,
    MemoryUsage, PipelineHandle, ShaderDesc,
};
use zengpu::shader::ZslShader;

use numina::{BFloat16, DType};

#[derive(Debug)]
pub enum ZenError {
    Execution(String),
}

impl std::fmt::Display for ZenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ZenError::Execution(msg) => write!(f, "zengpu execution error: {msg}"),
        }
    }
}

impl std::error::Error for ZenError {}

pub type Result<T> = std::result::Result<T, ZenError>;

pub(crate) static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DISPATCH_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DOWNLOAD_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ALLOC_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static N_DISPATCH: AtomicU64 = AtomicU64::new(0);

pub(crate) fn prof() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ZEN_PROF").is_ok())
}

pub fn prof_report() -> String {
    let upload_ms = UPLOAD_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let dispatch_ms = DISPATCH_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let download_ms = DOWNLOAD_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let alloc_ms = ALLOC_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let n_dispatch = N_DISPATCH.swap(0, Ordering::Relaxed);
    format!(
        "UPLOAD {upload_ms:.3} ms | DISPATCH {dispatch_ms:.3} ms | DOWNLOAD {download_ms:.3} ms | ALLOC {alloc_ms:.3} ms | dispatch count {n_dispatch}"
    )
}

pub(crate) fn err(s: impl Into<String>) -> ZenError {
    ZenError::Execution(s.into())
}

pub(crate) fn cast_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

pub(crate) fn cast_u8(v: &[u8]) -> &[f32] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const f32, v.len() / 4) }
}

pub(crate) fn elem_bytes(dtype: DType) -> Result<usize> {
    match dtype {
        DType::F32 => Ok(4),
        DType::BF16 => Ok(2),
        _ => Err(err(format!("unsupported resident device dtype: {dtype:?}"))),
    }
}

/// A compiled kernel kept alive for the engine's lifetime.
struct CachedPipeline {
    shader: zengpu::ShaderHandle,
    pipeline: zengpu::PipelineHandle,
}

/// Max recycled buffers kept per size bucket.
const POOL_BUCKET_CAP: usize = 32;

/// An owned device-resident buffer. Free it with [`ZenEngine::free_dev`] (returns it to the
/// pool) — it does NOT free on Drop (no engine handle here).
pub struct DevTensor {
    pub(crate) buf: zengpu::BufferHandle,
    pub(crate) len: usize,
    pub(crate) dtype: DType,
}

impl DevTensor {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

pub struct ZenEngine {
    pub(crate) device: Arc<zengpu::Device>,
    #[allow(dead_code)]
    instance: Instance,
    pub(crate) backend: BackendPreference,
    device_name: String,
    /// Kernel cache keyed by a caller-supplied kernel name. The backend entry-point
    /// name cannot be the key: ZSL emits every HIP kernel as `zsl_kernel`, so keying
    /// on it would silently hand one kernel's pipeline to another. Compiling a shader
    /// goes through hiprtc/naga per call otherwise — orders of magnitude slower than
    /// the kernel itself.
    pipelines: Mutex<HashMap<String, CachedPipeline>>,
    /// Free-list of device buffers keyed by byte size; avoids alloc/free per op and keeps
    /// differently-sized dtype allocations separate.
    pool: Mutex<HashMap<usize, Vec<zengpu::BufferHandle>>>,
}

impl ZenEngine {
    pub fn new() -> Result<Self> {
        Self::with_adapter(0)
    }

    /// Open the `index`-th GPU adapter. Each engine owns one device; for multi-GPU,
    /// create one engine per adapter and drive them from separate threads.
    pub fn with_adapter(index: usize) -> Result<Self> {
        let (instance, backend) = build_instance().map_err(|e| err(format!("ZenGPU init: {e}")))?;
        let adapters = instance.enumerate_adapters();
        if adapters.is_empty() {
            return Err(err("no ZenGPU adapters found"));
        }
        let adapter = adapters.get(index).ok_or_else(|| {
            err(format!(
                "adapter {index} out of range ({} found)",
                adapters.len()
            ))
        })?;
        let device_name = adapter.info().name.clone();
        let device = Arc::new(
            adapter
                .open(zengpu::DeviceRequest::default())
                .map_err(|e| err(format!("open device: {e}")))?,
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

    pub fn device_name(&self) -> String {
        self.device_name.clone()
    }

    pub fn backend(&self) -> BackendPreference {
        self.backend
    }

    pub fn device_ref(&self) -> &dyn zengpu::GpuDevice {
        self.device.as_dyn()
    }

    fn pick<'a>(&self, shader: &'a ZslShader) -> Result<(ShaderDesc<'a>, &'static str)> {
        shader
            .for_backend(self.backend)
            .map_err(|e| err(e.to_string()))
    }

    /// Take a pooled `byte_size` buffer or create one. Callers must return it
    /// with [`Self::recycle`] instead of destroying it.
    pub(crate) fn alloc(&self, byte_size: usize) -> zengpu::Result<zengpu::BufferHandle> {
        if let Some(buf) = self.pool.lock().unwrap().get_mut(&byte_size).and_then(Vec::pop) {
            return Ok(buf);
        }
        let start = prof().then(Instant::now);
        let result = self.device.create_buffer(BufferDesc {
            size: byte_size as u64,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::GpuOnly,
        });
        if let Some(start) = start {
            ALLOC_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        result
    }

    pub(crate) fn recycle(&self, buf: zengpu::BufferHandle, byte_size: usize) {
        let mut pool = self.pool.lock().unwrap();
        let already_pooled = pool
            .values()
            .any(|bucket| bucket.iter().any(|&pooled| pooled == buf));
        debug_assert!(
            !already_pooled,
            "device buffer recycled twice: index={}, generation={}",
            buf.index(),
            buf.generation(),
        );
        // Keep the release-build guard as a last line of defence. Destroying a
        // duplicate here would free the allocation still represented by the
        // first pool entry, so the only safe response is to retain one entry.
        if already_pooled {
            return;
        }
        let bucket = pool.entry(byte_size).or_default();
        if bucket.len() < POOL_BUCKET_CAP {
            bucket.push(buf);
        } else {
            drop(pool);
            self.device.destroy_buffer(buf);
        }
    }

    /// Compiled pipeline for `shader`, building and caching it under `name` on first use.
    pub(crate) fn pipeline_for(
        &self,
        shader: &ZslShader,
        name: &str,
        block: [u32; 3],
    ) -> Result<PipelineHandle> {
        if let Some(cached) = self.pipelines.lock().unwrap().get(name) {
            return Ok(cached.pipeline);
        }
        let (desc, entry) = self.pick(shader)?;
        let sh = self
            .device
            .create_shader(desc)
            .map_err(|e| err(e.to_string()))?;
        let pipeline = self
            .device
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry,
                block,
            })
            .map_err(|e| err(e.to_string()))?;
        self.pipelines.lock().unwrap().insert(
            name.to_owned(),
            CachedPipeline {
                shader: sh,
                pipeline,
            },
        );
        Ok(pipeline)
    }

    /// Compiled raw HIP pipeline, building and caching it under `name` on first use.
    pub(crate) fn pipeline_hip(
        &self,
        name: &str,
        src: &'static str,
        block: [u32; 3],
    ) -> Result<PipelineHandle> {
        if let Some(cached) = self.pipelines.lock().unwrap().get(name) {
            return Ok(cached.pipeline);
        }
        let desc = zengpu::ShaderDesc::hip(src);
        let entry = "zsl_kernel";
        let sh = self
            .device
            .create_shader(desc)
            .map_err(|e| err(e.to_string()))?;
        let pipeline = self
            .device
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry,
                block,
            })
            .map_err(|e| err(e.to_string()))?;
        self.pipelines.lock().unwrap().insert(
            name.to_owned(),
            CachedPipeline {
                shader: sh,
                pipeline,
            },
        );
        Ok(pipeline)
    }

    /// Select the portable ZSL kernel unless HIP has an override and it has not
    /// been disabled for parity testing. Raw and portable variants use distinct
    /// cache keys so an engine can safely compile both.
    pub(crate) fn kernel_pipeline(
        &self,
        name: &'static str,
        zsl: &ZslShader,
        raw_hip: Option<&'static str>,
        block: [u32; 3],
    ) -> Result<PipelineHandle> {
        if self.raw_hip_enabled() && raw_hip.is_some() {
            self.pipeline_hip(name, raw_hip.unwrap(), block)
        } else {
            let name_zsl = format!("{name}_zsl");
            self.pipeline_for(zsl, &name_zsl, block)
        }
    }

    pub(crate) fn raw_hip_enabled(&self) -> bool {
        self.backend == BackendPreference::Hip && std::env::var("ZEN_FORCE_ZSL").is_err()
    }

    pub(crate) fn upload(&self, data: &[f32]) -> zengpu::Result<zengpu::BufferHandle> {
        let buf = self.alloc(data.len() * 4)?;
        let start = prof().then(Instant::now);
        let result = self.device.write_buffer(buf, 0, cast_f32(data));
        if let Some(start) = start {
            UPLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        result?;
        Ok(buf)
    }

    pub(crate) fn download(&self, buf: zengpu::BufferHandle, n: usize) -> zengpu::Result<Vec<f32>> {
        let start = prof().then(Instant::now);
        let result = self.device.read_buffer(buf, 0, (n * 4) as u64);
        if let Some(start) = start {
            DOWNLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let raw = result?;
        Ok(cast_u8(&raw).to_vec())
    }

    pub fn upload_dev(&self, data: &[f32]) -> Result<DevTensor> {
        let buf = self.upload(data).map_err(|e| err(e.to_string()))?;
        Ok(DevTensor {
            buf,
            len: data.len(),
            dtype: DType::F32,
        })
    }

    pub fn upload_dev_bf16(&self, data: &[f32]) -> Result<DevTensor> {
        let converted: Vec<BFloat16> = data.iter().copied().map(BFloat16::from_f32).collect();
        let payload = unsafe {
            std::slice::from_raw_parts(converted.as_ptr() as *const u8, converted.len() * 2)
        };
        let tensor = self.alloc_dev_dtype(data.len(), DType::BF16)?;
        let start = prof().then(Instant::now);
        let result = self.device.write_buffer(tensor.buf, 0, payload);
        if let Some(start) = start {
            UPLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if let Err(error) = result {
            self.free_dev(tensor);
            return Err(err(error.to_string()));
        }
        Ok(tensor)
    }

    pub fn alloc_dev(&self, len: usize) -> Result<DevTensor> {
        self.alloc_dev_dtype(len, DType::F32)
    }

    pub fn alloc_dev_dtype(&self, len: usize, dtype: DType) -> Result<DevTensor> {
        let byte_size = len
            .checked_mul(elem_bytes(dtype)?)
            .ok_or_else(|| err("device allocation size overflow"))?;
        let buf = self.alloc(byte_size).map_err(|e| err(e.to_string()))?;
        Ok(DevTensor { buf, len, dtype })
    }

    pub fn download_dev(&self, t: &DevTensor) -> Result<Vec<f32>> {
        self.download_dev_f32(t)
    }

    pub fn download_dev_f32(&self, t: &DevTensor) -> Result<Vec<f32>> {
        if t.dtype == DType::F32 {
            return self.download(t.buf, t.len).map_err(|e| err(e.to_string()));
        }
        if t.dtype != DType::BF16 {
            return Err(err(format!("unsupported resident device dtype: {:?}", t.dtype)));
        }
        let start = prof().then(Instant::now);
        let result = self.device.read_buffer(t.buf, 0, (t.len * 2) as u64);
        if let Some(start) = start {
            DOWNLOAD_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let raw = result.map_err(|e| err(e.to_string()))?;
        Ok(raw
            .chunks_exact(2)
            .map(|bytes| f32::from_bits((u16::from_le_bytes([bytes[0], bytes[1]]) as u32) << 16))
            .collect())
    }

    pub fn free_dev(&self, t: DevTensor) {
        let byte_size = t.len * elem_bytes(t.dtype).expect("DevTensor has supported dtype");
        self.recycle(t.buf, byte_size);
    }

    pub(crate) fn dispatch_profiled(
        &self,
        pipeline: zengpu::PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> Result<()> {
        let start = prof().then(Instant::now);
        let result = self.device.dispatch(pipeline, bindings, grid);
        if let Some(start) = start {
            DISPATCH_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            N_DISPATCH.fetch_add(1, Ordering::Relaxed);
        }
        result.map_err(|e| err(e.to_string()))
    }
}

impl Drop for ZenEngine {
    fn drop(&mut self) {
        let mut destroyed = HashSet::new();
        for bucket in self.pool.lock().unwrap().drain() {
            for buf in bucket.1 {
                if destroyed.insert(buf) {
                    self.device.destroy_buffer(buf);
                }
            }
        }
        for (_, cached) in self.pipelines.lock().unwrap().drain() {
            self.device.destroy_pipeline(cached.pipeline);
            self.device.destroy_shader(cached.shader);
        }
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

