use std::env;
use std::sync::PoisonError;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use zengpu::shader::create_zsl;
use zengpu::{
    BackendPreference, Bindings, ComputePipelineDesc, DispatchOp, PipelineHandle, Scalar,
    Submission,
};

use super::Gpu;
use super::error::{DeviceError, Result};
use super::profile::{DISPATCH_NS, LAUNCHES, N_DISPATCH, prof, record_kernel};

/// A compiled kernel kept alive for the device's lifetime.
pub(super) struct CachedPipeline {
    pub(super) shader: zengpu::ShaderHandle,
    pub(super) pipeline: zengpu::PipelineHandle,
}

impl Gpu {
    pub(crate) fn cached_pipeline(&self, name: &str) -> Option<PipelineHandle> {
        self.pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
            .map(|cached| cached.pipeline)
    }

    /// Compiled pipeline for ZSL `source` built at run time, cached under `name`.
    pub(crate) fn pipeline_text(
        &self,
        name: &str,
        source: &str,
        block: [u32; 3],
    ) -> Result<PipelineHandle> {
        if let Some(cached) = self
            .pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
        {
            return Ok(cached.pipeline);
        }
        let (sh, entry) = create_zsl(self.device.as_dyn(), source)?;
        let pipeline = self.device.create_compute_pipeline(ComputePipelineDesc {
            shader: sh,
            entry: &entry,
            block,
        })?;
        self.pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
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
        src: &str,
        block: [u32; 3],
    ) -> Result<PipelineHandle> {
        if let Some(cached) = self
            .pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
        {
            return Ok(cached.pipeline);
        }
        let desc = zengpu::ShaderDesc::hip(src);
        let entry = "zsl_kernel";
        let sh = self.device.create_shader(desc)?;
        let pipeline = self.device.create_compute_pipeline(ComputePipelineDesc {
            shader: sh,
            entry,
            block,
        })?;
        self.pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                name.to_owned(),
                CachedPipeline {
                    shader: sh,
                    pipeline,
                },
            );
        Ok(pipeline)
    }

    /// Whether `bf16` products can run on the raw HIP wave-matrix kernel: a HIP device with
    /// matrix units. `ZEN_FORCE_ZSL` selects the portable kernel instead.
    pub(crate) fn bf16_wmma(&self) -> bool {
        self.backend == BackendPreference::Hip
            && !self.device.compute_caps().mma.is_empty()
            && env::var("ZEN_FORCE_ZSL").is_err()
    }

    fn pipeline_name(&self, pipeline: PipelineHandle) -> String {
        self.pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|(_, cached)| cached.pipeline == pipeline)
            .map_or_else(|| String::from("unknown"), |(name, _)| name.clone())
    }

    pub(crate) fn dispatch_profiled(
        &self,
        pipeline: zengpu::PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> Result<()> {
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
        if !prof() {
            let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
            queue.push(Queued {
                pipeline,
                buffers: bindings.buffers.to_vec(),
                scalars: bindings.scalars.to_vec(),
                grid,
            });
            if queue.len() >= MAX_QUEUED {
                return self.submit_queue(&mut queue).map_err(DeviceError::from);
            }
            return Ok(());
        }
        let start = Instant::now();
        let result = self.device.dispatch(pipeline, bindings, grid);
        DISPATCH_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        N_DISPATCH.fetch_add(1, Ordering::Relaxed);
        record_kernel(
            self.pipeline_name(pipeline),
            start.elapsed().as_nanos() as u64,
        );
        result.map_err(DeviceError::from)
    }

    fn submit_queue(&self, queue: &mut Vec<Queued>) -> zengpu::Result<()> {
        if queue.is_empty() {
            return Ok(());
        }
        let ops: Vec<DispatchOp<'_>> = queue
            .iter()
            .map(|q| DispatchOp {
                pipeline: q.pipeline,
                bindings: Bindings {
                    buffers: &q.buffers,
                    textures: &[],
                    images: &[],
                    scalars: &q.scalars,
                },
                grid: q.grid,
            })
            .collect();
        let result = self.device.submit_batch(0, &ops);
        drop(ops);
        queue.clear();
        let submission = result?;
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        pending.push(submission);
        if pending.len() >= MAX_PENDING {
            return wait_all(&mut pending);
        }
        Ok(())
    }

    /// Hand every recorded launch to the device. Call before the host touches a buffer.
    pub(crate) fn flush(&self) -> zengpu::Result<()> {
        let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        self.submit_queue(&mut queue)
    }

    /// Block until every launch so far has finished.
    pub fn synchronize(&self) -> Result<()> {
        Ok(self.wait_pending()?)
    }

    /// Make queued launches safe for the host to read or write buffers they use. HIP orders
    /// host access behind its stream; other backends refuse access to buffers in flight.
    pub(crate) fn host_barrier(&self) -> zengpu::Result<()> {
        if self.backend == BackendPreference::Hip {
            self.flush()
        } else {
            self.wait_pending()
        }
    }

    fn wait_pending(&self) -> zengpu::Result<()> {
        self.flush()?;
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        wait_all(&mut pending)
    }
}

/// A launch waiting in the queue.
pub(super) struct Queued {
    pipeline: PipelineHandle,
    buffers: Vec<u32>,
    scalars: Vec<Scalar>,
    grid: [u32; 3],
}

const MAX_QUEUED: usize = 64;
const MAX_PENDING: usize = 32;

fn wait_all(pending: &mut Vec<Submission>) -> zengpu::Result<()> {
    let result = match pending.last() {
        Some(last) => last.wait(Duration::MAX),
        None => Ok(()),
    };
    let rest: zengpu::Result<()> = pending.drain(..).try_for_each(|s| s.wait(Duration::MAX));
    result.and(rest)
}
