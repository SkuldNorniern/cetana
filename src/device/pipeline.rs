#[cfg(test)]
use std::cell::Cell;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::sync::PoisonError;
use std::time::Duration;

use zengpu::shader::create_zsl;
use zengpu::{
    BackendPreference, Bindings, ComputePipelineDesc, DispatchOp, PipelineHandle, Scalar,
    Submission,
};

use super::Gpu;
use super::error::{DeviceError, DeviceResult};
use super::inline::{Inline, MAX_BINDINGS};
use crate::profiler::{count_launches, launch_start, record_launch, tag_launch};

/// A compiled kernel kept alive for the device's lifetime.
pub(super) struct CachedPipeline {
    pub(super) shader: zengpu::ShaderHandle,
    pub(super) pipeline: zengpu::PipelineHandle,
}

/// Identity of a compiled kernel: a static family name, up to two static type names and a
/// number for whatever else changes the source. Copy, so a launch looks its pipeline up
/// without building a string.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Kernel {
    family: &'static str,
    ty: &'static str,
    alt: &'static str,
    variant: u64,
}

impl Kernel {
    pub(crate) const fn new(family: &'static str, ty: &'static str) -> Kernel {
        Kernel {
            family,
            ty,
            alt: "",
            variant: 0,
        }
    }

    /// A second static discriminator, such as an output type.
    pub(crate) const fn alt(mut self, alt: &'static str) -> Kernel {
        self.alt = alt;
        self
    }

    /// Whatever else selects the source, packed into a number.
    pub(crate) const fn with(mut self, variant: u64) -> Kernel {
        self.variant = variant;
        self
    }
}

impl Display for Kernel {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "{}", self.family)?;
        for part in [self.ty, self.alt] {
            if !part.is_empty() {
                write!(f, "_{part}")?;
            }
        }
        if self.variant != 0 {
            write!(f, "_{:x}", self.variant)?;
        }
        Ok(())
    }
}

impl Gpu {
    pub(crate) fn cached_pipeline(&self, key: Kernel) -> Option<PipelineHandle> {
        self.pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .map(|cached| cached.pipeline)
    }

    /// Compiled pipeline for the ZSL text `source` builds, cached under `key`. `source`
    /// runs only when the pipeline is not cached yet.
    pub(crate) fn pipeline_text(
        &self,
        key: Kernel,
        source: impl FnOnce() -> DeviceResult<String>,
        block: [u32; 3],
    ) -> DeviceResult<PipelineHandle> {
        if let Some(pipeline) = self.cached_pipeline(key) {
            return Ok(pipeline);
        }
        let source = source()?;
        let (sh, entry) = create_zsl(self.device.as_dyn(), &source)?;
        let pipeline = self.device.create_compute_pipeline(ComputePipelineDesc {
            shader: sh,
            entry: &entry,
            block,
        })?;
        self.pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                key,
                CachedPipeline {
                    shader: sh,
                    pipeline,
                },
            );
        self.pipeline_keys
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(pipeline, key);
        Ok(pipeline)
    }

    /// Whether `bf16` products can run on wave matrix instructions: the device reports a
    /// `bf16` matrix shape.
    pub(crate) fn bf16_wmma(&self) -> bool {
        self.device
            .compute_caps()
            .mma
            .iter()
            .any(|shape| shape.a == zengpu::DType::Bf16 && shape.b == zengpu::DType::Bf16)
    }

    /// Whether the hand-tiled `bf16` fragment kernels (flash attention, wave gemv) run here:
    /// HIP and CUDA lower ZSL fragments to native wave matrix ops and report a `bf16` shape.
    pub(crate) fn bf16_fragment_kernels(&self) -> bool {
        matches!(
            self.backend,
            BackendPreference::Hip | BackendPreference::Cuda
        ) && self.bf16_wmma()
    }

    /// Backend whose kernel variants this device's launches take.
    pub(crate) fn kernel_backend(&self) -> BackendPreference {
        #[cfg(test)]
        if AS_CUDA.with(Cell::get) {
            return BackendPreference::Cuda;
        }
        self.backend
    }

    /// Whether fragment elements sit where HIP's wave32 layout puts them, as kernels that
    /// read or write single fragment elements assume. CUDA's layout is opaque.
    pub(crate) fn fragment_layout_known(&self) -> bool {
        self.kernel_backend() == BackendPreference::Hip
    }

    pub(super) fn pipeline_name(&self, pipeline: PipelineHandle) -> String {
        self.pipeline_keys
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&pipeline)
            .map_or_else(|| String::from("unknown"), ToString::to_string)
    }

    pub(crate) fn dispatch_profiled(
        &self,
        pipeline: zengpu::PipelineHandle,
        bindings: Bindings<'_>,
        grid: [u32; 3],
    ) -> DeviceResult<()> {
        count_launches(1);
        let traced = launch_start();
        let trace = traced.map_or(0, |_| tag_launch(&self.pipeline_name(pipeline)));
        let op = Queued {
            trace,
            pipeline,
            buffers: Inline::from_slice(0, bindings.buffers)?,
            scalars: Inline::from_slice(Scalar::U32(0), bindings.scalars)?,
            grid,
        };
        self.note_launch(&op);
        let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        queue.push(op);
        let result = if queue.len() >= MAX_QUEUED {
            self.submit_queue(&mut queue).map_err(DeviceError::from)
        } else {
            Ok(())
        };
        if let Some(start) = traced {
            record_launch(self.pipeline_name(pipeline), start);
        }
        result
    }

    pub(super) fn submit_queue(&self, queue: &mut Vec<Queued>) -> zengpu::Result<()> {
        let result = self.submit_ops(queue);
        queue.clear();
        result
    }

    pub(super) fn submit_ops(&self, queued: &[Queued]) -> zengpu::Result<()> {
        if queued.is_empty() {
            return Ok(());
        }
        let ops: Vec<DispatchOp<'_>> = queued
            .iter()
            .map(|q| DispatchOp {
                pipeline: q.pipeline,
                bindings: Bindings {
                    buffers: q.buffers.as_slice(),
                    textures: &[],
                    images: &[],
                    scalars: q.scalars.as_slice(),
                },
                grid: q.grid,
            })
            .collect();
        let submission = if self.times_launches() {
            self.submit_timed(queued, &ops)?
        } else {
            self.device.submit_batch(0, &ops)?
        };
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        pending.push(submission);
        if pending.len() >= MAX_PENDING {
            let writes = wait_all(&mut self.writes.lock().unwrap_or_else(PoisonError::into_inner));
            return writes.and(wait_all(&mut pending));
        }
        Ok(())
    }

    /// Hand every recorded launch to the device. Call before the host touches a buffer.
    pub(crate) fn flush(&self) -> zengpu::Result<()> {
        let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        self.submit_queue(&mut queue)
    }

    /// Block until every launch so far has finished.
    pub fn synchronize(&self) -> DeviceResult<()> {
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

    /// Whether host writes are queued behind launches instead of copied with the device idle:
    /// HIP orders them on its stream, and CUDA makes later launches wait on each upload's event.
    pub(crate) fn queues_host_writes(&self) -> bool {
        matches!(
            self.backend,
            BackendPreference::Hip | BackendPreference::Cuda
        )
    }

    /// Make queued launches safe for a host write that follows. Backends that queue writes
    /// only submit the launches; others wait for them.
    pub(crate) fn write_barrier(&self) -> zengpu::Result<()> {
        if self.queues_host_writes() {
            self.flush()
        } else {
            self.wait_pending()
        }
    }

    /// [`host_barrier`](Self::host_barrier) and then `read`, with launches from other threads
    /// held back until it returns, so none can start using a buffer between the barrier and
    /// the host access. `read` must not launch.
    pub(crate) fn host_exclusive<R>(&self, read: impl FnOnce() -> R) -> zengpu::Result<R> {
        let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        self.submit_queue(&mut queue)?;
        if self.backend != BackendPreference::Hip {
            let writes = wait_all(&mut self.writes.lock().unwrap_or_else(PoisonError::into_inner));
            let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
            writes.and(wait_all(&mut pending))?;
        }
        Ok(read())
    }

    /// [`host_exclusive`](Self::host_exclusive) for a host read. On HIP it first waits for
    /// the launches so far without holding other threads back: HIP would order the copy
    /// behind its stream itself, but its kernels run markedly slower while the host blocks
    /// in a copy behind a deep queue.
    pub(crate) fn host_read<R>(&self, read: impl FnOnce() -> R) -> zengpu::Result<R> {
        if self.backend == BackendPreference::Hip {
            self.wait_pending()?;
        }
        self.host_exclusive(read)
    }

    fn wait_pending(&self) -> zengpu::Result<()> {
        self.flush()?;
        let writes = wait_all(&mut self.writes.lock().unwrap_or_else(PoisonError::into_inner));
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        writes.and(wait_all(&mut pending))
    }
}

#[cfg(test)]
thread_local! {
    static AS_CUDA: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with launches on this thread taking the kernel variants CUDA takes, so tests on
/// another backend cover them.
#[cfg(test)]
pub(crate) fn with_cuda_kernels<R>(f: impl FnOnce() -> R) -> R {
    AS_CUDA.with(|c| c.set(true));
    let r = f();
    AS_CUDA.with(|c| c.set(false));
    r
}

/// A launch waiting in the queue or kept by a recording.
#[derive(Clone, Copy)]
pub(super) struct Queued {
    /// Profiler tag of the launch, 0 when it was not profiled.
    pub(super) trace: u32,
    pub(super) pipeline: PipelineHandle,
    pub(super) buffers: Inline<u32, MAX_BINDINGS>,
    pub(super) scalars: Inline<Scalar, MAX_BINDINGS>,
    pub(super) grid: [u32; 3],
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
