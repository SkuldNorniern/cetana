use std::env;
use std::ptr;
use std::sync::mpsc::channel;
use std::sync::{Arc, OnceLock, PoisonError};
use std::thread;

use numina::DType;
use zengpu::{
    BackendPreference, BufferCopyOp, GpuDevice, PeerCopyOp, Submission, SubmissionStatus,
};

use super::buffer::elem_bytes;
use super::recording::CaptureFault;
use super::{Device, DeviceBuffer, DeviceError, DeviceResult, Gpu};

const STAGE_CHUNK: usize = 4 << 20;

/// Whether copies between GPUs run on the device's copy queue instead of blocking the host.
/// Set `CETANA_COPY_LANE` to turn it on. On two RX 9060 XTs without a direct link it
/// trains 5 to 15% slower than the blocking copy, because launches that wait for a copy
/// stall the compute queue behind them, so it is off by default.
pub(crate) fn copy_lane_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env::var_os("CETANA_COPY_LANE").is_some())
}
const MAX_HOST_SLOTS: usize = 4;

impl Gpu {
    /// True when the backend can copy buffers between `other` and this device directly.
    pub fn can_peer(&self, other: &Gpu) -> bool {
        other
            .device
            .device_ordinal()
            .is_some_and(|ordinal| self.device.can_peer(ordinal))
    }

    /// Copy `src`, which lives on another device, into a new buffer here. A direct peer link
    /// is used when the backend has one; otherwise the bytes move through reused host slots,
    /// reading chunk `k + 1` from `src` while chunk `k` is written here.
    pub fn copy_from_peer(&self, src: &DeviceBuffer) -> DeviceResult<DeviceBuffer> {
        self.note_fault(CaptureFault::OtherDevice);
        src.gpu().note_fault(CaptureFault::OtherDevice);
        let dst = self.alloc_dev_dtype(src.len(), src.dtype())?;
        self.host_barrier()?;
        if self.queues_peer_copies(src.gpu()) {
            self.queue_peer_copy(&dst, src)?;
            return Ok(dst);
        }
        src.gpu().host_exclusive(|| {
            if self.can_peer(src.gpu()) {
                self.device
                    .copy_from_peer(
                        dst.buf,
                        src.gpu().device_ref(),
                        src.buf,
                        src.byte_size as u64,
                    )
                    .map_err(DeviceError::from)
            } else {
                self.staged_copy(&dst, src)
            }
        })??;
        Ok(dst)
    }

    /// Whether a copy from `source` runs on the device's copy queue, ordered against both
    /// devices' launches by the buffers it touches, instead of blocking the host.
    fn queues_peer_copies(&self, source: &Gpu) -> bool {
        copy_lane_enabled()
            && self.backend == BackendPreference::Hip
            && source.backend == BackendPreference::Hip
    }

    fn queue_peer_copy(&self, dst: &DeviceBuffer, src: &DeviceBuffer) -> DeviceResult<()> {
        let bytes = src.byte_size.min(dst.byte_size) as u64;
        let source = src.gpu();
        let (submission, _) = source.host_exclusive(|| {
            self.device.submit_copy_from_peer(
                0,
                PeerCopyOp {
                    dst: dst.buf,
                    dst_offset: 0,
                    src: src.buf,
                    src_offset: 0,
                    len: bytes,
                },
                source.device_ref(),
                &[],
            )
        })??;
        self.track_copy(submission);
        Ok(())
    }

    /// Keep `submission` until it completes, dropping the ones that already have.
    fn track_copy(&self, submission: Submission) {
        let mut writes = self.writes.lock().unwrap_or_else(PoisonError::into_inner);
        writes.retain(|s| !matches!(s.poll(), Ok(SubmissionStatus::Complete)));
        writes.push(submission);
    }

    /// A new buffer of `dtype` holding `parts` back to back, filled by copies on the copy
    /// queue that run beside launches; later launches that read it wait for them on the GPU.
    /// `None` when this backend cannot queue copies, or a part lives elsewhere.
    pub(crate) fn concat_copies(
        &self,
        parts: &[&DeviceBuffer],
        dtype: DType,
    ) -> DeviceResult<Option<DeviceBuffer>> {
        if self.backend != BackendPreference::Hip
            || parts
                .iter()
                .any(|part| part.dtype != dtype || part.gpu().backend != BackendPreference::Hip)
        {
            return Ok(None);
        }
        let width = elem_bytes(dtype)?;
        let total = parts.iter().map(|part| part.len).sum();
        let out = self.alloc_dev_dtype(total, dtype)?;
        self.note_fault(CaptureFault::OtherDevice);
        self.host_barrier()?;
        let mut at = 0u64;
        for part in parts {
            let len = (part.len * width) as u64;
            if len > 0 {
                let source = part.gpu();
                let submission = if Arc::as_ptr(source) == ptr::from_ref(self) {
                    let copy = BufferCopyOp {
                        src: part.buf,
                        src_offset: 0,
                        dst: out.buf,
                        dst_offset: at,
                        len,
                    };
                    self.device.submit_copy_async(0, &[copy], &[])?.0
                } else {
                    source.note_fault(CaptureFault::OtherDevice);
                    let copy = PeerCopyOp {
                        dst: out.buf,
                        dst_offset: at,
                        src: part.buf,
                        src_offset: 0,
                        len,
                    };
                    source
                        .host_exclusive(|| {
                            self.device
                                .submit_copy_from_peer(0, copy, source.device_ref(), &[])
                        })??
                        .0
                };
                self.track_copy(submission);
            }
            at += len;
        }
        Ok(Some(out))
    }

    fn staged_copy(&self, dst: &DeviceBuffer, src: &DeviceBuffer) -> DeviceResult<()> {
        let total = src.byte_size.min(dst.byte_size);
        let (full_tx, full_rx) = channel::<(usize, Vec<u8>)>();
        let (free_tx, free_rx) = channel::<Vec<u8>>();
        {
            let mut pool = self
                .host_slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for _ in 0..2 {
                let _ = free_tx.send(pool.pop().unwrap_or_default());
            }
        }
        let source = src.gpu();
        let outcome = thread::scope(|scope| {
            let writer = scope.spawn(move || -> DeviceResult<()> {
                for (offset, chunk) in full_rx {
                    let written = self.device.write_buffer(dst.buf, offset as u64, &chunk);
                    let _ = free_tx.send(chunk);
                    written?;
                }
                Ok(())
            });
            let mut read = Ok(());
            for offset in (0..total).step_by(STAGE_CHUNK) {
                let Ok(mut slot) = free_rx.recv() else { break };
                let len = STAGE_CHUNK.min(total - offset);
                slot.resize(len, 0);
                match source
                    .device
                    .read_buffer_into(src.buf, offset as u64, &mut slot)
                {
                    Ok(()) => {
                        if full_tx.send((offset, slot)).is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        read = Err(DeviceError::from(error));
                        break;
                    }
                }
            }
            drop(full_tx);
            let written = writer
                .join()
                .unwrap_or(Err(DeviceError::CopyWorkerPanicked));
            read.and(written)
        });
        let mut pool = self
            .host_slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while let Ok(slot) = free_rx.try_recv() {
            if pool.len() < MAX_HOST_SLOTS {
                pool.push(slot);
            }
        }
        outcome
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
