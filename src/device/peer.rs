use std::sync::mpsc::channel;
use std::sync::{Arc, PoisonError};
use std::thread;
use std::time::Duration;

use zengpu::hal::PeerCopyOp;

use super::recording::CaptureFault;
use super::{Device, DeviceBuffer, DeviceError, DeviceResult, Gpu};

const STAGE_CHUNK: usize = 4 << 20;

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
        src.gpu().host_exclusive(|| {
            if self.can_peer(src.gpu()) {
                let copy = PeerCopyOp::new(src.buf, dst.buf, src.byte_size as u64);
                let done = self
                    .device
                    .copy_from_peer(copy, src.gpu().device_ref(), &[])?;
                Ok(self.device.wait(done, Duration::MAX)?)
            } else {
                self.staged_copy(&dst, src)
            }
        })??;
        Ok(dst)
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
