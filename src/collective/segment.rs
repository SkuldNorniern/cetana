use std::sync::atomic::AtomicU32;
use std::time::Duration;

#[cfg(not(unix))]
use super::error::{CollectiveError, CollectiveResult};

/// Header words a segment's two ends synchronise through, by byte offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Word {
    /// Slots the producer has published, wrapping.
    Head = 64,
    HeadWaiting = 68,
    /// Slots the consumer has released, wrapping.
    Tail = 128,
    TailWaiting = 132,
    /// Non-zero once either end has gone away.
    Closed = 192,
}

const MAGIC: u64 = u64::from_le_bytes(*b"CTNSHM01");
const MAGIC_AT: usize = 0;
const VERSION: u32 = 1;
const VERSION_AT: usize = 8;
const SLOTS_AT: usize = 12;
const SLOT_BYTES_AT: usize = 16;
const META_AT: usize = 256;
const DATA_AT: usize = 4096;
const PAGE: usize = 4096;
pub(super) const MIN_SLOTS: usize = 2;
pub(super) const MAX_SLOTS: usize = 64;
const MIN_SLOT_BYTES: usize = PAGE;
const MAX_SLOT_BYTES: usize = 64 << 20;

/// A ring of `slots` slots of `slot_bytes` each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    pub(super) slots: usize,
    pub(super) slot_bytes: usize,
}

impl Layout {
    pub(super) fn valid(&self) -> bool {
        (MIN_SLOTS..=MAX_SLOTS).contains(&self.slots)
            && (MIN_SLOT_BYTES..=MAX_SLOT_BYTES).contains(&self.slot_bytes)
            && self.slot_bytes % PAGE == 0
    }

    fn size(&self) -> usize {
        DATA_AT + self.slots * self.slot_bytes
    }
}

#[cfg(unix)]
pub(super) use mapped::Segment;

#[cfg(unix)]
mod mapped {
    use std::ffi::c_void;
    use std::io::{Error as IoError, ErrorKind};
    use std::ptr::{NonNull, copy_nonoverlapping, null_mut};
    use std::slice::from_raw_parts;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    use rustix::fd::OwnedFd;
    use rustix::fs::{Mode, fstat, ftruncate};
    use rustix::io::Errno;
    use rustix::mm::{MapFlags, ProtFlags, mmap, munmap};
    use rustix::process::geteuid;
    use rustix::shm::{self, OFlags};

    use super::{
        DATA_AT, Layout, MAGIC, MAGIC_AT, META_AT, SLOT_BYTES_AT, SLOTS_AT, VERSION, VERSION_AT,
        Word,
    };
    use crate::collective::error::{CollectiveError, CollectiveResult, IoContext, ShmField};

    fn os(error: Errno) -> CollectiveError {
        CollectiveError::Io {
            kind: IoError::from(error).kind(),
            context: IoContext::SharedMemory,
        }
    }

    const fn corrupt(field: ShmField) -> CollectiveError {
        CollectiveError::ShmCorrupt { field }
    }

    /// A POSIX shared-memory object mapped read-write. The end that created it unlinks the
    /// name on [`unlink`](Self::unlink) or drop; the mapping lives until drop.
    pub(in crate::collective) struct Segment {
        base: NonNull<u8>,
        layout: Layout,
        name: Option<String>,
    }

    // SAFETY: the mapping is owned by this value alone and every access through it goes
    // through atomics or slot ranges the ring protocol hands to one side at a time.
    unsafe impl Send for Segment {}

    impl Segment {
        /// Create `name` exclusively with mode 0600, size it for `layout` and write the header.
        pub(in crate::collective) fn create(name: &str, layout: Layout) -> CollectiveResult<Self> {
            if !layout.valid() {
                return Err(CollectiveError::BadShmLayout {
                    slots: layout.slots,
                    slot_bytes: layout.slot_bytes,
                });
            }
            let fd = shm::open(
                name,
                OFlags::CREATE | OFlags::EXCL | OFlags::RDWR,
                Mode::RUSR | Mode::WUSR,
            )
            .map_err(os)?;
            let segment = ftruncate(&fd, layout.size() as u64)
                .map_err(os)
                .and_then(|()| map(&fd, layout));
            let base = match segment {
                Ok(base) => base,
                Err(error) => {
                    let _ = shm::unlink(name);
                    return Err(error);
                }
            };
            let segment = Self {
                base,
                layout,
                name: Some(name.to_owned()),
            };
            segment.word64(MAGIC_AT).store(MAGIC, Ordering::Release);
            segment.word32(VERSION_AT).store(VERSION, Ordering::Release);
            segment
                .word32(SLOTS_AT)
                .store(layout.slots as u32, Ordering::Release);
            segment
                .word64(SLOT_BYTES_AT)
                .store(layout.slot_bytes as u64, Ordering::Release);
            Ok(segment)
        }

        /// Map `name`, created by a peer of this user for `layout`, after checking its
        /// owner, mode, size and header.
        pub(in crate::collective) fn open(name: &str, layout: Layout) -> CollectiveResult<Self> {
            if !layout.valid() {
                return Err(corrupt(ShmField::Layout));
            }
            let fd = shm::open(name, OFlags::RDWR, Mode::empty()).map_err(os)?;
            let stat = fstat(&fd).map_err(os)?;
            if stat.st_uid != geteuid().as_raw() || stat.st_mode & 0o077 != 0 {
                return Err(corrupt(ShmField::Owner));
            }
            if u64::try_from(stat.st_size).ok() != Some(layout.size() as u64) {
                return Err(corrupt(ShmField::Size));
            }
            let segment = Self {
                base: map(&fd, layout)?,
                layout,
                name: None,
            };
            if segment.word64(MAGIC_AT).load(Ordering::Acquire) != MAGIC {
                return Err(corrupt(ShmField::Magic));
            }
            if segment.word32(VERSION_AT).load(Ordering::Acquire) != VERSION
                || segment.word32(SLOTS_AT).load(Ordering::Acquire) as usize != layout.slots
                || segment.word64(SLOT_BYTES_AT).load(Ordering::Acquire) != layout.slot_bytes as u64
            {
                return Err(corrupt(ShmField::Layout));
            }
            for word in [Word::Head, Word::Tail, Word::Closed] {
                if segment.word(word).load(Ordering::Acquire) != 0 {
                    return Err(corrupt(ShmField::Counter));
                }
            }
            Ok(segment)
        }

        pub(in crate::collective) fn layout(&self) -> Layout {
            self.layout
        }

        /// Remove the name so nothing is left behind once both ends drop their mapping.
        pub(in crate::collective) fn unlink(&mut self) -> CollectiveResult<()> {
            match self.name.take() {
                Some(name) => shm::unlink(name.as_str()).map_err(os),
                None => Ok(()),
            }
        }

        fn word32(&self, at: usize) -> &AtomicU32 {
            // SAFETY: every offset used is a multiple of 4 inside the header page of a live,
            // page-aligned mapping, and the peer touches these words only atomically.
            unsafe { AtomicU32::from_ptr(self.base.as_ptr().add(at).cast()) }
        }

        fn word64(&self, at: usize) -> &AtomicU64 {
            // SAFETY: as for `word32`, with offsets that are multiples of 8.
            unsafe { AtomicU64::from_ptr(self.base.as_ptr().add(at).cast()) }
        }

        pub(in crate::collective) fn word(&self, word: Word) -> &AtomicU32 {
            self.word32(word as usize)
        }

        /// Length and tag words describing slot `index`.
        pub(in crate::collective) fn meta(
            &self,
            index: usize,
        ) -> CollectiveResult<(&AtomicU32, &AtomicU32)> {
            if index >= self.layout.slots {
                return Err(corrupt(ShmField::Counter));
            }
            let at = META_AT + 8 * index;
            Ok((self.word32(at), self.word32(at + 4)))
        }

        fn slot_ptr(&self, index: usize, len: usize) -> CollectiveResult<*mut u8> {
            if index >= self.layout.slots {
                return Err(corrupt(ShmField::Counter));
            }
            if len > self.layout.slot_bytes {
                return Err(corrupt(ShmField::Length));
            }
            // SAFETY: index and len were checked against the layout the mapping was sized for.
            Ok(unsafe {
                self.base
                    .as_ptr()
                    .add(DATA_AT + index * self.layout.slot_bytes)
            })
        }

        /// The first `len` bytes of slot `index`, which the producer has published and will
        /// not touch until the consumer releases it.
        pub(in crate::collective) fn slot(
            &self,
            index: usize,
            len: usize,
        ) -> CollectiveResult<&[u8]> {
            let ptr = self.slot_ptr(index, len)?;
            // SAFETY: the range lies inside the mapping, which outlives the borrow of self.
            Ok(unsafe { from_raw_parts(ptr, len) })
        }

        /// Copy `data` into slot `index`, which the consumer has released.
        pub(in crate::collective) fn fill(
            &mut self,
            index: usize,
            data: &[u8],
        ) -> CollectiveResult<()> {
            let ptr = self.slot_ptr(index, data.len())?;
            // SAFETY: the destination lies inside the mapping and cannot overlap `data`, a
            // slice this process owns outside it.
            unsafe { copy_nonoverlapping(data.as_ptr(), ptr, data.len()) };
            Ok(())
        }
    }

    fn map(fd: &OwnedFd, layout: Layout) -> CollectiveResult<NonNull<u8>> {
        // SAFETY: a fresh shared mapping chosen by the kernel overlaps nothing in this
        // process; the fd is sized to `layout.size()` and the mapping is undone in Drop.
        let ptr = unsafe {
            mmap(
                null_mut(),
                layout.size(),
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::SHARED,
                fd,
                0,
            )
        }
        .map_err(os)?;
        NonNull::new(ptr.cast()).ok_or(CollectiveError::Io {
            kind: ErrorKind::OutOfMemory,
            context: IoContext::SharedMemory,
        })
    }

    impl Drop for Segment {
        fn drop(&mut self) {
            let _ = self.unlink();
            // SAFETY: base and size are exactly what mmap returned and nothing borrows the
            // mapping once the owner is dropped.
            let _ = unsafe { munmap(self.base.as_ptr().cast::<c_void>(), self.layout.size()) };
        }
    }
}

/// Stand-in on platforms without POSIX shared memory; it can never be built.
#[cfg(not(unix))]
pub(super) enum Segment {}

#[cfg(not(unix))]
impl Segment {
    pub(super) fn create(_: &str, _: Layout) -> CollectiveResult<Self> {
        Err(CollectiveError::ShmUnsupported)
    }

    pub(super) fn open(_: &str, _: Layout) -> CollectiveResult<Self> {
        Err(CollectiveError::ShmUnsupported)
    }

    pub(super) fn layout(&self) -> Layout {
        match *self {}
    }

    pub(super) fn unlink(&mut self) -> CollectiveResult<()> {
        match *self {}
    }

    pub(super) fn word(&self, _: Word) -> &AtomicU32 {
        match *self {}
    }

    pub(super) fn meta(&self, _: usize) -> CollectiveResult<(&AtomicU32, &AtomicU32)> {
        match *self {}
    }

    pub(super) fn slot(&self, _: usize, _: usize) -> CollectiveResult<&[u8]> {
        match *self {}
    }

    pub(super) fn fill(&mut self, _: usize, _: &[u8]) -> CollectiveResult<()> {
        match *self {}
    }
}

/// Sleep until `word` may no longer hold `seen`, at most `timeout`. Spurious returns are fine.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(super) fn wait(word: &AtomicU32, seen: u32, timeout: Duration) {
    use rustix::thread::futex::{self, Flags, Timespec};
    let timeout = Timespec {
        tv_sec: timeout.as_secs().try_into().unwrap_or(i64::MAX),
        tv_nsec: timeout.subsec_nanos().into(),
    };
    let _ = futex::wait(word, Flags::empty(), seen, Some(&timeout));
}

/// Wake a thread, in any process, sleeping in [`wait`] on `word`.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(super) fn wake(word: &AtomicU32) {
    use rustix::thread::futex::{self, Flags};
    let _ = futex::wake(word, Flags::empty(), 1);
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(super) fn wait(_: &AtomicU32, _: u32, timeout: Duration) {
    use std::thread::sleep;
    sleep(timeout.min(Duration::from_micros(200)));
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(super) fn wake(_: &AtomicU32) {}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use std::sync::atomic::Ordering;

    use rustix::fs::{Mode, ftruncate};
    use rustix::shm::{self, OFlags};

    use super::*;
    use crate::collective::error::{CollectiveError, CollectiveResult, ShmField};
    use crate::collective::handshake::link_id;

    fn fresh_name() -> String {
        let id: String = link_id()
            .unwrap()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        format!("/cetana-test-{id}")
    }

    fn field(result: CollectiveResult<Segment>) -> Option<ShmField> {
        match result {
            Err(CollectiveError::ShmCorrupt { field }) => Some(field),
            _ => None,
        }
    }

    #[test]
    fn bad_header_values_are_rejected() {
        let layout = Layout {
            slots: 2,
            slot_bytes: 8192,
        };
        let same_size = Layout {
            slots: 4,
            slot_bytes: 4096,
        };
        let name = fresh_name();
        let mut created = Segment::create(&name, layout).unwrap();
        let bigger = Layout { slots: 3, ..layout };
        assert_eq!(field(Segment::open(&name, bigger)), Some(ShmField::Size));
        assert_eq!(
            field(Segment::open(&name, same_size)),
            Some(ShmField::Layout)
        );
        created.word(Word::Tail).store(1, Ordering::SeqCst);
        assert_eq!(field(Segment::open(&name, layout)), Some(ShmField::Counter));
        created.word(Word::Tail).store(0, Ordering::SeqCst);
        assert!(Segment::open(&name, layout).is_ok());
        created.unlink().unwrap();

        let blank = fresh_name();
        let fd = shm::open(
            blank.as_str(),
            OFlags::CREATE | OFlags::EXCL | OFlags::RDWR,
            Mode::RUSR | Mode::WUSR,
        )
        .unwrap();
        ftruncate(&fd, layout.size() as u64).unwrap();
        let opened = field(Segment::open(&blank, layout));
        shm::unlink(blank.as_str()).unwrap();
        assert_eq!(opened, Some(ShmField::Magic));
    }
}
