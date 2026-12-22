use std::hash::{BuildHasherDefault, Hasher};

use super::error::{DeviceError, DeviceResult};

/// Most buffers or scalars one launch can bind: a kernel gets at most 32 parameters.
pub(crate) const MAX_BINDINGS: usize = 32;

/// A short list stored in place, for launch arguments that would otherwise take a heap
/// allocation per launch.
#[derive(Clone, Copy)]
pub(crate) struct Inline<T: Copy, const N: usize> {
    items: [T; N],
    len: usize,
}

impl<T: Copy, const N: usize> Inline<T, N> {
    pub(crate) fn new(fill: T) -> Self {
        Inline {
            items: [fill; N],
            len: 0,
        }
    }

    pub(crate) fn from_slice(fill: T, items: &[T]) -> DeviceResult<Self> {
        let mut out = Inline::new(fill);
        out.extend("launch", items.iter().copied())?;
        Ok(out)
    }

    pub(crate) fn push(&mut self, op: &'static str, item: T) -> DeviceResult<()> {
        let slot = self
            .items
            .get_mut(self.len)
            .ok_or(DeviceError::InvalidShape { op })?;
        *slot = item;
        self.len += 1;
        Ok(())
    }

    pub(crate) fn extend(
        &mut self,
        op: &'static str,
        items: impl IntoIterator<Item = T>,
    ) -> DeviceResult<()> {
        items.into_iter().try_for_each(|item| self.push(op, item))
    }

    /// Replace item `at` when it exists.
    pub(crate) fn set(&mut self, at: usize, item: T) {
        if let Some(slot) = self.items[..self.len].get_mut(at) {
            *slot = item;
        }
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        &self.items[..self.len]
    }
}

/// Multiplicative hasher for small integer-like keys; the maps it serves hold trusted
/// keys and sit on the launch path.
#[derive(Default)]
pub(crate) struct FastHasher(u64);

const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let mut word = [0u8; 8];
            word.copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
        for &byte in chunks.remainder() {
            self.write_u64(u64::from(byte));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.write_u64(u64::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }

    fn write_i32(&mut self, value: i32) {
        self.write_u64(value as u32 as u64);
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(SEED);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

pub(crate) type FastBuild = BuildHasherDefault<FastHasher>;
