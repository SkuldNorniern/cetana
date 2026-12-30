use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;

use numina::cpu;
use numina::{Array, ArrayView, DType, Element, Layout, Location, NdArray, Shape};

use super::error::{TensorError, TensorResult};
#[cfg(feature = "gpu")]
use super::peer;
use super::strided_copy;
use crate::device::Device;
use crate::tensor::Storage;
use crate::trace::Tag;
use crate::trace::{Op, forbid_read, record};

/// Dtype-erased strided tensor over shared host or device storage.
///
/// Clones and views share storage; data is only copied by explicit movement or by
/// operations that produce new values.
#[derive(Clone)]
pub struct Tensor {
    pub(super) storage: Arc<Storage>,
    pub(super) layout: Layout,
    pub(super) dtype: DType,
    pub(super) trace: Option<Tag>,
}

impl Debug for Tensor {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("Tensor")
            .field("shape", &self.layout.shape().dims())
            .field("dtype", &self.dtype)
            .field("location", &self.storage.location())
            .finish()
    }
}

impl NdArray for Tensor {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn location(&self) -> Location {
        self.storage.location()
    }

    fn host_bytes(&self) -> Option<&[u8]> {
        self.storage.host_bytes()
    }
}

impl Tensor {
    pub(super) fn from_storage(storage: Storage) -> Self {
        Self {
            layout: storage.layout().clone(),
            dtype: storage.dtype(),
            storage: Arc::new(storage),
            trace: None,
        }
    }

    pub(super) fn from_array(array: Array) -> Self {
        Self::from_storage(Storage::Host(array))
    }

    pub(super) fn view_of(&self, layout: Layout) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
            trace: None,
        }
    }

    pub(crate) fn storage_key(&self) -> usize {
        Arc::as_ptr(&self.storage) as usize
    }

    #[cfg(test)]
    pub(crate) fn modified_after(&self, epoch: u64) -> bool {
        self.storage.modified_after(epoch)
    }

    pub(crate) fn trace_tag(&self) -> Option<Tag> {
        self.trace
    }

    /// This tensor without a recording tag.
    pub(crate) fn detached(&self) -> Tensor {
        let mut t = self.clone();
        t.trace = None;
        t
    }

    pub(crate) fn with_tag(mut self, tag: Tag) -> Tensor {
        self.trace = Some(tag);
        self
    }

    pub(super) fn same_device(&self, other: &Tensor) -> TensorResult<()> {
        let (left, right) = (self.storage.location(), other.storage.location());
        if left == right {
            Ok(())
        } else {
            Err(TensorError::DeviceMismatch { left, right })
        }
    }

    pub(super) fn same_dtype(&self, op: &'static str, other: &Tensor) -> TensorResult<()> {
        if self.dtype == other.dtype {
            Ok(())
        } else {
            Err(TensorError::DTypeMismatch {
                op,
                left: self.dtype,
                right: other.dtype,
            })
        }
    }

    /// Shape of this view.
    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// Dimension extents.
    pub fn dims(&self) -> &[usize] {
        self.layout.shape().dims()
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.layout.rank()
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    /// Element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Strides and offset of this view.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Device that holds the data.
    pub fn device(&self) -> Device {
        match &*self.storage {
            Storage::Host(_) => Device::Cpu,
            #[cfg(feature = "gpu")]
            Storage::Device { buf, .. } => Device::Gpu(Arc::clone(buf.gpu())),
        }
    }

    /// True when elements are row-major without gaps.
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Number of tensors holding this tensor's storage, this one included.
    pub(crate) fn storage_holders(&self) -> usize {
        Arc::strong_count(&self.storage)
    }

    /// True when both tensors view the same storage.
    pub fn shares_storage(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    fn read<R>(&self, f: impl FnOnce(ArrayView<'_>) -> numina::Result<R>) -> TensorResult<R> {
        if let Some(bytes) = self.storage.host_bytes() {
            return Ok(f(ArrayView::new(self.dtype, self.layout.clone(), bytes)?)?);
        }
        let base = self.storage.to_host()?;
        let bytes = base.host_bytes().ok_or(TensorError::NotHostAccessible)?;
        Ok(f(ArrayView::new(self.dtype, self.layout.clone(), bytes)?)?)
    }

    pub(super) fn to_host_array(&self) -> TensorResult<Array> {
        self.read(|view| strided_copy::contiguous_copy(&view))
    }

    /// Copy to `device`, or share storage when already there. Between two GPUs the copy
    /// never builds a host tensor: it uses the direct peer link when there is one and
    /// otherwise moves the bytes through reused host slots in pipelined chunks.
    pub fn to(&self, device: &Device) -> TensorResult<Tensor> {
        if self.device() == *device {
            return Ok(self.clone());
        }
        record(
            || Op::ToDevice(device.clone()),
            &[self],
            || self.copy_to(device),
        )
    }

    fn copy_to(&self, device: &Device) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if let Device::Gpu(dst) = device
            && self.on_gpu()
        {
            return peer::copy_from_peer(self, dst);
        }
        let host = Storage::Host(self.to_host_array()?);
        Ok(Tensor::from_storage(host.to_device(device)?))
    }

    /// Elements in row-major order.
    pub fn to_vec<T: Element>(&self) -> TensorResult<Vec<T>> {
        forbid_read("to_vec", self)?;
        if self.is_contiguous() {
            return self.read(|view| Ok(view.as_slice::<T>()?.to_vec()));
        }
        self.read(|view| {
            Ok(strided_copy::contiguous_copy(&view)?
                .as_slice::<T>()?
                .to_vec())
        })
    }

    /// The only element of a one-element tensor.
    pub fn item<T: Element>(&self) -> TensorResult<T> {
        forbid_read("item", self)?;
        if self.numel() != 1 {
            return Err(TensorError::ItemNotScalar {
                numel: self.numel(),
            });
        }
        let index = vec![0; self.rank()];
        self.read(|view| view.get::<T>(&index))
    }

    /// Copy converted to `dtype`.
    pub fn to_dtype(&self, dtype: DType) -> TensorResult<Tensor> {
        record(|| Op::ToDType(dtype), &[self], || self.to_dtype_run(dtype))
    }

    fn to_dtype_run(&self, dtype: DType) -> TensorResult<Tensor> {
        if dtype == self.dtype {
            return Ok(self.clone());
        }
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::cast(self, dtype);
        }
        Ok(Tensor::from_array(cpu::cast(self, dtype)?))
    }

    #[cfg(feature = "gpu")]
    pub(super) fn on_gpu(&self) -> bool {
        matches!(&*self.storage, Storage::Device { .. })
    }
}
