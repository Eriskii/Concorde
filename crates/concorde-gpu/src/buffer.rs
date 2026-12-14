//! `GpuBuffer`: a typed view of a unified-memory Metal buffer.

use std::marker::PhantomData;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use crate::scratch::RawBuffer;

/// Typed wrapper over a unified-memory `MTLBuffer` (`StorageModeShared`).
///
/// `len` may be smaller than the Metal buffer's byte length (scratch size classes, page-rounded file mappings).
pub struct GpuBuffer<T: Copy> {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// The buffer's `contents()`, fixed for a shared buffer's life: asked once, not on every CPU access (an
    /// Objective-C message each, about 3% of lowering's CPU, whose every op went through `as_mut_slice`).
    ptr: usize,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: Copy> GpuBuffer<T> {
    /// Wraps an existing Metal buffer holding at least `len` elements.
    pub(crate) fn from_raw(raw: RawBuffer, len: usize) -> Self {
        debug_assert!(raw.length() >= len * std::mem::size_of::<T>());
        let ptr = raw.contents().as_ptr() as usize;
        Self { raw, ptr, len, _marker: PhantomData }
    }

    pub(crate) fn retained(&self) -> RawBuffer {
        self.raw.clone()
    }

    /// A view of the same memory as elements of type `U` (`len * size_of::<T>() / size_of::<U>()` of them, rounding
    /// down). The view shares the memory and keeps the Metal buffer alive; writes through either are visible to
    /// both, so the usual rule applies: no CPU access while an uncompleted batch uses the buffer.
    ///
    /// `U` must not need stricter alignment than 16 bytes (buffers start 16-byte aligned; file mappings start
    /// page-aligned).
    pub fn reinterpret<U: Copy>(&self) -> GpuBuffer<U> {
        assert!(std::mem::align_of::<U>() <= 16, "reinterpret: alignment of the target type exceeds 16");
        GpuBuffer {
            raw: self.raw.clone(),
            ptr: self.ptr,
            len: self.byte_len() / std::mem::size_of::<U>(),
            _marker: PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Shortens the view to `len` elements (the memory stays; for a buffer allocated at an upper bound).
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    /// CPU view. Only read while no uncompleted batch writes this buffer.
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        let ptr = self.ptr as *const T;
        unsafe { std::slice::from_raw_parts(ptr, self.len) }
    }

    /// CPU view. Only use while no uncompleted batch reads or writes this buffer.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            return &mut [];
        }
        let ptr = self.ptr as *mut T;
        unsafe { std::slice::from_raw_parts_mut(ptr, self.len) }
    }

    pub fn zero(&mut self) {
        if self.len == 0 {
            return;
        }
        let ptr = self.ptr as *mut u8;
        unsafe {
            std::ptr::write_bytes(ptr, 0, self.byte_len());
        }
    }

    /// Ensures this buffer holds at least `min_len` elements, reusing the existing `MTLBuffer` with zero syscalls
    /// whenever it already has enough capacity; otherwise allocates `min_len.max(self.len() * 3 / 2).max(64)` via
    /// `ctx.alloc_buffer`.
    pub fn ensure_cap(&mut self, ctx: &crate::MetalContext, min_len: usize) -> Result<(), String> {
        if self.len >= min_len {
            return Ok(());
        }
        let elem = std::mem::size_of::<T>();
        if elem == 0 {
            self.len = min_len;
            return Ok(());
        }
        let backing = self.raw.length() / elem;
        if backing >= min_len {
            self.len = backing;
            return Ok(());
        }
        let new_len = min_len.max(self.len.saturating_mul(3) / 2).max(64);
        *self = ctx.alloc_buffer::<T>(new_len)?;
        Ok(())
    }
}

/// Ensures `*slot` holds a `GpuBuffer<T>` of at least `min_len` elements, reusing the existing `MTLBuffer` whenever
/// it already has enough capacity (0 syscalls, 0 zero-fill) and otherwise growing geometrically via `ctx.alloc_buffer`.
pub fn ensure_cap<'a, T: Copy>(
    slot: &'a mut Option<GpuBuffer<T>>,
    ctx: &crate::MetalContext,
    min_len: usize,
) -> Result<&'a mut GpuBuffer<T>, String> {
    match slot {
        Some(buf) => {
            buf.ensure_cap(ctx, min_len)?;
            Ok(buf)
        }
        None => {
            let new_len = min_len.max(64);
            Ok(slot.insert(ctx.alloc_buffer::<T>(new_len)?))
        }
    }
}
