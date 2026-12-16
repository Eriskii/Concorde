//! `GpuBuffer`: a typed view of a unified-memory Metal buffer (or a 16-KiB page-aligned host-memory fallback in
//! headless VMs with zero Metal devices).

use std::any::Any;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

enum HostBacking {
    /// Owned page-aligned anonymous `mmap` (zero-filled and demand-paged like `MTLBuffer`).
    Mmap,
    /// Wrapped external page-aligned memory (`wrap_pages`, `map_file`, `create_output_file`) kept alive until drop.
    External(#[allow(dead_code)] Box<dyn Any + Send>),
}

/// Host-memory backing used when no Metal device is available (e.g. headless CI VM).
pub(crate) struct HostBuf {
    ptr: NonNull<u8>,
    len: usize,
    backing: HostBacking,
}

// SAFETY: `HostBuf` owns or pins plain memory (`External` is `Send`); sharing via `Arc` and dropping from any thread
// matches `MTLBuffer`'s thread-safe reference counting.
unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl Drop for HostBuf {
    fn drop(&mut self) {
        if matches!(self.backing, HostBacking::Mmap) {
            // SAFETY: `ptr` and `len` came from `libc::mmap(..., MAP_PRIVATE | MAP_ANON, -1, 0)`.
            unsafe { libc::munmap(self.ptr.as_ptr().cast::<c_void>(), self.len) };
        }
    }
}

/// Backing storage of a [`GpuBuffer`]: a real `StorageModeShared` `MTLBuffer`, or a 16-KiB page-aligned host mapping
/// when running without a Metal device.
#[derive(Clone)]
pub(crate) enum RawBuffer {
    Metal(Retained<ProtocolObject<dyn MTLBuffer>>),
    Host(Arc<HostBuf>),
}

fn page_size() -> usize {
    // SAFETY: plain POSIX sysconf query.
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps > 0 { ps as usize } else { 16384 }
}

impl RawBuffer {
    pub(crate) fn alloc_host(bytes: usize) -> Result<Self, String> {
        let page = page_size();
        let map_len = bytes.max(16).div_ceil(page) * page;
        // SAFETY: anonymous zero-filled private mapping; checked against `MAP_FAILED`.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!("host mmap failed for {map_len} bytes: {}", std::io::Error::last_os_error()));
        }
        let ptr = NonNull::new(ptr.cast::<u8>()).ok_or("host mmap returned null")?;
        Ok(Self::Host(Arc::new(HostBuf { ptr, len: map_len, backing: HostBacking::Mmap })))
    }

    pub(crate) fn wrap_host(ptr: *mut c_void, map_len: usize, keepalive: impl Send + 'static) -> Result<Self, String> {
        let ptr = NonNull::new(ptr.cast::<u8>()).ok_or("null memory")?;
        Ok(Self::Host(Arc::new(HostBuf { ptr, len: map_len, backing: HostBacking::External(Box::new(keepalive)) })))
    }

    #[inline]
    pub(crate) fn length(&self) -> usize {
        match self {
            Self::Metal(b) => b.length(),
            Self::Host(h) => h.len,
        }
    }

    #[inline]
    pub(crate) fn contents_ptr(&self) -> *mut c_void {
        match self {
            Self::Metal(b) => b.contents().as_ptr(),
            Self::Host(h) => h.ptr.as_ptr().cast::<c_void>(),
        }
    }

    #[inline]
    pub(crate) fn as_metal(&self) -> Option<&ProtocolObject<dyn MTLBuffer>> {
        match self {
            Self::Metal(b) => Some(b),
            Self::Host(_) => None,
        }
    }
}

/// Typed wrapper over a unified-memory `MTLBuffer` (`StorageModeShared`) or host-memory fallback.
///
/// `len` may be smaller than the backing buffer's byte length (scratch size classes, page-rounded file mappings).
pub struct GpuBuffer<T: Copy> {
    raw: RawBuffer,
    /// The buffer's `contents()`, fixed for a shared buffer's life: asked once, not on every CPU access (an
    /// Objective-C message each, about 3% of lowering's CPU, whose every op went through `as_mut_slice`).
    ptr: usize,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: Copy> GpuBuffer<T> {
    /// Wraps an existing raw buffer holding at least `len` elements.
    pub(crate) fn from_raw(raw: RawBuffer, len: usize) -> Self {
        debug_assert!(raw.length() >= len * std::mem::size_of::<T>());
        let ptr = raw.contents_ptr() as usize;
        Self { raw, ptr, len, _marker: PhantomData }
    }

    pub(crate) fn retained(&self) -> RawBuffer {
        self.raw.clone()
    }

    /// A view of the same memory as elements of type `U` (`len * size_of::<T>() / size_of::<U>()` of them, rounding
    /// down). The view shares the memory and keeps the backing buffer alive; writes through either are visible to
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

    /// Total byte capacity of the underlying Metal or host buffer.
    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.raw.length()
    }

    /// Direct pointer to element 0 (works identically for Metal shared buffers and host-memory fallback buffers).
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    /// Direct mutable pointer to element 0 (works identically for Metal shared buffers and host-memory buffers).
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr as *mut T
    }

    /// The underlying `MTLBuffer` (panics on a host-only buffer created without a Metal device).
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        self.raw.as_metal().expect("GpuBuffer::raw() called on a host-only buffer (no Metal device)")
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
