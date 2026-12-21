//! `GpuBuffer`: a typed view of a unified-memory Metal buffer (or a 16-KiB page-aligned host-memory fallback in
//! headless VMs with zero Metal devices).

use std::any::Any;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

#[cfg(target_vendor = "apple")]
use objc2::rc::Retained;
#[cfg(target_vendor = "apple")]
use objc2::runtime::ProtocolObject;
#[cfg(target_vendor = "apple")]
use objc2_metal::MTLBuffer;

enum HostBacking {
    /// Owned page-aligned anonymous `mmap` (zero-filled and demand-paged like `MTLBuffer`).
    Mmap,
    /// Wrapped external page-aligned memory (`wrap_pages`, `map_file`, `create_output_file`) kept alive until drop.
    External(#[allow(dead_code)] Box<dyn Any + Send>),
}

/// Callback from a persistent WebGPU mirror: copies the GPU buffer back into host memory if the host copy is stale.
pub(crate) trait HostSync: Send + Sync {
    fn sync_host(&self) -> Result<(), String>;
    /// Records that the CPU handed out a pointer/slice into this host allocation while GPU writes may be pending.
    /// The mirror can then refresh the host copy when the pending submission completes.
    fn expose(&self) {}
}

/// Host-memory backing used when no Metal device is available (e.g. headless CI VM).
pub(crate) struct HostBuf {
    ptr: NonNull<u8>,
    len: usize,
    backing: HostBacking,
    /// Incremented by every host-side mutation (`as_mut_slice`, `zero`, ...), so a persistent GPU mirror knows
    /// when it must upload the host copy again.
    generation: AtomicU64,
    /// Set when a submitted GPU batch that writes this host allocation completes; cleared once the host copy has
    /// been synchronized.
    stale: AtomicBool,
    /// Persistent mirror that can read the GPU copy back before the host reads or writes it.
    sync: Mutex<Option<Weak<dyn HostSync>>>,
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
    #[cfg(target_vendor = "apple")]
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
        Ok(Self::Host(Arc::new(HostBuf {
            ptr,
            len: map_len,
            backing: HostBacking::Mmap,
            generation: AtomicU64::new(0),
            stale: AtomicBool::new(false),
            sync: Mutex::new(None),
        })))
    }

    pub(crate) fn wrap_host(ptr: *mut c_void, map_len: usize, keepalive: impl Send + 'static) -> Result<Self, String> {
        let ptr = NonNull::new(ptr.cast::<u8>()).ok_or("null memory")?;
        Ok(Self::Host(Arc::new(HostBuf {
            ptr,
            len: map_len,
            backing: HostBacking::External(Box::new(keepalive)),
            generation: AtomicU64::new(0),
            stale: AtomicBool::new(false),
            sync: Mutex::new(None),
        })))
    }

    #[inline]
    pub(crate) fn length(&self) -> usize {
        match self {
            #[cfg(target_vendor = "apple")]
            Self::Metal(b) => b.length(),
            Self::Host(h) => h.len,
        }
    }

    #[inline]
    pub(crate) fn contents_ptr(&self) -> *mut c_void {
        match self {
            #[cfg(target_vendor = "apple")]
            Self::Metal(b) => b.contents().as_ptr(),
            Self::Host(h) => h.ptr.as_ptr().cast::<c_void>(),
        }
    }

    #[inline]
    pub(crate) fn host_generation(&self) -> u64 {
        match self {
            Self::Host(h) => h.generation.load(Ordering::Relaxed),
            #[cfg(target_vendor = "apple")]
            Self::Metal(_) => 0,
        }
    }

    /// True only for a freshly allocated anonymous host mapping that no host write has touched: both the host
    /// mapping and a new WebGPU storage buffer are zero-filled, so a new mirror can skip uploading it.
    #[inline]
    pub(crate) fn is_untouched_zero(&self) -> bool {
        match self {
            Self::Host(h) => {
                matches!(h.backing, HostBacking::Mmap) && h.generation.load(Ordering::Relaxed) == 0
            }
            #[cfg(target_vendor = "apple")]
            Self::Metal(_) => false,
        }
    }

    #[inline]
    pub(crate) fn touch_host(&self) {
        match self {
            Self::Host(h) => {
                h.generation.fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(target_vendor = "apple")]
            Self::Metal(_) => {}
        }
    }

    #[inline]
    pub(crate) fn host_strong_count(&self) -> usize {
        match self {
            Self::Host(h) => Arc::strong_count(h),
            #[cfg(target_vendor = "apple")]
            Self::Metal(_) => 0,
        }
    }

    #[inline]
    pub(crate) fn set_host_sync(&self, sync: Weak<dyn HostSync>) {
        match self {
            Self::Host(h) => *h.sync.lock().unwrap() = Some(sync),
            #[cfg(target_vendor = "apple")]
            Self::Metal(_) => {}
        }
    }

    #[inline]
    pub(crate) fn mark_stale(&self) {
        match self {
            Self::Host(h) => h.stale.store(true, Ordering::Release),
            #[cfg(target_vendor = "apple")]
            Self::Metal(_) => {}
        }
    }

    #[inline]
    pub(crate) fn clear_stale(&self) {
        match self {
            Self::Host(h) => h.stale.store(false, Ordering::Release),
            #[cfg(target_vendor = "apple")]
            Self::Metal(_) => {}
        }
    }

    pub(crate) fn expose_host(&self) {
        match self {
            Self::Host(h) => {
                let sync = h.sync.lock().unwrap().clone();
                if let Some(sync) = sync
                    && let Some(sync) = sync.upgrade()
                {
                    sync.expose();
                }
            }
            #[cfg(target_vendor = "apple")]
            Self::Metal(_) => {}
        }
    }

    pub(crate) fn sync_host(&self) -> Result<(), String> {
        match self {
            Self::Host(h) => {
                if !h.stale.load(Ordering::Acquire) {
                    return Ok(());
                }
                let sync = h.sync.lock().unwrap().clone();
                if let Some(sync) = sync
                    && let Some(sync) = sync.upgrade()
                {
                    sync.sync_host()?;
                } else {
                    h.stale.store(false, Ordering::Release);
                }
                Ok(())
            }
            #[cfg(target_vendor = "apple")]
            Self::Metal(_) => Ok(()),
        }
    }

    #[cfg(target_vendor = "apple")]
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
    /// True for read-only file mappings (`map_file` / `map_file_region`); `as_mut_slice` and `zero` refuse them.
    read_only: bool,
    _marker: PhantomData<T>,
}

impl<T: Copy> GpuBuffer<T> {
    /// Wraps an existing raw buffer holding at least `len` elements.
    pub(crate) fn from_raw(raw: RawBuffer, len: usize) -> Self {
        Self::from_raw_access(raw, len, false)
    }

    pub(crate) fn from_raw_ro(raw: RawBuffer, len: usize) -> Self {
        Self::from_raw_access(raw, len, true)
    }

    fn from_raw_access(raw: RawBuffer, len: usize, read_only: bool) -> Self {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).expect("GpuBuffer::from_raw: byte length overflow");
        assert!(
            raw.length() >= bytes,
            "GpuBuffer::from_raw: backing buffer ({} bytes) smaller than requested {bytes} bytes",
            raw.length()
        );
        let ptr = raw.contents_ptr() as usize;
        assert!(
            len == 0 || (ptr != 0 && ptr.is_multiple_of(std::mem::align_of::<T>())),
            "GpuBuffer::from_raw: buffer pointer {ptr:#x} misaligned for align {}",
            std::mem::align_of::<T>()
        );
        Self { raw, ptr, len, read_only, _marker: PhantomData }
    }

    pub(crate) fn retained(&self) -> RawBuffer {
        self.raw.clone()
    }

    /// Base address of the backing allocation (page- or 16-byte-aligned on host-memory buffers).
    pub(crate) fn backing_ptr(&self) -> *mut u8 {
        self.ptr as *mut u8
    }

    /// Byte length of the backing allocation (not just this view).
    pub(crate) fn backing_len(&self) -> usize {
        self.raw.length()
    }

    /// Whether this view came from a read-only mapping (`map_file`).
    pub(crate) fn read_only(&self) -> bool {
        self.read_only
    }

    /// Consumes `self` and returns an exclusively-owned view of the same backing memory as elements of type `U`
    /// (`len * size_of::<T>() / size_of::<U>()`, rounding down). Prefer this over [`Self::reinterpret`] whenever
    /// exclusive ownership can be transferred, as it avoids creating aliased handles.
    ///
    /// # Panics
    /// If `U` is zero-sized, requires stricter alignment than 16 bytes, or the buffer address is misaligned for `U`.
    pub fn into_reinterpreted<U: Copy>(self) -> GpuBuffer<U> {
        let elem = std::mem::size_of::<U>();
        assert!(elem > 0, "reinterpret: target type cannot be zero-sized");
        assert!(std::mem::align_of::<U>() <= 16, "reinterpret: alignment of the target type exceeds 16");
        assert!(
            self.ptr.is_multiple_of(std::mem::align_of::<U>()),
            "reinterpret: buffer pointer {:#x} is not aligned to {}",
            self.ptr,
            std::mem::align_of::<U>()
        );
        let len = self.byte_len() / elem;
        GpuBuffer { raw: self.raw, ptr: self.ptr, len, read_only: self.read_only, _marker: PhantomData }
    }

    /// A view of the same memory as elements of type `U` (`len * size_of::<T>() / size_of::<U>()` of them, rounding
    /// down). The view shares the memory and keeps the backing buffer alive; writes through either are visible to
    /// both, so callers must never hold overlapping `&mut [T]`/`&mut [U]` CPU slices across aliases and must not
    /// touch the buffer on the CPU while an uncompleted GPU batch uses it. `U` must be valid for any bit pattern
    /// stored in the buffer (plain-old-data integers/floats/structs) and non-zero-sized.
    ///
    /// `U` must not need stricter alignment than 16 bytes (buffers start 16-byte aligned; file mappings start
    /// page-aligned).
    pub fn reinterpret<U: Copy>(&self) -> GpuBuffer<U> {
        let elem = std::mem::size_of::<U>();
        assert!(elem > 0, "reinterpret: target type cannot be zero-sized");
        assert!(std::mem::align_of::<U>() <= 16, "reinterpret: alignment of the target type exceeds 16");
        assert!(
            self.ptr.is_multiple_of(std::mem::align_of::<U>()),
            "reinterpret: buffer pointer {:#x} is not aligned to {}",
            self.ptr,
            std::mem::align_of::<U>()
        );
        GpuBuffer {
            raw: self.raw.clone(),
            ptr: self.ptr,
            len: self.byte_len() / elem,
            read_only: self.read_only,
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
        self.raw.expose_host();
        self.sync_host().expect("GpuBuffer::as_ptr: host mirror sync failed");
        self.ptr as *const T
    }

    /// Direct mutable pointer to element 0 (works identically for Metal shared buffers and host-memory buffers).
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut T {
        self.sync_host().expect("GpuBuffer::as_mut_ptr: host mirror sync failed");
        self.raw.touch_host();
        self.ptr as *mut T
    }

    /// The underlying `MTLBuffer` (panics on a host-only buffer created without a Metal device).
    #[cfg(target_vendor = "apple")]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        self.raw.as_metal().expect("GpuBuffer::raw() called on a host-only buffer (no Metal device)")
    }

    /// Copies a stale GPU-written host mirror back into host memory before a CPU read.
    pub fn sync_host(&self) -> Result<(), String> {
        self.raw.sync_host()
    }

    /// CPU view. Only read while no uncompleted batch writes this buffer.
    pub fn as_slice(&self) -> &[T] {
        self.raw.expose_host();
        self.sync_host().expect("GpuBuffer::as_slice: host mirror sync failed");
        if self.len == 0 {
            return &[];
        }
        let ptr = self.ptr as *const T;
        unsafe { std::slice::from_raw_parts(ptr, self.len) }
    }

    /// CPU view. Only use while no uncompleted batch reads or writes this buffer, and never on a read-only `map_file`
    /// buffer or concurrently with an overlapping `reinterpret` slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        assert!(!self.read_only, "GpuBuffer::as_mut_slice called on a read-only mapping");
        self.sync_host().expect("GpuBuffer::as_mut_slice: host mirror sync failed");
        self.raw.touch_host();
        if self.len == 0 {
            return &mut [];
        }
        let ptr = self.ptr as *mut T;
        unsafe { std::slice::from_raw_parts_mut(ptr, self.len) }
    }

    pub fn zero(&mut self) {
        assert!(!self.read_only, "GpuBuffer::zero called on a read-only mapping");
        self.sync_host().expect("GpuBuffer::zero: host mirror sync failed");
        if self.len == 0 {
            return;
        }
        self.raw.touch_host();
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

#[cfg(test)]
mod tests {
    use crate::MetalContext;

    #[test]
    fn into_reinterpreted_transfers_ownership_and_preserves_bytes() {
        let ctx = MetalContext::host_only();
        let mut buf = ctx.alloc_zeroed::<u32>(4).unwrap();
        buf.as_mut_slice().copy_from_slice(&[0x0403_0201, 0x0807_0605, 0, 0]);
        let bytes = buf.into_reinterpreted::<u8>();
        assert_eq!(bytes.len(), 16);
        assert_eq!(&bytes.as_slice()[..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    #[should_panic(expected = "zero-sized")]
    fn reinterpret_rejects_zst() {
        let ctx = MetalContext::host_only();
        let buf = ctx.alloc_zeroed::<u32>(4).unwrap();
        let _ = buf.reinterpret::<()>();
    }

    #[test]
    #[should_panic(expected = "read-only")]
    fn map_file_rejects_as_mut_slice() {
        let path = std::env::temp_dir().join(format!("concorde-ro-test-{}.bin", std::process::id()));
        std::fs::write(&path, [1u8, 2, 3, 4]).unwrap();
        let ctx = MetalContext::host_only();
        let mut buf = ctx.map_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let _ = buf.as_mut_slice();
    }
}
