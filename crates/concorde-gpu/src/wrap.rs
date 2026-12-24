//! Wrapping memory that already exists as Metal buffers without copying it.
//!
//! `MetalContext::wrap_pages` is the general entry: the CPU lexer and parser write their output into page-aligned
//! memory (`concorde_cpu::PageBuf`) while the device boots, and the GPU reads it from there once the device exists.

use std::ffi::c_void;

#[cfg(target_vendor = "apple")]
use std::any::Any;
#[cfg(target_vendor = "apple")]
use std::ptr::NonNull;
#[cfg(target_vendor = "apple")]
use std::sync::Mutex;

#[cfg(target_vendor = "apple")]
use block2::RcBlock;
#[cfg(target_vendor = "apple")]
use objc2::runtime::ProtocolObject;
#[cfg(target_vendor = "apple")]
use objc2_metal::{MTLBuffer, MTLDevice, MTLResource, MTLResourceOptions, MTLStorageMode};

use crate::buffer::GpuBuffer;
use crate::context::MetalContext;
use crate::scratch::RawBuffer;

fn page_size() -> usize {
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

impl MetalContext {
    /// The Metal device, for creating buffers of your own to hand to `GpuBuffer::from_metal_buffer`.
    #[cfg(target_vendor = "apple")]
    pub fn metal_device(&self) -> &ProtocolObject<dyn MTLDevice> {
        self.device()
    }

    /// Wraps `len` elements of page-aligned memory as a buffer the GPU reads and writes in place, without copying.
    /// `keepalive` owns the memory (an `concorde_cpu::PageBuf`, a mapping guard, ...): it is dropped when the last
    /// reference to the buffer goes away, including one held by an in-flight command buffer, and also if this
    /// returns an error.
    ///
    /// The memory is shared with the CPU, so the usual rule applies: no CPU access while an uncompleted batch uses
    /// it. Zero-length input gives an empty buffer.
    ///
    /// # Safety
    /// `ptr` must be page-aligned (checked) and the memory from `ptr` to `ptr + len * size_of::<T>()` rounded up to
    /// a whole number of pages (16 KiB on Apple Silicon) must be valid, writable, and stay valid and in place
    /// until `keepalive` is dropped. `concorde_cpu::PageBuf` guarantees this; moving it into `keepalive` does not move
    /// the memory.
    pub unsafe fn wrap_pages<T: Copy>(
        &self,
        ptr: *mut T,
        len: usize,
        keepalive: impl Send + 'static,
    ) -> Result<GpuBuffer<T>, String> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("wrap_pages: size overflow")?;
        if bytes == 0 {
            drop(keepalive);
            return self.alloc_zeroed::<T>(0);
        }
        let page = page_size();
        if !(ptr as usize).is_multiple_of(page) {
            return Err(format!("wrap_pages: address {ptr:p} is not page aligned ({page} bytes)"));
        }
        let raw = self.wrap_raw(ptr.cast(), bytes.div_ceil(page) * page, keepalive)?;
        Ok(GpuBuffer::from_raw(raw, len))
    }

    /// `newBufferWithBytesNoCopy` over `map_len` bytes (a multiple of the page size) at `ptr` (or a host-memory
    /// wrapper when running without a Metal device). `keepalive` is dropped exactly once: by Metal's deallocator /
    /// `HostBuf::drop`, or here if wrapping fails.
    pub(crate) fn wrap_raw(
        &self,
        ptr: *mut c_void,
        map_len: usize,
        keepalive: impl Send + 'static,
    ) -> Result<RawBuffer, String> {
        #[cfg(target_vendor = "apple")]
        {
            let Some(device) = self.device_opt() else {
                return RawBuffer::wrap_host(ptr, map_len, keepalive);
            };
            let holder: Mutex<Option<Box<dyn Any + Send>>> = Mutex::new(Some(Box::new(keepalive)));
            let dealloc = RcBlock::new(move |_p: NonNull<c_void>, _l: usize| {
                drop(holder.lock().unwrap_or_else(|e| e.into_inner()).take());
            });
            unsafe {
                device.newBufferWithBytesNoCopy_length_options_deallocator(
                    NonNull::new(ptr).ok_or("null memory")?,
                    map_len,
                    MTLResourceOptions::StorageModeShared,
                    Some(&dealloc),
                )
            }
            .map(RawBuffer::Metal)
            .ok_or_else(|| format!("Metal refused to wrap {map_len} bytes without copying"))
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = self;
            RawBuffer::wrap_host(ptr, map_len, keepalive)
        }
    }
}

#[cfg(target_vendor = "apple")]
impl<T: Copy> GpuBuffer<T> {
    /// Wraps a Metal buffer you created yourself (for instance with `MetalContext::metal_device`). It must use
    /// `StorageModeShared` and hold at least `len` elements; `len` may be smaller than the buffer.
    ///
    /// # Panics
    /// If the buffer is not shared-storage or too small.
    pub fn from_metal_buffer(raw: objc2::rc::Retained<ProtocolObject<dyn MTLBuffer>>, len: usize) -> Self {
        assert!(
            raw.storageMode() == MTLStorageMode::Shared,
            "GpuBuffer::from_metal_buffer: the buffer must use StorageModeShared"
        );
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .expect("GpuBuffer::from_metal_buffer: byte length overflow");
        assert!(
            raw.length() >= bytes,
            "GpuBuffer::from_metal_buffer: {} bytes cannot hold {len} elements of {} bytes",
            raw.length(),
            std::mem::size_of::<T>()
        );
        Self::from_raw(RawBuffer::Metal(raw), len)
    }
}
