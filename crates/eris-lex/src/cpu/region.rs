//! Page-aligned anonymous memory: the home of the CPU lexer's output (and optionally its source), so that Metal
//! can later wrap it with `newBufferWithBytesNoCopy`, which needs a page-aligned address and a whole number of
//! pages (16 KiB on Apple Silicon).

use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The VM page size (16 KiB on Apple Silicon).
pub fn page_size() -> usize {
    static CACHED: AtomicUsize = AtomicUsize::new(0);
    let mut v = CACHED.load(Ordering::Relaxed);
    if v == 0 {
        v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        CACHED.store(v, Ordering::Relaxed);
    }
    v
}

/// Rounds `n` up to a multiple of the page size.
pub fn round_up_page(n: usize) -> usize {
    n.div_ceil(page_size()) * page_size()
}

/// An anonymous private read-write mapping, zero-filled by the kernel (pages are faulted in on first touch, so a
/// large reservation costs nothing until used). Unmapped on drop.
pub struct PageRegion {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: the region is plain memory; users coordinate access (the lexer writes disjoint ranges from its threads).
unsafe impl Send for PageRegion {}
unsafe impl Sync for PageRegion {}

impl PageRegion {
    /// Maps at least `bytes` bytes (rounded up to whole pages, and at least one page).
    pub fn new(bytes: usize) -> Result<Self, String> {
        let len = round_up_page(bytes.max(1));
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(format!("mmap of {len} bytes failed: {}", std::io::Error::last_os_error()));
        }
        Ok(Self { ptr: NonNull::new(p.cast()).ok_or("mmap returned null")?, len })
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Length in bytes, a multiple of the page size.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The whole region as bytes. The caller must not hold it while another thread writes.
    ///
    /// # Safety
    /// No concurrent writes to the region while the slice is alive.
    pub unsafe fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Hints that the pages are not needed any more (the kernel may reclaim them; they read as zero afterwards).
    pub fn discard(&self, offset: usize, bytes: usize) {
        let page = page_size();
        let lo = offset.div_ceil(page) * page;
        let hi = ((offset + bytes) / page * page).min(self.len);
        if hi > lo {
            unsafe { libc::madvise(self.ptr.as_ptr().add(lo).cast(), hi - lo, libc::MADV_FREE) };
        }
    }
}

impl Drop for PageRegion {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.len) };
    }
}

/// Source bytes in page-aligned memory: all files back to back, followed by `SRC_PAD` zero bytes. This is what
/// `CpuLexer::lex_paths` returns and what a driver wraps as the GPU's `src` buffer without a copy.
pub struct SrcRegion {
    region: std::sync::Arc<PageRegion>,
    len: usize,
}

/// Zero bytes after the last source byte (the same guarantee as `eris_gpu::load::LOAD_PAD`).
pub const SRC_PAD: usize = 64;

impl SrcRegion {
    /// Allocates room for `len` source bytes (zero-filled).
    pub fn alloc(len: usize) -> Result<Self, String> {
        Ok(Self { region: std::sync::Arc::new(PageRegion::new(len + SRC_PAD)?), len })
    }

    /// Copies `bytes` into a fresh region.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let r = Self::alloc(bytes.len())?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), r.region.as_ptr(), bytes.len()) };
        Ok(r)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The source bytes (without the padding).
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.region.as_ptr(), self.len) }
    }

    /// Base pointer, for writers that fill disjoint ranges from several threads before lexing.
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.region.as_ptr()
    }

    pub fn region(&self) -> &std::sync::Arc<PageRegion> {
        &self.region
    }
}
