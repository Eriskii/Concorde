//! Page-aligned anonymous memory: the home of the CPU lexer's output (and optionally its source), so that Metal
//! can later wrap it without a copy (`concorde_gpu::MetalContext::wrap_pages`), which needs a page-aligned address
//! and a whole number of pages (16 KiB on Apple Silicon).

use concorde_cpu::PageBuf;

pub use concorde_cpu::{page_size, round_up_page};

/// An anonymous private mapping, zero-filled by the kernel (pages are faulted in on first touch, so a large
/// reservation costs nothing until used): an `concorde_cpu::PageBuf<u8>` in one piece (splitting a mapping costs a
/// syscall per MiB, and that takes the map lock while other threads fault), which also takes regions made by
/// `concorde_cpu::prefault`. Unmapped on drop.
pub struct PageRegion {
    buf: PageBuf<u8>,
}

impl PageRegion {
    /// Maps at least `bytes` bytes (rounded up to whole pages, and at least one page).
    pub fn new(bytes: usize) -> Result<Self, String> {
        Ok(Self { buf: PageBuf::zeroed_with_headroom(0, bytes.max(1))? })
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.buf.as_ptr()
    }

    /// Length in bytes, a multiple of the page size.
    pub fn len(&self) -> usize {
        self.buf.map_len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The whole region as bytes. The caller must not hold it while another thread writes.
    ///
    /// # Safety
    /// No concurrent writes to the region while the slice is alive.
    pub unsafe fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr(), self.len()) }
    }

    /// Hints that the pages are not needed any more (the kernel may reclaim them; they read as zero afterwards).
    pub fn discard(&self, offset: usize, bytes: usize) {
        self.buf.discard(offset, bytes);
    }

    /// Faults in the pages of the first `bytes` bytes (`madvise(MADV_WILLNEED)`, which XNU honours for anonymous
    /// memory). It neither reads nor writes the contents, so other threads may fill the region meanwhile.
    pub fn will_need(&self, bytes: usize) {
        let len = round_up_page(bytes.min(self.len()));
        if len > 0 {
            // SAFETY: a page-aligned range inside the mapping; the advice leaves its contents alone, and a failure
            // only means no prefetch.
            unsafe { libc::madvise(self.buf.as_ptr().cast(), len, libc::MADV_WILLNEED) };
        }
    }
}

/// Source bytes in page-aligned memory: all files back to back, followed by `SRC_PAD` zero bytes. This is what
/// `CpuLexer::lex_paths` returns and what a driver wraps as the GPU's `src` buffer without a copy.
pub struct SrcRegion {
    region: std::sync::Arc<PageRegion>,
    len: usize,
}

/// Zero bytes after the last source byte (the same guarantee as `concorde_gpu::load::LOAD_PAD`).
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
