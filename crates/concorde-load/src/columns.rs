//! Page-aligned columns with reserved capacity: the memory every global output array lives in.
//!
//! Each column is one anonymous mapping reserved for its worst-case size (untouched pages cost nothing) and filled
//! front to back as levels arrive, so a column's address never changes and Metal can later wrap its used prefix
//! (`newBufferWithBytesNoCopy` needs a page-aligned address). `split_range` remaps a range in 1 MiB pieces so that
//! first-touch page faults from many threads do not serialize on one mapping's lock (measured by `concorde-lex`: 2.5x
//! slower in one mapping with 18 threads).

use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU8, AtomicU32};

/// The VM page size (16 KiB on Apple Silicon).
pub use concorde_cpu::page_size;

/// A zero-filled column of up to `cap` elements of a plain-data type (valid when all zero).
pub struct Col<T: Copy> {
    ptr: NonNull<T>,
    cap: usize,
    map_len: usize,
    _marker: PhantomData<T>,
}

// SAFETY: plain memory; writers coordinate through the loader's phases (disjoint ranges between barriers).
unsafe impl<T: Copy + Send> Send for Col<T> {}
unsafe impl<T: Copy + Send> Sync for Col<T> {}

impl<T: Copy> Col<T> {
    /// Reserves room for `cap` elements.
    pub fn reserve(cap: usize) -> Result<Self, String> {
        let bytes = cap.max(1).checked_mul(std::mem::size_of::<T>()).ok_or("column size overflow")?;
        let map_len = bytes.div_ceil(page_size()) * page_size();
        // SAFETY: a fresh anonymous mapping.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(format!("mmap of {map_len} bytes failed: {}", std::io::Error::last_os_error()));
        }
        Ok(Self { ptr: NonNull::new(base.cast()).ok_or("mmap returned null")?, cap, map_len, _marker: PhantomData })
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Base address (page-aligned).
    pub fn as_ptr(&self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Touches every page of the first `len` elements, so later writers do not fault (writes the zero that is there).
    pub fn touch(&self, len: usize) {
        let bytes = (len * std::mem::size_of::<T>()).min(self.map_len);
        let mut off = 0;
        while off < bytes {
            // SAFETY: inside the mapping; a volatile write of the byte that is already zero.
            unsafe { std::ptr::write_volatile(self.ptr.as_ptr().cast::<u8>().add(off), 0) };
            off += page_size();
        }
    }

    /// The first `len` elements. No thread may write them while the slice is alive.
    pub fn head(&self, len: usize) -> &[T] {
        assert!(len <= self.cap);
        // SAFETY: inside the mapping; the loader's phases keep writers away from published prefixes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), len) }
    }

    /// An unchecked handle for parallel writers.
    pub fn raw(&self) -> Raw<T> {
        Raw { ptr: self.ptr.as_ptr(), cap: self.cap }
    }
}

impl Col<u8> {
    /// Atomic view of the whole column (for passes that several threads OR bits into).
    pub fn atomic(&self) -> &[AtomicU8] {
        // SAFETY: same layout; callers use it only atomically while it is shared.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast(), self.cap) }
    }
}

impl Col<u32> {
    pub fn atomic(&self) -> &[AtomicU32] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast(), self.cap) }
    }
}

impl<T: Copy> Drop for Col<T> {
    fn drop(&mut self) {
        if self.map_len > 0 {
            // SAFETY: the mapping is ours.
            unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.map_len) };
        }
    }
}

/// Unchecked pointer-and-capacity pair that parallel writers share: the caller promises that writes to one element
/// never race with other accesses to it.
pub struct Raw<T> {
    ptr: *mut T,
    cap: usize,
}

impl<T> Clone for Raw<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Raw<T> {}
// SAFETY: the type is just an address; see the type docs.
unsafe impl<T: Send> Send for Raw<T> {}
unsafe impl<T: Send> Sync for Raw<T> {}

impl<T: Copy> Raw<T> {
    /// Elements `lo..hi` as a mutable slice.
    ///
    /// # Safety
    /// No other thread accesses the range while the slice is alive.
    #[inline(always)]
    pub unsafe fn slice_mut<'a>(&self, lo: usize, hi: usize) -> &'a mut [T] {
        assert!(lo <= hi && hi <= self.cap, "column capacity exceeded");
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(lo), hi - lo) }
    }

    /// Elements `lo..hi` as a shared slice.
    ///
    /// # Safety
    /// No other thread writes the range while the slice is alive.
    #[inline(always)]
    pub unsafe fn slice<'a>(&self, lo: usize, hi: usize) -> &'a [T] {
        assert!(lo <= hi && hi <= self.cap, "column capacity exceeded");
        unsafe { std::slice::from_raw_parts(self.ptr.add(lo), hi - lo) }
    }
}

/// Read-only memory-mapped file (`PROT_READ | MAP_PRIVATE`) for zero-copy snapshot loading.
pub struct MappedFile {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: read-only mapping (`PROT_READ`), immutable for its entire lifetime.
unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    /// Opens `path` read-only and maps its entire byte range directly from the OS page cache.
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        use std::os::fd::AsRawFd;
        let file = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let meta = file.metadata().map_err(|e| format!("stat {}: {e}", path.display()))?;
        let len = usize::try_from(meta.len()).map_err(|_| format!("file too large: {}", path.display()))?;
        if len == 0 {
            return Ok(Self { ptr: NonNull::dangling(), len: 0 });
        }
        // SAFETY: valid open fd, `len > 0`, read-only private mapping.
        let base = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0) };
        if base == libc::MAP_FAILED {
            return Err(format!("mmap {} ({len} bytes) failed: {}", path.display(), std::io::Error::last_os_error()));
        }
        // Keep default kernel paging (`MADV_NORMAL`): macOS still performs sequential read-ahead during bulk scans
        // while keeping randomly-probed zero-copy snapshot prefixes (`SymIndex`, `Source::base`, `Toks::lo`/`hi`)
        // resident in the shared OS page cache across concurrent workers.
        Ok(Self { ptr: NonNull::new(base.cast()).ok_or("mmap returned null")?, len })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: valid read-only mapping of `self.len` bytes for `&self`'s lifetime.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl AsRef<[u8]> for MappedFile {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: `self.ptr..self.ptr + self.len` was mapped by `MappedFile::open`.
            unsafe {
                libc::munmap(self.ptr.as_ptr().cast(), self.len);
            }
        }
    }
}
