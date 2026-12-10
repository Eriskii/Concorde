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
pub fn page_size() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CACHED: AtomicUsize = AtomicUsize::new(0);
    let mut v = CACHED.load(Ordering::Relaxed);
    if v == 0 {
        v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        CACHED.store(v, Ordering::Relaxed);
    }
    v
}

const PIECE: usize = 1 << 20;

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

    /// A column with no memory (capacity 0): what is left behind by `into_vec`.
    pub fn empty() -> Self {
        Self { ptr: NonNull::dangling(), cap: 0, map_len: 0, _marker: PhantomData }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// The column as a `Vec` of its first `len` elements whose capacity is the whole mapping, handed to the process
    /// allocator (`concorde_cpu::big::adopt`): the next stage appends to it in place instead of copying it. `self`
    /// becomes `Col::empty()`. `None`, and nothing changes, when the allocator cannot take the mapping.
    pub fn into_vec(&mut self, len: usize) -> Option<Vec<T>> {
        let cap = self.map_len / std::mem::size_of::<T>();
        if len > self.cap || !concorde_cpu::big::adopt(self.ptr.as_ptr().cast(), cap * std::mem::size_of::<T>()) {
            return None;
        }
        let me = std::mem::ManuallyDrop::new(std::mem::replace(self, Col::empty()));
        // SAFETY: the mapping holds `cap` elements, the first `len` written by the loader; the allocator owns it now.
        Some(unsafe { Vec::from_raw_parts(me.ptr.as_ptr(), len, cap) })
    }

    /// Base address (page-aligned).
    pub fn as_ptr(&self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Remaps the (still untouched) elements `lo..hi` in 1 MiB pieces, so that threads faulting them in do not
    /// serialize on one mapping's lock. Call it on a range before its first write, from one thread.
    pub fn split_range(&self, lo: usize, hi: usize) {
        let sz = std::mem::size_of::<T>();
        let (a, b) = (lo * sz, (hi * sz).min(self.map_len));
        let mut off = a.div_ceil(PIECE) * PIECE;
        while off + PIECE <= b && b - a >= 4 * PIECE {
            // SAFETY: remaps whole pages of our own mapping that nothing has touched yet (the caller promises).
            unsafe {
                libc::mmap(
                    self.ptr.as_ptr().cast::<u8>().add(off).cast(),
                    PIECE,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED,
                    -1,
                    0,
                );
            }
            off += PIECE;
        }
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

    /// Length of the mapping in bytes (a multiple of the page size).
    pub fn map_len(&self) -> usize {
        self.map_len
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

    /// Bytes of the used prefix rounded up to whole pages: what a no-copy Metal wrap of `len` elements covers.
    pub fn wrap_bytes(&self, len: usize) -> usize {
        (len * std::mem::size_of::<T>()).div_ceil(page_size()).max(1) * page_size()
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
