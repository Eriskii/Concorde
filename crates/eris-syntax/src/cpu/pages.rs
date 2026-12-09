//! Page-aligned anonymous memory, the home of everything the CPU parser outputs.
//!
//! First-touch page faults on one mapping serialize on the kernel's per-object lock: measured on an M5 Pro, 32 MB
//! touched by 18 threads takes 1.9 ms in one mapping but 0.57 ms when the same address range is remapped in 1 MiB
//! pieces (`MAP_FIXED`, one object each, still contiguous). `reserve` does that, a microsecond per MiB.
//!
//! Metal can wrap such a region as a buffer without a copy (`newBufferWithBytesNoCopy` needs a page-aligned address
//! and a whole number of pages, 16 KiB on Apple Silicon), and no Metal device exists while the CPU parser runs. The
//! kernel zero-fills pages on first touch, so a large reservation costs nothing until it is used, and the first
//! touch happens on whichever worker thread writes the data.

use std::marker::PhantomData;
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

/// Size of the pieces a mapping is split into.
const PIECE: usize = 1 << 20;

/// Maps `len` bytes (a multiple of the page size) of zero-filled anonymous memory as one contiguous range whose first
/// `hot` bytes are made of separately faultable pieces (the rest is one plain mapping until `split_untouched`).
fn reserve(len: usize, hot: usize) -> Result<*mut u8, String> {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
    let fail = |what: &str| format!("mmap ({what}) of {len} bytes failed: {}", std::io::Error::last_os_error());
    let base = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
    if base == libc::MAP_FAILED {
        return Err(fail("reserve"));
    }
    // Only ranges big enough to matter are split; the first piece keeps the original mapping.
    if hot >= 4 * PIECE {
        split_pieces(base.cast(), PIECE, hot.min(len), len).inspect_err(|_| unsafe {
            libc::munmap(base, len);
        })?;
    }
    Ok(base.cast())
}

/// Remaps `[from, to)` (offsets from `base`, `from` a multiple of `PIECE`) as separate anonymous mappings of one
/// piece each. The range must not have been touched: remapping discards its contents.
fn split_pieces(base: *mut u8, from: usize, to: usize, len: usize) -> Result<(), String> {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED;
    let mut off = from;
    while off < to {
        let n = PIECE.min(len - off);
        let at = unsafe { base.add(off) };
        let p = unsafe { libc::mmap(at.cast(), n, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
        if p == libc::MAP_FAILED {
            return Err(format!("mmap (remap) of {n} bytes failed: {}", std::io::Error::last_os_error()));
        }
        off += PIECE;
    }
    Ok(())
}

/// Regions that `prefault` mapped and touched ahead of time, waiting for the `PageBuf` that needs them.
static CACHE: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// The smallest cached region of at least `need` bytes (and at most 4x as much), as `(address, length)`.
fn take_cached(need: usize) -> Option<(*mut u8, usize)> {
    let mut cache = CACHE.lock().unwrap();
    let best =
        (0..cache.len()).filter(|&i| cache[i].1 >= need && cache[i].1 <= 4 * need).min_by_key(|&i| cache[i].1)?;
    let (addr, len) = cache.swap_remove(best);
    Some((addr as *mut u8, len))
}

/// Maps a region for each `(bytes needed, bytes to touch)` and touches the first `touch` bytes of each, spread over
/// the workers of `pool`, so that a later `PageBuf::zeroed` of about that size finds its pages already resident.
/// Page faults cost about 0.6 us per 16 KiB page, 37 us per MiB even on 18 threads, which is a large part of a
/// 3 ms parse; the device-boot window is the place to pay it. Regions nobody asks for are leaked until exit.
pub fn prefault(pool: &super::Pool, specs: &[(usize, usize)]) -> Result<(), String> {
    let page = page_size();
    let mut regions = Vec::new();
    for &(bytes, touch) in specs {
        let map_len = bytes.max(1).div_ceil(page) * page;
        regions.push((reserve(map_len, map_len)? as usize, map_len, touch.min(map_len).div_ceil(page)));
    }
    let threads = pool.threads();
    pool.broadcast(&|id| {
        for &(addr, _, pages) in &regions {
            for p in pages * id / threads..pages * (id + 1) / threads {
                // SAFETY: inside the region; writing the zero it already holds just makes the page resident.
                unsafe { std::ptr::write_volatile((addr + p * page) as *mut u8, 0) };
            }
        }
    })?;
    let mut cache = CACHE.lock().unwrap();
    cache.extend(regions.iter().map(|&(addr, len, _)| (addr, len)));
    Ok(())
}

/// An anonymous private read-write mapping holding `len` elements of a plain-data type, zero-filled, page-aligned,
/// with a mapping length that is a whole number of pages. Unmapped on drop.
///
/// `T` must be valid when all-zero (`u8`, `u32`, `[u32; N]`, atomics of those).
pub struct PageBuf<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    map_len: usize,
    _marker: PhantomData<T>,
}

// SAFETY: plain memory; users coordinate concurrent access (see `RawSlice`).
unsafe impl<T: Copy + Send> Send for PageBuf<T> {}
unsafe impl<T: Copy + Send> Sync for PageBuf<T> {}

impl<T: Copy> PageBuf<T> {
    /// Maps room for `len` elements (at least one page).
    pub fn zeroed(len: usize) -> Result<Self, String> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("PageBuf size overflow")?;
        let page = page_size();
        let map_len = bytes.max(1).div_ceil(page) * page;
        assert!(std::mem::align_of::<T>() <= page);
        let (p, map_len) = match take_cached(map_len) {
            Some(hit) => hit,
            None => (reserve(map_len, map_len)?, map_len),
        };
        Ok(Self { ptr: NonNull::new(p.cast()).ok_or("mmap returned null")?, len, map_len, _marker: PhantomData })
    }

    /// Maps room for `len` elements whose first `hot` are split into separately faultable pieces: the rest (a
    /// reservation for later growth) costs one `mmap` and nothing else until `split_untouched` prepares it.
    pub fn zeroed_with_headroom(hot: usize, len: usize) -> Result<Self, String> {
        let size = std::mem::size_of::<T>();
        let page = page_size();
        let map_len = (len * size).max(1).div_ceil(page) * page;
        let (p, map_len) = match take_cached(map_len) {
            Some(hit) => hit,
            None => (reserve(map_len, hot * size)?, map_len),
        };
        Ok(Self { ptr: NonNull::new(p.cast()).ok_or("mmap returned null")?, len, map_len, _marker: PhantomData })
    }

    /// Splits the elements `from..to` into separately faultable pieces (from the next piece boundary on) so that
    /// threads can fault them in parallel. They must not have been touched yet.
    pub fn split_untouched(&self, from: usize, to: usize) -> Result<(), String> {
        let size = std::mem::size_of::<T>();
        let start = (from * size).div_ceil(PIECE) * PIECE;
        let end = (to * size).min(self.map_len);
        if start >= end {
            return Ok(());
        }
        split_pieces(self.ptr.as_ptr().cast(), start, end, self.map_len)
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Length of the mapping in bytes: a multiple of the page size, at least `len * size_of::<T>()`.
    pub fn map_len(&self) -> usize {
        self.map_len
    }

    /// Base address (page-aligned).
    pub fn as_ptr(&self) -> *mut T {
        self.ptr.as_ptr()
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// An unchecked shared view for writers on several threads.
    pub fn raw(&self) -> RawSlice<T> {
        RawSlice { ptr: self.ptr.as_ptr(), len: self.len }
    }

    /// Gives up ownership: `(address, mapping length in bytes, element count)`. The caller must `munmap` the
    /// mapping when done, which is what `eris_gpu`'s no-copy wrapper does in its deallocator.
    pub fn into_raw_parts(self) -> (NonNull<u8>, usize, usize) {
        let me = std::mem::ManuallyDrop::new(self);
        (me.ptr.cast(), me.map_len, me.len)
    }
}

impl<T: Copy> Drop for PageBuf<T> {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.map_len) };
    }
}

/// A pointer and length that several threads may use at once: the caller promises that writes to one element never
/// race with other accesses to it (disjoint ranges, or ordering through a barrier or an acquire/release pair).
pub struct RawSlice<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> Clone for RawSlice<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for RawSlice<T> {}
// SAFETY: see the type docs; the type itself is just an address.
unsafe impl<T: Send> Send for RawSlice<T> {}
unsafe impl<T: Send> Sync for RawSlice<T> {}

impl<T: Copy> RawSlice<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reads element `i` (bounds-checked).
    ///
    /// # Safety
    /// No other thread writes element `i` concurrently.
    #[inline(always)]
    pub unsafe fn get(&self, i: usize) -> T {
        assert!(i < self.len);
        unsafe { *self.ptr.add(i) }
    }

    /// Writes element `i` (bounds-checked).
    ///
    /// # Safety
    /// No other thread accesses element `i` concurrently.
    #[inline(always)]
    pub unsafe fn set(&self, i: usize, v: T) {
        assert!(i < self.len);
        unsafe { *self.ptr.add(i) = v }
    }

    /// Reads element `i`, which the caller has checked to be in bounds.
    ///
    /// # Safety
    /// `i < len`, and no other thread writes element `i` concurrently.
    #[inline(always)]
    pub unsafe fn get_unchecked(&self, i: usize) -> T {
        debug_assert!(i < self.len);
        unsafe { *self.ptr.add(i) }
    }

    /// Writes element `i`, which the caller has checked to be in bounds.
    ///
    /// # Safety
    /// `i < len`, and no other thread accesses element `i` concurrently.
    #[inline(always)]
    pub unsafe fn set_unchecked(&self, i: usize, v: T) {
        debug_assert!(i < self.len);
        unsafe { *self.ptr.add(i) = v }
    }

    /// Elements `lo..hi` as a shared slice.
    ///
    /// # Safety
    /// No other thread writes the range while the slice is alive.
    #[inline(always)]
    pub unsafe fn slice<'a>(&self, lo: usize, hi: usize) -> &'a [T] {
        assert!(lo <= hi && hi <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.add(lo), hi - lo) }
    }

    /// Elements `lo..hi` as a mutable slice.
    ///
    /// # Safety
    /// No other thread accesses the range while the slice is alive.
    #[inline(always)]
    pub unsafe fn slice_mut<'a>(&self, lo: usize, hi: usize) -> &'a mut [T] {
        assert!(lo <= hi && hi <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(lo), hi - lo) }
    }

    /// The whole range as a shared slice.
    ///
    /// # Safety
    /// No other thread writes anything while the slice is alive.
    pub unsafe fn all<'a>(&self) -> &'a [T] {
        unsafe { self.slice(0, self.len) }
    }
}

impl<const N: usize> RawSlice<[u32; N]> {
    /// Word `k` of record `i`.
    ///
    /// # Safety
    /// No other thread writes record `i` concurrently.
    #[inline(always)]
    pub unsafe fn word(&self, i: usize, k: usize) -> u32 {
        assert!(i < self.len && k < N);
        unsafe { *self.ptr.add(i).cast::<u32>().add(k) }
    }

    /// Sets word `k` of record `i`.
    ///
    /// # Safety
    /// No other thread accesses record `i` concurrently.
    #[inline(always)]
    pub unsafe fn set_word(&self, i: usize, k: usize, v: u32) {
        assert!(i < self.len && k < N);
        unsafe { *self.ptr.add(i).cast::<u32>().add(k) = v }
    }

    /// Word `k` of record `i` as an atomic, for words that another thread may write concurrently (a chunk unit
    /// sets flags and payload on the record of its owner).
    ///
    /// # Safety
    /// Every concurrent access to this word goes through this accessor.
    #[inline(always)]
    pub unsafe fn atomic_word(&self, i: usize, k: usize) -> &std::sync::atomic::AtomicU32 {
        assert!(i < self.len && k < N);
        unsafe { &*self.ptr.add(i).cast::<u32>().add(k).cast::<std::sync::atomic::AtomicU32>() }
    }
}

impl PageBuf<u32> {
    /// Atomic view for data that several threads read and write while the job runs.
    pub fn atomic(&self) -> &[std::sync::atomic::AtomicU32] {
        // SAFETY: same layout; callers use it only atomically while it is shared.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast(), self.len) }
    }
}

impl PageBuf<u8> {
    pub fn atomic(&self) -> &[std::sync::atomic::AtomicU8] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast(), self.len) }
    }
}
