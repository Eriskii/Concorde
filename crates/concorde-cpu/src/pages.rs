//! Page-aligned anonymous memory: the home of everything the CPU stages output, so that Metal can wrap it as a
//! buffer without a copy (`newBufferWithBytesNoCopy` needs a page-aligned address and a whole number of pages,
//! 16 KiB on Apple Silicon; see `concorde_gpu::MetalContext::wrap_pages`).
//!
//! First-touch page faults on one mapping serialize on the kernel's per-object lock: measured on an M5 Pro, 32 MB
//! touched by 18 threads takes 1.9 ms in one mapping but 0.57 ms when the same address range is remapped in 1 MiB
//! pieces (`MAP_FIXED`, one object each, still contiguous). `PageBuf` does that, about a microsecond per MiB. The
//! kernel zero-fills pages on first touch, so a large reservation costs nothing until it is used.
//!
//! [`prefault`] maps and touches regions ahead of time (the device-boot window is the place to pay for it);
//! `PageBuf::zeroed` then takes a matching region from that cache. While recycling is on (`crate::recycle`), a
//! dropped `PageBuf` goes back to that cache, zeroed, instead of being unmapped.

use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};

use crate::pool::Pool;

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

/// Mapping pieces are this big (4 MiB halves `mmap(MAP_FIXED)` syscalls and XNU `vm_map_entry` teardown vs 2 MiB
/// while keeping 8–16 independent VM objects for parallel first-touch faults); ranges below four pieces stay one.
const PIECE: usize = 4 << 20;

/// The `fd` argument of an anonymous `mmap` carries its VM tag (`VM_MAKE_TAG`, user tag 240).
const TAG_FD: i32 = 240 << 24;

/// Maps `len` bytes (a multiple of the page size) of zero-filled anonymous memory as one contiguous range whose first
/// `hot` bytes are made of separately faultable pieces (the rest is one plain mapping until `split_untouched`).
fn reserve(len: usize, hot: usize) -> Result<*mut u8, String> {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
    let fail = |what: &str| format!("mmap ({what}) of {len} bytes failed: {}", std::io::Error::last_os_error());
    let base = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, flags, TAG_FD, 0) };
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
        let p = unsafe { libc::mmap(at.cast(), n, libc::PROT_READ | libc::PROT_WRITE, flags, TAG_FD, 0) };
        if p == libc::MAP_FAILED {
            return Err(format!("mmap (remap) of {n} bytes failed: {}", std::io::Error::last_os_error()));
        }
        off += PIECE;
    }
    Ok(())
}

/// Regions that `prefault` mapped and touched ahead of time, or that `crate::recycle` zeroed after a `PageBuf` let go
/// of them, waiting for the `PageBuf` that needs them: `(address, length, session)`, `session` being the recycling
/// session that zeroed it (`crate::recycle`), or 0 for a prefaulted region.
static CACHE: std::sync::Mutex<Vec<(usize, usize, u32)>> = std::sync::Mutex::new(Vec::new());
static CACHE_LEN: AtomicUsize = AtomicUsize::new(0);

/// The smallest cached region of at least `need` bytes (and at most 4x as much), as `(address, length)`.
fn take_cached(need: usize) -> Option<(*mut u8, usize)> {
    if CACHE_LEN.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let best =
        (0..cache.len()).filter(|&i| cache[i].1 >= need && cache[i].1 <= 4 * need).min_by_key(|&i| cache[i].1)?;
    let (addr, len, session) = cache.swap_remove(best);
    CACHE_LEN.store(cache.len(), Ordering::Release);
    drop(cache);
    if session != 0 {
        crate::recycle::taken(len, session);
    }
    Some((addr as *mut u8, len))
}

/// Puts a zero-filled mapping into the cache (`session` 0: prefaulted, else the recycling session that zeroed it).
pub(crate) fn cache_put(addr: usize, len: usize, session: u32) {
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache.push((addr, len, session));
    CACHE_LEN.store(cache.len(), Ordering::Release);
}

/// Takes every region recycling session `session` put into the cache.
pub(crate) fn cache_take_recycled(session: u32) -> Vec<(usize, usize)> {
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let (out, keep): (Vec<_>, Vec<_>) = cache.drain(..).partition(|e| e.2 == session);
    *cache = keep;
    CACHE_LEN.store(cache.len(), Ordering::Release);
    out.into_iter().map(|(a, l, _)| (a, l)).collect()
}

/// Unmaps any unclaimed prefaulted (`session == 0`) regions still sitting in `CACHE` so unused boot-window mappings
/// return their physical pages to the OS after `front` finishes.
pub fn purge_page_cache() {
    if CACHE_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let unused: Vec<(usize, usize)> = {
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let (out, keep): (Vec<_>, Vec<_>) = cache.drain(..).partition(|e| e.2 == 0);
        *cache = keep;
        CACHE_LEN.store(cache.len(), Ordering::Release);
        out.into_iter().map(|(a, l, _)| (a, l)).collect()
    };
    for (addr, len) in unused {
        // SAFETY: unclaimed prefaulted anonymous mapping owned solely by `CACHE`.
        unsafe { libc::munmap(addr as *mut libc::c_void, len) };
    }
}

/// Number of prefaulted regions nobody has taken yet.
#[cfg(test)]
pub(crate) fn prefaulted_regions() -> usize {
    CACHE.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Maps a region for each `(bytes needed, bytes to touch)` and touches the first `touch` bytes of each, spread over
/// the workers of `pool`, so that a later `PageBuf::zeroed` of about that size finds its pages already resident.
/// Page faults cost about 0.6 us per 16 KiB page, 37 us per MiB even on 18 threads, which is a large part of a
/// 3 ms parse; the device-boot window is the place to pay it. Regions nobody asks for are leaked until exit.
pub fn prefault(pool: &Pool, specs: &[(usize, usize)]) -> Result<(), String> {
    let page = page_size();
    let mut regions = Vec::new();
    for &(bytes, touch) in specs {
        let map_len = round_up_page(bytes.max(1));
        regions.push((reserve(map_len, map_len)? as usize, map_len, touch.min(map_len).div_ceil(page)));
    }
    touch_pages(pool, &regions);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache.extend(regions.iter().map(|&(addr, len, _)| (addr, len, 0)));
    CACHE_LEN.store(cache.len(), Ordering::Release);
    Ok(())
}

/// Touches the first `pages` pages of each `(address, length, pages)` region, split over the pool's workers.
fn touch_pages(pool: &Pool, regions: &[(usize, usize, usize)]) {
    let page = page_size();
    let threads = pool.threads();
    let _ = pool.broadcast(&|id| {
        for &(addr, _, pages) in regions {
            for p in pages * id / threads..pages * (id + 1) / threads {
                // SAFETY: inside the region; writing the zero it already holds just makes the page resident.
                unsafe { std::ptr::write_volatile((addr + p * page) as *mut u8, 0) };
            }
        }
    });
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
    /// Maps room for `len` elements (at least one page), taking a prefaulted region when one fits.
    pub fn zeroed(len: usize) -> Result<Self, String> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("PageBuf size overflow")?;
        assert!(std::mem::align_of::<T>() <= page_size());
        let map_len = round_up_page(bytes.max(1));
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
        assert!(std::mem::align_of::<T>() <= page_size());
        let map_len = round_up_page((len * size).max(1));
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

    /// Like `zeroed`, but also touches the first `touch_bytes` bytes on the workers of `pool` (one mapping piece
    /// per worker at a time, see the module docs), so the first real write finds resident pages.
    pub fn zeroed_prefaulted(len: usize, touch_bytes: usize, pool: &Pool) -> Result<Self, String> {
        let buf = Self::zeroed(len)?;
        let pages = touch_bytes.min(buf.map_len).div_ceil(page_size());
        touch_pages(pool, &[(buf.ptr.as_ptr() as usize, buf.map_len, pages)]);
        Ok(buf)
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
    pub fn raw(&self) -> crate::RawSlice<T> {
        crate::RawSlice::new(self.ptr.as_ptr(), self.len)
    }

    /// Hints that the whole pages inside bytes `offset..offset + bytes` are not needed any more: the kernel may
    /// reclaim them, and they read as zero afterwards.
    pub fn discard(&self, offset: usize, bytes: usize) {
        let page = page_size();
        let lo = offset.div_ceil(page) * page;
        let hi = ((offset + bytes) / page * page).min(self.map_len);
        if hi > lo {
            unsafe { libc::madvise(self.ptr.as_ptr().cast::<u8>().add(lo).cast(), hi - lo, libc::MADV_FREE) };
        }
    }

    /// Gives up ownership: `(address, mapping length in bytes, element count)`. The caller must `munmap` the
    /// mapping when done. Prefer passing the `PageBuf` itself as the keepalive of `MetalContext::wrap_pages`.
    pub fn into_raw_parts(self) -> (NonNull<u8>, usize, usize) {
        let me = std::mem::ManuallyDrop::new(self);
        (me.ptr.cast(), me.map_len, me.len)
    }
}

/// Persistent `Qos::Utility` background unmapper for dropped multi-MiB `PageBuf`s so callers never block the critical
/// path on XNU `vm_map_remove` while still reaping dirty pages before `_exit(0)`.
fn unmap_async(addr: usize, len: usize) {
    static UNMAPPER: OnceLock<Mutex<mpsc::Sender<(usize, usize)>>> = OnceLock::new();
    let tx = UNMAPPER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<(usize, usize)>();
        let _ = std::thread::Builder::new().name("concorde-page-reaper".into()).spawn(move || {
            crate::qos::Qos::Utility.set_current();
            for (a, l) in rx {
                // SAFETY: exclusive mapping ownership transferred from `PageBuf::drop`.
                unsafe { libc::munmap(a as *mut libc::c_void, l) };
            }
        });
        Mutex::new(tx)
    });
    if tx.lock().ok().is_none_or(|s| s.send((addr, len)).is_err()) {
        // SAFETY: channel unavailable; unmap synchronously.
        unsafe { libc::munmap(addr as *mut libc::c_void, len) };
    }
}

impl<T: Copy> Drop for PageBuf<T> {
    fn drop(&mut self) {
        let addr = self.ptr.as_ptr() as usize;
        // While recycling is on, the mapping goes back to the cache, zeroed (`crate::recycle`).
        if !crate::recycle::give(addr, self.map_len) {
            if self.map_len >= (1 << 20) {
                unmap_async(addr, self.map_len);
            } else {
                unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.map_len) };
            }
        }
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

/// Tests that use the cache (it is global) take this first.
#[cfg(test)]
pub(crate) static TEST_CACHE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    /// How many of the pages of `[addr, addr + len)` are resident.
    fn resident_pages(addr: *mut u8, len: usize) -> usize {
        let pages = len / page_size();
        let mut v = vec![0 as libc::c_char; pages];
        let rc = unsafe { libc::mincore(addr.cast(), len, v.as_mut_ptr()) };
        assert_eq!(rc, 0);
        v.iter().filter(|&&b| b & libc::MINCORE_INCORE as libc::c_char != 0).count()
    }

    #[test]
    fn prefault_makes_pages_resident_and_zeroed_takes_the_region() {
        let _g = TEST_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let pool = Pool::new(4);
        let bytes = 6 << 20;
        let cold = PageBuf::<u8>::zeroed(bytes).unwrap();
        assert_eq!(resident_pages(cold.as_ptr(), cold.map_len()), 0);
        drop(cold);
        prefault(&pool, &[(bytes, bytes)]).unwrap();
        assert_eq!(prefaulted_regions(), 1);
        let warm = PageBuf::<u8>::zeroed(bytes).unwrap();
        assert_eq!(prefaulted_regions(), 0);
        assert_eq!(resident_pages(warm.as_ptr(), warm.map_len()), warm.map_len() / page_size());
        assert!(warm.as_slice().iter().all(|&b| b == 0));
    }
}
