//! Recycling dropped `PageBuf`s within a phase that maps and drops many of similar sizes (the front's body step parses
//! macro outputs round after round, each parse mapping its buffers fresh and unmapping them after): while it is on
//! (`recycle_start`), a dropped `PageBuf` of at least `MIN_BYTES` is not unmapped but handed to a thread of its own,
//! which zeroes it in place (`madvise(MADV_ZERO)`: the pages stay resident) and puts it into the prefault cache
//! (`pages.rs`), where the next `PageBuf::zeroed` of about its size takes it and finds its pages in, instead of
//! faulting them in on the threads that write it (first-touch faults are about a third of such a parse's time). At most
//! `cap` bytes are held at once; `recycle_stop` unmaps what is left, on a thread of its own. A mapping the zeroing
//! fails on is unmapped. Each `recycle_start` opens a new session: cached mappings are tagged with it, so a stopped
//! session's late unmapping never touches (or is charged to) the next one.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};

/// Smaller mappings are unmapped as usual.
const MIN_BYTES: usize = 1 << 16;

struct State {
    tx: Sender<(usize, usize)>,
    /// Bytes handed over and not yet taken out of the cache again.
    held: Arc<AtomicUsize>,
    cap: usize,
    session: u32,
    zeroer: std::thread::JoinHandle<()>,
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<State>> = Mutex::new(None);
/// The last session number handed out (sessions start at 1; 0 tags prefaulted cache regions).
static SESSION: AtomicU32 = AtomicU32::new(0);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn release(held: &AtomicUsize, len: usize) {
    let mut cur = held.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(len);
        match held.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(now) => cur = now,
        }
    }
}

/// Zeroes a whole mapping without unmapping it. macOS has `MADV_ZERO` (zeroes in place, pages stay resident);
/// Linux has no equivalent, so `MADV_DONTNEED` drops the pages and the next access faults in the shared zero page.
fn zero_mapping(addr: usize, len: usize) -> bool {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: a whole mapping owned by the recycled `PageBuf`.
        unsafe { libc::madvise(addr as *mut libc::c_void, len, libc::MADV_ZERO) == 0 }
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: as above.
        unsafe { libc::madvise(addr as *mut libc::c_void, len, libc::MADV_DONTNEED) == 0 }
    }
}

/// Starts recycling dropped `PageBuf`s, holding at most `cap` bytes at once (a no-op if it is on).
pub fn recycle_start(cap: usize) {
    let mut s = state();
    if s.is_some() {
        return;
    }
    let session = SESSION.fetch_add(1, Ordering::Relaxed).wrapping_add(1).max(1);
    let (tx, rx) = channel::<(usize, usize)>();
    let held = Arc::new(AtomicUsize::new(0));
    let h = held.clone();
    let zeroer = std::thread::spawn(move || {
        let _span = crate::trace::span("recycle: zero dropped PageBufs");
        for (addr, len) in rx {
            if zero_mapping(addr, len) {
                crate::pages::cache_put(addr, len, session);
            } else {
                release(&h, len);
                unsafe { libc::munmap(addr as *mut libc::c_void, len) };
            }
        }
    });
    *s = Some(State { tx, held, cap, session, zeroer });
    ACTIVE.store(true, Ordering::Release);
}

/// Stops recycling: dropped `PageBuf`s are unmapped again, and the recycled mappings nobody took are unmapped on a
/// thread of its own (after the zeroing thread is done).
pub fn recycle_stop() {
    let mut guard = state();
    let Some(State { tx, zeroer, session, .. }) = guard.take() else { return };
    ACTIVE.store(false, Ordering::Release);
    drop(guard);
    drop(tx);
    std::thread::spawn(move || {
        crate::qos::Qos::Utility.set_current();
        let _ = zeroer.join();
        let _span = crate::trace::span("recycle: unmap the rest");
        for (addr, len) in crate::pages::cache_take_recycled(session) {
            // SAFETY: a recycled mapping in the cache, owned by nobody.
            unsafe { libc::munmap(addr as *mut libc::c_void, len) };
        }
    });
}

/// Called by `PageBuf::drop` with its mapping: true if recycling took it (the caller must not unmap it).
pub(crate) fn give(addr: usize, len: usize) -> bool {
    if len < MIN_BYTES || !ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let s = state();
    let Some(st) = s.as_ref() else { return false };
    if st.held.load(Ordering::Relaxed).saturating_add(len) > st.cap {
        return false;
    }
    st.held.fetch_add(len, Ordering::Relaxed);
    if st.tx.send((addr, len)).is_err() {
        release(&st.held, len);
        return false;
    }
    true
}

/// A mapping of `len` bytes that recycling session `session` zeroed was taken out of the cache.
pub(crate) fn taken(len: usize, session: u32) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if let Some(st) = state().as_ref()
        && st.session == session
    {
        release(&st.held, len);
    }
}

#[cfg(test)]
mod tests {
    use crate::PageBuf;

    #[test]
    fn a_recycled_pagebuf_comes_back_zeroed() {
        let _g = crate::pages::TEST_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = 3 << 20;
        super::recycle_start(64 << 20);
        let mut a = PageBuf::<u32>::zeroed(bytes / 4).unwrap();
        a.as_mut_slice().iter_mut().enumerate().for_each(|(i, x)| *x = i as u32 | 1);
        let addr = a.as_ptr() as usize;
        drop(a);
        // The zeroing thread puts it into the cache.
        let t0 = std::time::Instant::now();
        while crate::pages::prefaulted_regions() == 0 && t0.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        let b = PageBuf::<u32>::zeroed(bytes / 4).unwrap();
        assert_eq!(b.as_ptr() as usize, addr, "the recycled mapping was taken");
        assert!(b.as_slice().iter().all(|&x| x == 0), "a recycled mapping reads as zero");
        super::recycle_stop();
        drop(b);
    }

    /// A stopped session's background unmapping must neither unmap the next session's cached mappings nor be charged
    /// to its byte count (which used to underflow to `usize::MAX` and refuse every later mapping).
    #[test]
    fn a_restarted_session_keeps_its_own_mappings_and_count() {
        let _g = crate::pages::TEST_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = 2 << 20;
        let wait_cached = |n: usize| {
            let t0 = std::time::Instant::now();
            while crate::pages::prefaulted_regions() < n && t0.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
        };
        let base = crate::pages::prefaulted_regions();
        super::recycle_start(64 << 20);
        drop(PageBuf::<u8>::zeroed(bytes).unwrap());
        wait_cached(base + 1);
        super::recycle_stop();
        super::recycle_start(64 << 20);
        // Taking the old session's mapping (if the old unmapper has not yet) must not touch the new count.
        let old = PageBuf::<u8>::zeroed(bytes).unwrap();
        let c = PageBuf::<u8>::zeroed(bytes).unwrap();
        let c_addr = c.as_ptr() as usize;
        drop(c);
        std::thread::sleep(std::time::Duration::from_millis(100));
        {
            let s = super::state();
            let st = s.as_ref().unwrap();
            assert!(st.held.load(std::sync::atomic::Ordering::Relaxed) <= st.cap, "held bytes underflowed");
        }
        let again = PageBuf::<u8>::zeroed(bytes).unwrap();
        assert_eq!(again.as_ptr() as usize, c_addr, "the old session's unmapper took the new session's mapping");
        super::recycle_stop();
        drop((old, again));
    }
}
