//! Recycling dropped `PageBuf`s within a phase that maps and drops many of similar sizes (the front's body step parses
//! macro outputs round after round, each parse mapping its buffers fresh and unmapping them after): while it is on
//! (`recycle_start`), a dropped `PageBuf` of at least `MIN_BYTES` is not unmapped but handed to a thread of its own,
//! which zeroes it in place (`madvise(MADV_ZERO)`: the pages stay resident) and puts it into the prefault cache
//! (`pages.rs`), where the next `PageBuf::zeroed` of about its size takes it and finds its pages in, instead of
//! faulting them in on the threads that write it (first-touch faults are about a third of such a parse's time). At most
//! `cap` bytes are held at once; `recycle_stop` unmaps what is left, on a thread of its own. A mapping the zeroing
//! fails on is unmapped.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};

/// Smaller mappings are unmapped as usual.
const MIN_BYTES: usize = 1 << 16;

struct State {
    tx: Sender<(usize, usize)>,
    /// Bytes handed over and not yet taken out of the cache again.
    held: Arc<AtomicUsize>,
    cap: usize,
    zeroer: std::thread::JoinHandle<()>,
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts recycling dropped `PageBuf`s, holding at most `cap` bytes at once (a no-op if it is on).
pub fn recycle_start(cap: usize) {
    let mut s = state();
    if s.is_some() {
        return;
    }
    let (tx, rx) = channel::<(usize, usize)>();
    let held = Arc::new(AtomicUsize::new(0));
    let h = held.clone();
    let zeroer = std::thread::spawn(move || {
        let _span = crate::trace::span("recycle: zero dropped PageBufs");
        for (addr, len) in rx {
            // SAFETY: a whole mapping the dropped `PageBuf` owned and nothing else refers to.
            if unsafe { libc::madvise(addr as *mut libc::c_void, len, libc::MADV_ZERO) } == 0 {
                crate::pages::cache_put(addr, len, true);
            } else {
                h.fetch_sub(len, Ordering::Relaxed);
                unsafe { libc::munmap(addr as *mut libc::c_void, len) };
            }
        }
    });
    *s = Some(State { tx, held, cap, zeroer });
    ACTIVE.store(true, Ordering::Release);
}

/// Stops recycling: dropped `PageBuf`s are unmapped again, and the recycled mappings nobody took are unmapped on a
/// thread of its own (after the zeroing thread is done).
pub fn recycle_stop() {
    let mut guard = state();
    let Some(State { tx, zeroer, .. }) = guard.take() else { return };
    ACTIVE.store(false, Ordering::Release);
    drop(guard);
    drop(tx);
    std::thread::spawn(move || {
        crate::qos::Qos::Utility.set_current();
        let _ = zeroer.join();
        let _span = crate::trace::span("recycle: unmap the rest");
        for (addr, len) in crate::pages::cache_take_recycled() {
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
    if st.held.load(Ordering::Relaxed) + len > st.cap {
        return false;
    }
    st.held.fetch_add(len, Ordering::Relaxed);
    if st.tx.send((addr, len)).is_err() {
        st.held.fetch_sub(len, Ordering::Relaxed);
        return false;
    }
    true
}

/// A recycled mapping of `len` bytes was taken out of the cache.
pub(crate) fn taken(len: usize) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if let Some(st) = state().as_ref() {
        st.held.fetch_sub(len, Ordering::Relaxed);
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
}
