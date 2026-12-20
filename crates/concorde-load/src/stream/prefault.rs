//! Faulting in the global columns and the source buffer ahead of the workers, on a couple of threads of their own.
//!
//! A first touch of a 16 KiB page costs 1 to 2 us (the kernel zeroes it), and a load touches about 8000 pages: 60 MB
//! of columns, 17 MB of source and the workers' scratch. Spare cores take the columns' share with
//! `madvise(MADV_WILLNEED)`, which on XNU faults anonymous pages in (faster than touching them: no trap per page) and
//! never reads or writes their contents, so it cannot race with the workers that fill them meanwhile; a worker that
//! gets to a page first just finds it resident (or pays the fault itself, as it would anyway).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

/// A range of memory to make resident, in order: `(address, bytes)`.
pub type Stream = (usize, usize);

/// The prefault threads. Dropping it (also on unwinding) stops them and waits for them, so no thread outlives the
/// memory it was given.
pub struct Prefault {
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

/// Bytes a stream is advised in one go before the thread moves on to its next stream.
const CHUNK: usize = 1 << 20;

impl Prefault {
    /// Starts `threads` threads faulting in `streams` (stream `i` by thread `i % threads`), at utility priority.
    ///
    /// # Safety
    /// Every stream must stay mapped until the returned `Prefault` is dropped or finished.
    pub unsafe fn start(streams: Vec<Stream>, threads: usize) -> Prefault {
        let stop = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();
        for id in 0..threads {
            let mine: Vec<Stream> = streams.iter().copied().skip(id).step_by(threads).collect();
            let stop = stop.clone();
            let spawned = std::thread::Builder::new().name(format!("concorde-load-prefault-{id}")).spawn(move || {
                concorde_cpu::Qos::Utility.set_current();
                advise(&mine, &stop);
            });
            if let Ok(h) = spawned {
                handles.push(h);
            }
        }
        Prefault { stop, handles }
    }

    /// Stops the threads (they may be done long since) and waits for them.
    pub fn finish(self) {}
}

impl Drop for Prefault {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn advise(streams: &[Stream], stop: &AtomicBool) {
    let page = concorde_cpu::page_size();
    let mut done = vec![0usize; streams.len()];
    loop {
        let mut left = false;
        for (i, &(addr, bytes)) in streams.iter().enumerate() {
            let end = (done[i] + CHUNK).min(bytes);
            if end > done[i] {
                // Whole pages only (the mapping's own pages: a stream starts at a mapping's start or inside it).
                let lo = (addr + done[i]) & !(page - 1);
                let hi = (addr + end).next_multiple_of(page);
                // SAFETY: the pages are inside the stream's mapping, which the caller keeps mapped; `MADV_WILLNEED`
                // only faults them in and leaves their contents alone. A failure only means no prefetch.
                unsafe { libc::madvise(lo as *mut libc::c_void, hi - lo, libc::MADV_WILLNEED) };
            }
            done[i] = end;
            left |= end < bytes;
            if stop.load(Ordering::Relaxed) {
                return;
            }
        }
        if !left {
            return;
        }
    }
}
