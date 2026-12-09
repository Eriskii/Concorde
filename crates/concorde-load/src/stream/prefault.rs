//! Faulting in the global columns and the source buffer ahead of the workers, on a couple of threads of their own.
//!
//! A first touch of a 16 KiB page costs 1 to 2 us (the kernel zeroes it), and a load touches about 8000 pages: 60 MB
//! of columns, 17 MB of source and the workers' scratch. Spare cores take the columns' share: each page is touched
//! with an atomic `fetch_or(0)`, a write that cannot change data a worker has stored there meanwhile, so a worker
//! that gets to a page first just finds it resident (or pays the fault itself, as it would anyway).

use concorde_cpu::page_size;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::thread::JoinHandle;

/// A range of memory to make resident, in order: `(address, bytes)`.
pub type Stream = (usize, usize);

pub struct Prefault {
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

/// Bytes a stream is touched in one go before the thread moves on to its next stream.
const CHUNK: usize = 1 << 20;

impl Prefault {
    /// Starts `threads` threads touching `streams` (stream `i` by thread `i % threads`), at utility priority.
    ///
    /// # Safety
    /// Every stream must be mapped, readable and writable until [`Prefault::finish`] returns.
    pub unsafe fn start(streams: Vec<Stream>, threads: usize) -> Prefault {
        let stop = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();
        for id in 0..threads {
            let mine: Vec<Stream> = streams.iter().copied().skip(id).step_by(threads).collect();
            let stop = stop.clone();
            let spawned = std::thread::Builder::new().name(format!("concorde-load-prefault-{id}")).spawn(move || {
                concorde_cpu::Qos::Utility.set_current();
                touch(&mine, &stop);
            });
            if let Ok(h) = spawned {
                handles.push(h);
            }
        }
        Prefault { stop, handles }
    }

    /// Stops the threads (they may be done long since) and waits for them.
    pub fn finish(self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.handles {
            let _ = h.join();
        }
    }
}

fn touch(streams: &[Stream], stop: &AtomicBool) {
    let page = page_size();
    let mut done = vec![0usize; streams.len()];
    loop {
        let mut left = false;
        for (i, &(addr, bytes)) in streams.iter().enumerate() {
            let end = (done[i] + CHUNK).min(bytes);
            let mut off = done[i];
            while off < end {
                // SAFETY: inside the stream, which the caller keeps mapped; `fetch_or(0)` leaves the byte as it is.
                unsafe { AtomicU8::from_ptr((addr + off) as *mut u8) }.fetch_or(0, Ordering::Relaxed);
                off += page;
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
