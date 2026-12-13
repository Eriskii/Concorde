//! Timing chaos for determinism tests (`CONCORDE_CHAOS=N`, off by default): the places where work is handed between
//! threads (a check worker taking its next chunk, a lowering shard taking its next item) call [`pause`], which with
//! `CONCORDE_CHAOS` set sleeps a random 0-`N` us about one time in four, and [`coin`], which flips a random coin there.
//! The output must not change: two builds of one input are byte-identical whatever the threads' timing, and this makes
//! the timings that are rare under load (a worker that takes the chunks in another order, a shard that runs dry and
//! takes another's work) common, so a stage whose output depends on them shows it within a few runs
//! (`tools/determinism.py`, `CONCORDE_CHECK_REPEAT`, `CONCORDE_LOWER_REPEAT`).

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, Ordering};

/// `u32::MAX` unknown, 0 off, else the longest pause in us.
static MAX_US: AtomicU32 = AtomicU32::new(u32::MAX);

thread_local! {
    static RNG: Cell<u64> = const { Cell::new(0) };
}

/// Whether chaos is on (`CONCORDE_CHAOS` set to a number above 0).
#[inline]
pub fn on() -> bool {
    max_us() != 0
}

fn max_us() -> u32 {
    match MAX_US.load(Ordering::Relaxed) {
        u32::MAX => {
            let v = std::env::var("CONCORDE_CHAOS").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
            MAX_US.store(v.min(u32::MAX - 1), Ordering::Relaxed);
            v
        }
        v => v,
    }
}

/// The thread's next random number (xorshift, seeded from the clock and the thread's address on first use: every
/// run differs).
fn next() -> u64 {
    RNG.with(|r| {
        let mut x = r.get();
        if x == 0 {
            let t =
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
            x = t ^ (r as *const Cell<u64> as u64).rotate_left(29) | 1;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        r.set(x);
        x
    })
}

/// With chaos on: about one time in four, sleeps a random 0-`N` us (`N` = `CONCORDE_CHAOS`).
#[inline]
pub fn pause() {
    if !on() {
        return;
    }
    let r = next();
    if r & 3 == 0 {
        let us = (r >> 8) % (max_us() as u64 + 1);
        std::thread::sleep(std::time::Duration::from_micros(us));
    }
}

/// With chaos on, true one time in `n`; always false with chaos off.
#[inline]
pub fn coin(n: u64) -> bool {
    on() && next().is_multiple_of(n.max(1))
}
