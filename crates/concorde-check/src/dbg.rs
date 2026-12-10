//! Debug switches read from the environment once per process (`ECHK_*`). Reading an environment variable takes a
//! global lock and scans the whole environment, too slow for the item rules, which test these switches on every
//! attempt.

use std::sync::atomic::{AtomicU8, Ordering};

pub const DEBUG: usize = 0;
pub const OBL: usize = 1;
pub const COERCE: usize = 2;
pub const CAP: usize = 3;
pub const STUCK: usize = 4;
const NAMES: [&str; 5] = ["ECHK_DEBUG", "ECHK_OBL", "ECHK_COERCE", "ECHK_CAP", "ECHK_STUCK"];

/// 0 not read yet, 1 off, 2 on.
static STATE: [AtomicU8; 5] = [const { AtomicU8::new(0) }; 5];

/// Whether switch `i` is set.
#[inline]
pub fn on(i: usize) -> bool {
    match STATE[i].load(Ordering::Relaxed) {
        0 => {
            let v = std::env::var_os(NAMES[i]).is_some();
            STATE[i].store(1 + v as u8, Ordering::Relaxed);
            v
        }
        s => s == 2,
    }
}
