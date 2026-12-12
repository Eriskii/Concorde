//! Debug switches read from the environment once per process (`ECHK_*`). Reading an environment variable takes a
//! global lock and scans the whole environment, too slow for the item rules, which test these switches on every
//! attempt.

use std::sync::atomic::{AtomicU8, Ordering};

pub const DEBUG: usize = 0;
pub const OBL: usize = 1;
pub const COERCE: usize = 2;
pub const CAP: usize = 3;
pub const STUCK: usize = 4;
/// Node types resolved by `gpu::resolve` are also resolved by the CPU path and compared (`gpu::resolve::MISMATCH`).
pub const RESOLVE: usize = 5;
/// The CPU path (`exec::run_typed`) takes its node types from the resolve twin where it decides.
pub const RESOLVE_TWIN: usize = 6;
/// The round census (`gpu::census`).
pub const CENSUS: usize = 7;
const NAMES: [&str; 8] = [
    "ECHK_DEBUG",
    "ECHK_OBL",
    "ECHK_COERCE",
    "ECHK_CAP",
    "ECHK_STUCK",
    "ECHK_RESOLVE",
    "ECHK_RESOLVE_TWIN",
    "ECHK_CENSUS",
];

/// 0 not read yet, 1 off, 2 on.
static STATE: [AtomicU8; 8] = [const { AtomicU8::new(0) }; 8];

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
