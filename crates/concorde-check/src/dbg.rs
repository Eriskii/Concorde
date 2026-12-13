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
/// Every drain is also run per body by the resident drain's twin (`gpu::resident::drain_lane`) and compared.
pub const DRAIN_TWIN: usize = 8;
/// Drains run as parallel unification (`gpu::punify`), the sequential drain only where a body met a mismatch.
pub const PAR_DRAIN: usize = 9;
const NAMES: [&str; 10] = [
    "ECHK_DEBUG",
    "ECHK_OBL",
    "ECHK_COERCE",
    "ECHK_CAP",
    "ECHK_STUCK",
    "ECHK_RESOLVE",
    "ECHK_RESOLVE_TWIN",
    "ECHK_CENSUS",
    "ECHK_DRAIN_TWIN",
    "ECHK_PAR_DRAIN",
];

/// 0 not read yet, 1 off, 2 on.
static STATE: [AtomicU8; 10] = [const { AtomicU8::new(0) }; 10];

/// Whether switch `i` is set.
#[inline]
pub fn on(i: usize) -> bool {
    match STATE[i].load(Ordering::Relaxed) {
        0 => {
            let v = std::env::var_os(NAMES[i]).is_some();
            STATE[i].store(1 + v as u8, Ordering::Relaxed);
            v
        }
        s => s == 2 && BODY_OK.with(|c| c.get()),
    }
}

thread_local! {
    /// Whether the body being checked matches `ECHK_BODY` (always, without it).
    static BODY_OK: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// `ECHK_BODY=<part of a def path>`: the switches print only while a matching body's items fire or its constraints
/// are generated.
pub fn body_filter() -> Option<&'static str> {
    static F: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    F.get_or_init(|| std::env::var("ECHK_BODY").ok()).as_deref()
}

/// Marks whether the body now being checked is the one `ECHK_BODY` names.
pub fn set_body(path: Option<&str>) {
    if let Some(f) = body_filter() {
        BODY_OK.with(|c| c.set(path.is_some_and(|p| p.contains(f))));
    }
}

/// Rule 782 (`docs/TYPES.md`): on unless `CONCORDE_EXPECT_CALLS=0`.
pub fn expect_calls() -> bool {
    static S: AtomicU8 = AtomicU8::new(0);
    match S.load(Ordering::Relaxed) {
        0 => {
            let v = std::env::var_os("CONCORDE_EXPECT_CALLS").is_none_or(|x| x != "0");
            S.store(1 + v as u8, Ordering::Relaxed);
            v
        }
        s => s == 2,
    }
}
