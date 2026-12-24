#![allow(dead_code)]
//! Command-buffer flight tracking stub for hosts without the Metal backend: there are no GPU flights.

pub(crate) fn has_real_flights() -> bool {
    false
}

pub(crate) fn live_is_empty() -> bool {
    true
}

pub(crate) fn report(_overdue: &[u64], _lock_wait_ns: u64) -> String {
    "(no GPU command buffers in flight; no GPU runtime on this host)".to_string()
}
