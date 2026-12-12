//! A diagnostic: `CONCORDE_PARSE_CAPTURE=<dir>` writes the input of every [`CpuParser::parse`](super::CpuParser::parse)
//! call (tokens, file starts, entries, the pool's thread count) to `<dir>/<seq>.call`, and marks a call that
//! `parse_all_bodies` continued on the same thread with `<dir>/<seq>.deep`. `examples/cpu_calls.rs` replays them: the
//! front's parse calls as a benchmark without the rest of the front, and as inputs of the differential test.
//!
//! Format (little-endian): `b"CPC1"`, `n`, `n_files`, `n_entries`, `threads` as `u32`, then `kind` (`n` bytes),
//! `flags` (`n` bytes), `lo`, `aux` (`n` words each), `file_start` (`n_files + 1` words), `entries` (`n_entries`
//! words).

use super::classify::Tokens;
use std::cell::Cell;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

fn dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("CONCORDE_PARSE_CAPTURE").map(PathBuf::from)).as_ref()
}

static SEQ: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static LAST: Cell<Option<u32>> = const { Cell::new(None) };
}

/// Writes the input of a header pass, if capturing is on.
pub fn call(toks: &Tokens, entries: &[u32], threads: usize) {
    let Some(dir) = dir() else { return };
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let n = toks.n();
    let mut b = Vec::with_capacity(20 + 10 * n + 4 * (toks.file_start.len() + entries.len()));
    b.extend_from_slice(b"CPC1");
    for v in [n, toks.n_files(), entries.len(), threads] {
        b.extend_from_slice(&(v as u32).to_le_bytes());
    }
    b.extend_from_slice(&toks.kind[..n]);
    b.extend_from_slice(&toks.flags[..n]);
    for v in [&toks.lo[..n], &toks.aux[..n], toks.file_start, entries] {
        v.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
    }
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(dir.join(format!("{seq:05}.call")), b);
    LAST.with(|l| l.set(Some(seq)));
}

/// Marks the last call of this thread as continued by `parse_all_bodies`.
pub fn deep() {
    let Some(dir) = dir() else { return };
    if let Some(seq) = LAST.with(|l| l.take()) {
        let _ = std::fs::write(dir.join(format!("{seq:05}.deep")), b"");
    }
}
