//! Finding the pass that breaks a program. Every pass runs through [`pass`], which does nothing more unless one of
//! these switches is set:
//!
//! - `CONCORDE_OPT_VERIFY=1`: [`SsaFn::verify`] after every pass; the first broken rule of each function is printed
//!   with the pass that broke it, and the build ends with status 101.
//! - `CONCORDE_OPT_FN=lo..hi` (or one id): only these functions are optimized. The others are lifted and compiled as
//!   they came.
//! - `CONCORDE_OPT_STEPS=n`: only the first `n` passes run on the last function `CONCORDE_OPT_FN` names. A function's
//!   passes always run in the same order, so a binary search over the end of the range, then over `n`, finds the pass
//!   that breaks a program; `CONCORDE_OPT_TRACE=1` prints the number and the name of each pass on that function.
//! - `CONCORDE_OPT_DUMP=1`: with these functions, the IR after every pass that changed it.
//!
//! `optfuzz --file F.rs` (crates/concorde-bench) does the searches.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use crate::ir::SsaFn;

struct Switches {
    any: bool,
    verify: bool,
    trace: bool,
    dump: bool,
    /// `CONCORDE_OPT_FN`.
    fns: Option<(u32, u32)>,
    steps: Option<u32>,
    /// Passes entered so far, per function id.
    count: Vec<AtomicU32>,
    broken: AtomicUsize,
}

/// Function ids at or above this are not counted apart (none of the programs under test come near).
const MAX_FNS: usize = 1 << 21;

/// `lo..hi`, `lo..`, `..hi` or one number.
pub(crate) fn range(s: &str) -> Option<(u32, u32)> {
    let num = |s: &str, none: u32| if s.trim().is_empty() { Some(none) } else { s.trim().parse().ok() };
    match s.split_once("..") {
        Some((lo, hi)) => Some((num(lo, 0)?, num(hi, u32::MAX)?)),
        None => num(s, 0).map(|n| (n, n + 1)),
    }
}

fn switches() -> &'static Switches {
    static S: OnceLock<Switches> = OnceLock::new();
    S.get_or_init(|| {
        let on = |k: &str| std::env::var(k).is_ok_and(|v| v != "0" && !v.is_empty());
        let (verify, trace, dump) = (
            on("CONCORDE_OPT_VERIFY"),
            on("CONCORDE_OPT_TRACE"),
            std::env::var("CONCORDE_OPT_DUMP").is_ok_and(|v| v == "1"),
        );
        let fns = std::env::var("CONCORDE_OPT_FN").ok().and_then(|s| range(&s));
        let steps = std::env::var("CONCORDE_OPT_STEPS").ok().and_then(|s| s.trim().parse().ok());
        let any = verify || trace || dump || fns.is_some() || steps.is_some();
        let n = if any { MAX_FNS } else { 0 };
        let count = (0..n).map(|_| AtomicU32::new(0)).collect();
        Switches { any, verify, trace, dump, fns, steps, count, broken: AtomicUsize::new(0) }
    })
}

/// Runs one pass on `f`, or, when a switch turns it off, returns `R::default()` (nothing changed).
#[inline]
pub fn pass<R: Default>(f: &mut SsaFn, name: &'static str, run: impl FnOnce(&mut SsaFn) -> R) -> R {
    let _t = crate::timing::scope(name);
    let s = switches();
    if s.any { checked(s, f, name, run) } else { run(f) }
}

/// Whether the switches let a pass on function `id` run that is not a function of one `SsaFn` (inlining into it).
#[inline]
pub(crate) fn allows(id: u32, name: &'static str) -> bool {
    let s = switches();
    !s.any || enter(s, id, name, "")
}

fn named(s: &Switches, id: u32) -> bool {
    s.fns.is_none_or(|(lo, hi)| (lo..hi).contains(&id))
}

/// The function `CONCORDE_OPT_STEPS` and `CONCORDE_OPT_TRACE` are about: every one without `CONCORDE_OPT_FN`.
fn last(s: &Switches, id: u32) -> bool {
    s.fns.is_none_or(|(_, hi)| hi == id + 1)
}

/// Counts a pass on function `id`; false if a switch turns it off.
fn enter(s: &Switches, id: u32, name: &str, f: &str) -> bool {
    let n = s.count.get(id as usize).map_or(0, |c| c.fetch_add(1, Ordering::Relaxed)) + 1;
    let run = named(s, id) && (!last(s, id) || s.steps.is_none_or(|steps| n <= steps));
    if s.trace && last(s, id) {
        eprintln!("[opt] fn {id} step {n} {name} {f}{}", if run { "" } else { " (off)" });
    }
    run
}

fn checked<R: Default>(s: &Switches, f: &mut SsaFn, name: &'static str, run: impl FnOnce(&mut SsaFn) -> R) -> R {
    if !enter(s, f.func_id, name, &f.name) {
        return R::default();
    }
    let before = (s.dump && named(s, f.func_id)).then(|| crate::dump::text(f));
    // (A step of a pass has a dot in its name.)
    let verify = |f: &SsaFn| {
        if name.contains('.') { f.verify_step() } else { f.verify() }.and_then(|()| crate::verify::escapes(f))
    };
    let was_good = s.verify && verify(f).is_ok();
    let r = run(f);
    if was_good && let Err(e) = verify(f) {
        report(s, f, name, &e);
    }
    if let Some(before) = before {
        let after = crate::dump::text(f);
        if after != before {
            eprintln!("[opt] fn {} after {name}: {after}", f.func_id);
        }
    }
    r
}

fn report(s: &Switches, f: &SsaFn, name: &str, e: &str) {
    if s.broken.fetch_add(1, Ordering::Relaxed) < 40 {
        eprintln!("[opt] fn {} `{}` broken by {name}: {e}", f.func_id, f.name);
    }
}

/// Checks a function no [`pass`] made: one just lifted, or changed by the inliner.
pub(crate) fn made(f: &SsaFn, by: &'static str) {
    let s = switches();
    if s.verify
        && let Err(e) = f.verify().and_then(|()| crate::verify::escapes(f))
    {
        report(s, f, by, &e);
    }
}

/// Ends the build if a pass broke a function.
pub(crate) fn finish() {
    static SAID: AtomicBool = AtomicBool::new(false);
    let s = switches();
    let n = s.broken.load(Ordering::Relaxed);
    if n > 0 && !SAID.swap(true, Ordering::Relaxed) {
        eprintln!("[opt] {n} broken function(s)");
        std::process::exit(101);
    }
}
