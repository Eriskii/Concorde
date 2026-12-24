//! Finding the pass that breaks a program. Every pass runs through [`pass`], which does nothing more unless one of
//! these switches is set:
//!
//! - `CONCORDE_OPT_VERIFY=1`: [`SsaFn::verify`] after every pass; the first broken rule of each function is printed
//!   with the pass that broke it, and the build ends with status 101.
//! - `CONCORDE_OPT_RUN=1`: every function runs on made-up inputs before and after every pass that changed it, and must
//!   do the same ([`crate::runcheck`]); the first difference of each function is printed, and the build ends with status
//!   101. A range (`CONCORDE_OPT_RUN=24..48`) picks other inputs; `=1` is `0..24`. Then the ARM64 machine code of every
//!   function runs on the same inputs, and must do what the function does; the stage that breaks it is named.
//! - `CONCORDE_OPT_FN=lo..hi` (or one id): only these functions are optimized. The others are lifted and compiled as
//!   they came.
//! - `CONCORDE_OPT_STEPS=n`: only the first `n` passes run on the last function `CONCORDE_OPT_FN` names. A function's
//!   passes always run in the same order, so a binary search over the end of the range, then over `n`, finds the pass
//!   that breaks a program; `CONCORDE_OPT_TRACE=1` prints the number and the name of each pass on that function.
//! - `CONCORDE_OPT_SKIP=gvn.thread_jumps,..`: these passes, or steps of passes, do not run. A name none of them has is
//!   reported at the end. (`lower.*` names are lowering's, `WorkPolicy::without_skipped`.)
//! - `CONCORDE_OPT_DUMP=1`: with these functions, the IR after every pass that changed it.
//!
//! `optfuzz --file F.rs` (crates/concorde-bench) does the searches.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use concorde_codegen::ir::{ModuleBuf, NativeFn};
use concorde_cpu::shared_pool;

use crate::runcheck::{Kept, Promises, Ran, World, code_differs, differs};
use crate::ir::SsaFn;

struct Switches {
    any: bool,
    verify: bool,
    /// `CONCORDE_OPT_RUN`: the inputs.
    run: Option<(u32, u32)>,
    trace: bool,
    dump: bool,
    /// `CONCORDE_OPT_FN`.
    fns: Option<(u32, u32)>,
    steps: Option<u32>,
    /// `CONCORDE_OPT_SKIP`, and whether a pass had the name.
    skip: Vec<(String, AtomicBool)>,
    /// Passes entered so far, per function id.
    count: Vec<AtomicU32>,
    broken: AtomicUsize,
    /// Functions with a difference already reported.
    said: Vec<AtomicBool>,
}

static WORLD: OnceLock<World> = OnceLock::new();
/// The same with the functions as the backend gets them.
static BACKEND: OnceLock<World> = OnceLock::new();
/// Comparisons no input could be used for, and the others.
static COMPARED: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// The blocks of the compared functions: those that ran, all.
static BLOCKS: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

/// Function ids at or above this are not counted apart (none of the programs under test come near).
const MAX_FNS: usize = 1 << 21;

/// What `CONCORDE_OPT_SKIP` turns off by a flag of its own (`OptBisect` in lib.rs).
const MAIN_PASSES: [&str; 11] =
    ["mem2reg", "sroa", "sccp", "rodata", "gvn", "mem_opt", "attrs", "loop_opt", "layout", "peep", "sched"];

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
        let (verify, trace, dump) = (on("CONCORDE_OPT_VERIFY"), on("CONCORDE_OPT_TRACE"), on("CONCORDE_OPT_DUMP"));
        let fns = std::env::var("CONCORDE_OPT_FN").ok().and_then(|s| range(&s));
        let steps = std::env::var("CONCORDE_OPT_STEPS").ok().and_then(|s| s.trim().parse().ok());
        let run = match std::env::var("CONCORDE_OPT_RUN").ok().filter(|v| v != "0").and_then(|v| range(&v)) {
            Some((1, 2)) => Some((0, 24)),
            r => r,
        };
        let skip = std::env::var("CONCORDE_OPT_SKIP").unwrap_or_default();
        let skip = skip.split(',').map(str::trim).filter(|n| !n.is_empty() && !n.starts_with("lower."));
        let skip: Vec<_> = skip.map(|n| (n.to_string(), AtomicBool::new(MAIN_PASSES.contains(&n)))).collect();
        let any = run.is_some() || verify || trace || dump || fns.is_some() || steps.is_some() || !skip.is_empty();
        let n = if any { MAX_FNS } else { 0 };
        let count = (0..n).map(|_| AtomicU32::new(0)).collect();
        let said = (0..if run.is_some() { MAX_FNS } else { 0 }).map(|_| AtomicBool::new(false)).collect();
        Switches { any, verify, run, trace, dump, fns, steps, skip, count, broken: AtomicUsize::new(0), said }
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

/// Whether `CONCORDE_OPT_SKIP` names this pass.
fn skipped(s: &Switches, name: &str) -> bool {
    s.skip.iter().any(|(n, met)| n == name && (met.load(Ordering::Relaxed) || !met.swap(true, Ordering::Relaxed)))
}

/// Counts a pass on function `id`; false if a switch turns it off.
fn enter(s: &Switches, id: u32, name: &str, f: &str) -> bool {
    let n = s.count.get(id as usize).map_or(0, |c| c.fetch_add(1, Ordering::Relaxed)) + 1;
    let run = named(s, id) && (!last(s, id) || s.steps.is_none_or(|steps| n <= steps)) && !skipped(s, name);
    if s.trace && last(s, id) {
        eprintln!("[opt] fn {id} step {n} {name} {f}{}", if run { "" } else { " (off)" });
    }
    run
}

fn checked<R: Default>(s: &Switches, f: &mut SsaFn, name: &'static str, run: impl FnOnce(&mut SsaFn) -> R) -> R {
    if !enter(s, f.func_id, name, &f.name) {
        return R::default();
    }
    let before = (s.dump && named(s, f.func_id)).then(|| format!("{f:#?}"));
    // (A step of a pass has a dot in its name.)
    let verify = |f: &SsaFn| {
        if name.contains('.') { f.verify_step() } else { f.verify() }.and_then(|()| crate::verify::escapes(f))
    };
    let was_good = s.verify && verify(f).is_ok();
    let old = s.run.is_some().then(|| f.clone());
    let r = run(f);
    if let Some(old) = old {
        same(s, &old, f, name);
    }
    if was_good && let Err(e) = verify(f) {
        report(s, f, name, &e);
    }
    if let Some(before) = before {
        let after = format!("{f:#?}");
        if after != before {
            eprintln!("[opt] fn {} after {name}: {after}", f.func_id);
        }
    }
    r
}

/// Compares what `f` does with what it did before.
fn same(s: &Switches, old: &SsaFn, f: &SsaFn, by: &str) {
    let changed = old.blocks.len() != f.blocks.len()
        || old.blocks.iter().zip(&f.blocks).any(|(a, b)| a.phis != b.phis || a.insts != b.insts || a.term != b.term);
    let (Some(world), Some(said), Some((lo, hi))) = (WORLD.get(), s.said.get(f.func_id as usize), s.run) else {
        return;
    };
    if !changed || said.load(Ordering::Relaxed) {
        return;
    }
    let mut ran = Ran::default();
    let e = differs(world, old, f, lo as u64..hi as u64, &mut ran);
    COMPARED[(ran.inputs > 0) as usize].fetch_add(1, Ordering::Relaxed);
    BLOCKS[0].fetch_add(ran.blocks.iter().filter(|b| **b).count(), Ordering::Relaxed);
    BLOCKS[1].fetch_add(old.blocks.len(), Ordering::Relaxed);
    if let Some(e) = e
        && !said.swap(true, Ordering::Relaxed)
    {
        report(s, f, by, &e);
    }
}

fn report(s: &Switches, f: &SsaFn, name: &str, e: &str) {
    if s.broken.fetch_add(1, Ordering::Relaxed) < 40 {
        eprintln!("[opt] fn {} `{}` broken by {name}: {e}", f.func_id, f.name);
    }
}

/// Before the first pass: `CONCORDE_OPT_RUN` calls functions as they were lifted.
pub(crate) fn begin(m: &ModuleBuf, view: &crate::lift::LiftView) {
    if switches().run.is_some() {
        WORLD.get_or_init(|| {
            World::new(m, (0..m.n_funcs).map(|id| crate::lift::lift_fn_from_view(view, id as u32)).collect())
        });
    }
}

/// Checks a function no [`pass`] made: one just lifted, or changed by the inliner.
pub(crate) fn made(f: &SsaFn, by: &'static str) {
    let s = switches();
    if s.run.is_some() {
        as_lifted(s, f, by);
    }
    if s.verify
        && let Err(e) = f.verify().and_then(|()| crate::verify::escapes(f))
    {
        report(s, f, by, &e);
    }
}

fn as_lifted(s: &Switches, f: &SsaFn, by: &str) {
    if let Some(Some(old)) = WORLD.get().and_then(|w| w.fns.get(f.func_id as usize)) {
        same(s, old, f, by);
    }
}

/// Ends the build if a pass broke a function.
pub(crate) fn finish(fns: &[Option<SsaFn>]) {
    static SAID: AtomicBool = AtomicBool::new(false);
    let s = switches();
    for (name, _) in s.skip.iter().filter(|(_, met)| !met.load(Ordering::Relaxed)) {
        eprintln!("[opt] CONCORDE_OPT_SKIP: no pass called `{name}` ran");
    }
    if s.run.is_some() {
        shared_pool().for_each_claimed(fns.len(), 8, |i| {
            if let Some(f) = &fns[i] {
                as_lifted(s, f, "something between the passes");
            }
        });
        let [no, yes] = [0, 1].map(|k| COMPARED[k].load(Ordering::Relaxed));
        let [reached, all] = [0, 1].map(|k| BLOCKS[k].load(Ordering::Relaxed));
        eprintln!(
            "[opt] compared {yes} changes of functions, {no} more on no usable input; {}% of their blocks ran",
            100 * reached / all.max(1)
        );
    }
    let n = s.broken.load(Ordering::Relaxed);
    if n > 0 && !SAID.swap(true, Ordering::Relaxed) {
        eprintln!("[opt] {n} broken function(s)");
        std::process::exit(101);
    }
}

/// Before the backend: machine code calls functions as they are now.
pub(crate) fn backend(m: &ModuleBuf, fns: &[Option<SsaFn>]) {
    if switches().run.is_some() {
        for n in COMPARED.iter().chain(&BLOCKS) {
            n.store(0, Ordering::Relaxed);
        }
        BACKEND.get_or_init(|| World::new(m, fns.to_vec()));
    }
}

/// Compares the machine code of `f` with `f`. `with` makes the code with only the first stages of the backend.
#[inline]
pub(crate) fn machine(
    f: &SsaFn,
    code: &NativeFn,
    promises: &Promises,
    names: &[&str],
    with: impl Fn(usize) -> Option<NativeFn>,
) {
    let s = switches();
    if let (Some((lo, hi)), Some(world)) = (s.run, BACKEND.get())
        && named(s, f.func_id)
    {
        let inputs = lo as u64..hi as u64;
        let mut ran = Ran::default();
        let e = code_differs(world, f, code, promises, inputs.clone(), &mut ran);
        COMPARED[(ran.inputs > 0) as usize].fetch_add(1, Ordering::Relaxed);
        BLOCKS[0].fetch_add(ran.blocks.iter().filter(|b| **b).count(), Ordering::Relaxed);
        BLOCKS[1].fetch_add(f.blocks.len(), Ordering::Relaxed);
        if let Some(mut e) = e {
            let mut by = "the backend";
            for (n, name) in names.iter().enumerate() {
                // (What its callers count on was read off the finished code.)
                let promises = Promises { of: promises.of, own: Kept::default() };
                let differs = |c: NativeFn| code_differs(world, f, &c, &promises, inputs.clone(), &mut Ran::default());
                if let Some(first) = with(n).and_then(differs) {
                    (e, by) = (first, name);
                    break;
                }
            }
            report(s, f, by, &e);
        }
    }
}

/// Ends the build if machine code differs from its function.
pub(crate) fn finish_backend() {
    let s = switches();
    if s.run.is_none() {
        return;
    }
    let [no, yes] = [0, 1].map(|k| COMPARED[k].load(Ordering::Relaxed));
    let [reached, all] = [0, 1].map(|k| BLOCKS[k].load(Ordering::Relaxed));
    eprintln!(
        "[opt] compared the machine code of {yes} functions, {no} more on no usable input; {}% of their blocks ran",
        100 * reached / all.max(1)
    );
    let unknown = crate::runcheck::unknown_words();
    if !unknown.is_empty() {
        let n: usize = unknown.iter().map(|x| x.1).sum();
        let some: Vec<_> = unknown.iter().take(8).map(|x| format!("{:#010x} ({})", x.0, x.1)).collect();
        eprintln!("[opt] {n} runs ended at instructions runcheck does not know: {}", some.join(", "));
    }
    let n = s.broken.load(Ordering::Relaxed);
    if n > 0 {
        eprintln!("[opt] {n} broken function(s)");
        std::process::exit(101);
    }
}
