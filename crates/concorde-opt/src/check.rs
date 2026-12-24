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
//! - `CONCORDE_OPT_NONNULL=trap`: the words lowering marked as never 0 (`SsaFn::nonnull`) are checked when the program
//!   runs; one that is 0 is a wrong mark and ends it with a load from address 8. `=off`: the marks are ignored.
//! - `CONCORDE_OPT_SKIP=gvn.thread_jumps,..`: these passes, or steps of passes, do not run. A name none of them has is
//!   reported at the end. (`lower.*` names are lowering's, `WorkPolicy::without_skipped`.)
//! - `CONCORDE_OPT_DUMP=1`: with these functions, the IR after every pass that changed it.
//!
//! `optfuzz --file F.rs` (crates/concorde-bench) does the searches.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use concorde_codegen::ir::{ModuleBuf, NativeFn, RelocTarget};
use concorde_cpu::shared_pool;

use crate::runcheck::{Kept, Promises, Ran, World, code_differs, differs, differs_between, signature};
use crate::ir::{CallTarget, GlobalKind, Inst, SsaFn, Terminator};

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

/// The program as the functions under test call it: as lifted, or as [`begin_again`] left it.
static WORLD: RwLock<Option<Arc<World>>> = RwLock::new(None);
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
        let (verify, trace, dump) = (
            on("CONCORDE_OPT_VERIFY"),
            on("CONCORDE_OPT_TRACE"),
            std::env::var("CONCORDE_OPT_DUMP").is_ok_and(|v| v == "1"),
        );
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

/// 1: `CONCORDE_OPT_NONNULL=trap`, 2: `=off`, 0 otherwise.
pub(crate) fn nonnull_switch() -> u8 {
    static S: OnceLock<u8> = OnceLock::new();
    *S.get_or_init(|| match std::env::var("CONCORDE_OPT_NONNULL").as_deref() {
        Ok("trap") => 1,
        Ok("off") => 2,
        _ => 0,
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
    let before = (s.dump && named(s, f.func_id)).then(|| crate::dump::text(f));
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
        let after = crate::dump::text(f);
        if after != before {
            eprintln!("[opt] fn {} after {name}: {after}", f.func_id);
        }
    }
    r
}

fn world() -> Option<Arc<World>> {
    WORLD.read().unwrap().clone()
}

/// Compares what `f` does with what it did before.
fn same(s: &Switches, old: &SsaFn, f: &SsaFn, by: &str) {
    let changed = old.blocks.len() != f.blocks.len()
        || old.blocks.iter().zip(&f.blocks).any(|(a, b)| a.phis != b.phis || a.insts != b.insts || a.term != b.term);
    if let Some(world) = world()
        && changed
    {
        compared(s, old, f, by, |inputs, ran| differs(&world, old, f, inputs, ran));
    }
}

/// Compares `old` with `f`, unless a difference is known already.
fn compared(
    s: &Switches,
    old: &SsaFn,
    f: &SsaFn,
    by: &str,
    differs: impl Fn(std::ops::Range<u64>, &mut Ran) -> Option<String>,
) {
    let (Some(said), Some((lo, hi))) = (s.said.get(f.func_id as usize), s.run) else { return };
    if said.load(Ordering::Relaxed) {
        return;
    }
    let mut ran = Ran::default();
    let e = differs(lo as u64..hi as u64, &mut ran);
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
        let fns = (0..m.n_funcs).map(|id| crate::lift::lift_fn_from_view(view, id as u32)).collect();
        *WORLD.write().unwrap() = Some(Arc::new(World::new(m, fns)));
    }
}

/// The functions a program can still call. Nothing holds for the others: what "every caller" passes is said of none.
fn callable(m: &ModuleBuf, fns: &[Option<SsaFn>]) -> Vec<bool> {
    let relocs = m.relocs.iter().chain(&m.tdata_relocs);
    let named = relocs.filter_map(|r| if let RelocTarget::Func(g) = r.target { Some(g.0) } else { None });
    let mut open: Vec<u32> = named.chain([m.entry_func]).chain(m.exports.iter().map(|e| e.1)).collect();
    open.extend(m.personality.iter().map(|p| p.0.0));
    open.extend(fns.iter().flatten().filter(|f| f.is_exported).map(|f| f.func_id));
    reached(open, fns)
}

/// What these functions call or name, and so on.
fn reached(mut open: Vec<u32>, fns: &[Option<SsaFn>]) -> Vec<bool> {
    let mut found = vec![false; fns.len()];
    while let Some(g) = open.pop() {
        let Some(new @ false) = found.get_mut(g as usize) else { continue };
        *new = true;
        for b in fns[g as usize].iter().flat_map(|f| &f.blocks) {
            open.extend(b.insts.iter().filter_map(|i| match i {
                Inst::GlobalAddr { kind: GlobalKind::Func(g), .. } => Some(*g),
                Inst::Call(c) => match c.target {
                    CallTarget::Direct(g) => Some(g),
                    _ => None,
                },
                _ => None,
            }));
            if let Terminator::TailCall { target: CallTarget::Direct(g), .. } = b.term {
                open.push(g);
            }
        }
    }
    found
}

/// After a step that changed many functions at once, and where they get arguments or put results: `fns` are what the
/// passes start from now. `CONCORDE_OPT_RUN` compares every function whose own arguments and results stayed where they
/// were, together with all it calls. (Those that moved are seen through their callers only.)
#[allow(dead_code)]
pub(crate) fn begin_again(m: &ModuleBuf, fns: &[Option<SsaFn>], by: &'static str) {
    let s = switches();
    let Some(old) = s.run.and_then(|_| world()) else { return };
    let mut new = World::new(m, fns.to_vec());
    let stayed = |id: usize| match (&old.fns[id], &fns[id]) {
        (Some(a), Some(b)) if signature(&old, a) == signature(&new, b) => Some((a, b)),
        _ => None,
    };
    let callable = callable(m, &old.fns);
    shared_pool().for_each_claimed(fns.len(), 8, |id| {
        if let Some((a, b)) = stayed(id).filter(|_| callable[id]) {
            compared(s, a, b, by, |inputs, ran| differs_between((&old, a), (&new, b), inputs, ran));
        }
    });
    let moved = (0..fns.len()).filter(|&id| fns[id].is_some() && stayed(id).is_none()).count();
    eprintln!("[opt] {by}: {moved} functions get arguments or put results in other places");
    let known = old.known.iter().filter(|(at, _)| stayed(at.0 as usize).is_some()).map(|(&at, &k)| (at, k)).collect();
    new.known = known;
    *WORLD.write().unwrap() = Some(Arc::new(new));
}

/// Checks a function no [`pass`] made: one just lifted, or changed by the inliner.
pub(crate) fn made(f: &SsaFn, by: &'static str) {
    let s = switches();
    if s.run.is_some() {
        as_lifted(s, f, by);
    }
    valid(f, by);
}

/// Checks only the form of a function: it was changed along with others, for [`begin_again`].
pub(crate) fn valid(f: &SsaFn, by: &'static str) {
    let s = switches();
    if s.verify
        && let Err(e) = f.verify().and_then(|()| crate::verify::escapes(f))
    {
        report(s, f, by, &e);
    }
}

fn as_lifted(s: &Switches, f: &SsaFn, by: &str) {
    if let Some(world) = world()
        && let Some(Some(old)) = world.fns.get(f.func_id as usize)
    {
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

/// A backend, for [`machine_code`].
pub(crate) struct Backend<'a> {
    pub stages: &'a [&'a str],
    /// The code of a function when only its first stages run, up to the given one.
    pub up_to: &'a (dyn Fn(&SsaFn, usize) -> Option<NativeFn> + Sync),
    /// What the first function counts on in a direct call of the second.
    pub of: &'a (dyn Fn(u32, u32) -> Kept + Sync),
    /// What the callers of a function may count on.
    pub own: &'a (dyn Fn(u32) -> Kept + Sync),
}

/// `CONCORDE_OPT_RUN`: runs the machine code the backend made of `fns`, and stops the build if it does something else.
pub(crate) fn machine_code(m: &ModuleBuf, fns: &[Option<SsaFn>], native: &[Option<NativeFn>], by: &Backend) {
    let s = switches();
    let Some((lo, hi)) = s.run else { return };
    let inputs = lo as u64..hi as u64;
    for n in COMPARED.iter().chain(&BLOCKS) {
        n.store(0, Ordering::Relaxed);
    }
    let world = World::new(m, fns.to_vec());
    shared_pool().for_each_claimed(fns.len(), 4, |id| {
        let (Some(f), Some(code)) = (&fns[id], &native[id]) else { return };
        if !named(s, f.func_id) {
            return;
        }
        let of = |callee: u32| (by.of)(f.func_id, callee);
        let differ = |code: &NativeFn, own: Kept, ran: &mut Ran| {
            code_differs(&world, f, code, &Promises { of: &of, own }, inputs.clone(), ran)
        };
        let mut ran = Ran::default();
        let first = differ(code, (by.own)(f.func_id), &mut ran);
        COMPARED[(ran.inputs > 0) as usize].fetch_add(1, Ordering::Relaxed);
        BLOCKS[0].fetch_add(ran.blocks.iter().filter(|b| **b).count(), Ordering::Relaxed);
        BLOCKS[1].fetch_add(f.blocks.len(), Ordering::Relaxed);
        let Some(first) = first else { return };
        // (What its callers count on was read off the finished code.)
        let broken = |n: usize| differ(&(by.up_to)(f, n)?, Kept::default(), &mut Ran::default());
        match by.stages.iter().enumerate().find_map(|(n, stage)| Some((broken(n)?, stage))) {
            Some((e, stage)) => report(s, f, stage, &e),
            None => report(s, f, "the backend", &first),
        }
    });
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{CallInfo, Ty};

    /// 0 calls 1, which jumps to 2, which names 3; 4 calls 5, but nothing calls 4.
    #[test]
    fn functions_nothing_calls_are_not_reached() {
        let mut fns: Vec<Option<SsaFn>> = (0..6).map(|id| Some(SsaFn::new(id, "f".into()))).collect();
        for f in fns.iter_mut().flatten() {
            f.new_block();
        }
        let call = |g: u32| {
            let target = CallTarget::Direct(g);
            Inst::Call(Box::new(CallInfo { target, args: vec![], rets: vec![], lpad: None, lpad_catch: false }))
        };
        let mut change = |id: usize, f: &mut dyn FnMut(&mut SsaFn)| f(fns[id].as_mut().unwrap());
        change(0, &mut |f| f.blocks[0].insts.push(call(1)));
        change(1, &mut |f| {
            f.blocks[0].term = Terminator::TailCall { target: CallTarget::Direct(2), args: vec![] };
        });
        change(2, &mut |f| {
            let dst = f.new_val(Ty::Ptr);
            f.blocks[0].insts.push(Inst::GlobalAddr { dst, kind: GlobalKind::Func(3) });
        });
        change(4, &mut |f| f.blocks[0].insts.push(call(5)));
        assert_eq!(reached(vec![0], &fns), [true, true, true, true, false, false]);
    }
}
