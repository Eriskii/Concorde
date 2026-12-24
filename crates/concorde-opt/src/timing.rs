//! Where the optimizer's time goes, printed at the end with `CONCORDE_OPT_TIME=1` (nothing is measured without it):
//!
//! - per phase of `optimize_module`: wall time, and the CPU time its threads took;
//! - per pass: calls, CPU time of its own and with the passes inside it (every [`check::pass`](crate::check::pass) is
//!   timed, the rest by [`scope`]);
//! - per phase, the function that took longest: no number of threads makes the phase shorter than that one;
//! - the module's size after each phase ([`census`]): functions, blocks, instructions, values, and how large the
//!   functions are.
//!
//! CPU time is the thread's own (`CLOCK_THREAD_CPUTIME_ID`), so waiting for a core does not count. Measuring costs time
//! too, which matters for what is called often: the report says what one scope costs, and how much of that is in its own
//! time (the rest is in the scope around it).

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use concorde_cpu::FxMap;

use crate::ir::SsaFn;

/// Whether `CONCORDE_OPT_TIME` is set.
#[inline]
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CONCORDE_OPT_TIME").is_ok_and(|v| v != "0" && !v.is_empty()))
}

/// CPU time of this thread in nanoseconds.
#[cfg(target_os = "macos")]
fn now() -> u64 {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    // SAFETY: a libSystem function without preconditions; 16 is `CLOCK_THREAD_CPUTIME_ID`.
    unsafe { clock_gettime_nsec_np(16) }
}

#[cfg(not(target_os = "macos"))]
fn now() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[derive(Clone, Copy, Default)]
struct Entry {
    calls: u64,
    own: u64,
    total: u64,
}

/// A thread adds to one shard, so the threads do not wait for each other.
const SHARDS: usize = 64;
static TIMES: [Mutex<Option<FxMap<&'static str, Entry>>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];
static NEXT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static SHARD: usize = NEXT.fetch_add(1, Ordering::Relaxed) % SHARDS;
    /// Per open scope, the time of the scopes that ended inside it.
    static INSIDE: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// Adds the CPU time from here to its end to `name`.
pub struct Timed {
    name: &'static str,
    t: u64,
    /// The function a phase works on, and its instructions before.
    function: Option<(u32, u32)>,
}

impl Drop for Timed {
    fn drop(&mut self) {
        let total = now() - self.t;
        let inside = INSIDE.with_borrow_mut(|s| {
            let inside = s.pop().unwrap_or(0);
            if let Some(outer) = s.last_mut() {
                *outer += total;
            }
            inside
        });
        {
            let mut shard = TIMES[SHARD.with(|s| *s)].lock().unwrap_or_else(|e| e.into_inner());
            let e = shard.get_or_insert_with(Default::default).entry(self.name).or_default();
            e.calls += 1;
            e.own += total.saturating_sub(inside);
            e.total += total;
        }
        if let Some((id, insts)) = self.function {
            let mut p = IN_PHASE.lock().unwrap_or_else(|e| e.into_inner());
            p.0 += total;
            if total > p.1.0 {
                p.1 = Slowest(total, id, insts);
            }
        }
    }
}

fn start(name: &'static str, function: Option<(u32, u32)>) -> Timed {
    INSIDE.with_borrow_mut(|s| s.push(0));
    Timed { name, t: now(), function }
}

/// Times what follows, to the end of the value's life (nothing without `CONCORDE_OPT_TIME`).
#[inline]
pub fn scope(name: &'static str) -> Option<Timed> {
    on().then(|| start(name, None))
}

/// Times the work of the running phase on function `f`, to the end of the value's life.
#[inline]
pub fn function(name: &'static str, f: &SsaFn) -> Option<Timed> {
    on().then(|| start(name, Some((f.func_id, f.inst_count() as u32))))
}

/// The slowest function of a phase: CPU time, function id, instructions before.
#[derive(Clone, Copy, Default)]
struct Slowest(u64, u32, u32);

struct Phase {
    name: &'static str,
    wall_ms: f64,
    cpu: u64,
    slowest: Slowest,
}

static PHASES: Mutex<Vec<Phase>> = Mutex::new(Vec::new());
/// CPU time and the slowest function since the last phase ended.
static IN_PHASE: Mutex<(u64, Slowest)> = Mutex::new((0, Slowest(0, 0, 0)));

/// Ends a phase of the module that began at `t` (on the thread that runs the module).
pub fn phase(name: &'static str, t: Instant) {
    if !on() {
        return;
    }
    let wall_ms = t.elapsed().as_secs_f64() * 1e3;
    let (cpu, slowest) = std::mem::take(&mut *IN_PHASE.lock().unwrap_or_else(|e| e.into_inner()));
    PHASES.lock().unwrap_or_else(|e| e.into_inner()).push(Phase { name, wall_ms, cpu, slowest });
}

/// Prints the module's size: what the optimizer works on at this point.
pub fn census(when: &str, fns: &[Option<SsaFn>]) {
    if !on() {
        return;
    }
    let (mut n, mut blocks, mut phis, mut phi_args, mut insts, mut vals, mut slots, mut edges) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    // Functions and their instructions by size: up to 16, 64, 256, 1k, 4k, 16k, more.
    let mut by_size = [(0usize, 0usize); 7];
    let mut top = (0usize, 0usize, 0u32);
    for f in fns.iter().flatten() {
        n += 1;
        blocks += f.blocks.len();
        vals += f.val_ty.len();
        slots += f.slots.iter().filter(|s| !s.dead).count();
        for b in &f.blocks {
            phis += b.phis.len();
            phi_args += b.phis.iter().map(|p| p.args.len()).sum::<usize>();
            b.for_each_succ(|_| edges += 1);
        }
        let size = f.inst_count();
        insts += size;
        let class = (0..6).find(|&k| size <= 16 << (2 * k)).unwrap_or(6);
        by_size[class].0 += 1;
        by_size[class].1 += size;
        top = top.max((size, f.blocks.len(), f.func_id));
    }
    eprintln!(
        "[opt-size] {when}: {n} functions, {blocks} blocks, {edges} edges, {insts} instructions ({phis} phis with {phi_args} \
         arguments), {vals} values, {slots} live slots; largest: function {} with {} instructions in {} blocks",
        top.2, top.0, top.1
    );
    let row = |(c, i): (usize, usize)| format!("{c}/{i}");
    let names = ["<=16", "<=64", "<=256", "<=1k", "<=4k", "<=16k", ">16k"];
    let cells: Vec<String> = names.iter().zip(by_size).map(|(n, c)| format!("{n} {}", row(c))).collect();
    eprintln!("[opt-size]   functions/instructions by size: {}", cells.join(", "));
}

/// What measuring costs, by measuring nothing: nanoseconds a scope takes, and those it counts as its own.
fn overhead() -> (f64, f64) {
    const N: u64 = 20_000;
    let t = now();
    for _ in 0..N {
        drop(start("(empty)", None));
    }
    let all = now() - t;
    let mut own = 0;
    for shard in &TIMES {
        if let Some(m) = shard.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            own += m.remove("(empty)").map_or(0, |e| e.own);
        }
    }
    (all as f64 / N as f64, own as f64 / N as f64)
}

/// Prints and clears what was measured.
pub fn report() {
    if !on() {
        return;
    }
    let (all, own) = overhead();
    eprintln!("[opt-time] measuring one scope costs {all:.0} ns, {own:.0} ns of them in its own time");
    for p in PHASES.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
        eprintln!(
            "[opt-time] phase {:<22} wall {:8.2} ms  cpu {:9.2} ms  slowest function {:7.2} ms (id {}, {} instructions)",
            p.name,
            p.wall_ms,
            p.cpu as f64 / 1e6,
            p.slowest.0 as f64 / 1e6,
            p.slowest.1,
            p.slowest.2
        );
    }
    let mut all: FxMap<&'static str, Entry> = FxMap::default();
    for shard in &TIMES {
        for (name, e) in shard.lock().unwrap_or_else(|e| e.into_inner()).take().into_iter().flatten() {
            let a = all.entry(name).or_default();
            a.calls += e.calls;
            a.own += e.own;
            a.total += e.total;
        }
    }
    let mut rows: Vec<_> = all.into_iter().collect();
    rows.sort_unstable_by_key(|&(name, e)| (std::cmp::Reverse(e.own), name));
    let sum: u64 = rows.iter().map(|r| r.1.own).sum();
    eprintln!("[opt-time] {:.2} ms of CPU in measured scopes", sum as f64 / 1e6);
    for (name, e) in rows {
        eprintln!(
            "[opt-time] {name:<26} own {:9.2} ms ({:4.1}%)  with inner {:9.2} ms  calls {:8}",
            e.own as f64 / 1e6,
            100.0 * e.own as f64 / sum.max(1) as f64,
            e.total as f64 / 1e6,
            e.calls
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scope's own time leaves out the scopes inside it, and its total does not.
    #[test]
    fn inner_scopes_are_not_counted_twice() {
        let work = || (0..200_000u64).fold(0, |a, b| std::hint::black_box(a ^ b));
        {
            let _outer = start("test.outer", None);
            let _inner = start("test.inner", None);
            std::hint::black_box(work());
        }
        let mut sum = [Entry::default(); 2];
        for shard in &TIMES {
            let mut shard = shard.lock().unwrap();
            for (k, name) in ["test.outer", "test.inner"].into_iter().enumerate() {
                if let Some(e) = shard.as_mut().and_then(|m| m.remove(name)) {
                    (sum[k].calls, sum[k].own, sum[k].total) = (e.calls, e.own, e.total);
                }
            }
        }
        let [outer, inner] = sum;
        assert_eq!((outer.calls, inner.calls), (1, 1));
        assert!(inner.own == inner.total && inner.total > 0);
        assert_eq!(outer.own + inner.total, outer.total);
    }
}
