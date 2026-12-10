//! Nested, thread-local timing spans shared by the solver and its callers (`concorde_check::gpu::prof` builds its
//! profile on them, `CONCORDE_CHECK_PROF=1`). Kinds `0..TY` are the solver's own (`k`); callers use `TY..MAX`. A span's
//! exclusive time excludes its child spans, so exclusive times add up to the instrumented wall time. Off by default: a
//! disabled span is one relaxed load.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

/// The solver's span kinds.
pub mod k {
    /// `env_with_opaques` of a root goal.
    pub const OPAQUE_ENV: usize = 0;
    /// Canonicalizing a root goal's arguments.
    pub const CANON: usize = 1;
    /// Interning the canonical list and looking the key up in the root cache (a hit ends here).
    pub const KEY: usize = 2;
    /// Solving a root goal that missed the root cache.
    pub const DRIVE: usize = 3;
    /// Mapping a solution back to the caller's variables (`bindings`, `term`).
    pub const UNCANON: usize = 4;
    /// `Tcx::mk` and `Tcx::intern_list` (only at profile level 2: a span costs about as much as a lookup).
    pub const INTERN: usize = 5;
    pub const NAMES: [&str; 6] = [
        "solver: opaque env",
        "solver: canonicalize",
        "solver: key + root cache",
        "solver: drive",
        "solver: uncanon",
        "interning",
    ];
}

/// Kinds below this are the solver's.
pub const TY: usize = 8;
pub const MAX: usize = 64;

#[derive(Clone)]
pub struct Totals {
    pub excl_ns: [u64; MAX],
    pub incl_ns: [u64; MAX],
    pub calls: [u64; MAX],
    /// `Tcx::mk` / `intern_list` calls, and those that added an entry (counted at any profile level).
    pub mk: [u64; 2],
    pub lists: [u64; 2],
}

impl Default for Totals {
    fn default() -> Totals {
        Totals { excl_ns: [0; MAX], incl_ns: [0; MAX], calls: [0; MAX], mk: [0; 2], lists: [0; 2] }
    }
}

impl Totals {
    pub fn add(&mut self, o: &Totals) {
        for i in 0..MAX {
            self.excl_ns[i] += o.excl_ns[i];
            self.incl_ns[i] += o.incl_ns[i];
            self.calls[i] += o.calls[i];
        }
        for i in 0..2 {
            self.mk[i] += o.mk[i];
            self.lists[i] += o.lists[i];
        }
    }
}

struct Frame {
    kind: usize,
    start: Instant,
    child_ns: u64,
}

#[derive(Default)]
struct Local {
    t: Totals,
    stack: Vec<Frame>,
}

thread_local! {
    static LOCAL: RefCell<Local> = RefCell::default();
    /// Interning calls: types, new types, lists, new lists.
    static INTERN: Cell<[u64; 4]> = const { Cell::new([0; 4]) };
}

/// 0 off, 1 spans, 2 spans and interning spans.
static LEVEL: AtomicU8 = AtomicU8::new(0);

pub fn set_level(l: u8) {
    LEVEL.store(l, Ordering::Relaxed);
}

#[inline]
pub fn level() -> u8 {
    LEVEL.load(Ordering::Relaxed)
}

/// A timed region; ends when dropped.
pub struct Span(bool);

#[inline]
pub fn span(kind: usize) -> Span {
    if level() == 0 {
        return Span(false);
    }
    open(kind)
}

/// A span only at profile level 2.
#[inline]
pub fn span2(kind: usize) -> Span {
    if level() < 2 {
        return Span(false);
    }
    open(kind)
}

fn open(kind: usize) -> Span {
    LOCAL.with(|l| l.borrow_mut().stack.push(Frame { kind, start: Instant::now(), child_ns: 0 }));
    Span(true)
}

impl Drop for Span {
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        LOCAL.with(|l| {
            let mut l = l.borrow_mut();
            let f = l.stack.pop().expect("span stack");
            let ns = f.start.elapsed().as_nanos() as u64;
            l.t.incl_ns[f.kind] += ns;
            l.t.excl_ns[f.kind] += ns.saturating_sub(f.child_ns);
            l.t.calls[f.kind] += 1;
            if let Some(parent) = l.stack.last_mut() {
                parent.child_ns += ns;
            }
        });
    }
}

/// Counts one interning call (`list`: a list, else a type) and whether it added an entry.
#[inline]
pub fn count_intern(list: bool, added: bool) {
    if level() == 0 {
        return;
    }
    INTERN.with(|c| {
        let mut v = c.get();
        let i = 2 * list as usize;
        v[i] += 1;
        v[i + 1] += added as u64;
        c.set(v);
    });
}

/// Takes this thread's totals (and resets them).
pub fn take_local() -> Totals {
    let mut t = LOCAL.with(|l| std::mem::take(&mut l.borrow_mut().t));
    let v = INTERN.with(|c| c.replace([0; 4]));
    t.mk = [v[0], v[1]];
    t.lists = [v[2], v[3]];
    t
}
