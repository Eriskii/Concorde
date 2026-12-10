//! Work of each root goal in the fuel units of a bounded GPU solver (`docs/TYPES.md`, "Next: T3 on the GPU"): unify
//! steps, candidate checks, env clause scans, cache probes and stack pushes, plus what the goal's subtree used (goal
//! operations, candidate kinds, cycles) and whether its answer needed a type the interner did not have before.
//!
//! Off unless a caller puts a `Probe` into `Solver::probe`; the solver then logs one `RootRec` per root goal that was
//! not a root-cache hit.

use super::goal::Key;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Fuel units.
pub mod unit {
    pub const UNIFY: usize = 0;
    pub const CAND: usize = 1;
    pub const ENV: usize = 2;
    pub const PROBE: usize = 3;
    pub const PUSH: usize = 4;
    pub const N: usize = 5;
    pub const NAMES: [&str; N] =
        ["unify steps", "candidate checks", "env clause scans", "cache probes", "stack pushes"];
}

/// What a root's subtree used (`RootRec::flags`).
pub mod rf {
    /// A goal of an operation other than TRAIT / EVAL / PROJ (CANDEVAL, NORM, SPEC: see `OPS`).
    pub const CANDEVAL: u32 = 1;
    pub const NORM: u32 = 2;
    pub const SPEC: u32 = 4;
    /// A TRAIT / EVAL goal of another trait than the root's (or a PROJ of another item).
    pub const OTHER: u32 = 8;
    pub const OBJECT: u32 = 16;
    pub const AUTO: u32 = 32;
    pub const BUILTIN: u32 = 64;
    pub const CYCLE: u32 = 128;
    /// Step budget or depth exceeded.
    pub const OVER: u32 = 256;
    /// The env was extended with opaque bounds (a solver-local env).
    pub const OPAQUE: u32 = 512;
    /// The projection's impl lacked the item and a specialization parent or the trait default was used.
    pub const SPEC_CHAIN: u32 = 1024;
    /// An env candidate was selected.
    pub const ENV_CAND: u32 = 2048;
    /// Several candidates survived static winnowing, or a lone candidate needed its nested obligations.
    pub const MULTI: u32 = 4096;
    /// The answer binds goal variables.
    pub const BINDS: u32 = 8192;
    /// The answer's term is a type the interner did not have before the root.
    pub const NEW_TERM: u32 = 16384;
    /// The interner grew while the root was solved.
    pub const GREW: u32 = 32768;
}

/// One root goal that was solved (not a root-cache hit).
#[derive(Clone, Copy, Debug)]
pub struct RootRec {
    pub key: Key,
    pub work: [u32; unit::N],
    pub flags: u32,
    pub status: u8,
    pub goals: u32,
    /// Wall time of the root's `drive`, in nanoseconds.
    pub ns: u32,
}

impl RootRec {
    pub fn total(&self) -> u32 {
        self.work.iter().sum()
    }
}

#[derive(Default, Clone)]
pub struct Probe {
    pub(crate) cur: [u32; unit::N],
    pub(crate) flags: u32,
    /// Flags for the next root (set before its `drive`, such as `OPAQUE`).
    pub(crate) next_flags: u32,
    pub(crate) unify0: u64,
    pub(crate) ents0: usize,
    pub(crate) pool0: usize,
    pub(crate) t0: Option<std::time::Instant>,
    pub log: Vec<RootRec>,
    /// Root goals answered from the root cache, by key operation and def (only counted).
    pub hits: Vec<Key>,
}

static ON: AtomicBool = AtomicBool::new(false);
thread_local! {
    static UNIFY_STEPS: Cell<u64> = const { Cell::new(0) };
}

/// Turns the unify step counter on for every thread (one relaxed load per unification otherwise).
pub fn enable() {
    ON.store(true, Ordering::Relaxed);
}

#[inline]
pub(crate) fn count_unify(n: u32) {
    if ON.load(Ordering::Relaxed) {
        UNIFY_STEPS.with(|c| c.set(c.get() + n as u64));
    }
}

pub(crate) fn unify_steps() -> u64 {
    UNIFY_STEPS.with(|c| c.get())
}

impl super::solver::Solver<'_> {
    /// Counts `n` units of `u` for the current root (no-op unless probing).
    #[inline]
    pub(crate) fn tick(&mut self, u: usize, n: u32) {
        if let Some(p) = &mut self.probe {
            p.cur[u] += n;
        }
    }

    #[inline]
    pub(crate) fn mark(&mut self, f: u32) {
        if let Some(p) = &mut self.probe {
            p.flags |= f;
        }
    }

    pub(crate) fn probe_begin(&mut self) {
        let (ne, np) = (self.tcx.ents.len(), self.tcx.pool.len());
        if let Some(p) = &mut self.probe {
            p.cur = [0; unit::N];
            p.flags = std::mem::take(&mut p.next_flags);
            p.unify0 = unify_steps();
            p.ents0 = ne;
            p.pool0 = np;
            p.t0 = Some(std::time::Instant::now());
        }
    }

    pub(crate) fn probe_end(&mut self, key: Key, root: u32, goals: usize) {
        let (ne, np) = (self.tcx.ents.len(), self.tcx.pool.len());
        let a = self.nodes[root as usize].ans;
        let Some(p) = &mut self.probe else { return };
        p.cur[unit::UNIFY] += (unify_steps() - p.unify0) as u32;
        if ne > p.ents0 || np > p.pool0 {
            p.flags |= rf::GREW;
        }
        if a.binds != 0 && a.binds != crate::consts::UNSET {
            p.flags |= rf::BINDS;
        }
        let new_term =
            |t: u32| t != 0 && t != crate::consts::UNSET && t & crate::consts::CONST_TAG == 0 && t as usize >= p.ents0;
        if new_term(a.term) {
            p.flags |= rf::NEW_TERM;
        }
        let ns = p.t0.map_or(0, |t| t.elapsed().as_nanos() as u32);
        p.log.push(RootRec { key, work: p.cur, flags: p.flags, status: a.status as u8, goals: goals as u32, ns });
    }

    pub(crate) fn probe_hit(&mut self, key: Key) {
        if let Some(p) = &mut self.probe {
            p.hits.push(key);
            p.next_flags = 0;
        }
    }

    pub(crate) fn mark_next_root(&mut self, f: u32) {
        if let Some(p) = &mut self.probe {
            p.next_flags |= f;
        }
    }

    /// Flags for a goal `g` stepped under root `root` (whose trait is `root_trait`).
    pub(crate) fn mark_op(&mut self, g: Key, root: Key, root_trait: u32) {
        use super::goal::op;
        let f = match g.op() {
            op::TRAIT | op::EVAL if g.def() != root_trait => rf::OTHER,
            op::PROJ if g.def() != root.def() => rf::OTHER,
            op::CANDEVAL => rf::CANDEVAL,
            op::NORM => rf::NORM,
            op::SPEC => rf::SPEC,
            _ => 0,
        };
        self.mark(f);
    }
}
