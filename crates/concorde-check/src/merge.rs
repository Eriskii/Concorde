//! Moving typed bodies between interners. Every checker worker owns a copy of the interner (`exec`), so the type ids
//! in its results are only valid there. `Export` copies the types a chunk's results use that the shared prefix (the
//! interner every worker cloned) does not have into a self-contained delta, numbered after the prefix ("virtual" ids:
//! type `n_base + i`, list `pool_base + 1 + i`). `Import` interns a delta into the caller's interner (serially, in chunk
//! order, so ids are deterministic) and `Map::fix` rewrites the results (in parallel).
//!
//! Closure stand-in defs come from a process-wide counter, so their numbers depend on thread timing; `Import` renumbers
//! them in chunk order (`closure_base + k`).

use crate::typed::{ClosT, TypedBody};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::{FxMap, dyn_parts};

/// How the elements of a list are read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lk {
    /// Types and tagged consts (generic arguments, tuple elements).
    Args,
    /// `[header, types..]` of a fn pointer.
    FnPtr,
    /// A `DYN` list (`dyn_parts`).
    Dyn,
    /// A const: `[VALUE, ty, lo, hi]`, `[PARAM, ..]`, `[UNEVAL, node, args list, 0]`, `[ERROR, ..]`.
    Const,
    /// Plain words: the binder signature of a fn pointer or `dyn` type (`concorde_ty::binder`).
    Words,
}

/// The shared prefix: ids below these are the same in every copy.
#[derive(Clone, Copy, Debug)]
pub struct Base {
    pub n_types: u32,
    pub pool: u32,
}

impl Base {
    pub fn of(t: &Tcx) -> Base {
        Base { n_types: t.n_ents() as u32, pool: t.pool_len() as u32 }
    }
}

/// New types and lists of one chunk, in virtual ids numbered after `base` (the prefix of the interner the chunk's
/// solver started from).
#[derive(Default)]
pub struct Delta {
    pub base: Option<Base>,
    tys: Vec<[u32; 3]>,
    /// Per list: how its elements are read, and where they are in `words` (start, length).
    lists: Vec<(Lk, u32, u32)>,
    words: Vec<u32>,
    /// Closure stand-in defs of the chunk, in body order.
    pub closures: Vec<u32>,
    /// After each body: how many types and lists the delta held. The import goes body by body (a body's lists that
    /// no type of it holds, const arguments, go in at its end), so the ids do not depend on where chunks end.
    pub body_ends: Vec<(u32, u32)>,
    /// Per body in the chunk: whether `Export::body` saw any non-base type/const or closure needing `Map::body`.
    pub body_needs_fix: Vec<bool>,
}

impl Delta {
    /// True if this delta holds no new types, lists, or renumbered closures.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.tys.is_empty() && self.lists.is_empty() && self.closures.is_empty()
    }

    fn list(&self, i: usize) -> (Lk, &[u32]) {
        let (lk, at, n) = self.lists[i];
        (lk, &self.words[at as usize..(at + n) as usize])
    }
}

/// The memo of an `Export` (worker type or list -> virtual id), kept by each thread across its chunks: dense tables
/// indexed from the prefix on, whose entries count only with the current export's stamp (nothing is cleared between
/// chunks). Lookups were hash map lookups, about one per node of every result.
#[derive(Default)]
struct Memo {
    stamp: u32,
    tys: Vec<(u32, u32)>,
    lists: Vec<(u32, u32)>,
    /// Elements of the lists being exported (nested lists push above their parent's).
    stack: Vec<u32>,
    /// Reusable sorted-key buffer for deterministic map walks in `Export::body`.
    keys: Vec<u32>,
    /// Closure stand-in defs seen during the current export (reused across chunks).
    seen: Vec<u32>,
    /// Current body's inference variables -> per-body sequential id (reused across bodies/chunks).
    vars: FxMap<u32, u32>,
}

impl Memo {
    #[inline]
    fn get(tab: &[(u32, u32)], stamp: u32, i: usize) -> Option<u32> {
        match tab.get(i) {
            Some(&(s, v)) if s == stamp => Some(v),
            _ => None,
        }
    }

    #[inline]
    fn put(tab: &mut Vec<(u32, u32)>, stamp: u32, i: usize, v: u32, max_len: usize) {
        if tab.len() <= i {
            let grow = (tab.len() + (tab.len() >> 1)).max(i + 1).min(max_len.max(i + 1));
            tab.resize(grow, (0, 0));
        }
        tab[i] = (stamp, v);
    }
}

thread_local! {
    static MEMO: std::cell::RefCell<Memo> = std::cell::RefCell::default();
}

pub struct Export<'a> {
    tcx: &'a Tcx,
    base: Base,
    memo: Memo,
    pub d: Delta,
    /// Closure stand-in defs (those from this number on) met in the exported types, in order: a body's closures that
    /// its result does not list (it gave up before capture analysis) are numbered right after its listed ones.
    pub closure_min: u32,
    /// Whether the current body referenced any non-base type or const list.
    touched: bool,
}

/// Maximum number of `(stamp, virtual_id)` entries retained per worker thread in TLS `MEMO.{tys,lists}` after
/// `Export::finish` (`262_144 * 8 B = 2 MiB` each), keeping normal chunks 100% warm while preventing giant worker
/// `Tcx` runs from permanently pinning `16–32+ MiB/thread` across persistent pool threads into `lower`/`codegen`.
const MEMO_KEEP_MAX: usize = 262_144;
/// Maximum capacity retained in per-body scratch buffers (`stack`, `keys`, `seen`, `vars`) inside TLS `MEMO`.
const MEMO_SCRATCH_MAX: usize = 4096;

/// Drops the current thread's cached `merge::Export` TLS memo immediately.
#[cfg(test)]
pub fn clear_current_worker_memo() {
    MEMO.with(|m| *m.borrow_mut() = Memo::default());
}

impl<'a> Export<'a> {
    pub fn new(tcx: &'a Tcx, base: Base) -> Export<'a> {
        let d = Delta { base: Some(base), ..Default::default() };
        let mut memo = MEMO.with(|m| std::mem::take(&mut *m.borrow_mut()));
        if memo.stamp == u32::MAX {
            memo = Memo::default();
        }
        memo.stamp += 1;
        memo.seen.clear();
        memo.vars.clear();
        Export { tcx, base, memo, d, closure_min: u32::MAX, touched: false }
    }

    /// The delta; the memo goes back to the thread for its next export, trimming oversized spike allocations so
    /// persistent worker threads never retain multi-MiB TLS buffers past `check`.
    pub fn finish(self) -> Delta {
        let Export { mut memo, d, .. } = self;
        if memo.tys.capacity() > MEMO_KEEP_MAX {
            memo.tys = Vec::new();
        }
        if memo.lists.capacity() > MEMO_KEEP_MAX {
            memo.lists = Vec::new();
        }
        if memo.stack.capacity() > MEMO_SCRATCH_MAX {
            memo.stack = Vec::new();
        }
        if memo.keys.capacity() > MEMO_SCRATCH_MAX {
            memo.keys = Vec::new();
        }
        if memo.seen.capacity() > MEMO_SCRATCH_MAX {
            memo.seen = Vec::new();
        }
        if memo.vars.capacity() > MEMO_SCRATCH_MAX {
            memo.vars = FxMap::default();
        }
        MEMO.with(|m| *m.borrow_mut() = memo);
        d
    }

    /// Whether the most recently exported body encountered any `tk::INFER` variable.
    #[inline]
    pub(crate) fn has_body_vars(&self) -> bool {
        !self.memo.vars.is_empty()
    }

    /// Invalidates the export memo without starting a new `Delta` (used when consecutive GPU bodies reuse local
    /// `tk::INFER` var IDs from 0 in the same `Tcx`).
    pub(crate) fn reset_memo(&mut self) {
        if self.memo.stamp == u32::MAX {
            self.memo.tys.clear();
            self.memo.lists.clear();
            self.memo.stamp = 0;
        }
        self.memo.stamp += 1;
        self.memo.vars.clear();
    }

    /// A type or tagged const of the worker's interner, as a virtual id.
    #[inline(always)]
    pub fn ty(&mut self, t: u32) -> u32 {
        if t < self.base.n_types || t == UNSET {
            return t;
        }
        self.ty_slow(t)
    }

    fn ty_slow(&mut self, t: u32) -> u32 {
        if t == 0 || t == UNSET {
            return t;
        }
        if t & CONST_TAG != 0 {
            let vl = self.list(t & !CONST_TAG, Lk::Const);
            if vl > self.base.pool && vl != UNSET {
                self.touched = true;
            }
            return CONST_TAG | vl;
        }
        self.touched = true;
        let i = (t - self.base.n_types) as usize;
        if let Some(v) = Memo::get(&self.memo.tys, self.memo.stamp, i) {
            return v;
        }
        let [k, a, b, _] = self.tcx.ent(t);
        let (a, b) = match k {
            tk::TUPLE => (self.list(a, Lk::Args), b),
            tk::ARRAY => (self.ty(a), self.list(b, Lk::Const)),
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => (self.ty(a), b),
            tk::FN_DEF
            | tk::CLOSURE
            | tk::ADT
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => (a, self.list(b, Lk::Args)),
            tk::FN_PTR => (self.list(a, Lk::FnPtr), self.list(b, Lk::Words)),
            tk::DYN => (self.list(a, Lk::Dyn), self.list(b, Lk::Words)),
            tk::INFER => {
                let n = self.memo.vars.len() as u32;
                (*self.memo.vars.entry(a).or_insert(n), b)
            }
            _ => (a, b),
        };
        if k == tk::CLOSURE && a >= self.closure_min {
            self.memo.seen.push(a);
        }
        let v = self.base.n_types + self.d.tys.len() as u32;
        self.d.tys.push([k, a, b]);
        let max_tys = self.tcx.n_ents().saturating_sub(self.base.n_types as usize);
        Memo::put(&mut self.memo.tys, self.memo.stamp, i, v, max_tys);
        v
    }

    fn list(&mut self, l: u32, lk: Lk) -> u32 {
        if l <= self.base.pool || l == UNSET {
            return l;
        }
        let i = (l - self.base.pool - 1) as usize;
        if let Some(v) = Memo::get(&self.memo.lists, self.memo.stamp, i) {
            return v;
        }
        let tcx: &'a Tcx = self.tcx;
        let src = tcx.list(l);
        if lk == Lk::Words {
            let v = self.base.pool + 1 + self.d.lists.len() as u32;
            let w0 = self.d.words.len() as u32;
            self.d.words.extend_from_slice(src);
            self.d.lists.push((lk, w0, src.len() as u32));
            let max_lists = tcx.pool_len().saturating_sub(self.base.pool as usize);
            Memo::put(&mut self.memo.lists, self.memo.stamp, i, v, max_lists);
            return v;
        }
        // The elements go on the stack (lists nested in them push above and pop again), then into the delta.
        let at = self.memo.stack.len();
        match lk {
            Lk::Args => {
                for &e in src {
                    let v = self.ty(e);
                    self.memo.stack.push(v);
                }
            }
            Lk::FnPtr => {
                self.memo.stack.push(src[0]);
                for &e in &src[1..] {
                    let v = self.ty(e);
                    self.memo.stack.push(v);
                }
            }
            Lk::Dyn => {
                let p = dyn_parts(src);
                self.memo.stack.extend_from_slice(src);
                for i in p.args.clone() {
                    let v = self.ty(src[i]);
                    self.memo.stack[at + i] = v;
                }
                for i in p.binds.clone().step_by(2) {
                    let v = self.ty(src[i + 1]);
                    self.memo.stack[at + i + 1] = v;
                }
            }
            Lk::Words => unreachable!(),
            Lk::Const => {
                self.memo.stack.extend_from_slice(src);
                match src.first().copied() {
                    Some(ck::VALUE) if src.len() > 1 => {
                        let v = self.ty(src[1]);
                        self.memo.stack[at + 1] = v;
                    }
                    Some(ck::UNEVAL) if src.len() > 2 => {
                        let v = self.list(src[2], Lk::Args);
                        self.memo.stack[at + 2] = v;
                    }
                    _ => {}
                }
            }
        }
        let v = self.base.pool + 1 + self.d.lists.len() as u32;
        let w0 = self.d.words.len() as u32;
        self.d.words.extend_from_slice(&self.memo.stack[at..]);
        self.d.lists.push((lk, w0, (self.memo.stack.len() - at) as u32));
        self.memo.stack.truncate(at);
        let max_lists = self.tcx.pool_len().saturating_sub(self.base.pool as usize);
        Memo::put(&mut self.memo.lists, self.memo.stamp, i, v, max_lists);
        v
    }

    /// Rewrites every type id of `tb` into virtual ids (and records its closures).
    pub fn body(&mut self, tb: &mut TypedBody) {
        self.memo.vars.clear();
        self.touched = false;
        let s0 = self.memo.seen.len();
        let base_n = self.base.n_types;
        let mut keys = std::mem::take(&mut self.memo.keys);
        rewrite_ordered_with_base(tb, &mut keys, base_n, &mut |t| self.ty(t));
        self.memo.keys = keys;
        self.d.closures.extend(tb.closures.iter().map(|c| c.def));
        for i in s0..self.memo.seen.len() {
            let c = self.memo.seen[i];
            if !self.d.closures.contains(&c) {
                self.d.closures.push(c);
            }
        }
        self.d.body_ends.push((self.d.tys.len() as u32, self.d.lists.len() as u32));
        self.d.body_needs_fix.push(self.touched || !tb.closures.is_empty());
    }
}

fn rewrite_vecs(tb: &mut TypedBody, f: &mut impl FnMut(u32) -> u32) {
    for t in &mut tb.ty {
        *t = f(*t);
    }
    for t in &mut tb.pexp {
        *t = f(*t);
    }
    for t in &mut tb.params {
        *t = f(*t);
    }
    tb.ret = f(tb.ret);
    for c in tb.closures.iter_mut() {
        closure(c, f);
    }
}

/// Applies `f` to every type id a typed body holds, walking maps in sorted node order using `keys`.
/// When `base_n > 0`, collects only keys whose entries contain a non-base type (`>= base_n && != UNSET`) in a single
/// pass, skipping sorting and `get_mut` probes for every base-only entry because `Export::ty` is the identity on them.
fn rewrite_ordered_with_base(tb: &mut TypedBody, keys: &mut Vec<u32>, base_n: u32, f: &mut impl FnMut(u32) -> u32) {
    rewrite_vecs(tb, f);
    if tb.callee.len() <= 1 {
        for c in tb.callee.values_mut() {
            for a in &mut c.1 {
                *a = f(*a);
            }
        }
    } else {
        keys.clear();
        if base_n == 0 {
            keys.extend(tb.callee.keys().copied());
        } else {
            for (&k, c) in &tb.callee {
                if c.1.iter().any(|&a| a >= base_n && a != UNSET) {
                    keys.push(k);
                }
            }
        }
        if !keys.is_empty() {
            if keys.len() > 1 {
                keys.sort_unstable();
            }
            for k in keys.iter() {
                for a in tb.callee.get_mut(k).map_or(&mut [][..], |c| &mut c.1[..]) {
                    *a = f(*a);
                }
            }
        }
    }
    if tb.coerce_to.len() <= 1 {
        for t in tb.coerce_to.values_mut() {
            *t = f(*t);
        }
    } else {
        keys.clear();
        if base_n == 0 {
            keys.extend(tb.coerce_to.keys().copied());
        } else {
            for (&k, &t) in &tb.coerce_to {
                if t >= base_n && t != UNSET {
                    keys.push(k);
                }
            }
        }
        if !keys.is_empty() {
            if keys.len() > 1 {
                keys.sort_unstable();
            }
            for k in keys.iter() {
                if let Some(t) = tb.coerce_to.get_mut(k) {
                    *t = f(*t);
                }
            }
        }
    }
}

/// Applies a pure/order-independent `f` to every type id a typed body holds without sorting map keys.
fn rewrite_unordered(tb: &mut TypedBody, f: &mut impl FnMut(u32) -> u32) {
    rewrite_vecs(tb, f);
    for c in tb.callee.values_mut() {
        for a in &mut c.1 {
            *a = f(*a);
        }
    }
    for t in tb.coerce_to.values_mut() {
        *t = f(*t);
    }
}

/// Applies `f` to every type id a typed body holds.
/// The maps are walked in node order: their own order follows the order the chunk's checker filled them in (by its
/// chunk-wide node ids), and an export numbers new types by their first appearance in this walk, so the ids would
/// depend on which bodies share the chunk.
pub(crate) fn rewrite(tb: &mut TypedBody, f: &mut impl FnMut(u32) -> u32) {
    let mut keys = Vec::new();
    rewrite_ordered_with_base(tb, &mut keys, 0, f);
}

/// `rewrite`'s walk, reading only: every type id a typed body holds.
pub(crate) fn visit(tb: &TypedBody, f: &mut impl FnMut(u32)) {
    for &t in tb.ty.iter().chain(tb.pexp.iter()).chain(tb.params.iter()) {
        f(t);
    }
    f(tb.ret);
    for (_, args) in tb.callee.values() {
        args.iter().for_each(|&a| f(a));
    }
    tb.coerce_to.values().for_each(|&t| f(t));
    for c in &tb.closures {
        f(c.ty);
        f(c.ret);
        c.params.iter().for_each(|&p| f(p));
        for cap in &c.caps {
            f(cap.place_ty);
            f(cap.field_ty);
        }
    }
}

fn closure(c: &mut ClosT, f: &mut impl FnMut(u32) -> u32) {
    c.ty = f(c.ty);
    c.ret = f(c.ret);
    for p in c.params.iter_mut() {
        *p = f(*p);
    }
    for cap in c.caps.iter_mut() {
        cap.place_ty = f(cap.place_ty);
        cap.field_ty = f(cap.field_ty);
    }
}

/// Virtual id -> id in the destination interner, for one chunk.
pub struct Map {
    base: Base,
    tys: Vec<u32>,
    lists: Vec<u32>,
    /// Old closure def -> renumbered def.
    pub closures: FxMap<u32, u32>,
    /// Per body in the chunk: `false` guarantees every type id in that body is already a base id and it has no
    /// closures, so `Map::body_at` can skip scanning it entirely.
    body_needs_fix: Vec<bool>,
}

impl Map {
    #[inline(always)]
    pub fn fix(&self, v: u32) -> u32 {
        if v < self.base.n_types || v == UNSET {
            return v;
        }
        self.fix_slow(v)
    }

    #[inline(never)]
    fn fix_slow(&self, v: u32) -> u32 {
        if v == 0 || v == UNSET {
            return v;
        }
        if v & CONST_TAG != 0 {
            let l = v & !CONST_TAG;
            return if l > self.base.pool { CONST_TAG | self.lists[(l - self.base.pool - 1) as usize] } else { v };
        }
        self.tys[(v - self.base.n_types) as usize]
    }

    /// Rewrites a typed body exported with this chunk's `Export` into destination ids.
    pub fn body(&self, tb: &mut TypedBody) {
        if !self.tys.is_empty() || !self.lists.is_empty() {
            rewrite_unordered(tb, &mut |t| self.fix(t));
        }
        if !self.closures.is_empty() {
            for c in tb.closures.iter_mut() {
                if let Some(&d) = self.closures.get(&c.def) {
                    c.def = d;
                }
            }
        }
    }

    /// Rewrites body `pos` of this chunk, skipping the scan completely when `Export::body` proved it used only base
    /// types and no closures.
    #[inline]
    pub fn body_at(&self, pos: usize, tb: &mut TypedBody) {
        if self.body_needs_fix.get(pos) == Some(&false) {
            return;
        }
        self.body(tb);
    }
}

/// Interns deltas into `dst`, one chunk at a time. A delta's prefix (`Delta::base`, else `Import::new`'s) must be a
/// prefix of `dst`: chunks checked on an interner the destination extends (a solver started before the param env
/// table was imported) map onto the same ids as chunks checked on the destination's own prefix.
/// Where an `Import` is (`Import::state`, `Import::resume`).
#[derive(Clone, Copy)]
pub struct ImportState {
    base: Base,
    next_closure: u32,
    closure_base: u32,
}

impl ImportState {
    #[inline]
    pub(crate) fn new(base: Base, closure_base: u32) -> ImportState {
        ImportState { base, next_closure: closure_base, closure_base }
    }

    /// The closure def the import gives out next (every one before it, from its `closure_base` on, is taken): a check
    /// into the destination that no import renumbers takes its closures' numbers from here and moves it past them
    /// (`Chk::closure_next`, the signature consts').
    pub fn next_closure_mut(&mut self) -> &mut u32 {
        &mut self.next_closure
    }

    /// How many closure numbers past `closure_base` are taken.
    pub fn closures_taken(&self) -> u32 {
        self.next_closure - self.closure_base
    }
}

pub struct Import<'a> {
    pub dst: &'a mut Tcx,
    base: Base,
    next_closure: u32,
    closure_base: u32,
    /// Elements of the lists being imported (nested lists push above their parent's).
    stack: Vec<u32>,
}

impl<'a> Import<'a> {
    /// `closure_base`: the first def number renumbered closures get (past every real def).
    pub fn new(dst: &'a mut Tcx, base: Base, closure_base: u32) -> Import<'a> {
        Import { dst, base, next_closure: closure_base, closure_base, stack: vec![] }
    }

    /// An import into `dst` that goes on where an earlier one over the same destination stopped (`state`).
    pub fn resume(dst: &'a mut Tcx, state: ImportState) -> Import<'a> {
        Self::resume_with_stack(dst, state, vec![])
    }

    /// Like [`Import::resume`], reusing a caller-owned `stack` buffer across chunks (`Import::into_parts`).
    pub(crate) fn resume_with_stack(dst: &'a mut Tcx, state: ImportState, mut stack: Vec<u32>) -> Import<'a> {
        stack.clear();
        Import { dst, base: state.base, next_closure: state.next_closure, closure_base: state.closure_base, stack }
    }

    /// Where this import is, to `resume` it.
    pub fn state(&self) -> ImportState {
        ImportState { base: self.base, next_closure: self.next_closure, closure_base: self.closure_base }
    }

    /// Returns the state and the reusable `stack` buffer.
    pub(crate) fn into_parts(self) -> (ImportState, Vec<u32>) {
        let st = self.state();
        (st, self.stack)
    }

    pub fn chunk(&mut self, d: &Delta) -> Map {
        let own = d.base.unwrap_or(self.base);
        let base = std::mem::replace(&mut self.base, own);
        let m = self.chunk_at(d, None, None);
        self.base = base;
        m
    }

    /// Like [`Import::chunk`], reusing existing closure stand-in DefIds from `reuse` (`worker_cl_def -> prior_cl_def`)
    /// before allocating fresh IDs from `next_closure` (for incremental body rechecks with unchanged closures).
    pub fn chunk_with_closure_reuse(&mut self, d: &Delta, reuse: &FxMap<u32, u32>) -> Map {
        let own = d.base.unwrap_or(self.base);
        let base = std::mem::replace(&mut self.base, own);
        let m = self.chunk_at(d, None, Some(reuse));
        self.base = base;
        m
    }

    /// Like [`Import::chunk`], taking `d.body_needs_fix` out of `d` to avoid cloning it.
    pub(crate) fn chunk_take(&mut self, d: &mut Delta) -> Map {
        let own = d.base.unwrap_or(self.base);
        let base = std::mem::replace(&mut self.base, own);
        let needs = std::mem::take(&mut d.body_needs_fix);
        let m = self.chunk_at(d, Some(needs), None);
        self.base = base;
        m
    }

    /// Imports `d` into `self.dst` using caller-owned scratch buffers `m_tys`/`m_lists` and rewrites `tb` in place
    /// (zero per-call `Vec` allocations when `d.closures.is_empty()`).
    pub(crate) fn chunk_into_body(&mut self, d: &Delta, tb: &mut TypedBody, m_tys: &mut Vec<u32>, m_lists: &mut Vec<u32>) {
        if d.is_empty() {
            return;
        }
        let own = d.base.unwrap_or(self.base);
        let base = std::mem::replace(&mut self.base, own);
        m_tys.clear();
        m_tys.resize(d.tys.len(), UNSET);
        m_lists.clear();
        m_lists.resize(d.lists.len(), UNSET);
        let mut m = Map {
            base: self.base,
            tys: std::mem::take(m_tys),
            lists: std::mem::take(m_lists),
            closures: self.alloc_closures(&d.closures),
            body_needs_fix: Vec::new(),
        };
        self.fill_map(d, &mut m);
        self.base = base;
        m.body(tb);
        *m_tys = m.tys;
        *m_lists = m.lists;
    }

    fn alloc_closures(&mut self, src: &[u32]) -> FxMap<u32, u32> {
        self.alloc_closures_with_reuse(src, None)
    }

    fn alloc_closures_with_reuse(&mut self, src: &[u32], reuse: Option<&FxMap<u32, u32>>) -> FxMap<u32, u32> {
        if src.is_empty() {
            return FxMap::default();
        }
        let mut closures = FxMap::with_capacity_and_hasher(src.len(), Default::default());
        for &c in src {
            if let Some(&old) = reuse.and_then(|r| r.get(&c)) {
                closures.insert(c, old);
            } else {
                closures.insert(c, self.next_closure);
                self.next_closure += 1;
            }
        }
        closures
    }

    fn fill_map(&mut self, d: &Delta, m: &mut Map) {
        // Every entry is mapped on first use (memoized), body by body: a body's types in order, then its lists no type
        // pulled in.
        let (mut t0, mut l0) = (0usize, 0usize);
        let ends = d.body_ends.iter().copied().chain([(d.tys.len() as u32, d.lists.len() as u32)]);
        for (te, le) in ends {
            for i in t0..te as usize {
                if m.tys[i] == UNSET {
                    self.ty_at(d, m, i);
                }
            }
            for i in l0..le as usize {
                if m.lists[i] == UNSET {
                    self.list_at(d, m, i);
                }
            }
            (t0, l0) = (t0.max(te as usize), l0.max(le as usize));
        }
    }

    fn chunk_at(&mut self, d: &Delta, taken_needs: Option<Vec<bool>>, reuse: Option<&FxMap<u32, u32>>) -> Map {
        if d.is_empty() {
            return Map {
                base: self.base,
                tys: Vec::new(),
                lists: Vec::new(),
                closures: FxMap::default(),
                body_needs_fix: Vec::new(),
            };
        }
        let mut m = Map {
            base: self.base,
            tys: vec![UNSET; d.tys.len()],
            lists: vec![UNSET; d.lists.len()],
            closures: self.alloc_closures_with_reuse(&d.closures, reuse),
            body_needs_fix: taken_needs.unwrap_or_else(|| d.body_needs_fix.clone()),
        };
        self.fill_map(d, &mut m);
        m
    }

    #[inline]
    fn ty(&mut self, d: &Delta, m: &mut Map, v: u32) -> u32 {
        if v < self.base.n_types {
            return v;
        }
        if v == 0 || v == UNSET {
            return v;
        }
        if v & CONST_TAG != 0 {
            return CONST_TAG | self.list(d, m, v & !CONST_TAG);
        }
        let i = (v - self.base.n_types) as usize;
        let cached = m.tys[i];
        if cached != UNSET {
            return cached;
        }
        self.ty_at(d, m, i)
    }

    fn ty_at(&mut self, d: &Delta, m: &mut Map, i: usize) -> u32 {
        let [k, a, b] = d.tys[i];
        let (a, b) = match k {
            tk::TUPLE => (self.list(d, m, a), b),
            tk::FN_PTR | tk::DYN => (self.list(d, m, a), self.list(d, m, b)),
            tk::ARRAY => (self.ty(d, m, a), self.list(d, m, b)),
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => (self.ty(d, m, a), b),
            tk::CLOSURE => {
                let mapped = if let Some(&d) = m.closures.get(&a) {
                    d
                } else if a >= self.closure_base {
                    // A closure type whose stand-in def the chunk did not list (a closure of a body that gave up) is
                    // renumbered too, on first use: the process-wide numbers depend on thread timing.
                    let d = self.next_closure;
                    self.next_closure += 1;
                    m.closures.insert(a, d);
                    d
                } else {
                    a
                };
                (mapped, self.list(d, m, b))
            }
            tk::FN_DEF | tk::ADT | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE => {
                (a, self.list(d, m, b))
            }
            _ => (a, b),
        };
        let r = if k == tk::INFER { self.dst.infer(a, b) } else { self.dst.mk(k, a, b) };
        m.tys[i] = r;
        r
    }

    #[inline]
    fn list(&mut self, d: &Delta, m: &mut Map, v: u32) -> u32 {
        if v <= self.base.pool || v == UNSET {
            return v;
        }
        let i = (v - self.base.pool - 1) as usize;
        let cached = m.lists[i];
        if cached != UNSET {
            return cached;
        }
        self.list_at(d, m, i)
    }

    fn list_at(&mut self, d: &Delta, m: &mut Map, i: usize) -> u32 {
        let (lk, src) = d.list(i);
        match lk {
            Lk::Words => {
                let r = self.dst.intern_list(src);
                m.lists[i] = r;
                return r;
            }
            Lk::Args if src.len() <= 8 => {
                let mut buf = [0u32; 8];
                for (j, &e) in src.iter().enumerate() {
                    buf[j] = self.ty(d, m, e);
                }
                let r = self.dst.intern_list(&buf[..src.len()]);
                m.lists[i] = r;
                return r;
            }
            Lk::FnPtr if !src.is_empty() && src.len() <= 8 => {
                let mut buf = [0u32; 8];
                buf[0] = src[0];
                for (j, &e) in src[1..].iter().enumerate() {
                    buf[1 + j] = self.ty(d, m, e);
                }
                let r = self.dst.intern_list(&buf[..src.len()]);
                m.lists[i] = r;
                return r;
            }
            Lk::Const if src.len() <= 4 => {
                let mut buf = [0u32; 4];
                buf[..src.len()].copy_from_slice(src);
                match src.first().copied() {
                    Some(ck::VALUE) if src.len() > 1 => buf[1] = self.ty(d, m, src[1]),
                    Some(ck::UNEVAL) if src.len() > 2 => buf[2] = self.list(d, m, src[2]),
                    _ => {}
                }
                let r = self.dst.intern_list(&buf[..src.len()]);
                m.lists[i] = r;
                return r;
            }
            Lk::Dyn if src.len() <= 16 => {
                let mut buf = [0u32; 16];
                buf[..src.len()].copy_from_slice(src);
                let p = dyn_parts(src);
                for j in p.args.clone() {
                    buf[j] = self.ty(d, m, src[j]);
                }
                for j in p.binds.clone().step_by(2) {
                    buf[j + 1] = self.ty(d, m, src[j + 1]);
                }
                let r = self.dst.intern_list(&buf[..src.len()]);
                m.lists[i] = r;
                return r;
            }
            Lk::Args if src.iter().all(|&e| e < self.base.n_types || e == UNSET) => {
                let r = self.dst.intern_list(src);
                m.lists[i] = r;
                return r;
            }
            Lk::FnPtr if src[1..].iter().all(|&e| e < self.base.n_types || e == UNSET) => {
                let r = self.dst.intern_list(src);
                m.lists[i] = r;
                return r;
            }
            _ => {}
        }
        let at = self.stack.len();
        match lk {
            Lk::Args => {
                for &e in src {
                    let v = self.ty(d, m, e);
                    self.stack.push(v);
                }
            }
            Lk::FnPtr => {
                self.stack.push(src[0]);
                for &e in &src[1..] {
                    let v = self.ty(d, m, e);
                    self.stack.push(v);
                }
            }
            Lk::Dyn => {
                let p = dyn_parts(src);
                self.stack.extend_from_slice(src);
                for j in p.args.clone() {
                    let v = self.ty(d, m, src[j]);
                    self.stack[at + j] = v;
                }
                for j in p.binds.clone().step_by(2) {
                    let v = self.ty(d, m, src[j + 1]);
                    self.stack[at + j + 1] = v;
                }
            }
            Lk::Words => unreachable!(),
            Lk::Const => {
                self.stack.extend_from_slice(src);
                match src.first().copied() {
                    Some(ck::VALUE) if src.len() > 1 => {
                        let v = self.ty(d, m, src[1]);
                        self.stack[at + 1] = v;
                    }
                    Some(ck::UNEVAL) if src.len() > 2 => {
                        let v = self.list(d, m, src[2]);
                        self.stack[at + 2] = v;
                    }
                    _ => {}
                }
            }
        }
        // A tuple's list may be empty only for `()`, which is in the prefix; `intern_list` maps empty to `EMPTY_LIST`.
        let r = self.dst.intern_list(&self.stack[at..]);
        self.stack.truncate(at);
        m.lists[i] = r;
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_ty::interner::TyView;

    /// The types of one checked "chunk": `(&Adt<u8>, u8)`, a slice of it and a fn pointer over both, interned into
    /// `t` (the reference to the ADT is the type a param env would have added).
    fn chunk(t: &mut Tcx) -> TypedBody {
        let adt = t.adt(700, &[2]);
        let r = t.mk(tk::REF, adt, 0);
        let tup = t.tuple(&[r, 2]);
        let sl = t.mk(tk::SLICE, tup, 0);
        let sig = t.intern_list(&[0, sl, tup]);
        let fp = t.mk(tk::FN_PTR, sig, 0);
        TypedBody { ty: vec![fp, sl, r, 1], ret: tup, ..Default::default() }
    }

    /// A chunk checked on an interner the destination extends (a solver started before the param env table) imports
    /// to the same ids, and leaves the same destination, as the chunk checked on the destination's own prefix.
    #[test]
    fn a_delta_of_a_shorter_prefix_imports_to_the_same_ids() {
        let ents = [[0; 4], [tk::BOOL, 0, 0, 0], [tk::UINT, 0, 0, 0]];
        let pre = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        // The env table's interner: the prefix plus `&Adt<u8>` (and a type no chunk uses).
        let mut post = pre.clone();
        let adt = post.adt(700, &[2]);
        post.mk(tk::REF, adt, 0);
        post.mk(tk::PTR_MUT, 1, 0);
        let (mut a, mut b) = (pre.clone(), post.clone());
        let (mut ta, mut tb) = (chunk(&mut a), chunk(&mut b));
        let mut ea = Export::new(&a, Base::of(&pre));
        ea.body(&mut ta);
        let mut eb = Export::new(&b, Base::of(&post));
        eb.body(&mut tb);
        let (da, db) = (ea.d, eb.d);
        assert!(da.tys.len() > db.tys.len(), "the shorter prefix's delta holds the env types too");
        let run = |d: &Delta, tb: &TypedBody| {
            let mut dst = post.clone();
            let mut tb2 = TypedBody { ty: tb.ty.clone(), ret: tb.ret, ..Default::default() };
            // A later chunk on the destination's prefix, imported after it.
            let mut c = post.clone();
            let mut tc = TypedBody { ty: vec![c.mk(tk::SLICE, 1, 0)], ..Default::default() };
            let mut ec = Export::new(&c, Base::of(&post));
            ec.body(&mut tc);
            let mut imp = Import::new(&mut dst, Base::of(&post), 1000);
            imp.chunk(d).body(&mut tb2);
            imp.chunk(&ec.d).body(&mut tc);
            (dst.to_ents_vec(), dst.to_pool_vec(), tb2.ty, tb2.ret, tc.ty)
        };
        assert_eq!(run(&da, &ta), run(&db, &tb));
    }

    #[test]
    fn body_needs_fix_and_empty_delta_match_full_body_rewrite() {
        let ents = [[0; 4], [tk::BOOL, 0, 0, 0], [tk::UINT, 0, 0, 0]];
        let base_tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let base = Base::of(&base_tcx);

        // 1. Empty delta chunk fast path.
        let mut w_empty = base_tcx.clone();
        let mut tb_empty = TypedBody { ty: vec![0, 1, 2, UNSET], pexp: vec![0, UNSET, 1, 2], ret: 1, ..Default::default() };
        tb_empty.callee.insert(10, (5, vec![1, 2]));
        tb_empty.callee.insert(2, (6, vec![2, UNSET]));
        tb_empty.coerce_to.insert(8, 1);
        tb_empty.coerce_to.insert(3, 2);
        let mut ex_empty = Export::new(&w_empty, base);
        ex_empty.body(&mut tb_empty);
        let d_empty = ex_empty.finish();
        assert!(d_empty.tys.is_empty() && d_empty.lists.is_empty() && d_empty.closures.is_empty());
        assert_eq!(d_empty.body_needs_fix, vec![false]);
        let mut dst_empty = base_tcx.clone();
        let m_empty = Import::new(&mut dst_empty, base, 1000).chunk(&d_empty);
        let mut tb_e_ref = tb_empty.clone();
        m_empty.body_at(0, &mut tb_empty);
        m_empty.body(&mut tb_e_ref);
        assert_eq!(tb_empty.ty, tb_e_ref.ty);
        assert_eq!(tb_empty.callee, tb_e_ref.callee);
        assert_eq!(tb_empty.coerce_to, tb_e_ref.coerce_to);

        // 2. Mixed chunk: body 0 base-only, body 1 new types + UNSET + multi-callee, body 2 base-only + closure.
        let new_slice = w_empty.mk(tk::SLICE, 2, 0);
        let new_ref = w_empty.mk(tk::REF, new_slice, 0);
        let mut b0 = TypedBody { ty: vec![1, 2, 0, UNSET], ret: 2, ..Default::default() };
        b0.callee.insert(5, (10, vec![1, 2]));
        b0.callee.insert(1, (11, vec![2]));
        let mut b1 = TypedBody { ty: vec![new_ref, UNSET, 1, new_slice], ret: new_slice, ..Default::default() };
        b1.callee.insert(7, (12, vec![new_ref, UNSET]));
        b1.callee.insert(2, (13, vec![new_slice]));
        b1.coerce_to.insert(4, new_ref);
        b1.coerce_to.insert(1, 2);
        let mut b2 = TypedBody {
            ty: vec![1, 2],
            ret: 1,
            closures: vec![ClosT { def: 5000, node: 0, kind: 0, caps: vec![], ty: 1, params: vec![2], ret: 1 }],
            ..Default::default()
        };

        let mut ex = Export::new(&w_empty, base);
        ex.body(&mut b0);
        ex.body(&mut b1);
        ex.body(&mut b2);
        let d = ex.finish();
        assert_eq!(d.body_needs_fix, vec![false, true, true]);

        // Pre-populate destination with a decoy type so destination IDs differ from virtual IDs.
        let mut dst = base_tcx.clone();
        dst.mk(tk::PTR_CONST, 1, 0);
        let m = Import::new(&mut dst, base, 1000).chunk(&d);
        let (mut r0, mut r1, mut r2) = (b0.clone(), b1.clone(), b2.clone());
        m.body_at(0, &mut b0);
        m.body_at(1, &mut b1);
        m.body_at(2, &mut b2);
        m.body(&mut r0);
        m.body(&mut r1);
        m.body(&mut r2);
        assert_eq!((b0.ty, b0.ret, b0.callee), (r0.ty, r0.ret, r0.callee));
        assert_eq!((b1.ty, b1.ret, b1.callee, b1.coerce_to), (r1.ty, r1.ret, r1.callee, r1.coerce_to));
        assert_eq!((b2.ty, b2.closures[0].def), (r2.ty, r2.closures[0].def));
        assert_eq!(b2.closures[0].def, 1000);
    }

    #[test]
    fn export_reset_memo_and_import_infer_fast_path_match_separate_parts() {
        let ents = [[0; 4], [tk::BOOL, 0, 0, 0], [tk::UINT, 0, 0, 0]];
        let base_tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let base = Base::of(&base_tcx);
        let mut gpu_tcx = base_tcx.clone();
        let inf0 = gpu_tcx.infer(0, 0);
        let inf5 = gpu_tcx.infer(5, 0);
        let ref_u8 = gpu_tcx.mk(tk::REF, 2, 0);
        let sig_list = gpu_tcx.intern_list(&[0, ref_u8, 1]);
        let fn_ptr = gpu_tcx.mk(tk::FN_PTR, sig_list, 0);

        // Body 0 has an unbound var at 5 (`-> var 0`) and a closed `fn(&u8) -> bool`.
        // Body 1 reuses var 0 (`-> var 0`) AND var 5 (`-> var 1`!), plus the same closed `fn(&u8) -> bool`.
        let b0_orig = TypedBody { ty: vec![0, inf5, fn_ptr], ret: 1, ..Default::default() };
        let b1_orig = TypedBody { ty: vec![0, inf0, inf5, fn_ptr], ret: 1, ..Default::default() };

        // Batched GPU export with `reset_memo` when `has_body_vars()`.
        let (mut b0_bat, mut b1_bat) = (b0_orig.clone(), b1_orig.clone());
        let mut ex = Export::new(&gpu_tcx, base);
        ex.body(&mut b0_bat);
        assert!(ex.has_body_vars());
        ex.reset_memo();
        ex.body(&mut b1_bat);
        assert!(ex.has_body_vars());
        ex.reset_memo();
        let mut d_bat = ex.finish();
        let mut dst_bat = base_tcx.clone();
        let m_bat = Import::new(&mut dst_bat, base, 1000).chunk_take(&mut d_bat);
        m_bat.body_at(0, &mut b0_bat);
        m_bat.body_at(1, &mut b1_bat);

        // Reference: separate `Export` per body.
        let (mut b0_sep, mut b1_sep) = (b0_orig, b1_orig);
        let mut ex0 = Export::new(&gpu_tcx, base);
        ex0.body(&mut b0_sep);
        let d0 = ex0.finish();
        let mut ex1 = Export::new(&gpu_tcx, base);
        ex1.body(&mut b1_sep);
        let d1 = ex1.finish();
        let mut dst_sep = base_tcx.clone();
        let mut imp_sep = Import::new(&mut dst_sep, base, 1000);
        imp_sep.chunk(&d0).body(&mut b0_sep);
        imp_sep.chunk(&d1).body(&mut b1_sep);

        assert_eq!(b0_bat.ty, b0_sep.ty);
        assert_eq!(b1_bat.ty, b1_sep.ty);
        assert_eq!(dst_bat.to_ents_vec(), dst_sep.to_ents_vec());
        assert_eq!(dst_bat.to_pool_vec(), dst_sep.to_pool_vec());
        assert_ne!(b1_bat.ty[1], b1_bat.ty[2], "body 1's var 0 and var 5 must stay distinct");
    }

    #[test]
    fn wave126_export_single_pass_callee_coerce_filter_and_dyn_import_exact() {
        let ents = [[0; 4], [tk::BOOL, 0, 0, 0], [tk::UINT, 0, 0, 0]];
        let base_tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let base = Base::of(&base_tcx);
        let mut w = base_tcx.clone();
        let ref_u8 = w.mk(tk::REF, 2, 0);
        let ref_bool = w.mk(tk::REF, 1, 0);
        // `dyn Trait<ref_u8, Assoc = ref_bool>`: `[principal=10, n_auto=0, n_args=1, ref_u8, n_binds=1, 20, ref_bool]`
        let dyn_l = w.intern_list(&[10, 0, 1, ref_u8, 1, 20, ref_bool]);
        let dyn_t = w.mk(tk::DYN, dyn_l, 0);

        // Mix base-only entries (`1`, `2`, `UNSET`) with sparse non-base entries (`ref_u8`, `dyn_t`) in unsorted keys.
        let mut tb = TypedBody { ty: vec![1, 2], ret: 1, ..Default::default() };
        tb.callee.insert(50, (7, vec![1, 2]));
        tb.callee.insert(10, (8, vec![dyn_t, 1]));
        tb.callee.insert(30, (9, vec![UNSET]));
        tb.callee.insert(20, (11, vec![ref_u8]));
        tb.coerce_to.insert(40, 2);
        tb.coerce_to.insert(5, dyn_t);
        tb.coerce_to.insert(15, UNSET);
        tb.coerce_to.insert(25, ref_bool);

        let mut tb_ref = tb.clone();
        let mut ex = Export::new(&w, base);
        ex.body(&mut tb);
        let d = ex.finish();

        // Compare against unconditional sorted-key walk (`base_n = 0`).
        let mut ex_ref = Export::new(&w, base);
        let mut keys = Vec::new();
        rewrite_ordered_with_base(&mut tb_ref, &mut keys, 0, &mut |t| ex_ref.ty(t));
        let d_ref = ex_ref.finish();

        assert_eq!(d.tys, d_ref.tys);
        assert_eq!(d.words, d_ref.words);
        assert_eq!(tb.callee, tb_ref.callee);
        assert_eq!(tb.coerce_to, tb_ref.coerce_to);

        // Import into destination with decoy type so remapped IDs differ from virtual IDs; verify `Lk::Dyn` stack path.
        let mut dst = base_tcx.clone();
        dst.mk(tk::PTR_CONST, 1, 0);
        let m = Import::new(&mut dst, base, 500).chunk(&d);
        m.body(&mut tb);
        let mapped_dyn = tb.callee[&10].1[0];
        let mapped_ref_u8 = tb.callee[&20].1[0];
        let mapped_ref_bool = tb.coerce_to[&25];
        assert_eq!(dst.ent(mapped_dyn)[0], tk::DYN);
        let l = dst.list(dst.ent(mapped_dyn)[1]);
        assert_eq!(l, &[10, 0, 1, mapped_ref_u8, 1, 20, mapped_ref_bool]);
        assert_eq!(tb.coerce_to[&5], mapped_dyn);
        assert_eq!(tb.callee[&50].1, vec![1, 2]);
        assert_eq!(tb.coerce_to[&40], 2);
    }

    #[test]
    fn wave135_export_finish_bounds_tls_memo_and_clear_works() {
        let base_tcx = Tcx::from_frozen_tables(&[], &[]);
        let base = Base::of(&base_tcx);
        // Prime TLS `MEMO` with oversized spike allocations and verify `Export::finish` trims them while retaining
        // moderate working buffers.
        MEMO.with(|m| {
            let mut memo = m.borrow_mut();
            memo.tys = Vec::with_capacity(MEMO_KEEP_MAX + 128);
            memo.lists = Vec::with_capacity(128);
            memo.stack = Vec::with_capacity(MEMO_SCRATCH_MAX + 64);
            memo.keys = Vec::with_capacity(64);
            memo.seen = Vec::with_capacity(MEMO_SCRATCH_MAX + 64);
        });
        let ex = Export::new(&base_tcx, base);
        let _ = ex.finish();
        MEMO.with(|m| {
            let memo = m.borrow();
            assert_eq!(memo.tys.capacity(), 0, "oversized tys should be trimmed");
            assert!(memo.lists.capacity() >= 128, "moderate lists should stay cached");
            assert_eq!(memo.stack.capacity(), 0, "oversized stack should be trimmed");
            assert!(memo.keys.capacity() >= 64, "moderate keys should stay cached");
            assert_eq!(memo.seen.capacity(), 0, "oversized seen should be trimmed");
        });
        clear_current_worker_memo();
        MEMO.with(|m| {
            let memo = m.borrow();
            assert_eq!(memo.lists.capacity(), 0);
            assert_eq!(memo.keys.capacity(), 0);
            assert_eq!(memo.stamp, 0);
        });
    }
}
