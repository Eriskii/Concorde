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
}

impl Delta {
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
    fn put(tab: &mut Vec<(u32, u32)>, stamp: u32, i: usize, v: u32) {
        if tab.len() <= i {
            tab.resize((i + 1).max(2 * tab.len()), (0, 0));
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
        Export { tcx, base, memo, d, closure_min: u32::MAX }
    }

    /// The delta; the memo goes back to the thread for its next export.
    pub fn finish(self) -> Delta {
        let Export { memo, d, .. } = self;
        MEMO.with(|m| *m.borrow_mut() = memo);
        d
    }

    /// A type or tagged const of the worker's interner, as a virtual id.
    #[inline]
    pub fn ty(&mut self, t: u32) -> u32 {
        if t < self.base.n_types {
            return t;
        }
        self.ty_slow(t)
    }

    fn ty_slow(&mut self, t: u32) -> u32 {
        if t == 0 || t == UNSET {
            return t;
        }
        if t & CONST_TAG != 0 {
            return CONST_TAG | self.list(t & !CONST_TAG, Lk::Const);
        }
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
        Memo::put(&mut self.memo.tys, self.memo.stamp, i, v);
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
            Memo::put(&mut self.memo.lists, self.memo.stamp, i, v);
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
        Memo::put(&mut self.memo.lists, self.memo.stamp, i, v);
        v
    }

    /// Rewrites every type id of `tb` into virtual ids (and records its closures).
    pub fn body(&mut self, tb: &mut TypedBody) {
        self.memo.vars.clear();
        let s0 = self.memo.seen.len();
        let mut keys = std::mem::take(&mut self.memo.keys);
        rewrite_ordered(tb, &mut keys, &mut |t| self.ty(t));
        self.memo.keys = keys;
        self.d.closures.extend(tb.closures.iter().map(|c| c.def));
        for i in s0..self.memo.seen.len() {
            let c = self.memo.seen[i];
            if !self.d.closures.contains(&c) {
                self.d.closures.push(c);
            }
        }
        self.d.body_ends.push((self.d.tys.len() as u32, self.d.lists.len() as u32));
    }
}

/// Applies `f` to every type id a typed body holds, walking maps in sorted node order using `keys`.
fn rewrite_ordered(tb: &mut TypedBody, keys: &mut Vec<u32>, f: &mut impl FnMut(u32) -> u32) {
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
    if tb.callee.len() <= 1 {
        for c in tb.callee.values_mut() {
            for a in &mut c.1 {
                *a = f(*a);
            }
        }
    } else {
        keys.clear();
        keys.extend(tb.callee.keys().copied());
        keys.sort_unstable();
        for k in keys.iter() {
            for a in tb.callee.get_mut(k).map_or(&mut [][..], |c| &mut c.1[..]) {
                *a = f(*a);
            }
        }
    }
    if tb.coerce_to.len() <= 1 {
        for t in tb.coerce_to.values_mut() {
            *t = f(*t);
        }
    } else {
        keys.clear();
        keys.extend(tb.coerce_to.keys().copied());
        keys.sort_unstable();
        for k in keys.iter() {
            if let Some(t) = tb.coerce_to.get_mut(k) {
                *t = f(*t);
            }
        }
    }
    for c in tb.closures.iter_mut() {
        closure(c, f);
    }
}

/// Applies a pure/order-independent `f` to every type id a typed body holds without sorting map keys.
fn rewrite_unordered(tb: &mut TypedBody, f: &mut impl FnMut(u32) -> u32) {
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
    for c in tb.callee.values_mut() {
        for a in &mut c.1 {
            *a = f(*a);
        }
    }
    for t in tb.coerce_to.values_mut() {
        *t = f(*t);
    }
    for c in tb.closures.iter_mut() {
        closure(c, f);
    }
}

/// Applies `f` to every type id a typed body holds.
/// The maps are walked in node order: their own order follows the order the chunk's checker filled them in (by its
/// chunk-wide node ids), and an export numbers new types by their first appearance in this walk, so the ids would
/// depend on which bodies share the chunk.
pub(crate) fn rewrite(tb: &mut TypedBody, f: &mut impl FnMut(u32) -> u32) {
    let mut keys = Vec::new();
    rewrite_ordered(tb, &mut keys, f);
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
}

impl Map {
    #[inline(always)]
    pub fn fix(&self, v: u32) -> u32 {
        if v < self.base.n_types {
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
        let m = self.chunk_at(d);
        self.base = base;
        m
    }

    fn chunk_at(&mut self, d: &Delta) -> Map {
        let mut closures = if d.closures.is_empty() {
            FxMap::default()
        } else {
            FxMap::with_capacity_and_hasher(d.closures.len(), Default::default())
        };
        for &c in &d.closures {
            closures.insert(c, self.next_closure);
            self.next_closure += 1;
        }
        let mut m = Map {
            base: self.base,
            tys: vec![UNSET; d.tys.len()],
            lists: vec![UNSET; d.lists.len()],
            closures,
        };
        // Every entry is mapped on first use (memoized), body by body: a body's types in order, then its lists no type
        // pulled in.
        let (mut t0, mut l0) = (0usize, 0usize);
        let ends = d.body_ends.iter().copied().chain([(d.tys.len() as u32, d.lists.len() as u32)]);
        for (te, le) in ends {
            for i in t0..te as usize {
                if m.tys[i] == UNSET {
                    self.ty_at(d, &mut m, i);
                }
            }
            for i in l0..le as usize {
                if m.lists[i] == UNSET {
                    self.list_at(d, &mut m, i);
                }
            }
            (t0, l0) = (t0.max(te as usize), l0.max(le as usize));
        }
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
            // A closure type whose stand-in def the chunk did not list (a closure of a body that gave up) is
            // renumbered too, on first use: the process-wide numbers depend on thread timing.
            tk::CLOSURE if a >= self.closure_base => {
                let next = &mut self.next_closure;
                let a = *m.closures.entry(a).or_insert_with(|| {
                    *next += 1;
                    *next - 1
                });
                (a, self.list(d, m, b))
            }
            tk::CLOSURE => (a, self.list(d, m, b)),
            tk::FN_DEF | tk::ADT | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE => {
                (a, self.list(d, m, b))
            }
            _ => (a, b),
        };
        let r = self.dst.mk(k, a, b);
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
        let direct = match lk {
            Lk::Words => true,
            Lk::Args => src.iter().all(|&e| e < self.base.n_types),
            Lk::FnPtr => src[1..].iter().all(|&e| e < self.base.n_types),
            Lk::Const => match src.first().copied() {
                Some(ck::VALUE) if src.len() > 1 => src[1] < self.base.n_types,
                Some(ck::UNEVAL) if src.len() > 2 => src[2] <= self.base.pool,
                _ => true,
            },
            Lk::Dyn => false,
        };
        if direct {
            let r = self.dst.intern_list(src);
            m.lists[i] = r;
            return r;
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
}
