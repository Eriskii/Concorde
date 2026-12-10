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
}

/// The shared prefix: ids below these are the same in every copy.
#[derive(Clone, Copy, Debug)]
pub struct Base {
    pub n_types: u32,
    pub pool: u32,
}

impl Base {
    pub fn of(t: &Tcx) -> Base {
        Base { n_types: t.ents.len() as u32, pool: t.pool.len() as u32 }
    }
}

/// New types and lists of one chunk, in virtual ids.
#[derive(Default)]
pub struct Delta {
    tys: Vec<[u32; 3]>,
    lists: Vec<(Lk, Vec<u32>)>,
    /// Closure stand-in defs of the chunk, in body order.
    pub closures: Vec<u32>,
}

pub struct Export<'a> {
    tcx: &'a Tcx,
    base: Base,
    tmap: FxMap<u32, u32>,
    lmap: FxMap<u32, u32>,
    pub d: Delta,
}

impl<'a> Export<'a> {
    pub fn new(tcx: &'a Tcx, base: Base) -> Export<'a> {
        Export { tcx, base, tmap: FxMap::default(), lmap: FxMap::default(), d: Delta::default() }
    }

    /// A type or tagged const of the worker's interner, as a virtual id.
    pub fn ty(&mut self, t: u32) -> u32 {
        if t == 0 || t == UNSET {
            return t;
        }
        if t & CONST_TAG != 0 {
            return CONST_TAG | self.list(t & !CONST_TAG, Lk::Const);
        }
        if t < self.base.n_types {
            return t;
        }
        if let Some(&v) = self.tmap.get(&t) {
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
            tk::FN_PTR => (self.list(a, Lk::FnPtr), b),
            tk::DYN => (self.list(a, Lk::Dyn), b),
            _ => (a, b),
        };
        let v = self.base.n_types + self.d.tys.len() as u32;
        self.d.tys.push([k, a, b]);
        self.tmap.insert(t, v);
        v
    }

    fn list(&mut self, l: u32, lk: Lk) -> u32 {
        if l == 0 || l == UNSET || l <= self.base.pool {
            return l;
        }
        if let Some(&v) = self.lmap.get(&l) {
            return v;
        }
        let src = self.tcx.list(l).to_vec();
        let out = match lk {
            Lk::Args => src.iter().map(|&e| self.ty(e)).collect(),
            Lk::FnPtr => {
                let mut o = vec![src[0]];
                o.extend(src[1..].iter().map(|&e| self.ty(e)));
                o
            }
            Lk::Dyn => {
                let p = dyn_parts(&src);
                let mut o = src.clone();
                for i in p.args.clone() {
                    o[i] = self.ty(src[i]);
                }
                for i in p.binds.clone().step_by(2) {
                    o[i + 1] = self.ty(src[i + 1]);
                }
                o
            }
            Lk::Const => {
                let mut o = src.clone();
                match src.first().copied() {
                    Some(ck::VALUE) if o.len() > 1 => o[1] = self.ty(src[1]),
                    Some(ck::UNEVAL) if o.len() > 2 => o[2] = self.list(src[2], Lk::Args),
                    _ => {}
                }
                o
            }
        };
        let v = self.base.pool + 1 + self.d.lists.len() as u32;
        self.d.lists.push((lk, out));
        self.lmap.insert(l, v);
        v
    }

    /// Rewrites every type id of `tb` into virtual ids (and records its closures).
    pub fn body(&mut self, tb: &mut TypedBody) {
        rewrite(tb, &mut |t| self.ty(t));
        self.d.closures.extend(tb.closures.iter().map(|c| c.def));
    }
}

/// Applies `f` to every type id a typed body holds.
fn rewrite(tb: &mut TypedBody, f: &mut dyn FnMut(u32) -> u32) {
    for t in tb.ty.iter_mut().chain(tb.pexp.iter_mut()).chain(tb.params.iter_mut()) {
        *t = f(*t);
    }
    tb.ret = f(tb.ret);
    for (_, args) in tb.callee.values_mut() {
        for a in args.iter_mut() {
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

fn closure(c: &mut ClosT, f: &mut dyn FnMut(u32) -> u32) {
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
    pub fn fix(&self, v: u32) -> u32 {
        if v == 0 || v == UNSET {
            return v;
        }
        if v & CONST_TAG != 0 {
            let l = v & !CONST_TAG;
            return if l > self.base.pool { CONST_TAG | self.lists[(l - self.base.pool - 1) as usize] } else { v };
        }
        if v >= self.base.n_types { self.tys[(v - self.base.n_types) as usize] } else { v }
    }

    /// Rewrites a typed body exported with this chunk's `Export` into destination ids.
    pub fn body(&self, tb: &mut TypedBody) {
        rewrite(tb, &mut |t| self.fix(t));
        for c in tb.closures.iter_mut() {
            if let Some(&d) = self.closures.get(&c.def) {
                c.def = d;
            }
        }
    }
}

/// Interns deltas into `dst`, one chunk at a time.
pub struct Import<'a> {
    pub dst: &'a mut Tcx,
    base: Base,
    next_closure: u32,
    closure_base: u32,
}

impl<'a> Import<'a> {
    /// `closure_base`: the first def number renumbered closures get (past every real def).
    pub fn new(dst: &'a mut Tcx, base: Base, closure_base: u32) -> Import<'a> {
        Import { dst, base, next_closure: closure_base, closure_base }
    }

    pub fn chunk(&mut self, d: &Delta) -> Map {
        let mut m = Map {
            base: self.base,
            tys: vec![UNSET; d.tys.len()],
            lists: vec![UNSET; d.lists.len()],
            closures: FxMap::default(),
        };
        for &c in &d.closures {
            m.closures.insert(c, self.next_closure);
            self.next_closure += 1;
        }
        // Every entry is mapped on first use (memoized), so the order of these passes does not matter.
        for i in 0..d.tys.len() {
            self.ty(d, &mut m, self.base.n_types + i as u32);
        }
        for i in 0..d.lists.len() {
            self.list(d, &mut m, self.base.pool + 1 + i as u32);
        }
        m
    }

    fn ty(&mut self, d: &Delta, m: &mut Map, v: u32) -> u32 {
        if v == 0 || v == UNSET {
            return v;
        }
        if v & CONST_TAG != 0 {
            return CONST_TAG | self.list(d, m, v & !CONST_TAG);
        }
        if v < self.base.n_types {
            return v;
        }
        let i = (v - self.base.n_types) as usize;
        if m.tys[i] != UNSET {
            return m.tys[i];
        }
        let [k, a, b] = d.tys[i];
        let (a, b) = match k {
            tk::TUPLE | tk::FN_PTR | tk::DYN => (self.list(d, m, a), b),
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

    fn list(&mut self, d: &Delta, m: &mut Map, v: u32) -> u32 {
        if v == 0 || v == UNSET || v <= self.base.pool {
            return v;
        }
        let i = (v - self.base.pool - 1) as usize;
        if m.lists[i] != UNSET {
            return m.lists[i];
        }
        let (lk, src) = (d.lists[i].0, &d.lists[i].1);
        let out: Vec<u32> = match lk {
            Lk::Args => src.iter().map(|&e| self.ty(d, m, e)).collect(),
            Lk::FnPtr => {
                let mut o = vec![src[0]];
                o.extend(src[1..].iter().map(|&e| self.ty(d, m, e)));
                o
            }
            Lk::Dyn => {
                let p = dyn_parts(src);
                let mut o = src.clone();
                for j in p.args.clone() {
                    o[j] = self.ty(d, m, src[j]);
                }
                for j in p.binds.clone().step_by(2) {
                    o[j + 1] = self.ty(d, m, src[j + 1]);
                }
                o
            }
            Lk::Const => {
                let mut o = src.clone();
                match src.first().copied() {
                    Some(ck::VALUE) if o.len() > 1 => o[1] = self.ty(d, m, src[1]),
                    Some(ck::UNEVAL) if o.len() > 2 => o[2] = self.list(d, m, src[2]),
                    _ => {}
                }
                o
            }
        };
        // A tuple's list may be empty only for `()`, which is in the prefix; `intern_list` maps empty to `EMPTY_LIST`.
        let r = self.dst.intern_list(&out);
        m.lists[i] = r;
        r
    }
}
