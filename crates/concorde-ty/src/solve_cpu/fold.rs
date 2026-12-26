//! Iterative (explicit stack, no recursion) folding of types: substitution, canonicalization, replacement.
//! A folder sees every interesting node before its children; the result of a node is rebuilt from its folded kids.

use super::tcx::{FxMap, Tcx, dyn_parts};
use crate::consts::{CONST_TAG, UNSET, ck, tf, tk};

pub enum Fold {
    /// Descend into the kids (a leaf has none).
    Keep,
    /// This node becomes the given id, which is not folded again.
    Replace(u32),
    /// This node becomes the fold of the given id.
    Again(u32),
}

pub trait Folder {
    /// Types whose flags have none of these bits are left alone (consts always reach `visit`).
    fn mask(&self) -> u32;
    fn visit(&mut self, tcx: &mut Tcx, t: u32) -> Fold;
}

/// A composite node being folded: its kids sit at `kids[k0..k0 + n]` of the scratch, their folded values at
/// `out[k0..k0 + done]`.
#[derive(Clone, Copy)]
struct Frame {
    orig: u32,
    t: u32,
    k0: u32,
    n: u32,
    done: u32,
}

/// Memo entries kept in a vector (linear search) before they move into a map.
const MEMO_LINEAR: usize = 24;

/// Buffers `fold` reuses across calls (taken out of the `Tcx` while a fold runs, so a nested fold gets fresh ones).
#[derive(Default, Clone)]
pub struct FoldScratch {
    frames: Vec<Frame>,
    kids: Vec<u32>,
    out: Vec<u32>,
    memo_v: Vec<(u32, u32)>,
    memo_m: FxMap<u32, u32>,
}

impl FoldScratch {
    #[inline]
    fn memo_get(&self, x: u32) -> Option<u32> {
        if self.memo_m.is_empty() {
            self.memo_v.iter().find(|e| e.0 == x).map(|e| e.1)
        } else {
            self.memo_m.get(&x).copied()
        }
    }

    #[inline]
    fn memo_put(&mut self, x: u32, v: u32) {
        if self.memo_m.is_empty() {
            if self.memo_v.len() < MEMO_LINEAR {
                self.memo_v.push((x, v));
                return;
            }
            self.memo_m.extend(self.memo_v.drain(..));
        }
        self.memo_m.insert(x, v);
    }

    fn reset(&mut self) {
        self.frames.clear();
        self.kids.clear();
        self.out.clear();
        self.memo_v.clear();
        if !self.memo_m.is_empty() {
            // A large map would make every later `clear` slow: drop it.
            if self.memo_m.capacity() > 4 * MEMO_LINEAR { self.memo_m = FxMap::default() } else { self.memo_m.clear() }
        }
    }
}

impl Tcx {
    /// The type and const elements of a type, in the order `rebuild` takes them back.
    pub fn kids(&self, t: u32, out: &mut Vec<u32>) {
        let [k, a, b, _] = self.ent(t);
        match k {
            tk::TUPLE => out.extend_from_slice(self.list(a)),
            tk::ARRAY => {
                out.push(a);
                out.push(CONST_TAG | b);
            }
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => out.push(a),
            tk::FN_DEF
            | tk::CLOSURE
            | tk::ADT
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => {
                if b != 0 && b != UNSET {
                    out.extend_from_slice(self.list(b))
                }
            }
            tk::FN_PTR => out.extend_from_slice(&self.list(a)[1..]),
            tk::DYN => {
                let l = self.list(a);
                let p = dyn_parts(l);
                out.extend_from_slice(&l[p.args]);
                for pair in l[p.binds].chunks(2) {
                    out.push(pair[1]);
                }
            }
            _ => {}
        }
    }

    /// The type `t` with its kids replaced by `new` (same length and order as `kids`).
    pub fn rebuild(&mut self, t: u32, new: &[u32]) -> u32 {
        let [k, a, b, _] = self.ent(t);
        match k {
            tk::TUPLE => self.tuple(new),
            // A type in the length slot (a type variable that stood for a const parameter) would be read as a list
            // id; it becomes the error const instead.
            tk::ARRAY if new[1] & CONST_TAG == 0 => {
                let e = self.error_const();
                self.mk(k, new[0], e & !CONST_TAG)
            }
            tk::ARRAY => self.mk(k, new[0], new[1] & !CONST_TAG),
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => self.mk(k, new[0], 0),
            tk::FN_DEF
            | tk::CLOSURE
            | tk::ADT
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => self.mk_list_ty(k, a, new),
            tk::FN_PTR => {
                let hdr = self.list(a)[0];
                let l = if new.len() <= 7 {
                    let mut buf = [0u32; 8];
                    buf[0] = hdr;
                    buf[1..1 + new.len()].copy_from_slice(new);
                    self.intern_list(&buf[..1 + new.len()])
                } else {
                    let mut v = Vec::with_capacity(1 + new.len());
                    v.push(hdr);
                    v.extend_from_slice(new);
                    self.intern_list(&v)
                };
                // The binder signature (`binder.rs`) names paths, which the new kids keep.
                self.mk(k, l, b)
            }
            tk::DYN => {
                let mut v = self.list(a).to_vec();
                let p = dyn_parts(&v);
                let na = p.args.len();
                v[p.args.clone()].copy_from_slice(&new[..na]);
                for (i, pair) in v[p.binds.clone()].chunks_mut(2).enumerate() {
                    pair[1] = new[na + i];
                }
                let l = self.intern_list(&v);
                self.mk(k, l, b)
            }
            _ => t,
        }
    }

    /// The arguments of the const `c` (tagged) if it is an `UNEVAL` that has them and they hold an inference variable.
    pub fn uneval_args(&self, c: u32) -> Vec<u32> {
        match *self.list(c & !CONST_TAG) {
            [ck::UNEVAL, _, a, _] if a != 0 && a != UNSET && self.const_flags(c & !CONST_TAG) & tf::HAS_INFER != 0 => {
                self.list(a).to_vec()
            }
            _ => vec![],
        }
    }

    /// The const `t` with the arguments of an `UNEVAL` (an anonymous const of a generic fn's signature) folded.
    fn fold_uneval_args<F: Folder>(&mut self, t: u32, f: &mut F, mask: u32) -> u32 {
        let l = self.list(t & !CONST_TAG);
        let (kind, def, al, w3) = match *l {
            [k, d, a, w] => (k, d, a, w),
            _ => return t,
        };
        if kind != ck::UNEVAL || al == 0 || al == UNSET || self.const_flags(t & !CONST_TAG) & mask == 0 {
            return t;
        }
        let args = self.list(al).to_vec();
        // A variable bound to a type whose `UNEVAL` arguments hold the variable again (a cycle the binding did not
        // see: `[[1, 2], [3, 4]].iter().map(|r| r.iter().collect_array()).collect_array()` with `-> [A; N]`) would
        // fold forever: past 64 nested folds the arguments stay as they are (as before they were folded at all).
        // The count goes down again however the fold ends: a panic the checker catches (it goes on with the thread's
        // next body) must not leave it raised, or that thread would stop folding sooner than the others.
        thread_local!(static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
        struct Level;
        impl Drop for Level {
            fn drop(&mut self) {
                DEPTH.with(|x| x.set(x.get() - 1));
            }
        }
        let d = DEPTH.with(|x| {
            x.set(x.get() + 1);
            x.get()
        });
        let level = Level;
        if d > 64 {
            return t;
        }
        // (A fold of its own: this one's scratch is in use.)
        let new: Vec<u32> = args.iter().map(|&a| self.fold(a, f)).collect();
        drop(level);
        if new == args {
            return t;
        }
        let nl = self.intern_list(&new);
        CONST_TAG | self.intern_list(&[ck::UNEVAL, def, nl, w3])
    }

    fn interesting(&self, t: u32, mask: u32) -> bool {
        t != UNSET && t != 0 && self.ent(t)[3] & mask != 0
    }

    /// Folds `root` (a type or a tagged const) with `f`. Nodes are visited in pre-order and rebuilt bottom-up, each
    /// distinct node once (memo).
    pub fn fold<F: Folder>(&mut self, root: u32, f: &mut F) -> u32 {
        let mask = f.mask();
        if root == UNSET || root == 0 || (root & CONST_TAG == 0 && !self.interesting(root, mask)) {
            return root;
        }
        let mut sc = std::mem::take(&mut self.scratch);
        sc.reset();
        let mut pending = Some(root);
        let mut value = root;
        loop {
            if let Some(x) = pending.take() {
                let mut t = x;
                let mut fuel = 4096u32;
                let done = loop {
                    if let Some(r) = sc.memo_get(x) {
                        break Some(r);
                    }
                    if t == UNSET || t == 0 {
                        break Some(t);
                    }
                    if t & CONST_TAG == 0 && !self.interesting(t, mask) {
                        break Some(t);
                    }
                    match f.visit(self, t) {
                        Fold::Replace(r) => break Some(r),
                        Fold::Again(n) => {
                            fuel -= 1;
                            if fuel == 0 {
                                break Some(t);
                            }
                            t = n;
                        }
                        Fold::Keep => break None,
                    }
                };
                let leaf = match done {
                    Some(v) => Some(v),
                    None if t & CONST_TAG != 0 => Some(self.fold_uneval_args(t, f, mask)),
                    None => {
                        let k0 = sc.kids.len();
                        self.kids(t, &mut sc.kids);
                        let n = sc.kids.len() - k0;
                        if n == 0 {
                            Some(t)
                        } else {
                            sc.out.resize(sc.kids.len(), 0);
                            sc.frames.push(Frame { orig: x, t, k0: k0 as u32, n: n as u32, done: 0 });
                            pending = Some(sc.kids[k0]);
                            None
                        }
                    }
                };
                match leaf {
                    Some(v) => {
                        // The root's own result is never looked up again.
                        if !sc.frames.is_empty() {
                            sc.memo_put(x, v);
                        }
                        value = v;
                    }
                    None => continue,
                }
            }
            loop {
                let Some(fr) = sc.frames.last_mut() else {
                    self.scratch = sc;
                    return value;
                };
                let (k0, n) = (fr.k0 as usize, fr.n as usize);
                sc.out[k0 + fr.done as usize] = value;
                fr.done += 1;
                if (fr.done as usize) < n {
                    pending = Some(sc.kids[k0 + fr.done as usize]);
                    break;
                }
                let fr = sc.frames.pop().unwrap();
                let v = if sc.out[k0..k0 + n] == sc.kids[k0..k0 + n] {
                    fr.t
                } else {
                    let new = &sc.out[k0..k0 + n];
                    self.rebuild(fr.t, new)
                };
                sc.kids.truncate(k0);
                sc.out.truncate(k0);
                if !sc.frames.is_empty() {
                    sc.memo_put(fr.orig, v);
                }
                value = v;
            }
        }
    }

    /// Replaces the parameters of `t` (a type or tagged const) by `args[index]`.
    #[inline]
    pub fn subst(&mut self, t: u32, args: &[u32]) -> u32 {
        if t == UNSET || t == 0 {
            return t;
        }
        if t & CONST_TAG == 0 {
            let e = self.ent(t);
            if e[3] & tf::HAS_PARAM == 0 {
                return t;
            }
            match e[0] {
                tk::PARAM => {
                    return match args.get(e[1] as usize) {
                        Some(&a) if a != UNSET => a,
                        _ => t,
                    };
                }
                tk::REF | tk::REF_MUT | tk::SLICE | tk::PTR_CONST | tk::PTR_MUT => {
                    let inner = self.ent(e[1]);
                    if inner[0] == tk::PARAM {
                        return match args.get(inner[1] as usize) {
                            Some(&a) if a != UNSET => {
                                if a == e[1] { t } else { self.mk(e[0], a, 0) }
                            }
                            _ => t,
                        };
                    }
                }
                tk::ADT
                | tk::FN_DEF
                | tk::CLOSURE
                | tk::ALIAS_PROJ
                | tk::ALIAS_OPAQUE
                | tk::ALIAS_INHERENT
                | tk::ALIAS_FREE
                    if e[2] != 0 && e[2] != UNSET =>
                {
                    let l = self.list(e[2]);
                    if l.len() <= 4 {
                        let n = l.len();
                        let mut buf = [0u32; 4];
                        let mut fast = true;
                        let mut changed = false;
                        for (k, &x) in l.iter().enumerate() {
                            if x == UNSET || x == 0 {
                                buf[k] = x;
                            } else if x & CONST_TAG != 0 {
                                if self.const_flags(x & !CONST_TAG) & tf::HAS_PARAM == 0 {
                                    buf[k] = x;
                                } else {
                                    fast = false;
                                    break;
                                }
                            } else {
                                let xe = self.ent(x);
                                if xe[3] & tf::HAS_PARAM == 0 {
                                    buf[k] = x;
                                } else if xe[0] == tk::PARAM {
                                    let v = match args.get(xe[1] as usize) {
                                        Some(&a) if a != UNSET => a,
                                        _ => x,
                                    };
                                    buf[k] = v;
                                    changed |= v != x;
                                } else {
                                    fast = false;
                                    break;
                                }
                            }
                        }
                        if fast {
                            return if changed { self.mk_list_ty(e[0], e[1], &buf[..n]) } else { t };
                        }
                    }
                }
                _ => {}
            }
        }
        self.fold(t, &mut Subst { args })
    }

    /// Like [`Self::subst`], returning `None` if any `tk::PARAM` or `ck::PARAM` referenced by `t` maps to `UNSET`
    /// (or is out of bounds in `args`).
    pub fn subst_checked(&mut self, t: u32, args: &[u32]) -> Option<u32> {
        if t == UNSET || t == 0 {
            return None;
        }
        if t & CONST_TAG == 0 && self.ent(t)[3] & tf::HAS_PARAM == 0 {
            return Some(t);
        }
        let mut f = CheckedSubst { args, missing: false };
        let out = self.fold(t, &mut f);
        if f.missing { None } else { Some(out) }
    }

    pub fn subst_all(&mut self, elems: &[u32], args: &[u32]) -> Vec<u32> {
        elems.iter().map(|&e| self.subst(e, args)).collect()
    }
}

struct CheckedSubst<'a> {
    args: &'a [u32],
    missing: bool,
}

impl Folder for CheckedSubst<'_> {
    fn mask(&self) -> u32 {
        tf::HAS_PARAM
    }

    fn visit(&mut self, tcx: &mut Tcx, t: u32) -> Fold {
        if t & CONST_TAG != 0 {
            let l = tcx.list(t & !CONST_TAG);
            return match l[0] {
                ck::PARAM => match self.args.get(l[1] as usize).copied().unwrap_or(UNSET) {
                    UNSET => {
                        self.missing = true;
                        Fold::Keep
                    }
                    a if a & CONST_TAG != 0 => Fold::Replace(a),
                    _ => Fold::Replace(tcx.error_const()),
                },
                _ => Fold::Keep,
            };
        }
        let e = tcx.ent(t);
        if e[0] == tk::PARAM {
            return match self.args.get(e[1] as usize).copied().unwrap_or(UNSET) {
                UNSET => {
                    self.missing = true;
                    Fold::Keep
                }
                a => Fold::Replace(a),
            };
        }
        Fold::Keep
    }
}

struct Subst<'a> {
    args: &'a [u32],
}

impl Folder for Subst<'_> {
    fn mask(&self) -> u32 {
        tf::HAS_PARAM
    }

    fn visit(&mut self, tcx: &mut Tcx, t: u32) -> Fold {
        if t & CONST_TAG != 0 {
            let l = tcx.list(t & !CONST_TAG);
            return match l[0] {
                // A const parameter takes a const argument. Callers instantiate every parameter with a type
                // variable (consts are not inferred), and a type in a const position would later be read as a list
                // id (whatever list sits at that offset of this interner): it becomes the error const.
                ck::PARAM if (l[1] as usize) < self.args.len() => match self.args[l[1] as usize] {
                    UNSET => Fold::Keep,
                    a if a & CONST_TAG != 0 => Fold::Replace(a),
                    _ => Fold::Replace(tcx.error_const()),
                },
                _ => Fold::Keep,
            };
        }
        let e = tcx.ent(t);
        if e[0] == tk::PARAM {
            return match self.args.get(e[1] as usize) {
                Some(&a) if a != UNSET => Fold::Replace(a),
                _ => Fold::Keep,
            };
        }
        Fold::Keep
    }
}

/// Inline-small canonical variable mapping (`0..=4` inference vars on the stack with zero heap allocations,
/// spilling to `Vec<u32>` only when a goal mentions `> 4` distinct inference vars).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CanonVars {
    Inline([u32; 4], u8),
    Heap(Vec<u32>),
}

impl Default for CanonVars {
    #[inline]
    fn default() -> Self {
        Self::Inline([0; 4], 0)
    }
}

impl CanonVars {
    #[inline]
    pub fn new() -> Self {
        Self::Inline([0; 4], 0)
    }

    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline(buf, n) => &buf[..*n as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub fn intern(&mut self, v: u32) -> u32 {
        if let Some(k) = self.as_slice().iter().position(|&x| x == v) {
            return k as u32;
        }
        match self {
            Self::Inline(buf, n) => {
                let len = *n as usize;
                if len < 4 {
                    buf[len] = v;
                    *n = (len + 1) as u8;
                    len as u32
                } else {
                    let mut vec = Vec::with_capacity(8);
                    vec.extend_from_slice(buf);
                    vec.push(v);
                    *self = Self::Heap(vec);
                    4
                }
            }
            Self::Heap(vec) => {
                vec.push(v);
                (vec.len() - 1) as u32
            }
        }
    }

    #[inline]
    pub fn into_vec(self) -> Vec<u32> {
        match self {
            Self::Inline(_, 0) => Vec::new(),
            Self::Inline(buf, n) => buf[..n as usize].to_vec(),
            Self::Heap(v) => v,
        }
    }
}

impl std::ops::Deref for CanonVars {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

/// Renumbers inference variables by first occurrence; `vars` receives the original ids in canonical order.
pub struct Canon {
    pub vars: Vec<u32>,
}

impl Folder for Canon {
    fn mask(&self) -> u32 {
        tf::HAS_INFER
    }

    fn visit(&mut self, tcx: &mut Tcx, t: u32) -> Fold {
        if t & CONST_TAG != 0 {
            if let [ck::INFER, v, tag @ (1 | 2), ..] = *tcx.list(t & !CONST_TAG) {
                let rec = if tag == 1 { v | CONST_TAG } else { v };
                let k = match self.vars.iter().position(|&x| x == rec) {
                    Some(k) => k,
                    None => {
                        self.vars.push(rec);
                        self.vars.len() - 1
                    }
                };
                return Fold::Replace(CONST_TAG | tcx.intern_list(&[ck::INFER, k as u32, 2, 0]));
            }
            return Fold::Keep;
        }
        if let Some((v, class)) = tcx.as_infer(t) {
            let k = match self.vars.iter().position(|&x| x == v) {
                Some(k) => k,
                None => {
                    self.vars.push(v);
                    self.vars.len() - 1
                }
            };
            return Fold::Replace(tcx.infer(k as u32, class));
        }
        Fold::Keep
    }
}

struct SmallCanon {
    vars: CanonVars,
}

impl Folder for SmallCanon {
    fn mask(&self) -> u32 {
        tf::HAS_INFER
    }

    fn visit(&mut self, tcx: &mut Tcx, t: u32) -> Fold {
        if t & CONST_TAG != 0 {
            if let [ck::INFER, v, tag @ (1 | 2), ..] = *tcx.list(t & !CONST_TAG) {
                let rec = if tag == 1 { v | CONST_TAG } else { v };
                let k = self.vars.intern(rec);
                return Fold::Replace(CONST_TAG | tcx.intern_list(&[ck::INFER, k, 2, 0]));
            }
            return Fold::Keep;
        }
        if let Some((v, class)) = tcx.as_infer(t) {
            let k = self.vars.intern(v);
            return Fold::Replace(tcx.infer(k, class));
        }
        Fold::Keep
    }
}

/// Substitutes inference variables by their bindings (`UNSET` = unbound), following chains. `consts`: the table is
/// the body checker's, which binds its const variables too (a solver table binds types only; a const variable in a
/// goal is the checker's, while solver-local impl const-parameter variables carry tag `1` in word 2).
pub struct Resolve<'a> {
    pub vt: &'a [u32],
    pub consts: bool,
}

impl Folder for Resolve<'_> {
    fn mask(&self) -> u32 {
        tf::HAS_INFER
    }

    fn visit(&mut self, tcx: &mut Tcx, t: u32) -> Fold {
        let v = if t & CONST_TAG != 0 {
            match *tcx.list(t & !CONST_TAG) {
                [ck::INFER, v, tag, ..] if self.consts || tag == 1 => Some(v),
                [ck::INFER, v] if self.consts => Some(v),
                _ => None,
            }
        } else {
            tcx.as_infer(t).map(|x| x.0)
        };
        match v.and_then(|v| self.vt.get(v as usize)) {
            Some(&b) if b != UNSET => Fold::Again(b),
            _ => Fold::Keep,
        }
    }
}

/// Replaces whole nodes by id.
pub struct Replace<'a> {
    pub map: &'a FxMap<u32, u32>,
    pub mask: u32,
}

impl Folder for Replace<'_> {
    fn mask(&self) -> u32 {
        self.mask
    }

    fn visit(&mut self, _: &mut Tcx, t: u32) -> Fold {
        match self.map.get(&t) {
            Some(&r) => Fold::Replace(r),
            None => Fold::Keep,
        }
    }
}

impl Tcx {
    #[inline]
    fn canon_var(c: &mut SmallCanon, v: u32) -> u32 {
        c.vars.intern(v)
    }

    #[inline]
    fn canon_elem(&mut self, e: u32, c: &mut SmallCanon) -> u32 {
        if e == UNSET || e == 0 {
            return e;
        }
        if e & CONST_TAG == 0 {
            let ent = self.ent(e);
            if ent[3] & tf::HAS_INFER == 0 {
                return e;
            }
            match ent[0] {
                tk::INFER => {
                    let k = Self::canon_var(c, ent[1]);
                    return self.infer(k, ent[2]);
                }
                tk::REF | tk::REF_MUT | tk::SLICE | tk::PTR_CONST | tk::PTR_MUT => {
                    let inner = self.ent(ent[1]);
                    if inner[0] == tk::INFER {
                        let k = Self::canon_var(c, inner[1]);
                        let nv = self.infer(k, inner[2]);
                        return if nv == ent[1] { e } else { self.mk(ent[0], nv, 0) };
                    }
                }
                tk::TUPLE if ent[1] != 0 && ent[1] != UNSET => {
                    let l = self.list(ent[1]);
                    if l.len() <= 4 {
                        let n = l.len();
                        let mut orig = [0u32; 4];
                        orig[..n].copy_from_slice(l);
                        let mut fast = true;
                        for &x in &orig[..n] {
                            if self.arg_flags(x) & tf::HAS_INFER != 0
                                && !(x & CONST_TAG == 0 && self.ent(x)[0] == tk::INFER)
                            {
                                fast = false;
                                break;
                            }
                        }
                        if fast {
                            let mut out = [0u32; 4];
                            let mut changed = false;
                            for k in 0..n {
                                let x = orig[k];
                                if self.arg_flags(x) & tf::HAS_INFER == 0 {
                                    out[k] = x;
                                } else {
                                    let xe = self.ent(x);
                                    let nv = self.infer(Self::canon_var(c, xe[1]), xe[2]);
                                    out[k] = nv;
                                    changed |= nv != x;
                                }
                            }
                            return if changed { self.tuple(&out[..n]) } else { e };
                        }
                    }
                }
                tk::ADT
                | tk::ALIAS_PROJ
                | tk::ALIAS_OPAQUE
                | tk::ALIAS_INHERENT
                | tk::ALIAS_FREE
                | tk::FN_DEF
                | tk::CLOSURE
                    if ent[2] != 0 && ent[2] != UNSET =>
                {
                    let l = self.list(ent[2]);
                    if l.len() <= 4 {
                        let n = l.len();
                        let mut orig = [0u32; 4];
                        orig[..n].copy_from_slice(l);
                        let mut fast = true;
                        for &x in &orig[..n] {
                            if self.arg_flags(x) & tf::HAS_INFER != 0
                                && !(x & CONST_TAG == 0 && self.ent(x)[0] == tk::INFER)
                            {
                                fast = false;
                                break;
                            }
                        }
                        if fast {
                            let mut out = [0u32; 4];
                            let mut changed = false;
                            for k in 0..n {
                                let x = orig[k];
                                if self.arg_flags(x) & tf::HAS_INFER == 0 {
                                    out[k] = x;
                                } else {
                                    let xe = self.ent(x);
                                    let nv = self.infer(Self::canon_var(c, xe[1]), xe[2]);
                                    out[k] = nv;
                                    changed |= nv != x;
                                }
                            }
                            return if changed { self.mk_list_ty(ent[0], ent[1], &out[..n]) } else { e };
                        }
                    }
                }
                _ => {}
            }
        } else if self.const_flags(e & !CONST_TAG) & tf::HAS_INFER == 0 {
            return e;
        }
        self.fold(e, c)
    }

    /// Canonicalizes `elems` in place with inline stack storage for `0..=4` inference vars (zero heap allocations).
    #[inline]
    pub fn canonicalize_in_place_small(&mut self, elems: &mut [u32]) -> CanonVars {
        if elems.iter().all(|&e| self.arg_flags(e) & tf::HAS_INFER == 0) {
            return CanonVars::new();
        }
        let mut c = SmallCanon { vars: CanonVars::new() };
        for slot in elems.iter_mut() {
            *slot = self.canon_elem(*slot, &mut c);
        }
        c.vars
    }

    /// Canonicalizes `elems` in place (zero heap allocation for the canonical element slice), returning the original
    /// variable ids in canonical order (empty when no element mentions an inference variable).
    #[inline]
    pub fn canonicalize_in_place(&mut self, elems: &mut [u32]) -> Vec<u32> {
        self.canonicalize_in_place_small(elems).into_vec()
    }

    /// Canonical form of a list of arguments: (new list id, original variable ids in canonical order).
    pub fn canonicalize(&mut self, elems: &[u32]) -> (Vec<u32>, Vec<u32>) {
        if elems.iter().all(|&e| self.arg_flags(e) & tf::HAS_INFER == 0) {
            return (elems.to_vec(), Vec::new());
        }
        let mut c = SmallCanon { vars: CanonVars::new() };
        let out = elems.iter().map(|&e| self.canon_elem(e, &mut c)).collect();
        (out, c.vars.into_vec())
    }

    /// Zero-allocation canonical form of a single type/const with inline stack storage for `0..=4` inference vars.
    #[inline]
    pub fn canonicalize_one_small(&mut self, t: u32) -> (u32, CanonVars) {
        if t == UNSET || t == 0 {
            return (t, CanonVars::new());
        }
        let mut c = SmallCanon { vars: CanonVars::new() };
        let out = self.canon_elem(t, &mut c);
        (out, c.vars)
    }

    /// Zero-allocation canonical form of a single type/const when it contains no inference variables.
    #[inline]
    pub fn canonicalize_one(&mut self, t: u32) -> (u32, Vec<u32>) {
        let (out, vars) = self.canonicalize_one_small(t);
        (out, vars.into_vec())
    }

    /// Zero-allocation canonical form of an argument slice when no element contains inference variables.
    #[inline]
    pub fn canonicalize_cow<'a>(&mut self, elems: &'a [u32]) -> (std::borrow::Cow<'a, [u32]>, Vec<u32>) {
        if elems.iter().all(|&e| self.arg_flags(e) & tf::HAS_INFER == 0) {
            return (std::borrow::Cow::Borrowed(elems), Vec::new());
        }
        let mut c = SmallCanon { vars: CanonVars::new() };
        let out = elems.iter().map(|&e| self.canon_elem(e, &mut c)).collect();
        (std::borrow::Cow::Owned(out), c.vars.into_vec())
    }

    /// Maps canonical variable `k` back to `vars[k]` in `t`.
    #[inline]
    pub fn uncanon(&mut self, t: u32, vars: &[u32]) -> u32 {
        if vars.is_empty() || t == UNSET || t == 0 {
            return t;
        }
        if t & CONST_TAG == 0 {
            let e = self.ent(t);
            if e[3] & tf::HAS_INFER == 0 {
                return t;
            }
            match e[0] {
                tk::INFER => {
                    return if (e[1] as usize) < vars.len() { self.infer(vars[e[1] as usize], e[2]) } else { t };
                }
                tk::REF | tk::REF_MUT | tk::SLICE | tk::PTR_CONST | tk::PTR_MUT => {
                    let inner = self.ent(e[1]);
                    if inner[0] == tk::INFER {
                        let nv = if (inner[1] as usize) < vars.len() {
                            self.infer(vars[inner[1] as usize], inner[2])
                        } else {
                            e[1]
                        };
                        return if nv == e[1] { t } else { self.mk(e[0], nv, 0) };
                    }
                }
                tk::TUPLE if e[1] != 0 && e[1] != UNSET => {
                    let l = self.list(e[1]);
                    if l.len() <= 4 {
                        let n = l.len();
                        let mut orig = [0u32; 4];
                        orig[..n].copy_from_slice(l);
                        let mut fast = true;
                        let mut out = [0u32; 4];
                        let mut changed = false;
                        for k in 0..n {
                            let x = orig[k];
                            if self.arg_flags(x) & tf::HAS_INFER == 0 {
                                out[k] = x;
                            } else if x & CONST_TAG == 0 && self.ent(x)[0] == tk::INFER {
                                let xe = self.ent(x);
                                let nv = if (xe[1] as usize) < vars.len() {
                                    self.infer(vars[xe[1] as usize], xe[2])
                                } else {
                                    x
                                };
                                out[k] = nv;
                                changed |= nv != x;
                            } else {
                                fast = false;
                                break;
                            }
                        }
                        if fast {
                            return if changed { self.tuple(&out[..n]) } else { t };
                        }
                    }
                }
                tk::ADT
                | tk::ALIAS_PROJ
                | tk::ALIAS_OPAQUE
                | tk::ALIAS_INHERENT
                | tk::ALIAS_FREE
                | tk::FN_DEF
                | tk::CLOSURE
                    if e[2] != 0 && e[2] != UNSET =>
                {
                    let l = self.list(e[2]);
                    if l.len() <= 4 {
                        let n = l.len();
                        let mut orig = [0u32; 4];
                        orig[..n].copy_from_slice(l);
                        let mut fast = true;
                        let mut out = [0u32; 4];
                        let mut changed = false;
                        for k in 0..n {
                            let x = orig[k];
                            if self.arg_flags(x) & tf::HAS_INFER == 0 {
                                out[k] = x;
                            } else if x & CONST_TAG == 0 && self.ent(x)[0] == tk::INFER {
                                let xe = self.ent(x);
                                let nv = if (xe[1] as usize) < vars.len() {
                                    self.infer(vars[xe[1] as usize], xe[2])
                                } else {
                                    x
                                };
                                out[k] = nv;
                                changed |= nv != x;
                            } else {
                                fast = false;
                                break;
                            }
                        }
                        if fast {
                            return if changed { self.mk_list_ty(e[0], e[1], &out[..n]) } else { t };
                        }
                    }
                }
                _ => {}
            }
        } else if self.const_flags(t & !CONST_TAG) & tf::HAS_INFER == 0 {
            return t;
        }
        struct Un<'a>(&'a [u32]);
        impl Folder for Un<'_> {
            fn mask(&self) -> u32 {
                tf::HAS_INFER
            }

            fn visit(&mut self, tcx: &mut Tcx, t: u32) -> Fold {
                if t & CONST_TAG != 0 {
                    if let [ck::INFER, k, 2, ..] = *tcx.list(t & !CONST_TAG)
                        && (k as usize) < self.0.len()
                    {
                        let rec = self.0[k as usize];
                        let (v, tag) = if rec & CONST_TAG != 0 { (rec & !CONST_TAG, 1) } else { (rec, 2) };
                        return Fold::Replace(CONST_TAG | tcx.intern_list(&[ck::INFER, v, tag, 0]));
                    }
                    return Fold::Keep;
                }
                match tcx.as_infer(t) {
                    Some((k, class)) if (k as usize) < self.0.len() => {
                        Fold::Replace(tcx.infer(self.0[k as usize], class))
                    }
                    _ => Fold::Keep,
                }
            }
        }
        self.fold(t, &mut Un(vars))
    }

    pub fn resolve(&mut self, t: u32, vt: &[u32]) -> u32 {
        self.resolve_impl(t, vt, false)
    }

    /// `resolve` for the body checker: its const variables are bound in the same table.
    pub fn resolve_all(&mut self, t: u32, vt: &[u32]) -> u32 {
        self.resolve_impl(t, vt, true)
    }

    #[inline]
    fn resolve_impl(&mut self, t: u32, vt: &[u32], consts: bool) -> u32 {
        if self.arg_flags(t) & tf::HAS_INFER == 0 {
            return t;
        }
        if let Some(x) = self.chain_end(t, vt) {
            return x;
        }
        if t & CONST_TAG == 0 {
            let e = self.ent(t);
            match e[0] {
                tk::REF | tk::REF_MUT | tk::SLICE | tk::PTR_CONST | tk::PTR_MUT => {
                    if let Some(a) = self.chain_end(e[1], vt) {
                        return if a == e[1] { t } else { self.mk(e[0], a, 0) };
                    }
                }
                tk::TUPLE if e[1] != 0 && e[1] != UNSET => {
                    let l = self.list(e[1]);
                    if l.len() <= 4 {
                        let n = l.len();
                        let mut buf = [0u32; 4];
                        let mut fast = true;
                        let mut changed = false;
                        for (k, &x) in l.iter().enumerate() {
                            if self.arg_flags(x) & tf::HAS_INFER == 0 {
                                buf[k] = x;
                            } else if let Some(v) = self.chain_end(x, vt) {
                                buf[k] = v;
                                changed |= v != x;
                            } else {
                                fast = false;
                                break;
                            }
                        }
                        if fast {
                            return if changed {
                                let nl = self.intern_args_list(&buf[..n]);
                                self.mk(tk::TUPLE, nl, 0)
                            } else {
                                t
                            };
                        }
                    }
                }
                tk::ADT
                | tk::FN_DEF
                | tk::CLOSURE
                | tk::ALIAS_PROJ
                | tk::ALIAS_OPAQUE
                | tk::ALIAS_INHERENT
                | tk::ALIAS_FREE
                    if e[2] != 0 && e[2] != UNSET =>
                {
                    let l = self.list(e[2]);
                    if l.len() <= 4 {
                        let n = l.len();
                        let mut buf = [0u32; 4];
                        let mut fast = true;
                        let mut changed = false;
                        for (k, &x) in l.iter().enumerate() {
                            if self.arg_flags(x) & tf::HAS_INFER == 0 {
                                buf[k] = x;
                            } else if let Some(v) = self.chain_end(x, vt) {
                                buf[k] = v;
                                changed |= v != x;
                            } else {
                                fast = false;
                                break;
                            }
                        }
                        if fast {
                            return if changed { self.mk_list_ty(e[0], e[1], &buf[..n]) } else { t };
                        }
                    }
                }
                _ => {}
            }
        }
        self.fold(t, &mut Resolve { vt, consts })
    }

    /// The fold's answer for a type variable bound (through a chain of at most 64 links) to a type without variables,
    /// or to an unbound variable (which has no kids): no fold needed. `None` otherwise.
    fn chain_end(&self, t: u32, vt: &[u32]) -> Option<u32> {
        if t & CONST_TAG != 0 {
            return None;
        }
        let mut x = t;
        for _ in 0..64 {
            match self.as_infer(x).map(|(v, _)| vt.get(v as usize).copied().unwrap_or(UNSET)) {
                Some(b) if b != UNSET => x = b,
                Some(_) => return Some(x),
                None => break,
            }
        }
        (x != t && self.arg_flags(x) & tf::HAS_INFER == 0).then_some(x)
    }

    /// Whether `t` mentions a node satisfying `pred` (iterative walk; descends only where `mask` flags are set).
    pub fn any_node(&self, t: u32, mask: u32, pred: &dyn Fn(&Tcx, u32) -> bool) -> bool {
        self.visit_nodes(&[t], mask, |tcx, x| pred(tcx, x))
    }

    /// Visits every distinct type node reachable from `roots` whose flags intersect `mask` (skipping consts/0/`UNSET`),
    /// stopping early and returning `true` if `f` returns `true`. Reuses a thread-local stack and visited set
    /// (linear `Vec` for <= 24 nodes, spilling to `FxMap` only for large graphs).
    pub(crate) fn visit_nodes(&self, roots: &[u32], mask: u32, mut f: impl FnMut(&Tcx, u32) -> bool) -> bool {
        if !roots.iter().any(|&x| x != UNSET && x != 0 && x & CONST_TAG == 0 && self.ent(x)[3] & mask != 0) {
            return false;
        }
        #[derive(Default)]
        struct WalkScratch {
            stack: Vec<u32>,
            seen_v: Vec<u32>,
            seen_m: FxMap<u32, ()>,
        }
        impl WalkScratch {
            #[inline]
            fn mark(&mut self, x: u32) -> bool {
                if self.seen_m.is_empty() {
                    if self.seen_v.contains(&x) {
                        return false;
                    }
                    if self.seen_v.len() < MEMO_LINEAR {
                        self.seen_v.push(x);
                        return true;
                    }
                    self.seen_m.extend(self.seen_v.drain(..).map(|v| (v, ())));
                }
                self.seen_m.insert(x, ()).is_none()
            }
            #[inline]
            fn reset(&mut self) {
                self.stack.clear();
                self.seen_v.clear();
                if !self.seen_m.is_empty() {
                    if self.seen_m.capacity() > 4 * MEMO_LINEAR {
                        self.seen_m = FxMap::default();
                    } else {
                        self.seen_m.clear();
                    }
                }
            }
        }
        thread_local! {
            static WALK: std::cell::RefCell<WalkScratch> = std::cell::RefCell::default();
        }
        let mut run = |ws: &mut WalkScratch| {
            ws.stack.extend_from_slice(roots);
            while let Some(x) = ws.stack.pop() {
                if x == UNSET || x == 0 || x & CONST_TAG != 0 || self.ent(x)[3] & mask == 0 || !ws.mark(x) {
                    continue;
                }
                if f(self, x) {
                    return true;
                }
                self.kids(x, &mut ws.stack);
            }
            false
        };
        WALK.with(|w| match w.try_borrow_mut() {
            Ok(mut ws) => {
                ws.reset();
                run(&mut ws)
            }
            Err(_) => run(&mut WalkScratch::default()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interner::TyView;

    /// `[T; N]` with a type variable for `N` (how the solver instantiates impl parameters): the length becomes the
    /// error const instead of the variable's id read as a list id; a const argument is taken as is.
    #[test]
    fn const_params_take_const_args() {
        let mut t = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let p0 = t.mk(tk::PARAM, 0, 0);
        let n = t.intern_list(&[ck::PARAM, 1, 0, 0]);
        let arr = t.mk(tk::ARRAY, p0, n);
        let u = t.mk(tk::ADT, 7, 0);
        let var = t.infer(3, 0);
        let out = t.subst(arr, &[u, var]);
        let [k, a, b, _] = t.ent(out);
        assert_eq!((k, a), (tk::ARRAY, u));
        assert_eq!(t.list(b), &[ck::ERROR, 0, 0, 0]);
        assert_eq!(t.arg_flags(out), 0);
        let five = CONST_TAG | t.intern_list(&[ck::VALUE, u, 5, 0]);
        let out = t.subst(arr, &[u, five]);
        assert_eq!(t.ent(out)[2], five & !CONST_TAG);
        assert_eq!(t.subst(CONST_TAG | n, &[u, var]), t.error_const());
    }

    /// `resolve`'s shortcuts (a chain ending at a type without variables, or at an unbound variable) give the fold's
    /// answer, and a structural type still folds.
    #[test]
    fn resolve_shortcuts_agree_with_the_fold() {
        let mut t = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let u = t.mk(tk::ADT, 7, 0);
        let v: Vec<u32> = (0..4).map(|i| t.infer(i, 0)).collect();
        let r = t.mk(tk::REF, v[3], 0);
        let ru = t.mk(tk::REF, u, 0);
        let adt_v = t.adt(9, &[v[0], v[3], u]);
        let adt_want = t.adt(9, &[v[2], u, u]);
        let adt_same = t.adt(9, &[v[2], u]);
        let proj_v = t.alias(11, &[v[3], v[0]]);
        let proj_want = t.alias(11, &[u, v[2]]);
        let tup_l = t.intern_list(&[v[3], v[0]]);
        let tup_v = t.mk(tk::TUPLE, tup_l, 0);
        let tup_wl = t.intern_list(&[u, v[2]]);
        let tup_want = t.mk(tk::TUPLE, tup_wl, 0);
        // ?0 -> ?1 -> ?2 (unbound); ?3 -> u.
        let vt = [v[1], v[2], UNSET, u];
        for (x, want) in [
            (v[0], v[2]),
            (v[2], v[2]),
            (v[3], u),
            (r, ru),
            (adt_v, adt_want),
            (adt_same, adt_same),
            (proj_v, proj_want),
            (tup_v, tup_want),
        ] {
            assert_eq!(t.resolve(x, &vt), want);
            assert_eq!(t.resolve_all(x, &vt), want);
            assert_eq!(t.fold(x, &mut Resolve { vt: &vt, consts: false }), want);
            assert_eq!(t.fold(x, &mut Resolve { vt: &vt, consts: true }), want);
        }
    }

    #[test]
    fn subst_and_canon_fast_paths_match_full_fold() {
        let mut t = Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let u = t.mk(tk::ADT, 7, 0);
        let p0 = t.mk(tk::PARAM, 0, 0);
        let p1 = t.mk(tk::PARAM, 1, 0);
        let c_val = CONST_TAG | t.intern_list(&[ck::VALUE, u, 4, 0]);
        let c_param = CONST_TAG | t.intern_list(&[ck::PARAM, 1, 0, 0]);
        let ref_p0 = t.mk(tk::REF, p0, 0);
        let adt_p0_u = t.adt(10, &[p0, u, c_val]);
        let adt_with_cparam = t.adt(11, &[p0, c_param]);
        let proj_p0_p1 = t.alias(12, &[p0, p1]);
        let args = [u, c_val];
        for ty in [ref_p0, adt_p0_u, adt_with_cparam, proj_p0_p1] {
            let fast = t.subst(ty, &args);
            let full = t.fold(ty, &mut Subst { args: &args });
            assert_eq!(fast, full);
        }
        // Identity substitution returns the exact same type ID without re-interning.
        assert_eq!(t.subst(ref_p0, &[p0]), ref_p0);
        assert_eq!(t.subst(adt_p0_u, &[p0, p1]), adt_p0_u);

        let v5 = t.infer(5, 0);
        let v9 = t.infer(9, 1);
        let ref_v5 = t.mk(tk::REF, v5, 0);
        let elems = [u, v9, ref_v5, v5];
        let (c_fast, vars_fast) = t.canonicalize(&elems);
        let mut cf = Canon { vars: Vec::new() };
        let c_full: Vec<u32> = elems.iter().map(|&e| t.fold(e, &mut cf)).collect();
        assert_eq!((c_fast, vars_fast), (c_full, cf.vars));

        // Single-wrapper `canonicalize_one` and shallow `uncanon` roundtrip parity.
        let (c_one, vars_one) = t.canonicalize_one(ref_v5);
        assert_eq!(vars_one, vec![5]);
        assert_eq!(t.uncanon(c_one, &vars_one), ref_v5);

        let v0 = t.infer(0, 0);
        let v1 = t.infer(1, 1);
        let tup = t.tuple(&[v0, u, v1]);
        let adt = t.adt(13, &[v1, u, v0]);
        let proj = t.alias(14, &[v0, v1]);
        let map = [5u32, 9u32];
        assert_eq!(t.uncanon(tup, &map), t.tuple(&[v5, u, v9]));
        assert_eq!(t.uncanon(adt, &map), t.adt(13, &[v9, u, v5]));
        assert_eq!(t.uncanon(proj, &map), t.alias(14, &[v5, v9]));

        // Shallow `canon_elem` (`TUPLE`/`ADT`/`ALIAS_PROJ`) and `canonicalize_in_place` match full `fold`.
        let tup_hi = t.tuple(&[v9, u, v5]);
        let adt_hi = t.adt(13, &[v5, u, v9]);
        let proj_hi = t.alias(14, &[v9, v5]);
        let mut ip = [tup_hi, adt_hi, proj_hi, u];
        let vars_ip = t.canonicalize_in_place(&mut ip);
        let mut cf2 = Canon { vars: Vec::new() };
        let full2: Vec<u32> = [tup_hi, adt_hi, proj_hi, u].iter().map(|&e| t.fold(e, &mut cf2)).collect();
        assert_eq!((ip.as_slice(), vars_ip), (full2.as_slice(), cf2.vars));

        // `resolve_all` shallow fast paths agree with full `Resolve { consts: true }` including const infer args.
        let c_inf = CONST_TAG | t.intern_list(&[ck::INFER, 0, 0, 0]);
        let adt_c = t.adt(15, &[v0, c_inf]);
        let vt_c = [c_val];
        assert_eq!(t.resolve_all(adt_c, &vt_c), t.fold(adt_c, &mut Resolve { vt: &vt_c, consts: true }));

        // `CanonVars` stays inline on `<= 4` distinct inference vars and spills seamlessly to heap on `5+`.
        let mut ip_small = [tup_hi, adt_hi, proj_hi, u];
        let small_vars = t.canonicalize_in_place_small(&mut ip_small);
        assert!(matches!(small_vars, CanonVars::Inline(_, 2)));
        assert_eq!(&*small_vars, &[9u32, 5u32]);
        assert_eq!(ip_small, ip);

        let v10 = t.infer(10, 0);
        let v11 = t.infer(11, 0);
        let v12 = t.infer(12, 0);
        let v13 = t.infer(13, 0);
        let v14 = t.infer(14, 0);
        let mut ip_many = [v14, v12, v10, v11, v13, v12];
        let spill_vars = t.canonicalize_in_place_small(&mut ip_many);
        assert!(matches!(spill_vars, CanonVars::Heap(_)));
        assert_eq!(&*spill_vars, &[14u32, 12, 10, 11, 13]);
        assert_eq!(ip_many, [t.infer(0, 0), t.infer(1, 0), t.infer(2, 0), t.infer(3, 0), t.infer(4, 0), t.infer(1, 0)]);

        let (c_one_s, v_one_s) = t.canonicalize_one_small(ref_v5);
        assert!(matches!(v_one_s, CanonVars::Inline(_, 1)));
        assert_eq!(c_one_s, c_one);
        assert_eq!(&*v_one_s, &[5u32]);
    }
}
