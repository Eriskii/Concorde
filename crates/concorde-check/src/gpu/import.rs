//! Copies types and lists interned in one `Tcx` (a clone of a base) into another `Tcx` that shares the same base:
//! ids below the base sizes are kept, newer ones are rebuilt bottom-up (memoized) by `mk` / `intern_list`. The
//! parallel passes intern into thread-local clones and merge through this, in a fixed order (deterministic).

use concorde_ty::consts::{CONST_TAG, UNSET, ck, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::FxMap;

/// Longest chain of nested new types followed (a type deeper than this is kept as an error).
const FUEL: u32 = 1 << 12;

pub struct Import<'a> {
    src: &'a Tcx,
    n0: u32,
    p0: u32,
    tys: FxMap<u32, u32>,
    lists: FxMap<(u32, u8), u32>,
    pub depth_max: u32,
}

/// What an import made (`Import::into_memo`), for `imported_*` lookups once it is over: it borrows no source.
pub struct Memo {
    n0: u32,
    p0: u32,
    tys: FxMap<u32, u32>,
    lists: FxMap<(u32, u8), u32>,
}

impl Memo {
    /// `Import::imported_arg`.
    pub fn imported_arg(&self, e: u32) -> Option<u32> {
        if e == UNSET || e == 0 {
            Some(e)
        } else if e & CONST_TAG != 0 {
            let l = e & !CONST_TAG;
            if l < self.p0 { Some(e) } else { self.lists.get(&(l, 1)).map(|&x| CONST_TAG | x) }
        } else if e < self.n0 {
            Some(e)
        } else {
            self.tys.get(&e).copied()
        }
    }

    /// `Import::imported_args`.
    pub fn imported_args(&self, l: u32) -> Option<u32> {
        if l == 0 || l == UNSET || l < self.p0 { Some(l) } else { self.lists.get(&(l, 0)).copied() }
    }
}

impl<'a> Import<'a> {
    /// What the import made, for lookups without the source (`Memo`).
    pub fn into_memo(self) -> Memo {
        Memo { n0: self.n0, p0: self.p0, tys: self.tys, lists: self.lists }
    }

    /// `src` was cloned from a base with `n0` entries and `p0` pool words.
    pub fn new(src: &'a Tcx, n0: usize, p0: usize) -> Import<'a> {
        Import { src, n0: n0 as u32, p0: p0 as u32, tys: FxMap::default(), lists: FxMap::default(), depth_max: 0 }
    }

    /// A generic argument: a type, or `CONST_TAG | const list`.
    pub fn arg(&mut self, dst: &mut Tcx, e: u32, d: u32) -> u32 {
        if e == UNSET || e == 0 {
            e
        } else if e & CONST_TAG != 0 {
            CONST_TAG | self.konst(dst, e & !CONST_TAG, d)
        } else {
            self.ty(dst, e, d)
        }
    }

    pub fn ty(&mut self, dst: &mut Tcx, t: u32, d: u32) -> u32 {
        if t < self.n0 || t == UNSET {
            return t;
        }
        if let Some(&x) = self.tys.get(&t) {
            return x;
        }
        self.depth_max = self.depth_max.max(d);
        if d > FUEL {
            return concorde_ty::consts::ty::ERROR;
        }
        let [k, a, b, _] = self.src.ents[t as usize];
        let x = match k {
            tk::TUPLE => {
                let l = self.args(dst, a, d + 1);
                dst.mk(k, l, b)
            }
            tk::ARRAY => {
                let (e, c) = (self.ty(dst, a, d + 1), if b == 0 { 0 } else { self.konst(dst, b, d + 1) });
                dst.mk(k, e, c)
            }
            tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => {
                let e = self.ty(dst, a, d + 1);
                dst.mk(k, e, b)
            }
            tk::FN_DEF
            | tk::CLOSURE
            | tk::ADT
            | tk::ALIAS_PROJ
            | tk::ALIAS_OPAQUE
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE => {
                let l = self.args(dst, b, d + 1);
                dst.mk(k, a, l)
            }
            tk::FN_PTR => {
                let l = self.list_with(dst, a, 2, d + 1, |s, dst, i, e| if i == 0 { e } else { s.arg(dst, e, d + 1) });
                let bs = if b == 0 { 0 } else { self.list_with(dst, b, 6, d + 1, |_, _, _, e| e) };
                dst.mk(k, l, bs)
            }
            tk::DYN => {
                let l = self.dyn_list(dst, a, d + 1);
                let bs = if b == 0 { 0 } else { self.list_with(dst, b, 6, d + 1, |_, _, _, e| e) };
                dst.mk(k, l, bs)
            }
            _ => dst.mk(k, a, b),
        };
        self.tys.insert(t, x);
        x
    }

    /// What `arg` returned for `e` before, without importing anything (`None`: not imported yet).
    pub fn imported_arg(&self, e: u32) -> Option<u32> {
        if e == UNSET || e == 0 {
            Some(e)
        } else if e & CONST_TAG != 0 {
            let l = e & !CONST_TAG;
            if l < self.p0 { Some(e) } else { self.lists.get(&(l, 1)).map(|&x| CONST_TAG | x) }
        } else if e < self.n0 {
            Some(e)
        } else {
            self.tys.get(&e).copied()
        }
    }

    /// What `args` returned for `l` before, without importing anything (`None`: not imported yet).
    pub fn imported_args(&self, l: u32) -> Option<u32> {
        if l == 0 || l == UNSET || l < self.p0 { Some(l) } else { self.lists.get(&(l, 0)).copied() }
    }

    /// A list of generic arguments (0 / `UNSET` kept).
    pub fn args(&mut self, dst: &mut Tcx, l: u32, d: u32) -> u32 {
        if l == 0 || l == UNSET {
            return l;
        }
        self.list_with(dst, l, 0, d, |s, dst, _, e| s.arg(dst, e, d))
    }

    fn konst(&mut self, dst: &mut Tcx, l: u32, d: u32) -> u32 {
        self.list_with(dst, l, 1, d, |s, dst, i, e| {
            let kind = s.src.list(l).first().copied().unwrap_or(0);
            match (kind, i) {
                (ck::VALUE, 1) => s.ty(dst, e, d + 1),
                (ck::UNEVAL, 2) => s.args(dst, e, d + 1),
                _ => e,
            }
        })
    }

    /// `[principal, #autos, autos.., #args, args.., #binds, (item, term)..]`: args and terms are arguments.
    fn dyn_list(&mut self, dst: &mut Tcx, l: u32, d: u32) -> u32 {
        if l < self.p0 {
            return l;
        }
        let src = self.src.list(l).to_vec();
        let p = 2 + src[1] as usize;
        let nargs = src[p] as usize;
        let q = p + 1 + nargs;
        let mut out = src.clone();
        for i in 0..src.len() {
            let is_arg = (i > p && i <= p + nargs) || (i > q && (i - q).is_multiple_of(2));
            if is_arg {
                out[i] = self.arg(dst, src[i], d);
            }
        }
        dst.intern_list(&out)
    }

    /// Rebuilds list `l` (used as `tag`: 0 arguments, 1 const, 2 fn signature) with `f` applied to each element.
    fn list_with(
        &mut self,
        dst: &mut Tcx,
        l: u32,
        tag: u8,
        _d: u32,
        f: impl Fn(&mut Self, &mut Tcx, usize, u32) -> u32,
    ) -> u32 {
        if l < self.p0 {
            return l;
        }
        if let Some(&x) = self.lists.get(&(l, tag)) {
            return x;
        }
        let src = self.src.list(l).to_vec();
        let out: Vec<u32> = src.iter().enumerate().map(|(i, &e)| f(self, dst, i, e)).collect();
        let x = dst.intern_list(&out);
        self.lists.insert((l, tag), x);
        x
    }
}
