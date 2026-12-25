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
    /// Flat direct-indexed map for new type IDs `t >= n0` (`tys[(t - n0) as usize]`, `UNSET` if not imported yet).
    tys: Vec<u32>,
    /// Flat direct-indexed map for `tag == 0` generic argument lists `l >= p0` (`args[(l - p0) as usize]`, `UNSET`
    /// if not imported yet), handling ~98% of all list lookups with zero hash probes.
    args: Vec<u32>,
    /// Sparse map for non-`args` lists (`tag != 0`: consts, fn-ptr signatures, dyn trait lists).
    lists: FxMap<(u32, u8), u32>,
    pub depth_max: u32,
}

/// What an import made (`Import::into_memo`), for `imported_*` lookups once it is over: it borrows no source.
pub struct Memo {
    n0: u32,
    p0: u32,
    tys: Vec<u32>,
    args: Vec<u32>,
    lists: FxMap<(u32, u8), u32>,
}

impl Memo {
    /// True when the memo carries no remapped types or lists (every clause ID is already `< n0` / `< p0`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tys.is_empty() && self.args.is_empty() && self.lists.is_empty()
    }

    /// `Import::imported_arg`.
    #[inline]
    pub fn imported_arg(&self, e: u32) -> Option<u32> {
        if e == UNSET || e == 0 {
            Some(e)
        } else if e & CONST_TAG != 0 {
            let l = e & !CONST_TAG;
            if l < self.p0 { Some(e) } else { self.lists.get(&(l, 1)).map(|&x| CONST_TAG | x) }
        } else if e < self.n0 {
            Some(e)
        } else {
            self.tys.get((e - self.n0) as usize).copied().filter(|&x| x != UNSET)
        }
    }

    /// `Import::imported_args`.
    #[inline]
    pub fn imported_args(&self, l: u32) -> Option<u32> {
        if l == 0 || l == UNSET || l < self.p0 {
            Some(l)
        } else {
            self.args.get((l - self.p0) as usize).copied().filter(|&x| x != UNSET)
        }
    }
}

impl<'a> Import<'a> {
    /// What the import made, for lookups without the source (`Memo`).
    pub fn into_memo(self) -> Memo {
        Memo { n0: self.n0, p0: self.p0, tys: self.tys, args: self.args, lists: self.lists }
    }

    /// `src` was cloned from a base with `n0` entries and `p0` pool words.
    pub fn new(src: &'a Tcx, n0: usize, p0: usize) -> Import<'a> {
        let extra_ty = src.n_ents().saturating_sub(n0);
        let extra_pool = src.pool_len().saturating_sub(p0);
        Import {
            src,
            n0: n0 as u32,
            p0: p0 as u32,
            tys: vec![UNSET; extra_ty],
            args: vec![UNSET; extra_pool],
            lists: FxMap::default(),
            depth_max: 0,
        }
    }

    /// A generic argument: a type, or `CONST_TAG | const list`.
    #[inline]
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
        let idx = (t - self.n0) as usize;
        if let Some(&x) = self.tys.get(idx)
            && x != UNSET
        {
            return x;
        }
        self.depth_max = self.depth_max.max(d);
        if d > FUEL {
            return concorde_ty::consts::ty::ERROR;
        }
        let [k, a, b, _] = self.src.ent(t);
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
        if idx >= self.tys.len() {
            self.tys.resize(idx + 1, UNSET);
        }
        self.tys[idx] = x;
        x
    }

    /// A list of generic arguments (0 / `UNSET` kept).
    #[inline]
    pub fn args(&mut self, dst: &mut Tcx, l: u32, d: u32) -> u32 {
        if l == 0 || l == UNSET {
            return l;
        }
        self.list_with(dst, l, 0, d, |s, dst, _, e| s.arg(dst, e, d))
    }

    fn konst(&mut self, dst: &mut Tcx, l: u32, d: u32) -> u32 {
        let kind = self.src.list(l).first().copied().unwrap_or(0);
        self.list_with(dst, l, 1, d, |s, dst, i, e| match (kind, i) {
            (ck::VALUE, 1) => s.ty(dst, e, d + 1),
            (ck::UNEVAL, 2) => s.args(dst, e, d + 1),
            _ => e,
        })
    }

    /// `[principal, #autos, autos.., #args, args.., #binds, (item, term)..]`: args and terms are arguments.
    fn dyn_list(&mut self, dst: &mut Tcx, l: u32, d: u32) -> u32 {
        if l < self.p0 {
            return l;
        }
        if let Some(&x) = self.lists.get(&(l, 3)) {
            return x;
        }
        let src = self.src.list(l);
        let n = src.len();
        let x = if n <= 16 {
            let mut buf = [0u32; 16];
            buf[..n].copy_from_slice(src);
            let p = 2 + buf[1] as usize;
            let nargs = buf[p] as usize;
            let q = p + 1 + nargs;
            for (i, slot) in buf[..n].iter_mut().enumerate() {
                if (i > p && i <= p + nargs) || (i > q && (i - q).is_multiple_of(2)) {
                    *slot = self.arg(dst, *slot, d);
                }
            }
            dst.intern_list(&buf[..n])
        } else {
            let mut out = src.to_vec();
            let p = 2 + out[1] as usize;
            let nargs = out[p] as usize;
            let q = p + 1 + nargs;
            for (i, slot) in out.iter_mut().enumerate() {
                if (i > p && i <= p + nargs) || (i > q && (i - q).is_multiple_of(2)) {
                    *slot = self.arg(dst, *slot, d);
                }
            }
            dst.intern_list(&out)
        };
        self.lists.insert((l, 3), x);
        x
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
        if tag == 0 {
            let idx = (l - self.p0) as usize;
            if let Some(&x) = self.args.get(idx)
                && x != UNSET
            {
                return x;
            }
        } else if let Some(&x) = self.lists.get(&(l, tag)) {
            return x;
        }
        let src = self.src.list(l);
        let n = src.len();
        let x = if n <= 8 {
            let mut buf = [0u32; 8];
            for (i, (slot, &e)) in buf[..n].iter_mut().zip(src).enumerate() {
                *slot = f(self, dst, i, e);
            }
            dst.intern_list(&buf[..n])
        } else {
            let mut out = Vec::with_capacity(n);
            for (i, &e) in src.iter().enumerate() {
                out.push(f(self, dst, i, e));
            }
            dst.intern_list(&out)
        };
        if tag == 0 {
            let idx = (l - self.p0) as usize;
            if idx >= self.args.len() {
                self.args.resize(idx + 1, UNSET);
            }
            self.args[idx] = x;
        } else {
            self.lists.insert((l, tag), x);
        }
        x
    }
}
