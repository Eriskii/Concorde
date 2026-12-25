//! Read-only view of the interner's type table and structural child accessors for parallel unification.

use concorde_ty::consts::{CONST_TAG, UNSET, tk};

/// The interner's entries `[kind, a, b, flags]` and list pool (a list id points just past its length word).
#[derive(Clone, Copy)]
pub struct Tys<'a> {
    pub ents: &'a [[u32; 4]],
    pub pool: &'a [u32],
}

impl Tys<'_> {
    #[inline]
    pub fn ent(&self, t: u32) -> [u32; 4] {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 { [0; 4] } else { self.ents[t as usize] }
    }
    #[inline]
    pub fn kind(&self, t: u32) -> u32 {
        self.ent(t)[0]
    }
    #[inline]
    pub fn flags(&self, t: u32) -> u32 {
        self.ent(t)[3]
    }
    /// Whether a variable of class `class` (1 integer, 2 float, else any) may be bound to `t`.
    pub fn class_ok(&self, class: u32, t: u32) -> bool {
        match class {
            1 => matches!(self.kind(t), tk::INT | tk::UINT | tk::INFER | tk::ERROR),
            2 => matches!(self.kind(t), tk::FLOAT | tk::INFER | tk::ERROR),
            _ => true,
        }
    }
    #[inline]
    pub fn list(&self, id: u32) -> &[u32] {
        let len = self.pool[id as usize - 1] as usize;
        &self.pool[id as usize..id as usize + len]
    }
    #[inline]
    pub fn list_len(&self, id: u32) -> u32 {
        self.pool[id as usize - 1]
    }
    #[inline]
    pub fn elem(&self, id: u32, i: u32) -> u32 {
        self.pool[(id + i) as usize]
    }
}

/// Number of children of `t` (`Tcx::kids`).
#[inline]
pub fn nkids(tys: &Tys, t: u32) -> u32 {
    let [k, a, b, _] = tys.ents[t as usize];
    match k {
        tk::TUPLE => tys.list_len(a),
        tk::ARRAY => 2,
        tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => 1,
        tk::FN_DEF
        | tk::CLOSURE
        | tk::ADT
        | tk::ALIAS_PROJ
        | tk::ALIAS_OPAQUE
        | tk::ALIAS_INHERENT
        | tk::ALIAS_FREE => {
            if b != 0 && b != UNSET {
                tys.list_len(b)
            } else {
                0
            }
        }
        tk::FN_PTR => tys.list_len(a).saturating_sub(1),
        tk::DYN => {
            let (nargs, _, nb, _) = dyn_layout(tys, a);
            nargs + nb
        }
        _ => 0,
    }
}

/// `(number of args, first arg index, number of bindings, first binding index)` of a `DYN` list.
#[inline]
fn dyn_layout(tys: &Tys, l: u32) -> (u32, u32, u32, u32) {
    let na = tys.elem(l, 1);
    let p = 2 + na;
    let nargs = tys.elem(l, p);
    let q = p + 1 + nargs;
    (nargs, p + 1, tys.elem(l, q), q + 1)
}

/// Child `j` of `t` (`Tcx::kids`).
#[inline]
pub fn kid(tys: &Tys, t: u32, j: u32) -> u32 {
    let [k, a, b, _] = tys.ents[t as usize];
    match k {
        tk::TUPLE => tys.elem(a, j),
        tk::ARRAY => {
            if j == 0 {
                a
            } else {
                CONST_TAG | b
            }
        }
        tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => a,
        tk::FN_PTR => tys.elem(a, 1 + j),
        tk::DYN => {
            let (nargs, args, _, binds) = dyn_layout(tys, a);
            if j < nargs { tys.elem(a, args + j) } else { tys.elem(a, binds + 2 * (j - nargs) + 1) }
        }
        _ => tys.elem(b, j),
    }
}
