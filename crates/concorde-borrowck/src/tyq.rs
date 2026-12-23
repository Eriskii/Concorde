//! Type questions the borrow checker asks, read off a snapshot of the check's interner (no interning, no solver):
//! whether a type can hold a region (a value of it can carry loans), whether it is `Copy`, what a builtin deref
//! reaches.

use concorde_ty::consts::{CONST_TAG, UNSET, tk};
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::goal::Clause;
use concorde_ty::solve_cpu::tcx::FxMap;

/// Zero-copy shared snapshot of the interner's two tables (`ents` and `pool`), indexed by type ids of typed bodies.
/// Backed by a frozen `Tcx::clone()` whose `base_ents` and `base_pool` are contiguous `Arc` slices with empty `own_*`.
pub struct Snapshot(concorde_ty::solve_cpu::Tcx);

impl Snapshot {
    /// Zero-copy snapshot of `tcx` via `Tcx::clone()` (shares frozen `Arc` base tables in O(1), copying 0 bytes when
    /// frozen and caching the frozen `Arc` on `tcx` for downstream lowering shards).
    pub fn from_tcx(tcx: &concorde_ty::solve_cpu::Tcx) -> Snapshot {
        let cloned = tcx.clone();
        debug_assert!(cloned.view().own_ents.is_empty() && cloned.view().own_pool.is_empty());
        Snapshot(cloned)
    }

    #[inline]
    pub fn ents(&self) -> &[[u32; 4]] {
        self.0.view().base_ents
    }

    #[inline]
    pub fn pool(&self) -> &[u32] {
        self.0.view().base_pool
    }
}

/// What a type question needs: the interner's tables, the solver world (defs, impls, envs), the ADTs with lifetime
/// parameters, the `Copy` impls by self type.
pub struct Tys<'a> {
    pub ents: &'a [[u32; 4]],
    pub pool: &'a [u32],
    pub w: &'a World,
    /// ADT (or trait) def -> its lifetime parameters (only those with some).
    pub lifetimes: &'a FxMap<u32, u8>,
    pub boxed: u32,
    pub copy_trait: u32,
    /// ADT def -> the `Copy` impls whose self type names it (index into `World::impls`).
    pub copy_impls: &'a FxMap<u32, Vec<u32>>,
    /// ADTs with a `Drop` impl of their own and lifetime parameters: dropping one uses its regions (`drop_uses`).
    pub drop_adts: &'a FxMap<u32, ()>,
}

/// Iterates every impl of lang-item trait `lk` whose `self_ty` is an `ADT`, calling `f(adt_def, impl_idx)`.
fn for_trait_adt_impls(w: &World, ents: &[[u32; 4]], lk: u32, mut f: impl FnMut(u32, u32)) {
    let tr = w.lang_def[lk as usize - 1];
    if tr == 0 || tr == u32::MAX {
        return;
    }
    let mut visit = |idx: u32, self_ty: u32| {
        if let Some(&e) = ents.get(self_ty as usize)
            && e[0] == tk::ADT
        {
            f(e[1], idx);
        }
    };
    if let Some(&seg) = w.tseg.get(tr as usize)
        && seg[0] < seg[2]
        && (seg[2] as usize) <= w.tent.len()
    {
        for entry in &w.tent[seg[0] as usize..seg[2] as usize] {
            let idx = entry[2];
            visit(idx, w.impls[idx as usize].self_ty);
        }
    } else {
        for (i, r) in w.impls.iter().enumerate() {
            if r.trait_def == tr {
                visit(i as u32, r.self_ty);
            }
        }
    }
}

/// The ADTs with lifetime parameters that have a `Drop` impl: dropping a value of one uses what it borrows (rustc's
/// drop-liveness; std's containers mark their `Drop` `#[may_dangle]` and have no lifetime parameters of their own).
pub fn drop_adts(w: &World, ents: &[[u32; 4]], lifetimes: &FxMap<u32, u8>) -> FxMap<u32, ()> {
    let mut m: FxMap<u32, ()> = FxMap::default();
    for_trait_adt_impls(w, ents, concorde_ty::solve_cpu::consts::lk::DROP, |adt, _| {
        if lifetimes.contains_key(&adt) {
            m.insert(adt, ());
        }
    });
    m
}

/// All ADTs with a `Drop` impl (excluding `boxed` = `Box<T, A>`, whose contents may be moved out): moving a projection
/// out of a value of one of these is `E0509`, and values of these types are not implicitly rvalue-promoted.
pub fn all_drop_adts(w: &World, ents: &[[u32; 4]], boxed: u32) -> FxMap<u32, ()> {
    let mut m: FxMap<u32, ()> = FxMap::default();
    for_trait_adt_impls(w, ents, concorde_ty::solve_cpu::consts::lk::DROP, |adt, _| {
        if adt != boxed {
            m.insert(adt, ());
        }
    });
    m
}

/// The `Copy` impls of `w` by the ADT their self type names.
pub fn copy_impls(w: &World, ents: &[[u32; 4]]) -> FxMap<u32, Vec<u32>> {
    let mut m: FxMap<u32, Vec<u32>> = FxMap::default();
    for_trait_adt_impls(w, ents, concorde_ty::solve_cpu::consts::lk::COPY, |adt, idx| {
        m.entry(adt).or_default().push(idx);
    });
    m
}

/// Answers of `Tys::copy`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Copyness {
    Yes,
    No,
}

impl Tys<'_> {
    #[inline]
    pub fn ok(&self, t: u32) -> bool {
        t != 0 && t != UNSET && t & CONST_TAG == 0 && (t as usize) < self.ents.len()
    }
    #[inline]
    pub fn kind(&self, t: u32) -> u32 {
        if self.ok(t) { self.ents[t as usize][0] } else { 0 }
    }
    #[inline]
    pub fn ent(&self, t: u32) -> [u32; 4] {
        if self.ok(t) { self.ents[t as usize] } else { [0; 4] }
    }
    #[inline]
    pub fn list(&self, id: u32) -> &[u32] {
        if id == 0 || id as usize > self.pool.len() {
            return &[];
        }
        let len = self.pool[id as usize - 1] as usize;
        self.pool.get(id as usize..id as usize + len).unwrap_or(&[])
    }

    /// The length of array type `t`, when it is a known value.
    pub fn array_len(&self, t: u32) -> Option<u64> {
        let e = self.ent(t);
        if e[0] != tk::ARRAY {
            return None;
        }
        let c = self.list(e[2] & !CONST_TAG);
        (c.len() == 4 && c[0] == concorde_ty::consts::ck::VALUE).then(|| c[2] as u64 | (c[3] as u64) << 32)
    }

    /// What a builtin deref of `t` reaches: a reference's or raw pointer's pointee, a box's contents.
    pub fn pointee(&self, t: u32) -> Option<u32> {
        let e = self.ent(t);
        match e[0] {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => Some(e[1]),
            tk::ADT if e[1] == self.boxed => self.list(e[2]).first().copied(),
            _ => None,
        }
    }

    /// Whether a value of `t` can hold a region a local loan may flow into: references, ADTs with lifetime
    /// parameters, and whatever holds those. Type parameters, projections left unnormalized and trait objects do not
    /// count (their regions are the signature's, or a loan could not reach them without an error rustc reports
    /// elsewhere): the checker misses errors there rather than report false ones.
    pub fn carries(&self, t: u32, memo: &mut FxMap<u32, bool>) -> bool {
        self.carries_d(t, memo, 0)
    }

    fn carries_d(&self, t: u32, memo: &mut FxMap<u32, bool>, depth: u32) -> bool {
        if !self.ok(t) || depth > 64 {
            return false;
        }
        let e = self.ents[t as usize];
        match e[0] {
            tk::REF | tk::REF_MUT => true,
            tk::TUPLE | tk::ADT | tk::ARRAY | tk::SLICE | tk::CLOSURE | tk::ALIAS_OPAQUE => {
                if let Some(&c) = memo.get(&t) {
                    return c;
                }
                memo.insert(t, false);
                let c = match e[0] {
                    tk::TUPLE => self.list(e[1]).iter().any(|&x| self.carries_d(x, memo, depth + 1)),
                    tk::ARRAY | tk::SLICE => self.carries_d(e[1], memo, depth + 1),
                    tk::ADT => {
                        self.lifetimes.contains_key(&e[1])
                            || self.list(e[2]).iter().any(|&x| self.carries_d(x, memo, depth + 1))
                    }
                    // A closure: its upvar tuple (the last argument).
                    tk::CLOSURE => self.list(e[2]).last().is_some_and(|&u| self.carries_d(u, memo, depth + 1)),
                    // An opaque type holds what its defining fn captured: flows from the call decide.
                    _ => true,
                };
                memo.insert(t, c);
                c
            }
            _ => false,
        }
    }

    /// Whether `t` is `Copy` in the param env of `def` (`env`: the env's clauses). Decided structurally and from the
    /// `Copy` impls (a derive's `T: Copy` bounds on the type's arguments); whatever is not decided that way (aliases,
    /// unusual impls) counts as `Copy`, so a move is missed rather than reported falsely.
    pub fn copy(&self, t: u32, env: &[Clause], memo: &mut FxMap<u32, Copyness>) -> Copyness {
        self.copy_d(t, env, memo, 0)
    }

    fn copy_d(&self, t: u32, env: &[Clause], memo: &mut FxMap<u32, Copyness>, depth: u32) -> Copyness {
        use Copyness::*;
        if !self.ok(t) || depth > 32 {
            return Yes;
        }
        let e = self.ents[t as usize];
        match e[0] {
            k if crate::build::is_prim_copy_kind(k) => Yes,
            tk::REF_MUT | tk::STR | tk::SLICE | tk::DYN | tk::FOREIGN => No,
            tk::TUPLE | tk::ARRAY | tk::CLOSURE | tk::ADT | tk::PARAM => {
                if let Some(&c) = memo.get(&t) {
                    return c;
                }
                memo.insert(t, Yes);
                let c = if self.env_has_copy(t, env) {
                    Yes
                } else {
                    match e[0] {
                        tk::TUPLE => self.all_copy(self.list(e[1]), env, memo, depth),
                        tk::ARRAY => self.copy_d(e[1], env, memo, depth + 1),
                        tk::CLOSURE => {
                            // A coroutine (its kind argument is a marker, not an integer kind) is never `Copy` here.
                            match self.list(e[2]).last() {
                                Some(&u) => self.copy_d(u, env, memo, depth + 1),
                                None => Yes,
                            }
                        }
                        tk::PARAM => No,
                        _ => self.adt_copy(e[1], e[2], env, memo, depth),
                    }
                };
                memo.insert(t, c);
                c
            }
            _ => Yes,
        }
    }

    fn all_copy(&self, l: &[u32], env: &[Clause], memo: &mut FxMap<u32, Copyness>, depth: u32) -> Copyness {
        for &x in l {
            if x & CONST_TAG == 0 && self.copy_d(x, env, memo, depth + 1) == Copyness::No {
                return Copyness::No;
            }
        }
        Copyness::Yes
    }

    /// Whether `env` explicitly grants `t: Copy` (covers both `T: Copy` params and compound where-clauses like
    /// `where UInt<Ui, Bi>: Copy`; envs are elaborated so supertraits of `Copy` list `Copy` too).
    #[inline]
    pub(crate) fn env_has_copy(&self, t: u32, env: &[Clause]) -> bool {
        env.iter().any(|c| {
            matches!(*c, Clause::Trait { trait_def, args } if trait_def == self.copy_trait && self.list(args).first() == Some(&t))
        })
    }

    fn adt_copy(&self, def: u32, args: u32, env: &[Clause], memo: &mut FxMap<u32, Copyness>, depth: u32) -> Copyness {
        let Some(impls) = self.copy_impls.get(&def) else { return Copyness::No };
        let args = self.list(args);
        for &i in impls {
            let r = &self.w.impls[i as usize];
            let self_args = self.list(self.ents[r.self_ty as usize][2]);
            if self_args.len() != args.len() {
                continue;
            }
            if self_args.is_empty() && self.w.pred_count[r.def as usize] == 0 {
                return Copyness::Yes;
            }
            // Impl parameter index -> the self type's argument position it stands at (inline for <= 16 params).
            let mut at_inline = [(0u32, 0usize); 16];
            let mut n_at = 0usize;
            let mut fits = true;
            for (j, &a) in self_args.iter().enumerate() {
                if !fits {
                    break;
                }
                if a & CONST_TAG != 0 {
                    continue;
                }
                match self.ents.get(a as usize).map(|x| x[0]) {
                    Some(tk::PARAM) => {
                        let p = self.ents[a as usize][1];
                        if let Some(slot) = at_inline[..n_at].iter_mut().find(|x| x.0 == p) {
                            slot.1 = j;
                        } else if n_at < at_inline.len() {
                            at_inline[n_at] = (p, j);
                            n_at += 1;
                        }
                    }
                    // A concrete argument must be the type's own (`impl Copy for Foo<u8>`).
                    Some(_) => fits = args[j] == a,
                    None => {}
                }
            }
            if !fits {
                continue;
            }
            // The impl's `P: Copy` bounds on its parameters must hold for the arguments there.
            let (first, n) = (self.w.pred_first[r.def as usize] as usize, self.w.pred_count[r.def as usize] as usize);
            let mut holds = true;
            for p in self.w.preds.get(first..first + n).unwrap_or(&[]) {
                if p.kind != concorde_ty::consts::pk::TRAIT || p.b != self.copy_trait || p.neg {
                    continue;
                }
                let Some(&subj) = self.list(p.a).first() else { continue };
                let se = self.ent(subj);
                if se[0] != tk::PARAM {
                    continue;
                }
                let pos = at_inline[..n_at].iter().find(|x| x.0 == se[1]).map(|x| x.1).or_else(|| {
                    (self_args.len() > at_inline.len()).then(|| {
                        self_args.iter().rposition(|&a| {
                            a & CONST_TAG == 0
                                && self.ents.get(a as usize).is_some_and(|x| x[0] == tk::PARAM && x[1] == se[1])
                        })
                    })?
                });
                if let Some(j) = pos
                    && let Some(&a) = args.get(j)
                    && a & CONST_TAG == 0
                    && self.copy_d(a, env, memo, depth + 1) == Copyness::No
                {
                    holds = false;
                    break;
                }
            }
            if holds {
                return Copyness::Yes;
            }
        }
        Copyness::No
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_from_tcx_matches_and_shares_arc() {
        let mut tcx = concorde_ty::solve_cpu::Tcx::from_view(
            concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 },
            1,
        );
        let t_u32 = tcx.mk(tk::UINT, 32, 0);
        let t_ref = tcx.mk(tk::REF, t_u32, 0);
        let list = tcx.intern_list(&[t_u32, t_ref]);
        let _tup = tcx.mk(tk::TUPLE, list, 0);
        tcx.freeze();

        let snap = Snapshot::from_tcx(&tcx);
        assert_eq!(snap.ents().len(), tcx.n_ents());
        assert_eq!(snap.pool().len(), tcx.pool_len());
        assert_eq!(snap.ents()[t_ref as usize], tcx.ent(t_ref));
        assert_eq!(snap.ents().as_ptr(), tcx.view().base_ents.as_ptr(), "must share Arc base without copying");
        assert_eq!(snap.pool().as_ptr(), tcx.view().base_pool.as_ptr(), "must share Arc pool without copying");
    }

    #[test]
    fn copy_honors_compound_where_clause_bounds() {
        let mut tcx = concorde_ty::solve_cpu::Tcx::from_view(
            concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 },
            1,
        );
        let p_ui = tcx.mk(tk::PARAM, 0, 0);
        let p_bi = tcx.mk(tk::PARAM, 1, 0);
        let adt_args = tcx.intern_list(&[p_ui, p_bi]);
        let uint_ty = tcx.mk(tk::ADT, 7, adt_args);
        let tup_ty = tcx.mk(tk::TUPLE, adt_args, 0);
        let arr_len = tcx.error_const();
        let arr_ty = tcx.mk(tk::ARRAY, p_ui, arr_len & !CONST_TAG);
        let copy_uint_args = tcx.intern_list(&[uint_ty]);
        let copy_tup_args = tcx.intern_list(&[tup_ty]);
        let copy_arr_args = tcx.intern_list(&[arr_ty]);
        tcx.freeze();
        let snap = Snapshot::from_tcx(&tcx);
        let w = World::default();
        let empty_u8: FxMap<u32, u8> = FxMap::default();
        let empty_impls: FxMap<u32, Vec<u32>> = FxMap::default();
        let empty_drop: FxMap<u32, ()> = FxMap::default();
        let copy_trait = 42;
        let tys = Tys {
            ents: snap.ents(),
            pool: snap.pool(),
            w: &w,
            lifetimes: &empty_u8,
            boxed: UNSET,
            copy_trait,
            copy_impls: &empty_impls,
            drop_adts: &empty_drop,
        };

        // Without where-clauses, unconstrained `UInt<Ui, Bi>`, `(Ui, Bi)`, and `[Ui; 4]` are non-Copy.
        assert_eq!(tys.copy(uint_ty, &[], &mut FxMap::default()), Copyness::No);
        assert_eq!(tys.copy(tup_ty, &[], &mut FxMap::default()), Copyness::No);
        assert_eq!(tys.copy(arr_ty, &[], &mut FxMap::default()), Copyness::No);

        // With `where UInt<Ui, Bi>: Copy` (typenum `GetBit`/`PrivateDivIf` pattern) and compound bounds in env:
        let env = [
            Clause::Trait { trait_def: copy_trait, args: copy_uint_args },
            Clause::Trait { trait_def: copy_trait, args: copy_tup_args },
            Clause::Trait { trait_def: copy_trait, args: copy_arr_args },
        ];
        assert_eq!(tys.copy(uint_ty, &env, &mut FxMap::default()), Copyness::Yes);
        assert_eq!(tys.copy(tup_ty, &env, &mut FxMap::default()), Copyness::Yes);
        assert_eq!(tys.copy(arr_ty, &env, &mut FxMap::default()), Copyness::Yes);
        // Unrelated unconstrained param `Ui` remains non-Copy.
        assert_eq!(tys.copy(p_ui, &env, &mut FxMap::default()), Copyness::No);
    }
}
