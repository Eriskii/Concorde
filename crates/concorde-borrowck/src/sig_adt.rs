//! ADT field bucket analysis, associated-type precision queries, receiver-ref helpers, and per-worker `Sigs` cache.

use crate::cache::{SharedCache, SmallU32};
use crate::sig::{
    A_ANY, A_NAMED, A_PARAM, A_SELF, A_STATIC, Arena, Scope, Sig, W, adt_leading_lt_split, gather_generics, is_elided,
    is_named, is_param, is_ty, params_only_in_assoc, reaches,
};
use concorde_syntax::ast as k;
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::Arc;

/// Directional outlives spill bit: constructing an enum variant whose field lifetime must outlive a lifetime
/// in the opposite bucket (`'a: 'b` on `First(&'a T)` or `'b: 'a` on `Second(&'b T)`) flows into BOTH buckets
/// at construction, while pattern-matching the variant strips this bit to read only the declared field slot.
pub(crate) const BOUND_SPILL: u8 = 32;

/// True if `adt` is a plain struct (`2..=8` fields, `>= 2` lifetime params, 0 type params, no outlives bounds)
/// whose region-carrying fields each use pairwise disjoint sets of `adt`'s declared lifetime parameters
/// (e.g. `Parser<'f, 'i, 't> { fmt: &'f [u8], inp: &'i [u8], tm: &'t mut Tm }`).
pub fn struct_disjoint_lt_fields(ar: Arena<'_>, w: &World, fields: &[u32], adt: u32) -> bool {
    if w.kind(adt) != concorde_resolve::consts::dk::STRUCT || !(2..=8).contains(&fields.len()) {
        return false;
    }
    let node = w.defs.get(adt as usize).map_or(u32::MAX, |d| d.node);
    if ar.kind(node) != k::STRUCT {
        return false;
    }
    let mut lts = SmallU32::default();
    for c in ar.kids(node).filter(|&c| ar.kind(c) == k::GENERICS) {
        for g in ar.kids(c).filter(|&g| ar.kind(g) == k::LIFETIME_PARAM) {
            lts.push(ar.payload(g));
        }
    }
    if lts.len() < 2 {
        return false;
    }
    let mut sc = Scope::default();
    gather_generics(ar, node, &mut sc);
    if !sc.params.is_empty() || !sc.outlives.is_empty() {
        return false;
    }
    let mut wk = W::new(ar, &sc, 0, 4096);
    let mut used_lts: Vec<u64> = Vec::with_capacity(lts.len());
    let mut atoms: Vec<u64> = Vec::new();
    for &fd in fields {
        let fnode = w.defs.get(fd as usize).map_or(u32::MAX, |d| d.node);
        let Some(fty) = ar.kids(fnode).filter(|&c| is_ty(ar.kind(c))).last() else {
            return false;
        };
        atoms.clear();
        wk.atoms(ar.strip_parens(fty), &mut atoms);
        let mut field_lts: Vec<u64> = Vec::new();
        for &a in &atoms {
            if a == A_STATIC {
                continue;
            }
            if !is_named(a) || !lts.as_slice().contains(&((a & 0xFFFF_FFFF) as u32)) {
                return false;
            }
            if !field_lts.contains(&a) {
                if used_lts.contains(&a) {
                    return false;
                }
                field_lts.push(a);
            }
        }
        used_lts.extend(field_lts);
    }
    !used_lts.is_empty()
}

/// Per-field region bucket mask for a multi-region struct or enum variant `S<'a, Rest...>`:
/// - bit 0 (`1`): field mentions the leading borrow group (`'a`, plus any type param that only co-occurs with `'a`)
/// - bit 1 (`2`): field mentions the remaining group (`'tcx` / other lifetimes & type params)
/// - bit 2 (`4`): field is `&'a [mut] T` (or `adt_top_aligned`) whose inner part does not mention `'a`
/// - bit 3 (`8`): field is `&'a [mut] (dyn Fn*(...) + 'a)`
/// - bit 4 (`16`): field is `&'inner T<'top>` (swapped outer/inner buckets)
/// - bit 5 (`32`, [`BOUND_SPILL`]): enum variant construction must also satisfy an outlives bound into the other bucket
pub fn struct_field_buckets(ar: Arena<'_>, w: &World, fields: &[u32], adt: u32) -> Option<Vec<u8>> {
    if fields.is_empty() {
        return None;
    }
    let owner = if w.kind(adt) == concorde_resolve::consts::dk::VARIANT { w.parent(adt) } else { adt };
    let node = w.defs.get(owner as usize).map_or(u32::MAX, |d| d.node);
    if !matches!(ar.kind(node), k::STRUCT | k::ENUM) {
        return None;
    }
    let mut lts = SmallU32::default();
    for c in ar.kids(node).filter(|&c| ar.kind(c) == k::GENERICS) {
        for g in ar.kids(c).filter(|&g| ar.kind(g) == k::LIFETIME_PARAM) {
            lts.push(ar.payload(g));
        }
    }
    let mut sc = Scope::default();
    gather_generics(ar, node, &mut sc);
    if lts.is_empty() {
        // Plain 0-lifetime, `>= 2`-type-param struct (e.g. `winnow::Stateful<I, S> { input: I, state: S }`):
        // split `param[0]` (`TOP`, mask 1) from `param[1..]` (`INNER`, mask 2) only when every field is cleanly
        // disjoint and there are no outlives bounds tying the type parameters together.
        if ar.kind(node) != k::STRUCT || sc.params.len() < 2 || !sc.outlives.is_empty() {
            return None;
        }
        let top_param = A_PARAM | sc.params[0] as u64;
        let mut wk = W::new(ar, &sc, 0, 4096);
        let mut out = Vec::with_capacity(fields.len());
        let (mut any_top, mut any_inner) = (false, false);
        let mut atoms = vec![];
        for &fd in fields {
            let fnode = w.defs.get(fd as usize).map_or(u32::MAX, |d| d.node);
            let fty = ar.strip_parens(ar.kids(fnode).filter(|&c| is_ty(ar.kind(c))).last()?);
            atoms.clear();
            wk.atoms(fty, &mut atoms);
            let has_top = atoms.contains(&top_param);
            let has_inner =
                atoms.iter().any(|&a| a != top_param && a != A_STATIC && (is_param(a) || is_named(a) || a == A_SELF));
            if has_top && has_inner {
                return None;
            }
            any_top |= has_top;
            any_inner |= has_inner;
            out.push((has_top as u8) | ((has_inner as u8) << 1));
        }
        return (any_top && any_inner).then_some(out);
    }
    if lts.len() < 2 && sc.params.is_empty() {
        return None;
    }
    let top_lt = A_NAMED | lts[0] as u64;
    let mut wk = W::new(ar, &sc, 0, 4096);
    let mut field_tys = Vec::with_capacity(fields.len());
    let mut field_atoms: Vec<Vec<u64>> = Vec::with_capacity(fields.len());
    for &fd in fields {
        let fnode = w.defs.get(fd as usize).map_or(u32::MAX, |d| d.node);
        let fty = ar.strip_parens(ar.kids(fnode).filter(|&c| is_ty(ar.kind(c))).last()?);
        let mut atoms = vec![];
        wk.atoms(fty, &mut atoms);
        field_tys.push(fty);
        field_atoms.push(atoms);
    }
    let mut top_atoms = vec![top_lt];
    // For a single variant of a multi-lifetime enum, `fields` only covers that variant, so field co-occurrence
    // cannot assign type parameters to `top_atoms`, and `'a: 'b` must stay directional (never merging `'b` into `'a`).
    let split_enum = owner != adt && lts.len() >= 2;
    if lts.len() >= 2 && !split_enum {
        for &p in &sc.params {
            let pa = A_PARAM | p as u64;
            let (mut seen, mut only_with_top) = (false, true);
            for atoms in &field_atoms {
                if atoms.contains(&pa) {
                    seen = true;
                    if !atoms.iter().any(|&a| a == top_lt || reaches(&sc, top_lt, a)) {
                        only_with_top = false;
                        break;
                    }
                }
            }
            if seen && only_with_top {
                top_atoms.push(pa);
            }
        }
    }
    let is_top = |a: u64| top_atoms.iter().any(|&t| a == t || (!split_enum && reaches(&sc, t, a)));
    let is_inner = |a: u64| !is_top(a) && a != A_STATIC && (is_named(a) || is_param(a) || a == A_SELF);
    let top_outlives_inner = split_enum && sc.outlives.iter().any(|&(a, b)| a == top_lt && b != top_lt);
    let mut out = Vec::with_capacity(fields.len());
    let mut scratch = vec![];
    for (fty, atoms) in field_tys.into_iter().zip(field_atoms) {
        let has_top = atoms.iter().any(|&a| is_top(a));
        let has_inner = atoms.iter().any(|&a| is_inner(a));
        let (mut outer_ref_top, mut dyn_fn_top, mut outer_ref_inner) = (false, false, false);
        if has_top && has_inner && ar.is_plain_ref(fty) {
            let (lt, x) = ar.ref_parts(fty);
            if lt.is_some_and(|l| ar.payload(l) == lts[0]) {
                if let Some(x) = x {
                    let sx = ar.strip_parens(x);
                    if ar.kind(sx) == k::TY_DYN
                        && ar.kids(sx).any(|b| ar.kind(b) == k::LIFETIME_BOUND && ar.payload(b) == lts[0])
                        && ar.kids(sx).any(|b| {
                            ar.kind(b) == k::TRAIT_BOUND
                                && ar.kids(b).any(|s| ar.kind(s) == k::PATH_SEG && ar.flags(s) & k::F_PAREN_ARGS != 0)
                        })
                    {
                        dyn_fn_top = true;
                    } else {
                        scratch.clear();
                        wk.atoms(x, &mut scratch);
                        outer_ref_top = !scratch.iter().any(|&a| is_top(a));
                    }
                }
            } else if let Some(l) = lt
                && ar.payload(l) != ar.sym_static
                && let Some(x) = x
                && !is_top(wk.lifetime(Some(l)))
            {
                scratch.clear();
                wk.atoms(x, &mut scratch);
                outer_ref_inner = !scratch.iter().any(|&a| is_inner(a));
            }
        } else if has_top && has_inner && adt_top_aligned(&mut wk, fty, &is_top, 0) {
            outer_ref_top = true;
        }
        // Directional outlives at construction: a longer lifetime (`'a: 'b` or `'b: 'a`) spills into both buckets so
        // constructing the longer-lived variant with a short local is rejected when the shorter variant escapes, while
        // constructing the shorter-lived variant never contaminates the longer-lived bucket.
        let spill = (has_top && top_outlives_inner)
            || (split_enum && has_inner && atoms.iter().any(|&a| is_inner(a) && reaches(&sc, a, top_lt)));
        out.push(
            (has_top as u8)
                | ((has_inner as u8) << 1)
                | ((outer_ref_top as u8) << 2)
                | ((dyn_fn_top as u8) << 3)
                | ((outer_ref_inner as u8) << 4)
                | (u8::from(spill) * BOUND_SPILL),
        );
    }
    Some(out)
}

fn adt_top_aligned(wk: &mut W<'_, '_>, fty: u32, is_top: &dyn Fn(u64) -> bool, depth: u32) -> bool {
    if depth > 4 {
        return false;
    }
    let Some(seg) = wk.ar.last_plain_seg(fty) else { return false };
    let (lts, tys) = wk.ar.seg_lts_tys(seg);
    if lts.is_empty() || !is_top(wk.lifetime(Some(lts[0]))) || lts[1..].iter().any(|&lt| is_top(wk.lifetime(Some(lt)))) {
        return false;
    }
    let mut atoms = vec![];
    for &ty in tys.as_slice() {
        atoms.clear();
        wk.atoms(ty, &mut atoms);
        if atoms.iter().any(|&a| is_top(a)) && !adt_top_aligned(wk, ty, is_top, depth + 1) {
            return false;
        }
    }
    true
}

/// How `impl<...> Trait<...> for SelfTy { type Assoc = Rhs; }` propagates regions from `SelfTy` into `Assoc`.
#[derive(Clone, Copy, Debug)]
pub enum AssocForward {
    /// Conservative fallback: cannot prove `Assoc` drops `SelfTy`'s regions.
    Opaque,
    /// `SelfTy` is `&'x [mut] P` dropping `'x` (neither in trait args nor `Rhs`), and `P` only appears as `P::Assoc`.
    RefForward,
    /// `SelfTy` is `Adt<'x..., P0, ...>` dropping all `'x...`, with `proj_mask` params only in `Pi::Assoc` and
    /// `bare_mask` params appearing directly in `Rhs`.
    AdtForward { proj_mask: u32, bare_mask: u32 },
}

/// Checks whether every occurrence of `sym` in AST type `t` is projected through `sym::<assoc_sym>` (or
/// `<sym as Trait>::<assoc_sym>` where the trait's last segment matches `trait_sym`).
fn param_only_in_same_assoc(ar: Arena<'_>, t: u32, sym: u32, assoc_sym: u32, trait_sym: u32, depth: u32) -> bool {
    if depth > 16 {
        return false;
    }
    let t = ar.strip_parens(t);
    match ar.kind(t) {
        k::TY_PATH => {
            if ar.flags(t) & k::F_QSELF != 0 {
                let mut kids = ar.kids(t);
                let Some(qself) = kids.next() else { return false };
                let segs: Vec<u32> = kids.filter(|&c| ar.kind(c) == k::PATH_SEG).collect();
                let qself_is_sym = ar.single_seg_sym(qself, false) == Some(sym);
                if qself_is_sym {
                    let Some(&last) = segs.last() else { return false };
                    let trait_ok = segs
                        .len()
                        .checked_sub(2)
                        .and_then(|i| segs.get(i))
                        .is_some_and(|&ts| ar.payload(ts) == trait_sym);
                    if !trait_ok || ar.payload(last) != assoc_sym || ar.seg_has_args(last) {
                        return false;
                    }
                } else if !param_only_in_same_assoc(ar, qself, sym, assoc_sym, trait_sym, depth + 1) {
                    return false;
                }
                for seg in segs {
                    let (_, tys) = ar.seg_lts_tys(seg);
                    if !tys.as_slice().iter().all(|&a| param_only_in_same_assoc(ar, a, sym, assoc_sym, trait_sym, depth + 1)) {
                        return false;
                    }
                }
                true
            } else {
                let mut segs = ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG);
                let Some(s0) = segs.next() else { return true };
                let s1 = segs.next();
                if ar.payload(s0) == sym {
                    let Some(s1) = s1 else { return false };
                    if segs.next().is_some()
                        || ar.seg_has_args(s0)
                        || ar.seg_has_args(s1)
                        || ar.flags(s1) & k::F_PAREN_ARGS != 0
                        || ar.payload(s1) != assoc_sym
                    {
                        return false;
                    }
                    return true;
                }
                for seg in std::iter::once(s0).chain(s1).chain(segs) {
                    let (_, tys) = ar.seg_lts_tys(seg);
                    if !tys.as_slice().iter().all(|&a| param_only_in_same_assoc(ar, a, sym, assoc_sym, trait_sym, depth + 1)) {
                        return false;
                    }
                }
                true
            }
        }
        k::TY_TUPLE | k::TY_SLICE | k::TY_ARRAY | k::TY_REF | k::TY_PTR | k::TY_FN | k::TY_PAREN => ar
            .kids(t)
            .filter(|&c| is_ty(ar.kind(c)))
            .all(|c| param_only_in_same_assoc(ar, c, sym, assoc_sym, trait_sym, depth + 1)),
        k::TY_NEVER => true,
        _ => false,
    }
}

/// Summarizes how `impl<...> Trait<...> for SelfTy { type <assoc_sym> = Rhs; }` forwards regions of `SelfTy`.
pub fn assoc_impl_forward_step(
    ar: Arena<'_>,
    impl_node: u32,
    assoc_node: u32,
    assoc_sym: u32,
    trait_sym: u32,
) -> AssocForward {
    if ar.kind(impl_node) != k::IMPL || ar.flags(impl_node) & k::F_TRAIT == 0 || ar.kind(assoc_node) != k::TYPE_ALIAS {
        return AssocForward::Opaque;
    }
    let mut ty_kids = ar.kids(impl_node).filter(|&c| is_ty(ar.kind(c)));
    let (Some(trait_ty), Some(raw_st)) = (ty_kids.next(), ty_kids.next()) else { return AssocForward::Opaque };
    let Some(rhs) = ar.kids(assoc_node).filter(|&c| is_ty(ar.kind(c))).last() else { return AssocForward::Opaque };
    let st = ar.strip_parens(raw_st);
    let mut sc = Scope::default();
    gather_generics(ar, impl_node, &mut sc);
    let mut wk = W::new(ar, &sc, 0, 2048);
    let mut trait_atoms = vec![];
    wk.atoms(trait_ty, &mut trait_atoms);
    let mut rhs_atoms = vec![];
    wk.atoms(rhs, &mut rhs_atoms);
    let lt_leaks = |lt_atom: u64, extra: &[u64]| -> bool {
        if !(is_named(lt_atom) || is_elided(lt_atom)) {
            return true;
        }
        let hit = |atoms: &[u64]| {
            if is_elided(lt_atom) {
                atoms.iter().any(|&a| is_elided(a))
            } else {
                atoms.iter().any(|&a| a == lt_atom || reaches(&sc, lt_atom, a))
            }
        };
        hit(&trait_atoms) || hit(&rhs_atoms) || hit(extra)
    };
    if ar.is_plain_ref(st) {
        let (lt, inner) = ar.ref_parts(st);
        let Some(ix) = inner else { return AssocForward::Opaque };
        let Some(p_sym) = ar.single_seg_sym(ix, false) else { return AssocForward::Opaque };
        if !sc.params.contains(&p_sym) {
            return AssocForward::Opaque;
        }
        let mut inner_atoms = vec![];
        wk.atoms(ix, &mut inner_atoms);
        let top_lt = wk.lifetime(lt);
        if lt_leaks(top_lt, &inner_atoms) {
            return AssocForward::Opaque;
        }
        let pa = A_PARAM | p_sym as u64;
        if !rhs_atoms.contains(&pa) || param_only_in_same_assoc(ar, rhs, p_sym, assoc_sym, trait_sym, 0) {
            return AssocForward::RefForward;
        }
        return AssocForward::Opaque;
    }
    let Some(seg) = ar.last_plain_seg(st) else { return AssocForward::Opaque };
    let (lts, tys) = ar.seg_lts_tys(seg);
    if tys.len() > 32 {
        return AssocForward::Opaque;
    }
    if lts.is_empty()
        && (trait_atoms.iter().any(|&a| is_elided(a)) || rhs_atoms.iter().any(|&a| is_elided(a)))
    {
        return AssocForward::Opaque;
    }
    for &l in lts.as_slice() {
        let la = wk.lifetime(Some(l));
        if la != A_STATIC && lt_leaks(la, &[]) {
            return AssocForward::Opaque;
        }
    }
    let (mut proj_mask, mut bare_mask) = (0u32, 0u32);
    for (k, &t) in tys.as_slice().iter().enumerate() {
        let Some(p_sym) = ar.single_seg_sym(t, false) else { return AssocForward::Opaque };
        if !sc.params.contains(&p_sym) {
            return AssocForward::Opaque;
        }
        let pa = A_PARAM | p_sym as u64;
        // If `trait_ty` mentions `p_sym` (e.g. `impl<V> Tr<V> for Adt<V>`), be conservative.
        if trait_atoms.contains(&pa) {
            return AssocForward::Opaque;
        }
        if !rhs_atoms.contains(&pa) {
            continue;
        }
        if param_only_in_same_assoc(ar, rhs, p_sym, assoc_sym, trait_sym, 0) {
            proj_mask |= 1u32 << k;
        } else {
            bare_mask |= 1u32 << k;
        }
    }
    AssocForward::AdtForward { proj_mask, bare_mask }
}

/// Whether `impl<'a, ...> Trait<...> for Adt<'a, Rest...>` drops its leading lifetime `'a` (`lts[0]`):
/// `'a` is not `'static`, does not appear in (or outlive anything in) `Trait<...>`'s args, any other arg of `Adt`,
/// or any RHS of `assoc_nodes`.
pub fn adt_impl_drops_leading_lt(ar: Arena<'_>, impl_node: u32, assoc_nodes: &[u32]) -> bool {
    if ar.kind(impl_node) != k::IMPL || ar.flags(impl_node) & k::F_TRAIT == 0 {
        return false;
    }
    let mut ty_kids = ar.kids(impl_node).filter(|&c| is_ty(ar.kind(c)));
    let (Some(trait_ty), Some(raw_st)) = (ty_kids.next(), ty_kids.next()) else {
        return false;
    };
    let st = ar.strip_parens(raw_st);
    let Some(seg) = ar.last_plain_seg(st) else {
        return false;
    };
    let (lts, tys) = ar.seg_lts_tys(seg);
    if lts.is_empty() || (lts.len() < 2 && tys.is_empty()) {
        return false;
    }
    let mut sc = Scope::default();
    gather_generics(ar, impl_node, &mut sc);
    let mut wk = W::new(ar, &sc, 0, 2048);
    let top_lt = wk.lifetime(Some(lts[0]));
    if !(is_named(top_lt) || is_elided(top_lt)) {
        return false;
    }
    let mentions = |atoms: &[u64]| {
        if is_elided(top_lt) {
            atoms.iter().any(|&a| is_elided(a))
        } else {
            atoms.iter().any(|&a| a == top_lt || reaches(&sc, top_lt, a))
        }
    };
    let mut atoms = vec![];
    wk.atoms(trait_ty, &mut atoms);
    if mentions(&atoms) {
        return false;
    }
    atoms.clear();
    for &l in &lts.as_slice()[1..] {
        atoms.push(wk.lifetime(Some(l)));
    }
    for &t in tys.as_slice() {
        wk.atoms(t, &mut atoms);
    }
    if mentions(&atoms) {
        return false;
    }
    for &an in assoc_nodes {
        if ar.kind(an) != k::TYPE_ALIAS {
            return false;
        }
        let Some(rhs) = ar.kids(an).filter(|&c| is_ty(ar.kind(c))).last() else {
            return false;
        };
        atoms.clear();
        wk.atoms(rhs, &mut atoms);
        if mentions(&atoms) {
            return false;
        }
    }
    true
}

/// Whether `fn_node` (or its enclosing `parent_node` trait/impl) places any lifetime outlives bound (`P: 'a` or
/// `P: 'static`) on type parameter `param_sym` (`SYM_SELF` for `Self`).
pub fn fn_param_has_outlives_bound(ar: Arena<'_>, fn_node: u32, parent_node: u32, param_sym: u32) -> bool {
    let mut sc = Scope::default();
    if parent_node != u32::MAX && matches!(ar.kind(parent_node), k::IMPL | k::TRAIT) {
        gather_generics(ar, parent_node, &mut sc);
    }
    if fn_node != u32::MAX && ar.kind(fn_node) == k::FN {
        gather_generics(ar, fn_node, &mut sc);
    }
    let atom = if param_sym == ar.sym_self { A_SELF } else { A_PARAM | param_sym as u64 };
    sc.outlives.iter().any(|&(a, _)| a == atom)
}

fn ast_ty_has_opaque(ar: Arena<'_>, t: u32, depth: u32) -> bool {
    if depth > 16 {
        return true;
    }
    let t = ar.strip_parens(t);
    match ar.kind(t) {
        k::TY_IMPL | k::TY_DYN | k::TY_INFER => true,
        k::TY_PATH => {
            if ar.flags(t) & k::F_QSELF != 0 {
                return true;
            }
            ar.kids(t)
                .filter(|&c| ar.kind(c) == k::PATH_SEG)
                .any(|seg| ar.seg_lts_tys(seg).1.as_slice().iter().any(|&a| ast_ty_has_opaque(ar, a, depth + 1)))
        }
        k::TY_TUPLE | k::TY_SLICE | k::TY_ARRAY | k::TY_REF | k::TY_PTR | k::TY_FN | k::TY_PAREN => {
            ar.kids(t).filter(|&c| is_ty(ar.kind(c))).any(|c| ast_ty_has_opaque(ar, c, depth + 1))
        }
        _ => false,
    }
}

/// Resolves a `TYPE_ALIAS` `ta_node` whose RHS is `Adt<Arg0, Arg1, ...>` (matching `adt_sym`) and substitutes
/// the call-site `(call_lts, call_tys)` into `(top_atoms, inner_atoms)` in the caller's `wk` scope.
fn expand_type_alias_adt_split(
    ar: Arena<'_>,
    ta_node: u32,
    adt_sym: u32,
    call_lts: &[u32],
    call_tys: &[u32],
    wk: &mut W<'_, '_>,
) -> Option<(Vec<u64>, Vec<u64>)> {
    if ar.kind(ta_node) != k::TYPE_ALIAS {
        return None;
    }
    let mut ta_lts = SmallU32::default();
    let mut ta_tys = SmallU32::default();
    for c in ar.kids(ta_node).filter(|&c| ar.kind(c) == k::GENERICS) {
        for g in ar.kids(c) {
            match ar.kind(g) {
                k::LIFETIME_PARAM => ta_lts.push(ar.payload(g)),
                k::TYPE_PARAM => ta_tys.push(ar.payload(g)),
                _ => {}
            }
        }
    }
    let mut ta_sc = Scope::default();
    gather_generics(ar, ta_node, &mut ta_sc);
    if !ta_sc.outlives.is_empty() {
        return None;
    }
    let rhs = ar.strip_parens(ar.kids(ta_node).filter(|&c| is_ty(ar.kind(c))).last()?);
    let rhs_seg = ar.last_plain_seg(rhs)?;
    if ar.payload(rhs_seg) != adt_sym {
        return None;
    }
    let (rhs_lts, rhs_tys) = ar.seg_lts_tys(rhs_seg);
    if !rhs_lts.is_empty() || rhs_tys.len() < 2 {
        return None;
    }
    let mut ta_wk = W::new(ar, &ta_sc, 1 << 20, 4096);
    let mut raw_top = vec![];
    ta_wk.atoms(rhs_tys[0], &mut raw_top);
    let mut raw_inner = vec![];
    for &t in &rhs_tys.as_slice()[1..] {
        ta_wk.atoms(t, &mut raw_inner);
    }
    let mut subst = |raw: &[u64]| -> Option<Vec<u64>> {
        let mut out = Vec::with_capacity(raw.len());
        for &a in raw {
            if a == A_STATIC {
                out.push(A_STATIC);
            } else if is_named(a) {
                let sym = (a & 0xFFFF_FFFF) as u32;
                let idx = ta_lts.as_slice().iter().position(|&l| l == sym)?;
                let cl = *call_lts.get(idx)?;
                out.push(wk.lifetime(Some(cl)));
            } else if is_param(a) {
                let sym = (a & 0xFFFF_FFFF) as u32;
                let idx = ta_tys.as_slice().iter().position(|&p| p == sym)?;
                let ct = *call_tys.get(idx)?;
                wk.atoms(ct, &mut out);
            } else {
                return None;
            }
        }
        Some(out)
    };
    Some((subst(&raw_top)?, subst(&raw_inner)?))
}

/// For a `&[mut] Adt<T0, T1, ...>` argument `arg_idx` of fn `d` (either written directly or through a `TYPE_ALIAS`
/// such as `type InputStream<'a, 'l> = Stateful<LocatingSlice<&'a str>, &'l State<'l>>`), checks whether `d`'s
/// return type and remaining parameters only observe `TOP` (`T0`, returns `Some(1)` -> `BorrowRead::TopOnly`) or
/// only observe `INNER` (`T1..`, returns `Some(2)` -> `BorrowRead::InnerOnly`), never leaking the outer `&[mut]`
/// reference lifetime.
pub fn type_param_adt_ref_arg_split(
    cx: &crate::Cx<'_>,
    shared: &SharedCache,
    d: u32,
    arg_idx: usize,
    adt: u32,
) -> Option<u8> {
    let ar = cx.ar;
    let w = cx.w;
    let fn_node = w.defs.get(d as usize).map_or(u32::MAX, |x| x.node);
    if ar.kind(fn_node) != k::FN {
        return None;
    }
    let mut sc = Scope::default();
    let parent = w.parent(d);
    let pnode = if parent != concorde_check::ast::NONE {
        w.defs.get(parent as usize).map_or(u32::MAX, |x| x.node)
    } else {
        u32::MAX
    };
    match ar.kind(pnode) {
        k::IMPL => {
            gather_generics(ar, pnode, &mut sc);
            let skip = usize::from(ar.flags(pnode) & k::F_TRAIT != 0);
            if let Some(st) = ar.kids(pnode).filter(|&c| is_ty(ar.kind(c))).nth(skip) {
                let st = ar.strip_parens(st);
                let mut wk = W::new(ar, &sc, 1 << 20, 4096);
                let mut v = vec![];
                wk.atoms(st, &mut v);
                for a in &mut v {
                    if is_elided(*a) {
                        *a = A_NAMED | (1 << 31) | (*a & 0xFFFF_FFFF);
                    }
                }
                sc.self_atoms = v;
            }
        }
        k::TRAIT => {
            gather_generics(ar, pnode, &mut sc);
            sc.self_atoms = vec![A_SELF];
        }
        _ => {}
    }
    gather_generics(ar, fn_node, &mut sc);
    let params = ar.kids(fn_node).find(|&c| ar.kind(c) == k::PARAMS)?;
    let param_nodes: Vec<u32> = ar.kids(params).filter(|&c| matches!(ar.kind(c), k::PARAM | k::SELF_PARAM)).collect();
    let target_param = *param_nodes.get(arg_idx)?;
    if ar.kind(target_param) != k::PARAM {
        return None;
    }
    let param_ty = ar.strip_parens(ar.kids(target_param).filter(|&c| is_ty(ar.kind(c))).last()?);
    if !ar.is_plain_ref(param_ty) {
        return None;
    }
    let (ref_lt, raw_pointee) = ar.ref_parts(param_ty);
    let pointee = ar.strip_parens(raw_pointee?);
    let seg = ar.last_plain_seg(pointee)?;
    let seg_sym = ar.payload(seg);
    let (call_lts, call_tys) = ar.seg_lts_tys(seg);
    let adt_sym = w.defs.get(adt as usize)?.name;

    let mut wk = W::new(ar, &sc, 1 << 20, 4096);
    let ref_lt_atom = wk.lifetime(ref_lt);

    let ret = if ar.flags(fn_node) & k::F_HAS_RET != 0 {
        let mut seen_params = false;
        ar.kids(fn_node).find(|&c| {
            if ar.kind(c) == k::PARAMS {
                seen_params = true;
                false
            } else {
                seen_params && is_ty(ar.kind(c))
            }
        })?
    } else {
        return None;
    };
    if ast_ty_has_opaque(ar, ret, 0) {
        return None;
    }
    let mut ret_atoms = vec![];
    wk.atoms(ret, &mut ret_atoms);
    if ret_atoms.is_empty()
        || ret_atoms.iter().any(|&a| {
            a == A_ANY || a == A_SELF || is_elided(a) || a == ref_lt_atom || reaches(&sc, ref_lt_atom, a)
        })
    {
        return None;
    }

    let mut other_atoms = vec![];
    for (j, &pn) in param_nodes.iter().enumerate() {
        if j == arg_idx {
            continue;
        }
        if ar.kind(pn) == k::SELF_PARAM {
            other_atoms.extend_from_slice(&sc.self_atoms);
            if ar.flags(pn) & k::F_REF != 0 {
                let slt = ar.kids(pn).find(|&c| ar.kind(c) == k::LIFETIME);
                other_atoms.push(wk.lifetime(slt));
            }
        } else if let Some(pty) = ar.kids(pn).filter(|&c| is_ty(ar.kind(c))).last() {
            wk.atoms(pty, &mut other_atoms);
        }
    }

    let classify = |top_atoms: &[u64], inner_atoms: &[u64]| -> Option<u8> {
        let bucket_used = |atoms: &[u64]| -> bool {
            atoms.iter().any(|&a| {
                a == A_ANY
                    || is_elided(a)
                    || (a != A_STATIC
                        && (ret_atoms.iter().any(|&r| a == r || reaches(&sc, a, r))
                            || other_atoms.iter().any(|&o| {
                                o != A_STATIC && (a == o || reaches(&sc, a, o) || reaches(&sc, o, a))
                            })))
            })
        };
        match (bucket_used(top_atoms), bucket_used(inner_atoms)) {
            (true, false) => Some(1),
            (false, true) => Some(2),
            _ => None,
        }
    };

    if seg_sym == adt_sym && call_lts.is_empty() && call_tys.len() >= 2 {
        let mut top_atoms = vec![];
        wk.atoms(call_tys[0], &mut top_atoms);
        let mut inner_atoms = vec![];
        for &t in &call_tys.as_slice()[1..] {
            wk.atoms(t, &mut inner_atoms);
        }
        return classify(&top_atoms, &inner_atoms);
    }

    let aliases = shared.type_aliases_for_adt(cx, seg_sym, adt);
    if aliases.is_empty() {
        return None;
    }
    let fn_krate = cx.f.krate.get(d as usize).copied().unwrap_or(u32::MAX);
    let mut same_krate = SmallU32::default();
    for &a in aliases {
        if cx.f.krate.get(a as usize).copied() == Some(fn_krate) {
            same_krate.push(a);
        }
    }
    let cands = if same_krate.is_empty() { aliases } else { same_krate.as_slice() };
    let mut agreed: Option<u8> = None;
    for &ta in cands {
        let ta_node = w.defs.get(ta as usize).map_or(u32::MAX, |x| x.node);
        let (top_atoms, inner_atoms) =
            expand_type_alias_adt_split(ar, ta_node, adt_sym, call_lts.as_slice(), call_tys.as_slice(), &mut wk)?;
        let res = classify(&top_atoms, &inner_atoms)?;
        if let Some(prev) = agreed
            && prev != res
        {
            return None;
        }
        agreed = Some(res);
    }
    agreed
}

/// Whether `impl<'a, ...> Trait for &'a [mut] T` drops its outer reference lifetime `'a` from every associated type
/// in `assoc_nodes` (and `'a` does not appear inside `T`).
pub fn trait_ref_impl_drops_lt(ar: Arena<'_>, impl_node: u32, assoc_nodes: &[u32]) -> bool {
    if assoc_nodes.is_empty() || ar.kind(impl_node) != k::IMPL || ar.flags(impl_node) & k::F_TRAIT == 0 {
        return false;
    }
    let Some(st) = ar.kids(impl_node).filter(|&c| is_ty(ar.kind(c))).nth(1).map(|t| ar.strip_parens(t)) else {
        return false;
    };
    if !ar.is_plain_ref(st) {
        return false;
    }
    let (lt, inner) = ar.ref_parts(st);
    let mut sc = Scope::default();
    gather_generics(ar, impl_node, &mut sc);
    let mut wk = W::new(ar, &sc, 0, 2048);
    let top_lt = wk.lifetime(lt);
    if !(is_named(top_lt) || is_elided(top_lt)) {
        return false;
    }
    let mentions = |atoms: &[u64]| {
        if is_elided(top_lt) {
            atoms.iter().any(|&a| is_elided(a))
        } else {
            atoms.iter().any(|&a| a == top_lt || reaches(&sc, top_lt, a))
        }
    };
    let mut atoms = vec![];
    if let Some(ix) = inner {
        wk.atoms(ix, &mut atoms);
        if mentions(&atoms) {
            return false;
        }
    }
    for &an in assoc_nodes {
        if ar.kind(an) != k::TYPE_ALIAS {
            return false;
        }
        let Some(rhs) = ar.kids(an).filter(|&c| is_ty(ar.kind(c))).last() else { return false };
        atoms.clear();
        wk.atoms(rhs, &mut atoms);
        if mentions(&atoms) {
            return false;
        }
    }
    true
}

/// Checks a tuple trait impl `impl<...> Trait for (E0, ..., E_{k-1})` over all `assoc_nodes`:
/// - `Some(true)`: every `Ei` is `&[mut] Ti` and all associated types drop every outer reference lifetime.
/// - `Some(false)`: every `Ei` is a bare type param `Pi` and all associated types only mention `Pi` inside `Pi::Assoc`.
/// - `None`: unsafe or non-matching shape.
pub fn trait_tuple_impl_assoc_only(
    ar: Arena<'_>,
    impl_node: u32,
    assoc_nodes: &[u32],
    arity: usize,
) -> Option<bool> {
    if assoc_nodes.is_empty() || arity == 0 || ar.kind(impl_node) != k::IMPL || ar.flags(impl_node) & k::F_TRAIT == 0 {
        return None;
    }
    let st = ar.strip_parens(ar.kids(impl_node).filter(|&c| is_ty(ar.kind(c))).nth(1)?);
    if ar.kind(st) != k::TY_TUPLE {
        return None;
    }
    let mut elems = SmallU32::default();
    for c in ar.kids(st).filter(|&c| is_ty(ar.kind(c))) {
        elems.push(ar.strip_parens(c));
    }
    if elems.len() != arity {
        return None;
    }
    let mut sc = Scope::default();
    gather_generics(ar, impl_node, &mut sc);
    if elems.as_slice().iter().all(|&e| ar.is_plain_ref(e)) {
        let mut wk = W::new(ar, &sc, 0, 2048);
        let mut top_lts: Vec<u64> = Vec::with_capacity(arity);
        let mut atoms = vec![];
        for &e in elems.as_slice() {
            let (lt, inner) = ar.ref_parts(e);
            let tlt = wk.lifetime(lt);
            if !(is_named(tlt) || is_elided(tlt)) {
                return None;
            }
            if let Some(ix) = inner {
                atoms.clear();
                wk.atoms(ix, &mut atoms);
                if (is_elided(tlt) && atoms.iter().any(|&a| is_elided(a)))
                    || (!is_elided(tlt) && atoms.iter().any(|&a| a == tlt || reaches(&sc, tlt, a)))
                {
                    return None;
                }
            }
            top_lts.push(tlt);
        }
        for &an in assoc_nodes {
            if ar.kind(an) != k::TYPE_ALIAS {
                return None;
            }
            let rhs = ar.kids(an).filter(|&c| is_ty(ar.kind(c))).last()?;
            atoms.clear();
            wk.atoms(rhs, &mut atoms);
            for &tlt in &top_lts {
                if (is_elided(tlt) && atoms.iter().any(|&a| is_elided(a)))
                    || (!is_elided(tlt) && atoms.iter().any(|&a| a == tlt || reaches(&sc, tlt, a)))
                {
                    return None;
                }
            }
        }
        return Some(true);
    }
    let mut params = SmallU32::default();
    for &e in elems.as_slice() {
        let sym = ar.single_seg_sym(e, false)?;
        if !sc.params.contains(&sym) {
            return None;
        }
        params.push(sym);
    }
    for &an in assoc_nodes {
        if ar.kind(an) != k::TYPE_ALIAS {
            return None;
        }
        let rhs = ar.kids(an).filter(|&c| is_ty(ar.kind(c))).last()?;
        if !params_only_in_assoc(ar, rhs, params.as_slice(), 0) {
            return None;
        }
    }
    Some(false)
}

/// Whether `impl<...> Trait for Adt<'a, Rest...>` has an associated type (`Deref::Target` / `Iterator::Item`)
/// that does NOT mention the leading borrow lifetime `'a`.
pub fn assoc_ty_impl_inner_only(ar: Arena<'_>, impl_node: u32, assoc_node: u32) -> bool {
    let Some((st, target_ty)) = ar.trait_impl_assoc_tys(impl_node, assoc_node) else { return false };
    let mut sc = Scope::default();
    gather_generics(ar, impl_node, &mut sc);
    let mut wk = W::new(ar, &sc, 0, 2048);
    let Some((top_lt, _)) = adt_leading_lt_split(&mut wk, st) else { return false };
    if !(is_named(top_lt) || is_elided(top_lt)) {
        return false;
    }
    let mut atoms = vec![];
    wk.atoms(target_ty, &mut atoms);
    if is_elided(top_lt) {
        !atoms.iter().any(|&a| is_elided(a))
    } else {
        !atoms.iter().any(|&a| a == top_lt || reaches(&sc, top_lt, a))
    }
}

/// If `impl<T0, ...> Trait for Adt<A0, A1, ...>` defines `type Assoc = Tk;` where `Tk` is the `pos`-th
/// type argument of `Adt<...>`, returns `Some(pos)`.
pub fn assoc_ty_param_index(ar: Arena<'_>, impl_node: u32, assoc_node: u32) -> Option<usize> {
    let (st, assoc_ty) = ar.trait_impl_assoc_tys(impl_node, assoc_node)?;
    let sym = ar.single_seg_sym(assoc_ty, true)?;
    let st = ar.strip_parens(st);
    if ar.kind(st) != k::TY_PATH || ar.flags(st) & k::F_QSELF != 0 {
        return None;
    }
    let last_seg = ar.kids(st).filter(|&c| ar.kind(c) == k::PATH_SEG).last()?;
    let (mut ty_idx, mut found) = (0usize, None);
    ar.for_seg_args(last_seg, |a| {
        if found.is_none() && is_ty(ar.kind(a)) {
            if ar.single_seg_sym(a, true) == Some(sym) {
                found = Some(ty_idx);
            }
            ty_idx += 1;
        }
    });
    found
}

/// Whether `impl<F, ...> Future for Adt<F, ...>` (no lifetime params) defines `type Output = ...` where every
/// occurrence of `F` is projected through `allowed_assocs` (`Output`/`Ok`/`Error`), e.g. `JoinAll<F>`, `TryJoinAll<F>`.
pub fn future_adt_output_only_assoc(
    ar: Arena<'_>,
    impl_node: u32,
    assoc_node: u32,
    allowed_assocs: &[u32],
) -> bool {
    let Some((st, out_ty)) = ar.trait_impl_assoc_tys(impl_node, assoc_node) else { return false };
    let Some(seg) = ar.last_plain_seg(st) else { return false };
    let (lts, tys) = ar.seg_lts_tys(seg);
    if !lts.is_empty() || tys.is_empty() {
        return false;
    }
    let mut sc = Scope::default();
    gather_generics(ar, impl_node, &mut sc);
    let mut params = SmallU32::default();
    for &ty in tys.as_slice() {
        let Some(sym) = ar.single_seg_sym(ty, false) else { return false };
        if !sc.params.contains(&sym) {
            return false;
        }
        params.push(sym);
    }
    fn walk(ar: Arena<'_>, t: u32, params: &[u32], allowed_assocs: &[u32], depth: u32) -> bool {
        if depth > 16 {
            return false;
        }
        let t = ar.strip_parens(t);
        match ar.kind(t) {
            k::TY_TUPLE | k::TY_SLICE | k::TY_ARRAY | k::TY_PAREN => {
                ar.kids(t).filter(|&c| is_ty(ar.kind(c))).all(|c| walk(ar, c, params, allowed_assocs, depth + 1))
            }
            k::TY_REF => ar.ref_parts(t).1.is_none_or(|x| walk(ar, x, params, allowed_assocs, depth + 1)),
            k::TY_PTR | k::TY_NEVER => true,
            k::TY_PATH => {
                let fl = ar.flags(t);
                if fl & k::F_QSELF != 0 {
                    let Some(qself) = ar.kids(t).find(|&c| is_ty(ar.kind(c))) else { return false };
                    let Some(last) = ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG).last() else { return false };
                    return !ar.seg_has_args(last)
                        && allowed_assocs.contains(&ar.payload(last))
                        && ar.single_seg_sym(qself, false).is_some_and(|s| params.contains(&s));
                }
                let mut segs = SmallU32::default();
                for c in ar.kids(t) {
                    if ar.kind(c) == k::PATH_SEG {
                        segs.push(c);
                    }
                }
                if segs.is_empty() {
                    return false;
                }
                let sym0 = ar.payload(segs[0]);
                if fl & k::F_GLOBAL == 0 && sym0 == ar.sym_self {
                    return false;
                }
                if fl & k::F_GLOBAL == 0 && params.contains(&sym0) {
                    return segs.len() == 2
                        && !ar.seg_has_args(segs[0])
                        && !ar.seg_has_args(segs[1])
                        && ar.flags(segs[1]) & k::F_PAREN_ARGS == 0
                        && allowed_assocs.contains(&ar.payload(segs[1]));
                }
                for &seg in segs.as_slice() {
                    if ar.flags(seg) & k::F_PAREN_ARGS != 0 {
                        return false;
                    }
                    let mut ok = true;
                    ar.for_seg_args(seg, |a| {
                        if ok {
                            match ar.kind(a) {
                                k::LIFETIME | k::CONST_ARG => {}
                                kd if is_ty(kd) => ok = walk(ar, a, params, allowed_assocs, depth + 1),
                                _ => ok = false,
                            }
                        }
                    });
                    if !ok {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }
    walk(ar, out_ty, params.as_slice(), allowed_assocs, 0)
}

/// Fast receiver-reference check without parsing the full signature: 0 none or by value, 1 `&self`, 2 `&mut self`.
pub fn self_ref_of(ar: Arena<'_>, w: &World, def: u32) -> u8 {
    let Some(p) = ar.fn_self_param(w, def) else { return 0 };
    let fl = ar.flags(p);
    if fl & k::F_TYPED != 0 {
        let Some(t) = ar.kids(p).filter(|&x| is_ty(ar.kind(x))).last().map(|t| ar.strip_parens(t)) else {
            return 0;
        };
        if ar.is_plain_ref(t) {
            return 1 + (ar.flags(t) & k::F_PTR_MUT != 0) as u8;
        }
        return 0;
    }
    if fl & k::F_REF != 0 { 1 + (fl & k::F_SELF_MUT != 0) as u8 } else { 0 }
}

/// True for `&pin const self` / `self: Pin<&Self>` (`ReborrowPin` on `Pin<&mut T>`).
pub fn pin_shared_self_of(ar: Arena<'_>, w: &World, def: u32) -> bool {
    let Some(p) = ar.fn_self_param(w, def) else { return false };
    if ar.flags(p) & k::F_TYPED == 0 {
        return false;
    }
    let Some(t) = ar.kids(p).filter(|&x| is_ty(ar.kind(x))).last().map(|t| ar.strip_parens(t)) else { return false };
    if ar.kind(t) == k::TY_REF && ar.flags(t) & k::F_TY_PIN != 0 {
        return ar.flags(t) & k::F_PTR_MUT == 0;
    }
    if ar.kind(t) == k::TY_PATH && ar.flags(t) & k::F_QSELF == 0
        && let Some(last_seg) = ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG).last()
    {
        let mut hit = false;
        ar.for_seg_args(last_seg, |a| {
            let a = ar.strip_parens(a);
            hit |= ar.is_plain_ref(a) && ar.flags(a) & k::F_PTR_MUT == 0;
        });
        return hit;
    }
    false
}

/// Signatures and per-struct bucket masks read so far (L1 cache per worker thread, backed by `SharedCache`).
#[derive(Default)]
pub struct Sigs {
    pub map: FxMap<u32, Arc<Sig>>,
    pub struct_fields: FxMap<u32, Option<Arc<[u8]>>>,
}

impl Sigs {
    #[inline]
    pub fn get_shared_ref(&mut self, shared: &SharedCache, cx: &crate::Cx<'_>, def: u32, edition_2024: bool) -> &Sig {
        &**self.map.entry(def).or_insert_with(|| shared.sig_cached(cx, def, edition_2024))
    }

    #[inline]
    pub fn struct_field_buckets(&mut self, shared: &SharedCache, cx: &crate::Cx<'_>, adt: u32) -> Option<&[u8]> {
        // Real builds populate `cx.tys.lifetimes` for every struct/enum with >= 1 lifetime param; skip map/mutex
        // traffic for the ~95% of structs that carry no lifetime parameters at all.
        if cx.tys.lifetimes.len() >= 64 {
            let owner = if cx.w.kind(adt) == concorde_resolve::consts::dk::VARIANT { cx.w.parent(adt) } else { adt };
            if !cx.tys.lifetimes.contains_key(&owner)
                && !(cx.w.kind(owner) == concorde_resolve::consts::dk::STRUCT
                    && cx.w.gen_own.get(owner as usize).copied().unwrap_or(0) >= 2)
            {
                return None;
            }
        }
        self.struct_fields.entry(adt).or_insert_with(|| shared.struct_field_buckets(cx, adt)).as_deref()
    }
}
