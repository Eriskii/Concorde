//! ADT field bucket analysis, associated-type precision queries, receiver-ref helpers, and per-worker `Sigs` cache.

use crate::cache::{SharedCache, SmallU32};
use crate::sig::{
    A_NAMED, A_PARAM, A_SELF, A_STATIC, Arena, Scope, Sig, W, adt_leading_lt_split, gather_generics, is_elided,
    is_named, is_param, is_ty, reaches,
};
use concorde_syntax::ast as k;
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::Arc;

/// Directional outlives spill bit: constructing an enum variant whose field lifetime must outlive a lifetime
/// in the opposite bucket (`'a: 'b` on `First(&'a T)` or `'b: 'a` on `Second(&'b T)`) flows into BOTH buckets
/// at construction, while pattern-matching the variant strips this bit to read only the declared field slot.
pub(crate) const BOUND_SPILL: u8 = 32;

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
    if lts.is_empty() || (lts.len() < 2 && sc.params.is_empty()) {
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
            if !cx.tys.lifetimes.contains_key(&owner) {
                return None;
            }
        }
        self.struct_fields.entry(adt).or_insert_with(|| shared.struct_field_buckets(cx, adt)).as_deref()
    }
}
