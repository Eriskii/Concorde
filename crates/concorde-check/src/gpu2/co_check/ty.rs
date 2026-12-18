//! Closed-type classification, visibility/predicate guards, and body-syntax type lowering for `gpu2::co_check`.

use crate::ast::{Body, NONE, k, lit};
use crate::facts::Facts;
use concorde_resolve::consts::{PRIM_NAMES, dk, res};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, fnh, pk as ppk, tf, tk, ty};
use concorde_ty::solve_cpu::{Tcx, World};

/// True if `t` is a valid interned type containing no inference vars, errors, projections, opaques, or unsupported
/// leaves. Type parameters (`tk::PARAM`) are permitted because they are rigid inside a generic body.
#[inline]
pub(super) fn is_closed(tcx: &Tcx, t: u32) -> bool {
    t != 0
        && t != UNSET
        && t & CONST_TAG == 0
        && (t as usize) < tcx.n_ents()
        && tcx.flags(t) & (tf::HAS_INFER | tf::HAS_ERROR | tf::HAS_PROJ | tf::HAS_OPAQUE | tf::HAS_UNSUPPORTED) == 0
}

/// True if `t` (possibly containing `HAS_PARAM` or `HAS_INFER` after substitution) has no errors, projections,
/// opaques, or unsupported leaves.
#[inline]
pub(super) fn is_sig_clean(tcx: &Tcx, t: u32) -> bool {
    t != 0
        && t != UNSET
        && t & CONST_TAG == 0
        && (t as usize) < tcx.n_ents()
        && tcx.flags(t) & (tf::HAS_ERROR | tf::HAS_PROJ | tf::HAS_OPAQUE | tf::HAS_UNSUPPORTED) == 0
}

/// True if coercing `t` to `t` (`from == to`) produces zero `Adj` entries and zero `coerce_to` entries in `Chk`.
#[inline]
pub(super) fn is_coercion_trivial(tcx: &Tcx, t: u32) -> bool {
    if !is_closed(tcx, t) {
        return false;
    }
    match tcx.kind(t) {
        tk::INT
        | tk::UINT
        | tk::FLOAT
        | tk::BOOL
        | tk::CHAR
        | tk::TUPLE
        | tk::ARRAY
        | tk::PARAM
        | tk::FOREIGN
        | tk::ADT
        | tk::FN_PTR => true,
        tk::PTR_CONST | tk::PTR_MUT => tcx.kind(tcx.ent(t)[1]) != tk::DYN,
        _ => false,
    }
}

/// If coercing `t` to `t` (`from == to`) at an exact coercion site always performs a pure reference reborrow
/// (`[Adj::Deref { overloaded: false }, Adj::Borrow { mutable }]` + `coerce_to[node] = t`), returns `Some(mutable)`.
#[inline]
pub(super) fn is_ref_reborrow_trivial(tcx: &Tcx, t: u32) -> Option<bool> {
    if !is_closed(tcx, t) {
        return None;
    }
    let k = tcx.kind(t);
    if !matches!(k, tk::REF | tk::REF_MUT) {
        return None;
    }
    let inner = tcx.ent(t)[1];
    if tcx.kind(inner) == tk::DYN {
        return None;
    }
    if tcx.kind(inner) == tk::ADT
        && tcx.list(tcx.ent(inner)[2]).iter().any(|&a| a & CONST_TAG == 0 && tcx.kind(a) == tk::DYN)
    {
        return None;
    }
    Some(k == tk::REF_MUT)
}

/// Scalar kind of a closed type matching `Chk::scalar_kind`:
/// 1 integral, 2 floating, 3 bool, 4 char, 5 raw pointer.
#[inline]
pub(super) fn scalar_kind_closed(tcx: &Tcx, t: u32) -> Option<u8> {
    if !is_closed(tcx, t) {
        return None;
    }
    match tcx.kind(t) {
        tk::INT | tk::UINT => Some(1),
        tk::FLOAT => Some(2),
        tk::BOOL => Some(3),
        tk::CHAR => Some(4),
        tk::PTR_CONST | tk::PTR_MUT => Some(5),
        _ => None,
    }
}

/// True if `def` and its enclosing generic scopes carry no trait/projection predicates.
pub(super) fn no_preds(w: &World, def: u32) -> bool {
    let mut d = def;
    for _ in 0..4 {
        if d == NONE {
            break;
        }
        if w.kind(d) == dk::TRAIT && d != def {
            return false;
        }
        if (d as usize) < w.pred_first.len()
            && w.preds_of(d).iter().any(|pr| pr.tags & ppk::TAG_PRED != 0 && !pr.neg)
        {
            return false;
        }
        d = w.generics_parent(d);
    }
    true
}

/// Fast O(1)-per-body lazy pre-filter for GPU-feeder chunk eligibility over pre-extracted `(def, ret_override)`
/// pairs of clean `< 256`-node bodies: true when at least half of `chunk_len` bodies have closed, predicate-free
/// signatures, so the single GPU feeder skips generic/trait-heavy chunks without scanning `Body`s on the main thread.
pub(crate) fn is_meta_gpu_suitable(
    f: &Facts,
    w: &World,
    tcx: &Tcx,
    meta: &[(u32, u32)],
    chunk_len: usize,
) -> bool {
    if chunk_len == 0 {
        return false;
    }
    let need = (chunk_len / 2).max(1);
    if meta.len() < need {
        return false;
    }
    let has_deleg = !f.deleg.is_empty();
    let mut ok = 0usize;
    let total = meta.len();
    for (i, &(def, ret_override)) in meta.iter().enumerate() {
        if (has_deleg && f.deleg.contains_key(&def)) || (def as usize) >= w.ty_of.len() || !no_preds(w, def) {
            if ok + (total - i - 1) < need {
                return false;
            }
            continue;
        }
        let closed = if ret_override != 0 {
            is_closed(tcx, ret_override)
        } else {
            let kd = w.kind(def);
            matches!(kd, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC)
                && is_closed(tcx, w.ty_of[def as usize])
        };
        if closed {
            ok += 1;
            if ok >= need {
                return true;
            }
        } else if ok + (total - i - 1) < need {
            return false;
        }
    }
    false
}

/// True if `def` or any enclosing generic scope defines const generic parameters.
pub(super) fn has_const_params(f: &Facts, w: &World, def: u32) -> bool {
    let mut d = def;
    for _ in 0..4 {
        if d == NONE {
            break;
        }
        if f.const_params.get(&d).is_some_and(|v| !v.is_empty()) {
            return true;
        }
        d = w.generics_parent(d);
    }
    false
}

/// Visibility check matching `Chk::field_visible`: `field_def`'s module restriction is an ancestor of `body_def`.
pub(super) fn field_visible(f: &Facts, body_def: u32, field_def: u32) -> bool {
    let Some(&m) = f.field_vis.get(&field_def) else {
        return true;
    };
    let mut d = body_def;
    for _ in 0..256 {
        if d == m {
            return true;
        }
        match f.parents.get(d as usize) {
            Some(&p) if p != NONE => d = p,
            _ => return false,
        }
    }
    false
}

pub(super) fn suffix_ty(f: &Facts, sym: u32) -> Option<u32> {
    let name = f.syms.get(sym as usize)?;
    PRIM_NAMES.iter().position(|p| p == name).map(|i| crate::lower_ty::prim_ty(i as u32))
}

#[inline]
pub(super) fn const_usize(tcx: &mut Tcx, n: u64) -> u32 {
    tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, n as u32, (n >> 32) as u32])
}

/// Direct integer-literal length inside `ARRAY_LEN` or an `E_REPEAT` count node.
pub(super) fn lit_len(b: &Body, l: u32) -> Option<u64> {
    let e = if b.kind[l as usize] == k::ARRAY_LEN {
        let mut ch = b.children(l);
        let first = ch.next()?;
        if ch.next().is_some() {
            return None;
        }
        first
    } else {
        l
    };
    if b.kind[e as usize] == k::E_LIT && b.lit[e as usize] == lit::INT {
        let v = b.litval[e as usize];
        (v != u64::MAX).then_some(v)
    } else {
        None
    }
}

/// Lowers closed generic arguments from a `PATH_SEG` (skipping lifetimes). If `allow_infer` is true, `TY_INFER` yields
/// `None`; otherwise any `TY_INFER`, `CONST_ARG`, or `ASSOC_BINDING` rejects.
pub(super) fn lower_seg_args(
    f: &Facts,
    w: &World,
    tcx: &mut Tcx,
    b: &Body,
    seg: u32,
    allow_infer: bool,
) -> Option<Vec<Option<u32>>> {
    let mut out = Vec::new();
    for c in b.children(seg) {
        let ck = b.kind[c as usize];
        match ck {
            k::LIFETIME => {}
            k::TY_INFER if allow_infer => out.push(None),
            k::CONST_ARG | k::ASSOC_BINDING | k::TY_INFER => return None,
            kd if (k::TY_PATH..=k::TY_TYPEOF).contains(&kd) => {
                // Reject const paths written as `TY_PATH` (`Foo<N>`).
                if kd == k::TY_PATH && b.rest[c as usize] & 0xFF == 0 {
                    let r = b.res[c as usize];
                    if res::class(r) == res::DEF {
                        let d = res::payload(r);
                        if (d as usize) < w.defs.len() && matches!(w.kind(d), dk::CONST_PARAM | dk::CONST) {
                            return None;
                        }
                    }
                }
                out.push(Some(lower_simple_ty(f, w, tcx, b, c)?));
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Lowers closed body-syntax types (`let x: T`, `e as T`, turbofish `foo::<T>`) identically to `Chk::lower_ty`.
pub(super) fn lower_simple_ty(f: &Facts, w: &World, tcx: &mut Tcx, b: &Body, n: u32) -> Option<u32> {
    match b.kind[n as usize] {
        k::TY_PATH => {
            if b.fl(n) & k::F_QSELF != 0 || b.rest[n as usize] & 0xFF != 0 {
                return None;
            }
            let segs: Vec<u32> = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect();
            let &last = segs.last()?;
            let r = b.res[n as usize];
            match res::class(r) {
                res::PRIM => Some(crate::lower_ty::prim_ty(res::payload(r))),
                res::SELF_TY_ALIAS => {
                    let d = res::payload(r);
                    if (d as usize) >= w.ty_of.len() || w.kind(d) != dk::IMPL {
                        return None;
                    }
                    let st = w.ty_of[d as usize];
                    is_closed(tcx, st).then_some(st)
                }
                res::DEF => {
                    let d = res::payload(r);
                    if (d as usize) >= w.defs.len() {
                        return None;
                    }
                    match w.kind(d) {
                        dk::TY_PARAM => {
                            let &idx = f.param_index.get(&d)?;
                            Some(tcx.mk(tk::PARAM, idx, w.defs[d as usize].name))
                        }
                        dk::STRUCT | dk::ENUM | dk::UNION => {
                            if !no_preds(w, d) || has_const_params(f, w, d) {
                                return None;
                            }
                            if segs[..segs.len() - 1].iter().any(|&s| b.fl(s) & k::F_ANGLE != 0) {
                                return None;
                            }
                            let given = if b.fl(last) & k::F_ANGLE != 0 {
                                lower_seg_args(f, w, tcx, b, last, false)?
                                    .into_iter()
                                    .collect::<Option<Vec<u32>>>()?
                            } else {
                                Vec::new()
                            };
                            if given.len() != w.gen_total[d as usize] as usize {
                                return None;
                            }
                            let at = tcx.adt(d, &given);
                            is_closed(tcx, at).then_some(at)
                        }
                        dk::FOREIGN_TY => Some(tcx.mk(tk::FOREIGN, d, 0)),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        k::TY_PAREN => {
            let kids = b.kid_list(n);
            (kids.len() == 1).then(|| lower_simple_ty(f, w, tcx, b, kids[0])).flatten()
        }
        k::TY_NEVER => Some(ty::NEVER),
        k::TY_SLICE => {
            let kids = b.kid_list(n);
            if kids.len() != 1 {
                return None;
            }
            let inner = lower_simple_ty(f, w, tcx, b, kids[0])?;
            Some(tcx.mk(tk::SLICE, inner, 0))
        }
        k::TY_ARRAY => {
            let kids = b.kid_list(n);
            if kids.len() != 2 {
                return None;
            }
            let elem = lower_simple_ty(f, w, tcx, b, kids[0])?;
            let len = lit_len(b, kids[1])?;
            let cl = const_usize(tcx, len);
            Some(tcx.mk(tk::ARRAY, elem, cl))
        }
        k::TY_REF => {
            if b.fl(n) & k::F_TY_PIN != 0 {
                return None;
            }
            let mut inner_node = None;
            for c in b.children(n) {
                let ck = b.kind[c as usize];
                if ck == k::LIFETIME {
                    continue;
                }
                if (k::TY_PATH..=k::TY_TYPEOF).contains(&ck) && inner_node.is_none() {
                    inner_node = Some(c);
                } else {
                    return None;
                }
            }
            let inner = lower_simple_ty(f, w, tcx, b, inner_node?)?;
            let rk = if b.fl(n) & k::F_PTR_MUT != 0 { tk::REF_MUT } else { tk::REF };
            Some(tcx.mk(rk, inner, 0))
        }
        k::TY_PTR => {
            let kids = b.kid_list(n);
            if kids.len() != 1 {
                return None;
            }
            let inner = lower_simple_ty(f, w, tcx, b, kids[0])?;
            let pk_ = if b.fl(n) & k::F_PTR_MUT != 0 { tk::PTR_MUT } else { tk::PTR_CONST };
            Some(tcx.mk(pk_, inner, 0))
        }
        k::TY_TUPLE => {
            let mut es = Vec::new();
            for c in b.children(n) {
                es.push(lower_simple_ty(f, w, tcx, b, c)?);
            }
            Some(tcx.tuple(&es))
        }
        k::TY_FN => {
            let fl = b.fl(n);
            if fl & k::F_VARIADIC != 0 {
                return None;
            }
            // Reject HRTB, attributes (`rustc_splat`), and any refs/lifetimes inside `TY_FN` so `binder_sig` is 0.
            for sub in (n + 1)..b.end(n) {
                if matches!(b.kind[sub as usize], k::BINDER | k::ATTR | k::TY_REF | k::LIFETIME) {
                    return None;
                }
            }
            let mut hdr = 0u32;
            if fl & k::F_UNSAFE != 0 {
                hdr |= fnh::UNSAFE;
            }
            if fl & k::F_EXTERN != 0 {
                let abi = b
                    .children(n)
                    .find(|&c| b.kind[c as usize] == k::ABI)
                    .map(|c| b.litval[c as usize])
                    .filter(|&v| v != 0)
                    .map_or(1, |v| v as u32 - 1);
                hdr |= abi << fnh::ABI_SHIFT;
            }
            let mut tys = Vec::new();
            for c in b.children(n) {
                let kc = b.kind[c as usize];
                if kc == k::ABI {
                    continue;
                }
                if (k::TY_PATH..=k::TY_TYPEOF).contains(&kc) {
                    tys.push(lower_simple_ty(f, w, tcx, b, c)?);
                } else {
                    return None;
                }
            }
            let has_ret = fl & k::F_HAS_RET != 0;
            if has_ret && tys.is_empty() {
                return None;
            }
            let mut l = Vec::with_capacity(tys.len() + 2);
            l.push(hdr);
            if has_ret {
                l.extend_from_slice(&tys[..tys.len() - 1]);
                l.push(tys[tys.len() - 1]);
            } else {
                l.extend_from_slice(&tys);
                l.push(ty::UNIT);
            }
            let lid = tcx.intern_list(&l);
            Some(tcx.mk(tk::FN_PTR, lid, 0))
        }
        _ => None,
    }
}
