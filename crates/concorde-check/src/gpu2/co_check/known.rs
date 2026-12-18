//! Bottom-up known-type queries, pattern type propagation, and exact block-divergence classification for `co_check`.

use super::ty::{field_visible, is_closed, lower_simple_ty, suffix_ty};
use crate::ast::{Body, NONE, k, lit};
use crate::cx::is_pat_kind;
use crate::facts::Facts;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{UNSET, tk, ty};
use concorde_ty::solve_cpu::{Tcx, World};

pub(super) fn has_angle_seg(b: &Body, n: u32) -> bool {
    b.children(n).any(|c| b.kind[c as usize] == k::PATH_SEG && b.fl(c) & k::F_ANGLE != 0)
}

pub(super) fn mark_sig_ty_subtree(b: &Body, allowed: &mut [bool], root: u32) -> bool {
    for sub in root..b.end(root) {
        let sk = b.kind[sub as usize];
        if (k::TY_PATH..=k::TY_TYPEOF).contains(&sk)
            || matches!(
                sk,
                k::PATH_SEG
                    | k::LIFETIME
                    | k::DELIM
                    | k::TRAIT_BOUND
                    | k::ASSOC_BINDING
                    | k::CONST_ARG
                    | k::BINDER
                    | k::LIFETIME_PARAM
                    | k::LIFETIME_BOUND
                    | k::ARRAY_LEN
                    | k::E_LIT
            )
        {
            allowed[sub as usize] = true;
        } else {
            return false;
        }
    }
    true
}

/// Resolves unlabeled unit `break;` / `continue;` jump targets across `b`; returns `None` if any jump is labeled,
/// carries a value, or targets an unsupported construct.
pub(super) fn resolve_jump_targets(b: &Body) -> Option<(Vec<u32>, Vec<bool>)> {
    let len = b.len();
    let mut target = vec![NONE; len];
    let mut has_break = vec![false; len];
    for n in 0..len as u32 {
        let kd = b.kind[n as usize];
        if !matches!(kd, k::E_BREAK | k::E_CONTINUE) {
            continue;
        }
        if b.children(n).next().is_some() {
            return None;
        }
        let mut p = b.parent[n as usize];
        while p != NONE {
            match b.kind[p as usize] {
                k::E_LOOP | k::E_WHILE => {
                    target[n as usize] = p;
                    if kd == k::E_BREAK {
                        has_break[p as usize] = true;
                    }
                    break;
                }
                k::E_FOR | k::E_CLOSURE => return None,
                k::E_BLOCK if crate::coroutine::is_closure_like(b, p) => return None,
                _ => p = b.parent[p as usize],
            }
        }
        if target[n as usize] == NONE {
            return None;
        }
    }
    Some((target, has_break))
}

pub(super) fn block_has_tail(b: &Body, n: u32) -> bool {
    b.children(n)
        .filter(|&c| matches!(b.kind[c as usize], k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI))
        .last()
        .is_some_and(|c| b.kind[c as usize] == k::STMT_EXPR)
}

#[inline]
pub(super) fn can_allow_ref_reborrow(b: &Body, node: u32) -> bool {
    matches!(
        b.kind[node as usize],
        k::E_PATH | k::E_REF | k::E_FIELD | k::E_TUPLE_FIELD | k::E_CALL | k::E_LIT | k::E_UNARY | k::E_STRUCT
    )
}

fn stmt_has_direct_jump(b: &Body, s: u32) -> bool {
    b.kind[s as usize] == k::STMT_SEMI
        && b.kid_list(s).first().is_some_and(|&e| matches!(b.kind[e as usize], k::E_RETURN | k::E_BREAK | k::E_CONTINUE))
}

fn expr_may_diverge(b: &Body, e: u32, depth: u8) -> bool {
    if depth > 8 {
        return true;
    }
    match b.kind[e as usize] {
        k::E_RETURN | k::E_BREAK | k::E_CONTINUE => true,
        k::E_TUPLE
        | k::E_ARRAY
        | k::E_CALL
        | k::E_PAREN
        | k::E_STRUCT
        | k::E_FIELD_INIT
        | k::E_UNARY
        | k::E_REF
        | k::E_CAST
        | k::E_FIELD
        | k::E_TUPLE_FIELD
        | k::E_REPEAT => b.children(e).any(|c| expr_may_diverge(b, c, depth + 1)),
        k::E_BINARY if (b.fl(e) & k::F_OP_MASK) < k::B_AND => b.children(e).any(|c| expr_may_diverge(b, c, depth + 1)),
        k::E_IF | k::E_WHILE => b.kid_list(e).first().is_some_and(|&c| expr_may_diverge(b, c, depth + 1)),
        _ => false,
    }
}

pub(super) fn stmt_expr_of(b: &Body, s: u32) -> Option<u32> {
    match b.kind[s as usize] {
        k::STMT_SEMI | k::STMT_EXPR => b.kid_list(s).first().copied(),
        k::STMT_LET if b.fl(s) & k::F_LET_INIT != 0 => {
            let kids = b.kid_list(s);
            let pi = kids.iter().position(|&c| is_pat_kind(b.kind[c as usize]))?;
            let ii = pi + 1 + (b.fl(s) & k::F_HAS_TY != 0) as usize;
            kids.get(ii).copied()
        }
        _ => None,
    }
}

/// Classifies whether a tail-less block diverges (`Some(true)`), definitely does not diverge structurally
/// (`Some(false)`, still verified by `PostCheck::NonNever` in `finish.rs`), or is ambiguous (`None` -> CPU).
pub(super) fn block_diverges_exact(b: &Body, blk: u32) -> Option<bool> {
    let mut direct_jump = false;
    let mut other_div = false;
    for c in b.children(blk) {
        if !matches!(b.kind[c as usize], k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI) {
            continue;
        }
        if stmt_has_direct_jump(b, c) {
            direct_jump = true;
        } else if let Some(e) = stmt_expr_of(b, c)
            && expr_may_diverge(b, e, 0)
        {
            other_div = true;
        }
    }
    if direct_jump {
        Some(true)
    } else if other_div {
        None
    } else {
        Some(false)
    }
}

/// Propagates a known closed type `pt` down simple patterns into `local_ty` for downstream field/deref/method resolution.
pub(super) fn bind_pat_known(
    f: &Facts,
    w: &World,
    b: &Body,
    tcx: &mut Tcx,
    pat: u32,
    pt: u32,
    local_ty: &mut [u32],
) {
    if !is_closed(tcx, pt) {
        return;
    }
    match b.kind[pat as usize] {
        k::SELF_PARAM | k::PAT_IDENT => local_ty[pat as usize] = pt,
        k::PAT_REF => {
            let want = if b.fl(pat) & k::F_PAT_MUT != 0 { tk::REF_MUT } else { tk::REF };
            if tcx.kind(pt) == want
                && let Some(c) = b.children(pat).next()
            {
                let inner = tcx.ent(pt)[1];
                bind_pat_known(f, w, b, tcx, c, inner, local_ty);
            }
        }
        k::PAT_TUPLE => {
            if tcx.kind(pt) == tk::TUPLE {
                let es = tcx.list(tcx.ent(pt)[1]).to_vec();
                let kids = b.kid_list(pat);
                if es.len() == kids.len() {
                    for (&c, et) in kids.iter().zip(es) {
                        bind_pat_known(f, w, b, tcx, c, et, local_ty);
                    }
                }
            }
        }
        k::PAT_TUPLE_STRUCT | k::PAT_STRUCT if tcx.kind(pt) == tk::ADT => {
            let kids = b.kid_list(pat);
            let Some(&pn) = kids.first() else { return };
            if b.kind[pn as usize] != k::PAT_PATH || res::class(b.res[pn as usize]) != res::DEF {
                return;
            }
            let d = res::payload(b.res[pn as usize]);
            if (d as usize) >= w.defs.len() {
                return;
            }
            let adt = if w.kind(d) == dk::VARIANT { w.parent(d) } else { d };
            let pe = tcx.ent(pt);
            if pe[1] != adt {
                return;
            }
            let Some(fields) = f.fields.get(&d) else { return };
            let args = tcx.list(pe[2]).to_vec();
            if b.kind[pat as usize] == k::PAT_TUPLE_STRUCT {
                let subs = &kids[1..];
                let rp = subs.iter().position(|&c| b.kind[c as usize] == k::PAT_REST);
                let rp_i = rp.unwrap_or(subs.len());
                let after = subs.len().saturating_sub(rp_i + 1);
                for (i, &c) in subs.iter().enumerate() {
                    if Some(i) == rp {
                        continue;
                    }
                    let fi = if i < rp_i { i } else { fields.len().saturating_sub(after) + (i - rp_i - 1) };
                    if let Some(&fd) = fields.get(fi) {
                        let ft = tcx.subst(w.ty_of[fd as usize], &args);
                        bind_pat_known(f, w, b, tcx, c, ft, local_ty);
                    }
                }
            } else {
                for &c in &kids[1..] {
                    if b.kind[c as usize] != k::PAT_FIELD {
                        continue;
                    }
                    if let Some(fi) = b.field_pos(c, fields, |fd| w.defs[fd as usize].name) {
                        let ft = tcx.subst(w.ty_of[fields[fi] as usize], &args);
                        if b.fl(c) & k::F_SHORTHAND != 0 {
                            if is_closed(tcx, ft) {
                                local_ty[c as usize] = ft;
                            }
                        } else if let Some(&sub) = b.kid_list(c).first() {
                            bind_pat_known(f, w, b, tcx, sub, ft, local_ty);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Peels builtin `&`/`&mut` references from `base_ty` and resolves a visible field of a tuple or ADT.
pub(super) fn lookup_field(
    f: &Facts,
    w: &World,
    tcx: &mut Tcx,
    body_def: u32,
    b: &Body,
    n: u32,
    base_ty: u32,
) -> Option<(u32, u8)> {
    let tuple = b.kind[n as usize] == k::E_TUPLE_FIELD;
    let idx = b.litval[n as usize] as usize;
    let name = b.payload[n as usize];
    let mut cur = base_ty;
    for derefs in 0u8..=8 {
        if !is_closed(tcx, cur) {
            return None;
        }
        let e = tcx.ent(cur);
        match e[0] {
            tk::TUPLE if tuple => {
                let ft = *tcx.list(e[1]).get(idx)?;
                return is_closed(tcx, ft).then_some((ft, derefs));
            }
            tk::ADT => {
                let adt = e[1];
                let fields = f.fields.get(&adt)?;
                let fd = if tuple {
                    if f.ctor.get(adt as usize) == Some(&1) { *fields.get(idx)? } else { return None }
                } else {
                    *fields.iter().find(|&&fd| w.defs[fd as usize].name == name)?
                };
                if !field_visible(f, body_def, fd) {
                    return None;
                }
                let args = tcx.list(e[2]).to_vec();
                let ft = tcx.subst(w.ty_of[fd as usize], &args);
                return is_closed(tcx, ft).then_some((ft, derefs));
            }
            tk::REF | tk::REF_MUT => cur = e[1],
            _ => return None,
        }
    }
    None
}

/// Lightweight bottom-up known-type query for `E_FIELD`, `E_TUPLE_FIELD`, `U_DEREF`, and unannotated `let`.
pub(super) fn expr_known_ty(
    f: &Facts,
    w: &World,
    tcx: &mut Tcx,
    b: &Body,
    e: u32,
    local_ty: &[u32],
    depth: u8,
) -> Option<u32> {
    if depth > 12 {
        return None;
    }
    let t = match b.kind[e as usize] {
        k::E_PATH => {
            if b.fl(e) & k::F_QSELF != 0 || b.rest[e as usize] & 0xFF != 0 {
                return None;
            }
            let r = b.res[e as usize];
            match res::class(r) {
                res::LOCAL => *local_ty.get(res::payload(r) as usize).filter(|&&t| t != UNSET)?,
                res::DEF => {
                    let d = res::payload(r);
                    if (d as usize) >= w.defs.len() {
                        return None;
                    }
                    match w.kind(d) {
                        dk::CONST | dk::STATIC => w.ty_of[d as usize],
                        dk::ASSOC_CONST if w.kind(w.parent(d)) != dk::TRAIT => w.ty_of[d as usize],
                        dk::CONST_PARAM => *f.const_param_ty.get(&d)?,
                        dk::STRUCT | dk::VARIANT => {
                            let adt = if w.kind(d) == dk::VARIANT { w.parent(d) } else { d };
                            if w.gen_total[adt as usize] == 0 && f.ctor.get(d as usize) == Some(&0) {
                                tcx.adt(adt, &[])
                            } else {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        k::E_LIT => match b.lit[e as usize] {
            lit::INT | lit::FLOAT if b.suffix[e as usize] != NONE => suffix_ty(f, b.suffix[e as usize])?,
            lit::BOOL => ty::BOOL,
            lit::CHAR => ty::CHAR,
            lit::BYTE => ty::UINT0,
            lit::STR => tcx.mk(tk::REF, ty::STR, 0),
            _ => return None,
        },
        k::E_PAREN => {
            let kids = b.kid_list(e);
            (kids.len() == 1).then(|| expr_known_ty(f, w, tcx, b, kids[0], local_ty, depth + 1))??
        }
        k::E_REF => {
            if b.fl(e) & k::F_REF_PIN != 0 {
                return None;
            }
            let kids = b.kid_list(e);
            if kids.len() != 1 {
                return None;
            }
            let inner = expr_known_ty(f, w, tcx, b, kids[0], local_ty, depth + 1)?;
            let rk = if b.fl(e) & k::F_REF_RAW != 0 {
                if b.fl(e) & k::F_REF_MUT != 0 { tk::PTR_MUT } else { tk::PTR_CONST }
            } else if b.fl(e) & k::F_REF_MUT != 0 {
                tk::REF_MUT
            } else {
                tk::REF
            };
            tcx.mk(rk, inner, 0)
        }
        k::E_TUPLE => {
            let mut es = Vec::new();
            for c in b.children(e) {
                es.push(expr_known_ty(f, w, tcx, b, c, local_ty, depth + 1)?);
            }
            tcx.tuple(&es)
        }
        k::E_UNARY if b.fl(e) & 3 == k::U_DEREF => {
            let op = *b.kid_list(e).first()?;
            let ot = expr_known_ty(f, w, tcx, b, op, local_ty, depth + 1)?;
            let ent = tcx.ent(ot);
            matches!(ent[0], tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT).then_some(ent[1])?
        }
        k::E_FIELD | k::E_TUPLE_FIELD => {
            let bse = *b.kid_list(e).first()?;
            let bt = expr_known_ty(f, w, tcx, b, bse, local_ty, depth + 1)?;
            lookup_field(f, w, tcx, b.def, b, e, bt)?.0
        }
        k::E_CAST => {
            let kids = b.kid_list(e);
            (kids.len() == 2).then(|| lower_simple_ty(f, w, tcx, b, kids[1]))??
        }
        k::E_STRUCT => {
            let pn = b.children(e).find(|&c| b.kind[c as usize] == k::E_PATH)?;
            if b.fl(pn) & k::F_QSELF != 0 || b.rest[pn as usize] & 0xFF != 0 {
                return None;
            }
            let r = b.res[pn as usize];
            match res::class(r) {
                res::SELF_TY_ALIAS if w.kind(res::payload(r)) == dk::IMPL => w.ty_of[res::payload(r) as usize],
                res::DEF => {
                    let d = res::payload(r);
                    let adt = if w.kind(d) == dk::VARIANT { w.parent(d) } else { d };
                    if w.gen_total[adt as usize] == 0 && !has_angle_seg(b, pn) {
                        tcx.adt(adt, &[])
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        k::E_METHOD => {
            let kids = b.kid_list(e);
            if kids.len() < 2 || b.kind[kids[1] as usize] != k::PATH_SEG {
                return None;
            }
            let recv_ty = expr_known_ty(f, w, tcx, b, kids[0], local_ty, depth + 1)?;
            let re = tcx.ent(recv_ty);
            let base_ty = match re[0] {
                tk::REF | tk::REF_MUT => re[1],
                _ => recv_ty,
            };
            let simp = concorde_ty::solve_cpu::simp_of(tcx, base_ty);
            let cands = f.inherent_methods.get(&(simp, b.payload[kids[1] as usize]))?;
            if cands.len() != 1 {
                return None;
            }
            let item = cands[0].1;
            if w.gen_total[item as usize] != 0 {
                return None;
            }
            let sig = w.ty_of[item as usize];
            (tcx.kind(sig) == tk::FN_PTR).then(|| tcx.list(tcx.ent(sig)[1]).last().copied()).flatten()?
        }
        k::E_CALL => {
            let callee_n = *b.kid_list(e).first()?;
            if b.kind[callee_n as usize] != k::E_PATH || b.fl(callee_n) & k::F_QSELF != 0 {
                return None;
            }
            let rest = b.rest[callee_n as usize] & 0xFF;
            if rest == 1 {
                super::pack_adt::known_call_rest1(f, w, tcx, b, callee_n)?
            } else if rest == 0 && res::class(b.res[callee_n as usize]) == res::DEF {
                let d = res::payload(b.res[callee_n as usize]);
                if (d as usize) >= w.ty_of.len() {
                    return None;
                }
                match w.kind(d) {
                    dk::FN | dk::ASSOC_FN if w.gen_total[d as usize] == 0 => {
                        let sig = w.ty_of[d as usize];
                        (tcx.kind(sig) == tk::FN_PTR).then(|| tcx.list(tcx.ent(sig)[1]).last().copied()).flatten()?
                    }
                    dk::STRUCT | dk::VARIANT => {
                        let adt = if w.kind(d) == dk::VARIANT { w.parent(d) } else { d };
                        if w.gen_total[adt as usize] == 0 && f.ctor.get(d as usize) == Some(&1) {
                            tcx.adt(adt, &[])
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            } else {
                return None;
            }
        }
        _ => return None,
    };
    is_closed(tcx, t).then_some(t)
}
