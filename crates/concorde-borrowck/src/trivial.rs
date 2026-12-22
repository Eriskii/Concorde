//! O(N) sound pre-check (`is_trivial_clean`) that skips IR construction and dataflow on bodies that cannot
//! mathematically emit any borrowck error.

use crate::Cx;
use crate::build::{alias_root_in, is_mut_binding, is_prim_copy_kind, is_scalar_ty};
use crate::cache::SharedCache;
use crate::tyq::Copyness;
use concorde_check::ast::{NONE as AST_NONE, k};
use concorde_check::cx::Adj;
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::res;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::tcx::FxMap;

/// Sound O(N) pre-check: returns `true` only when `tb` mathematically cannot emit any borrowck error:
/// - No closures, async/gen, `format_args!`, uninitialized `let`, `&mut` types/borrows, overloaded `Deref`/`Index`,
///   `Fn`/`FnMut` calls, `Adj::Unsize`, `ref`/`ref mut` bindings, or `&mut self` methods;
/// - Every `E_ASSIGN`/`E_ASSIGN_OP` targets a direct `mut` by-value local (never combined with borrows or non-`Copy`);
/// - Every shared borrow (`&expr`, `&self` autoref, overloaded `PartialEq`/`PartialOrd`) neither escapes nor coexists
///   with assignments or non-`Copy` locals;
/// - Every non-`Copy` local is referenced at most once in a loop-free, borrow-free, assign-free body with zero
///   consumed non-`Copy` projections (`E_FIELD`/`E_INDEX`/`U_DEREF`/destructure).
pub fn is_trivial_clean(cx: &Cx<'_>, tb: &TypedBody, sc: &mut crate::Scratch) -> bool {
    let b = &tb.body;
    let n = b.len();
    if n < 2 || !tb.closures.is_empty() {
        return false;
    }
    let mut has_autoref_shared = false;
    for (&node, adjs) in &tb.adj {
        for a in adjs {
            match a {
                Adj::Borrow { mutable: false } => {
                    let p = b.parent.get(node as usize).copied().unwrap_or(AST_NONE);
                    if p == AST_NONE || b.kind[p as usize] != k::E_METHOD {
                        return false;
                    }
                    has_autoref_shared = true;
                }
                Adj::Borrow { mutable: true } | Adj::Deref { overloaded: true } | Adj::Unsize => return false,
                _ => {}
            }
        }
    }
    for &(d, _) in tb.callee.values() {
        if d == cx.fn_calls[0] || d == cx.fn_calls[1] || d == cx.fn_calls[3] || d == cx.fn_calls[4] {
            return false;
        }
    }
    let bad_ty = |t: u32| matches!(cx.tys.kind(t), tk::REF_MUT | tk::CLOSURE);
    if bad_ty(tb.ret) {
        return false;
    }
    SharedCache::ensure_slot(cx, &mut sc.shared);
    let shared: &SharedCache = sc.shared.as_deref().unwrap();
    let (carry_memo, copy_memo) = (&mut sc.carry, &mut sc.copy);
    let copy_ok = |t: u32, copy_memo: &mut FxMap<u32, Copyness>| -> bool {
        if t == 0 || !cx.tys.ok(t) {
            return true;
        }
        let e = cx.tys.ents[t as usize];
        is_prim_copy_kind(e[0])
            || (matches!(e[0], tk::ADT | tk::TUPLE | tk::ARRAY)
                && e[3] & concorde_ty::consts::tf::HAS_PARAM == 0
                && shared.copy_cached(cx, t, copy_memo))
    };
    let ty_of = |idx: usize| tb.ty.get(idx).copied().unwrap_or(0);
    let first_kid = |idx: u32| b.children(idx).find(|&c| b.kind[c as usize] != k::ATTR);
    let two_kids = |idx: u32| {
        let mut ch = b.children(idx).filter(|&c| b.kind[c as usize] != k::ATTR);
        (ch.next(), ch.next())
    };
    let is_mut_local_lhs = |lhs: u32| -> bool {
        b.kind[lhs as usize] == k::E_PATH
            && res::class(b.res[lhs as usize]) == res::LOCAL
            && is_mut_binding(b, alias_root_in(&b.alias, res::payload(b.res[lhs as usize])))
    };
    let is_place_base = |mut cur: u32| -> bool {
        for _ in 0..4 {
            let p = b.parent[cur as usize];
            if p == AST_NONE {
                return false;
            }
            match b.kind[p as usize] {
                k::E_PAREN if tb.adj.is_empty() || !tb.adj.contains_key(&cur) => cur = p,
                k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX | k::E_MATCH => return first_kid(p) == Some(cur),
                k::E_LET => return two_kids(p).1 == Some(cur),
                k::E_UNARY if b.flags[p as usize] & 3 == k::U_DEREF => return true,
                _ => return false,
            }
        }
        false
    };
    let mut has_shared_ref = false;
    let mut has_assign = false;
    let mut has_loop = false;
    let mut has_non_copy_local = false;
    let mut non_copy_locals = [0u32; 8];
    let mut n_non_copy_locals = 0usize;
    let mut has_carry_escape = tb.ret != 0 && shared.carries_fast(cx, tb.ret, carry_memo);
    for i in 0..n {
        let kd = b.kind[i];
        let fl = b.flags[i];
        let t = ty_of(i);
        if t != 0 && bad_ty(t) {
            return false;
        }
        let pt = tb.pexp.get(i).copied().unwrap_or(0);
        if pt != 0 && pt != t && bad_ty(pt) {
            return false;
        }
        match kd {
            k::E_FORMAT_ARGS | k::E_CLOSURE => return false,
            k::E_PATH | k::E_FIELD_INIT if kd == k::E_PATH || b.size[i] == 1 => {
                let r = b.res[i];
                if res::class(r) == res::LOCAL {
                    let d = alias_root_in(&b.alias, res::payload(r));
                    let mut lt = ty_of(d as usize);
                    if lt == 0 {
                        lt = tb.pexp.get(d as usize).copied().unwrap_or(0);
                    }
                    if (lt != 0 && !copy_ok(lt, copy_memo)) || (t != 0 && t != lt && !copy_ok(t, copy_memo)) {
                        has_non_copy_local = true;
                        if non_copy_locals[..n_non_copy_locals].contains(&d)
                            || n_non_copy_locals >= non_copy_locals.len()
                        {
                            return false;
                        }
                        non_copy_locals[n_non_copy_locals] = d;
                        n_non_copy_locals += 1;
                    }
                }
            }
            k::E_FIELD | k::E_TUPLE_FIELD => {
                if t != 0 && !copy_ok(t, copy_memo) && !is_place_base(i as u32) {
                    return false;
                }
            }
            k::E_STRUCT => {
                if fl & k::F_HAS_BASE != 0 && t != 0 && !copy_ok(t, copy_memo) {
                    return false;
                }
            }
            k::E_BINARY => {
                if (k::B_EQ..=k::B_GE).contains(&(fl & k::F_OP_MASK)) {
                    let (Some(lhs), Some(rhs)) = two_kids(i as u32) else { return false };
                    if tb.callee.contains_key(&(i as u32))
                        || !is_scalar_ty(cx, ty_of(lhs as usize))
                        || !is_scalar_ty(cx, ty_of(rhs as usize))
                    {
                        has_autoref_shared = true;
                    }
                }
            }
            k::E_ASSIGN => {
                let Some(lhs) = first_kid(i as u32) else { return false };
                if !is_mut_local_lhs(lhs) {
                    return false;
                }
                has_assign = true;
            }
            k::E_ASSIGN_OP => {
                if tb.callee.contains_key(&(i as u32)) {
                    return false;
                }
                let (Some(lhs), Some(rhs)) = two_kids(i as u32) else { return false };
                if !is_scalar_ty(cx, ty_of(lhs as usize))
                    || !is_scalar_ty(cx, ty_of(rhs as usize))
                    || !is_mut_local_lhs(lhs)
                {
                    return false;
                }
                has_assign = true;
            }
            k::E_REF => {
                if fl & k::F_REF_MUT != 0 {
                    return false;
                }
                if fl & k::F_REF_RAW == 0 {
                    has_shared_ref = true;
                }
            }
            k::E_INDEX => {
                if tb.callee.contains_key(&(i as u32)) {
                    return false;
                }
                let Some(c) = first_kid(i as u32) else { return false };
                let mut ct = ty_of(c as usize);
                if cx.tys.kind(ct) == tk::REF {
                    ct = cx.tys.pointee(ct).unwrap_or(0);
                }
                if !matches!(cx.tys.kind(ct), tk::ARRAY | tk::SLICE)
                    || (t != 0 && !copy_ok(t, copy_memo) && !is_place_base(i as u32))
                {
                    return false;
                }
            }
            k::E_METHOD => {
                if t == 0 || shared.carries_fast(cx, t, carry_memo) {
                    return false;
                }
                let Some(&(d, ref args)) = tb.callee.get(&(i as u32)) else { return false };
                let sr = shared.self_ref_cached(cx, d);
                if sr == 2 || (sr == 0 && args.first().is_some_and(|&a| cx.tys.kind(a) == tk::REF_MUT)) {
                    return false;
                }
                if sr == 1
                    || args.first().is_some_and(|&a| cx.tys.kind(a) == tk::REF)
                    || first_kid(i as u32)
                        .is_some_and(|c| matches!(cx.tys.kind(ty_of(c as usize)), tk::STR | tk::SLICE | tk::DYN))
                {
                    has_autoref_shared = true;
                }
            }
            k::E_UNARY if fl & 3 == k::U_DEREF => {
                let Some(c) = first_kid(i as u32) else { return false };
                if !matches!(cx.tys.kind(ty_of(c as usize)), tk::REF | tk::PTR_CONST | tk::PTR_MUT)
                    || (t != 0 && !copy_ok(t, copy_memo) && !is_place_base(i as u32))
                {
                    return false;
                }
            }
            k::E_BLOCK | k::E_IF | k::E_MATCH | k::E_LOOP | k::E_WHILE | k::E_FOR => {
                if kd == k::E_BLOCK && fl & (k::F_ASYNC | k::F_GEN) != 0 {
                    return false;
                }
                if matches!(kd, k::E_LOOP | k::E_WHILE | k::E_FOR) {
                    has_loop = true;
                }
                if t != 0 && shared.carries_fast(cx, t, carry_memo) {
                    has_carry_escape = true;
                }
            }
            k::STMT_LET if fl & k::F_LET_INIT == 0 => return false,
            k::PAT_IDENT | k::PAT_FIELD => {
                let is_bind = (kd == k::PAT_IDENT || b.size[i] == 1)
                    && b.res.get(i).is_some_and(|&r| r == 0 || res::class(r) == res::LOCAL);
                if !is_bind {
                    continue;
                }
                if fl & k::F_PAT_REF != 0 || matches!(tb.bm.get(i).copied(), Some(1 | 2)) {
                    return false;
                }
                let p = b.parent[i];
                if p != AST_NONE && b.kind[p as usize] != k::PARAM {
                    if (t != 0 && shared.carries_fast(cx, t, carry_memo))
                        || (pt != 0 && shared.carries_fast(cx, pt, carry_memo))
                    {
                        has_carry_escape = true;
                    }
                }
                if (t != 0 && !copy_ok(t, copy_memo)) || (pt != 0 && pt != t && !copy_ok(pt, copy_memo)) {
                    has_non_copy_local = true;
                    if fl & k::F_HAS_SUB != 0
                        || p == AST_NONE
                        || !matches!(b.kind[p as usize], k::PARAM | k::STMT_LET)
                    {
                        return false;
                    }
                }
            }
            k::SELF_PARAM => {
                if t != 0 && !copy_ok(t, copy_memo) {
                    has_non_copy_local = true;
                }
            }
            _ => {}
        }
        if (has_shared_ref && has_carry_escape)
            || ((has_shared_ref || has_autoref_shared) && (has_assign || has_non_copy_local))
            || (has_non_copy_local && (has_loop || has_assign))
        {
            return false;
        }
    }
    true
}
