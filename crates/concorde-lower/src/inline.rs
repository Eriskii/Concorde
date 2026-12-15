//! 100%-deterministic multi-tier `#[inline]` + "Free Fat-LTO" auto-inlining driven by [`crate::OptPolicy`].
//!
//! Each def's body is classified once per build into `(tier, has_panic, tiny_tail, pure_getter)` cached in
//! `Shared::attr_bits` (`0` = ineligible, `1` = `<= 24` nodes, `2` = `<= 64` nodes, `3` = `<= 96` nodes).
//! Call sites read their budgets solely from `Cx::opt_policy()` (single source of truth in `worklist.rs`):
//! - `--fast` (`FAST`): inlining disabled (`inline_max_depth == 0`).
//! - Default (`DEFAULT`): `<= 16`-node single-tail `#[inline]` (`LEAF_TINY_TAIL`, excluding `fold*`) + `<= 10`-node
//!   call/branch/arithmetic/index-free non-`#[inline]` getters (`LEAF_PURE_GETTER`), preserving 100% `m9` parity.
//! - Size (`OS`/`OZ`): `LEAF_TINY_TAIL` + `LEAF_PURE_GETTER` (including small `core`/`alloc` callers).
//! - Release (`O1..=O3`, `INTENSE_MIN..=250`) & `is_pm_host`: Tier-2/Tier-3 explicit `#[inline]` + Tier-1 Free Fat-LTO.

use crate::R;
use crate::expr::V;
use crate::fx::{Base, CloEnv, Fx, InlineFrame, Pl};
use crate::shared::ab;
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::Block;
use concorde_resolve::consts::{dk, res};
use concorde_ty::solve_cpu::tcx::FxMap;

const PM_MAX_DEPTH: usize = 4;
const PURE_GETTER_MAX_NODES: usize = 10;
const TINY_TAIL_MAX_NODES: usize = 16;
const TIER1_MAX_NODES: usize = 24;
const CLOSURE_MAX_NODES: usize = 32;
const COMBINATOR_MAX_NODES: usize = 64;
const TIER2_MAX_NODES: usize = 64;
const TIER3_MAX_NODES: usize = 96;
const CORE_MAX_DEPTH: usize = 2;
const CORE_MAX_CALLER: usize = 320;
const GENERIC_COMBINATOR_MAX_CALLER: usize = 256;
const GENERIC_CLOSURE_MAX_CALLER: usize = 512;
const BTREE_MAX_CALLER: usize = 1536;
const CORE_COMBINATOR_MAX_CALLER: usize = 160;
const PM_MAX_PARAMS: usize = 6;
const PM_MAX_STMTS: usize = 18;
const PM_MAX_BODY_KINDS: usize = 384;

/// Cached per-def inline eligibility summary (`Shared::attr_bits`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyInfo {
    pub tier: u32,
    pub has_panic: bool,
    pub tiny_tail: bool,
    pub pure_getter: bool,
    pub combinator: bool,
    pub poly_ptr_leaf: bool,
}

#[inline]
fn is_panic_or_backtrace_path(p: &str) -> bool {
    p.contains("panic") || p.contains("backtrace") || p.contains("unwrap_failed") || p.contains("expect_failed")
}

/// Whether `n` is `if false { ... }` (no `else`), e.g. an expanded `debug_assert!` when `debug_assertions` is off.
#[inline]
fn is_const_false_if(body: &concorde_check::ast::Body, n: u32) -> bool {
    if body.kind[n as usize] != k::E_IF || body.flags[n as usize] & k::F_HAS_ELSE != 0 {
        return false;
    }
    let Some(&cond) = body.kid_list(n).first() else {
        return false;
    };
    let mut c = cond;
    while body.kind[c as usize] == k::E_PAREN {
        let Some(&inner) = body.kid_list(c).first() else {
            return false;
        };
        c = inner;
    }
    body.kind[c as usize] == k::E_LIT
        && body.lit[c as usize] == concorde_check::ast::lit::BOOL
        && body.litval[c as usize] == 0
}

/// Checks whether a candidate non-`#[inline]` Tier-1 body calls or references any panic/backtrace/unwrap helper,
/// keeping `m9` (`RUST_BACKTRACE=1`) panic call stacks 100% identical to `rustc`.
fn body_has_panic_or_backtrace(cx: &crate::cx::Cx<'_>, tb: &TypedBody) -> bool {
    let body = &tb.body;
    let mut n = 0usize;
    while n < body.len() {
        // Zero-sized `const { assert!(...) }` and dead `if false { ... }` (`debug_assert!` when off) never run.
        if (body.kind[n] == k::E_BLOCK
            && body.flags[n] & k::F_CONST != 0
            && tb.ty.get(n).copied() == Some(concorde_ty::consts::ty::UNIT))
            || is_const_false_if(body, n as u32)
        {
            n = (body.end(n as u32) as usize).max(n + 1);
            continue;
        }
        match body.kind[n] {
            k::E_PATH => {
                let r = body.res[n];
                if res::class(r) == res::DEF && is_panic_or_backtrace_path(cx.path_str(res::payload(r))) {
                    return true;
                }
            }
            k::E_METHOD => {
                if let Some(sym) = cx.f.syms.get(body.payload[n] as usize)
                    && (sym.contains("panic")
                        || sym.contains("unwrap")
                        || sym.contains("expect")
                        || sym.contains("backtrace"))
                {
                    return true;
                }
            }
            _ => {}
        }
        n += 1;
    }
    false
}

/// Known layout/pointer-only `core` helpers whose behavior is identical across all concrete sized thin pointer/ref
/// arguments (`*const T -> *const u8`, `&T -> &u8`, etc.): zero `TypeId`/`type_name`, zero trait dispatch on `T`.
#[inline]
fn is_safe_poly_ptr_builtin(path: &str) -> bool {
    let name = path.rsplit("::").next().unwrap_or("");
    if path.starts_with("core::ptr::non_null::") {
        matches!(
            name,
            "as_ptr"
                | "as_ref"
                | "as_mut"
                | "new_unchecked"
                | "new"
                | "cast"
                | "dangling"
                | "add"
                | "sub"
                | "offset"
                | "byte_add"
                | "byte_sub"
                | "byte_offset"
                | "addr"
                | "from_ref"
                | "from_mut"
        )
    } else if path.starts_with("core::ptr::const_ptr::") || path.starts_with("core::ptr::mut_ptr::") {
        matches!(
            name,
            "add"
                | "sub"
                | "offset"
                | "wrapping_add"
                | "wrapping_sub"
                | "wrapping_offset"
                | "byte_add"
                | "byte_sub"
                | "byte_offset"
                | "wrapping_byte_add"
                | "wrapping_byte_sub"
                | "wrapping_byte_offset"
                | "is_null"
                | "cast"
                | "cast_const"
                | "cast_mut"
                | "addr"
                | "with_addr"
        )
    } else if path.starts_with("core::ptr::") {
        matches!(
            name,
            "null"
                | "null_mut"
                | "dangling"
                | "dangling_mut"
                | "from_ref"
                | "from_mut"
                | "addr_eq"
                | "slice_from_raw_parts"
                | "slice_from_raw_parts_mut"
        )
    } else if path.starts_with("core::mem::manually_drop::") {
        matches!(name, "new" | "into_inner")
    } else if path.starts_with("core::mem::maybe_uninit::") {
        matches!(name, "new" | "as_ptr" | "as_mut_ptr" | "assume_init")
    } else if path.starts_with("core::slice::") {
        matches!(
            name,
            "len"
                | "is_empty"
                | "as_ptr"
                | "as_mut_ptr"
                | "as_ptr_range"
                | "as_mut_ptr_range"
                | "from_raw_parts"
                | "from_raw_parts_mut"
        )
    } else if path.starts_with("core::option::") {
        matches!(name, "is_some" | "is_none" | "as_ref" | "as_mut")
    } else if path.starts_with("core::result::") {
        matches!(name, "is_ok" | "is_err" | "as_ref" | "as_mut")
    } else if path.starts_with("core::hint::") {
        matches!(name, "likely" | "unlikely" | "cold_path" | "unreachable_unchecked")
    } else {
        false
    }
}

/// Checks def-level header & predicate preconditions shared by pure-getter and widened `POLY_PTR_LEAF` checks.
fn def_poly_ptr_header_ok(cx: &mut crate::cx::Cx<'_>, def: u32) -> bool {
    if (def as usize) >= cx.w.defs.len() || cx.w.pred_count.get(def as usize).copied().unwrap_or(1) != 0 {
        return false;
    }
    let parent = cx.w.parent(def);
    let pk = cx.w.kind(parent);
    if pk == dk::TRAIT
        || (pk == dk::IMPL
            && (cx.w.pred_count.get(parent as usize).copied().unwrap_or(1) != 0
                || cx.w.impl_trait.get(parent as usize).copied().unwrap_or(concorde_ty::consts::NONE)
                    != concorde_ty::consts::NONE))
    {
        return false;
    }
    let _ = cx.item_attr(def, "no_mangle");
    cx.sh.bits(def) & (ab::H_NO_MANGLE | ab::H_EXPORT_NAME | ab::H_STD_INTERNAL | ab::H_INTRINSIC) == 0
        && !cx.track_caller(def)
}

/// Checks whether a `pure_getter` body satisfies `POLY_PTR_LEAF` (zero calls, zero `Adj::Unsize`, local/ctor paths).
fn body_is_poly_ptr_pure(cx: &mut crate::cx::Cx<'_>, def: u32, tb: &TypedBody) -> bool {
    if !def_poly_ptr_header_ok(cx, def) {
        return false;
    }
    if tb.adj.values().any(|adjs| adjs.iter().any(|a| matches!(a, Adj::Unsize))) {
        return false;
    }
    let body = &tb.body;
    for n in 0..body.len() {
        if body.kind[n] == k::E_PATH {
            let r = body.res[n];
            match res::class(r) {
                res::LOCAL => {}
                res::DEF if matches!(cx.w.kind(res::payload(r)), dk::STRUCT | dk::VARIANT) => {}
                _ => return false,
            }
        }
    }
    true
}

/// Deterministic 1-hop check whether `cdef` is safe to call from a widened `POLY_PTR_LEAF` body (no dependence on
/// shard evaluation order -> 100% `CONCORDE_CHAOS` bit-identical).
fn is_safe_poly_callee(cx: &mut crate::cx::Cx<'_>, caller_def: u32, cdef: u32) -> bool {
    if cdef == caller_def || (cdef as usize) >= cx.w.defs.len() {
        return false;
    }
    if is_safe_poly_ptr_builtin(cx.path_str(cdef)) {
        return true;
    }
    let Some(ctb) = cx.sess.body(cdef) else {
        return false;
    };
    let (_, _, pure_getter, _) = classify_body_info(&ctb);
    pure_getter && body_is_poly_ptr_pure(cx, cdef, &ctb)
}

/// Checks whether `def`'s body is eligible for pre-lowering thin-pointer polymorphization (`ab::POLY_PTR_LEAF`):
/// either a call-free `pure_getter` leaf OR a `<= 80`-node panic-free, predicate-free, non-reflecting pointer/slice
/// helper (including internal `while`/`loop`/`if`/`match`) whose calls only target safe pointer builtins or 1-hop
/// pure-getter `POLY_PTR_LEAF` functions.
fn body_is_poly_ptr_leaf(cx: &mut crate::cx::Cx<'_>, def: u32, tb: &TypedBody, pure_getter: bool) -> bool {
    if pure_getter {
        return body_is_poly_ptr_pure(cx, def, tb);
    }
    if tb.unsupported.is_some()
        || !tb.closures.is_empty()
        || tb.body.len() > 256
        || !def_poly_ptr_header_ok(cx, def)
        || body_has_panic_or_backtrace(cx, tb)
    {
        return false;
    }
    if tb.adj.values().any(|adjs| {
        adjs.iter()
            .any(|a| matches!(a, Adj::Unsize | Adj::Deref { overloaded: true }))
    }) {
        return false;
    }
    let body = &tb.body;
    let mut counted = 0usize;
    for n in 0..body.len() {
        let kd = body.kind[n];
        if !is_syntax_only_kind(kd) {
            counted += 1;
            if counted > 80 {
                return false;
            }
        }
        // Guard EVERY overloaded operator / index / method callee recorded by the type checker!
        if let Some(&(cdef, _)) = tb.callee.get(&(n as u32))
            && !is_safe_poly_callee(cx, def, cdef)
        {
            return false;
        }
        match kd {
            k::E_CLOSURE
            | k::E_YIELD
            | k::E_AWAIT
            | k::E_TRY
            | k::E_FORMAT_ARGS
            | k::E_BUILTIN
            | k::E_BECOME
            | k::E_FOR => return false,
            k::E_BLOCK if body.flags[n] & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY) != 0 => return false,
            k::E_METHOD => {
                if !tb.callee.contains_key(&(n as u32)) {
                    return false;
                }
            }
            k::E_CALL => {
                let ks = body.kid_list(n as u32);
                let Some(&callee) = ks.first() else {
                    return false;
                };
                if body.kind[callee as usize] != k::E_PATH {
                    return false;
                }
                let r = body.res[callee as usize];
                if res::class(r) != res::DEF {
                    return false;
                }
                let cdef = res::payload(r);
                if !matches!(cx.w.kind(cdef), dk::STRUCT | dk::VARIANT) && !is_safe_poly_callee(cx, def, cdef) {
                    return false;
                }
            }
            k::E_PATH => {
                let r = body.res[n];
                match res::class(r) {
                    res::LOCAL => {}
                    res::DEF if matches!(cx.w.kind(res::payload(r)), dk::STRUCT | dk::VARIANT) => {}
                    res::DEF if matches!(cx.w.kind(res::payload(r)), dk::FN | dk::ASSOC_FN) => {
                        let p = body.parent[n];
                        if p == u32::MAX
                            || body.kind[p as usize] != k::E_CALL
                            || body.kid_list(p).first() != Some(&(n as u32))
                        {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            _ => {}
        }
    }
    true
}

impl crate::cx::Cx<'_> {
    /// Cached per-def [`BodyInfo`] (`0` = ineligible, `1` = `<= 24` nodes, `2` = `<= 64` nodes, `3` = `<= 96` nodes;
    /// `tiny_tail` = single-tail, loop/return-free `<= 16`-node expression; `pure_getter` = call/branch/arithmetic/
    /// index-free `<= 10`-node single-tail getter/wrapper; `combinator` = loop-free `<= 40`-node combinator;
    /// `poly_ptr_leaf` = predicate-free, panic-free `<= 80`-node pointer helper eligible for pointer polymorphization).
    pub fn inline_body_info(&mut self, def: u32, tb: &TypedBody) -> BodyInfo {
        let bits = self.sh.bits(def);
        if bits & ab::LEAF_KNOWN != 0 {
            return BodyInfo {
                tier: (bits & ab::LEAF_TIER_MASK) >> ab::LEAF_TIER_SHIFT,
                has_panic: (bits & ab::LEAF_HAS_PANIC) != 0,
                tiny_tail: (bits & ab::LEAF_TINY_TAIL) != 0,
                pure_getter: (bits & ab::LEAF_PURE_GETTER) != 0,
                combinator: (bits & ab::LEAF_COMBINATOR) != 0,
                poly_ptr_leaf: (bits & ab::POLY_PTR_LEAF) != 0,
            };
        }
        let (tier, tiny_tail, pure_getter, combinator) = classify_body_info(tb);
        let has_panic = (tier == 1 || combinator) && !pure_getter && body_has_panic_or_backtrace(self, tb);
        let poly_ptr_leaf = !has_panic && body_is_poly_ptr_leaf(self, def, tb, pure_getter);
        self.sh.set_bits(
            def,
            ab::LEAF_KNOWN
                | (tier << ab::LEAF_TIER_SHIFT)
                | if has_panic { ab::LEAF_HAS_PANIC } else { 0 }
                | if tiny_tail { ab::LEAF_TINY_TAIL } else { 0 }
                | if pure_getter { ab::LEAF_PURE_GETTER } else { 0 }
                | if combinator { ab::LEAF_COMBINATOR } else { 0 }
                | if poly_ptr_leaf { ab::POLY_PTR_LEAF } else { 0 },
        );
        BodyInfo { tier, has_panic, tiny_tail, pure_getter, combinator, poly_ptr_leaf }
    }
}

/// Checks whether a parameter list has only simple `self` or plain `PAT_IDENT` bindings (at most `PM_MAX_PARAMS`).
fn check_simple_params(tb: &TypedBody) -> bool {
    let body = &tb.body;
    if let Some(pn) = body.first_of(0, k::PARAMS) {
        let mut np = 0usize;
        for c in body.kids(pn) {
            np += 1;
            if np > PM_MAX_PARAMS {
                return false;
            }
            let ck = body.kind[c as usize];
            if ck == k::SELF_PARAM {
                continue;
            }
            if ck != k::PARAM || body.flags[c as usize] & k::F_VARIADIC != 0 {
                return false;
            }
            let pk = body.kid_list(c);
            let Some(&pat) = pk.first() else { return false };
            if body.kind[pat as usize] != k::PAT_IDENT
                || body.res[pat as usize] != 0
                || body.flags[pat as usize] & (k::F_HAS_SUB | k::F_PAT_REF) != 0
            {
                return false;
            }
        }
    }
    true
}

#[inline]
fn is_syntax_only_kind(kd: u16) -> bool {
    matches!(
        kd,
        k::ATTR
            | k::LIFETIME
            | k::PATH_SEG
            | k::GENERIC_ARGS
            | k::ASSOC_BINDING
            | k::TY_PATH
            | k::TY_REF
            | k::TY_PTR
            | k::TY_TUPLE
            | k::TY_ARRAY
            | k::TY_SLICE
            | k::TY_NEVER
            | k::TY_INFER
            | k::TY_FN
            | k::TY_DYN
            | k::TY_IMPL
            | k::TY_PAREN
    )
}

/// Classifies `tb` into `(tier, tiny_tail, pure_getter, combinator)` (`0` = ineligible, `1` = `<= 24` nodes, `2` =
/// `<= 64` nodes, `3` = `<= 96` nodes; `tiny_tail` = single-tail, loop/return/try-free `<= 16`-node body;
/// `pure_getter` = call/branch/arithmetic/index/overloaded-deref-free `<= 10`-node single-tail getter/wrapper;
/// `combinator` = loop-free `<= 40`-node body for user/Cargo-crate `#[inline]` combinator elision in Default `-O0`).
fn classify_body_info(tb: &TypedBody) -> (u32, bool, bool, bool) {
    if tb.unsupported.is_some() || !tb.closures.is_empty() || tb.body.kind.len() > PM_MAX_BODY_KINDS {
        return (0, false, false, false);
    }
    if !check_simple_params(tb) {
        return (0, false, false, false);
    }
    let body = &tb.body;
    let Some(block) = body.kids(0).into_iter().rev().find(|&c| body.kind[c as usize] == k::E_BLOCK) else {
        return (0, false, false, false);
    };
    if body.flags[block as usize] != 0 || tb.adj.contains_key(&block) {
        return (0, false, false, false);
    }
    let bkids = body.kid_list(block);
    if bkids.is_empty() || bkids.len() > PM_MAX_STMTS {
        return (0, false, false, false);
    }
    let mut is_single_tail = bkids.len() == 1 && body.kind[bkids[0] as usize] == k::STMT_EXPR;
    let mut is_pure_getter = is_single_tail;
    let mut has_loop = false;
    let mut stack = [0u32; 384];
    let mut top = 0usize;
    for c in bkids {
        if !matches!(body.kind[c as usize], k::STMT_EXPR | k::STMT_SEMI | k::STMT_LET) || top >= stack.len() {
            return (0, false, false, false);
        }
        stack[top] = c;
        top += 1;
    }
    let mut count = 0usize;
    while top > 0 {
        top -= 1;
        let n = stack[top];
        let kd = body.kind[n as usize];
        if is_syntax_only_kind(kd) {
            continue;
        }
        count += 1;
        if count > TIER3_MAX_NODES {
            return (0, false, false, false);
        }
        if matches!(kd, k::E_FOR | k::E_WHILE | k::E_LOOP) {
            has_loop = true;
            is_single_tail = false;
        } else if matches!(kd, k::E_RETURN | k::E_TRY | k::E_BREAK | k::E_CONTINUE | k::STMT_LET) {
            is_single_tail = false;
        }
        if is_pure_getter
            && (!matches!(
                kd,
                k::E_BLOCK
                    | k::STMT_EXPR
                    | k::E_PATH
                    | k::E_LIT
                    | k::E_PAREN
                    | k::E_FIELD
                    | k::E_TUPLE_FIELD
                    | k::E_REF
                    | k::E_CAST
                    | k::E_TUPLE
                    | k::E_STRUCT
                    | k::E_FIELD_INIT
                    | k::E_ARRAY
            ) || tb
                .adj
                .get(&n)
                .is_some_and(|adjs| adjs.iter().any(|a| matches!(a, Adj::Deref { overloaded: true }))))
        {
            is_pure_getter = false;
        }
        let fl = body.flags[n as usize];
        match kd {
            k::E_BLOCK => {
                // Zero-sized `const { assert!(...) }` (e.g. `alloc::collections::btree::node::Handle::descend`) is a
                // pure compile-time check (`expr_ctl.rs` lowers it to `V::Zst`) — treat as a 1-node no-op.
                if fl & k::F_CONST != 0
                    && fl & (k::F_ASYNC | k::F_GEN | k::F_TRY | k::F_BLOCK_LABEL) == 0
                    && tb.ty.get(n as usize).copied() == Some(concorde_ty::consts::ty::UNIT)
                {
                    continue;
                }
                if fl & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY | k::F_BLOCK_LABEL) != 0 {
                    return (0, false, false, false);
                }
                let ks = body.kid_list(n);
                if top + ks.len() > stack.len() {
                    return (0, false, false, false);
                }
                for c in ks {
                    if !matches!(body.kind[c as usize], k::STMT_EXPR | k::STMT_SEMI | k::STMT_LET) {
                        return (0, false, false, false);
                    }
                    stack[top] = c;
                    top += 1;
                }
            }
            k::STMT_EXPR | k::STMT_SEMI => {
                let ks = body.kid_list(n);
                if ks.len() > 1 || top + ks.len() > stack.len() {
                    return (0, false, false, false);
                }
                for c in ks {
                    stack[top] = c;
                    top += 1;
                }
            }
            k::STMT_LET => {
                if fl & k::F_SUPER != 0 || fl & k::F_LET_INIT == 0 {
                    return (0, false, false, false);
                }
                let ks = body.kid_list(n);
                let Some(&pat) = ks.first() else { return (0, false, false, false) };
                let idx = if fl & k::F_HAS_TY != 0 { 2 } else { 1 };
                let Some(&init) = ks.get(idx) else { return (0, false, false, false) };
                if fl & k::F_LET_ELSE != 0 {
                    let Some(&else_blk) = ks.get(idx + 1) else { return (0, false, false, false) };
                    if ks.len() != idx + 2 || top + 3 > stack.len() {
                        return (0, false, false, false);
                    }
                    stack[top] = pat;
                    stack[top + 1] = init;
                    stack[top + 2] = else_blk;
                    top += 3;
                } else {
                    let simple_ident = |p: u32| {
                        body.kind[p as usize] == k::PAT_IDENT
                            && body.res[p as usize] == 0
                            && body.flags[p as usize] & (k::F_HAS_SUB | k::F_PAT_REF) == 0
                    };
                    let pat_ok = simple_ident(pat)
                        || body.kind[pat as usize] == k::PAT_WILD
                        || (body.kind[pat as usize] == k::PAT_TUPLE
                            && body
                                .kid_list(pat)
                                .iter()
                                .all(|&c| simple_ident(c) || body.kind[c as usize] == k::PAT_WILD));
                    if !pat_ok || top >= stack.len() {
                        return (0, false, false, false);
                    }
                    stack[top] = init;
                    top += 1;
                }
            }
            k::ARM => {
                if fl & k::F_HAS_GUARD != 0 {
                    return (0, false, false, false);
                }
                let ks = body.kid_list(n);
                if top + ks.len() > stack.len() {
                    return (0, false, false, false);
                }
                for c in ks {
                    stack[top] = c;
                    top += 1;
                }
            }
            k::PAT_IDENT => {
                if fl & k::F_HAS_SUB != 0 {
                    return (0, false, false, false);
                }
            }
            k::E_IF if is_const_false_if(body, n) => {
                // Dead `if false { ... }` (`debug_assert!` with `debug_assertions` off) is elided by `expr_ctl.rs`.
            }
            k::E_PATH
            | k::E_LIT
            | k::E_PAREN
            | k::E_FIELD
            | k::E_TUPLE_FIELD
            | k::E_REF
            | k::E_UNARY
            | k::E_BINARY
            | k::E_CAST
            | k::E_TUPLE
            | k::E_STRUCT
            | k::E_FIELD_INIT
            | k::E_ARRAY
            | k::E_INDEX
            | k::E_RANGE
            | k::E_CALL
            | k::E_METHOD
            | k::E_IF
            | k::E_MATCH
            | k::E_RETURN
            | k::E_TRY
            | k::E_FOR
            | k::E_WHILE
            | k::E_LOOP
            | k::E_BREAK
            | k::E_CONTINUE
            | k::E_ASSIGN
            | k::E_ASSIGN_OP
            | k::PAT_WILD
            | k::PAT_PATH
            | k::PAT_TUPLE_STRUCT
            | k::PAT_STRUCT
            | k::PAT_FIELD
            | k::PAT_TUPLE
            | k::PAT_LIT
            | k::PAT_PAREN
            | k::PAT_REF
            | k::PAT_REST => {
                let ks = body.kid_list(n);
                if top + ks.len() > stack.len() {
                    return (0, false, false, false);
                }
                for c in ks {
                    stack[top] = c;
                    top += 1;
                }
            }
            _ => return (0, false, false, false),
        }
    }
    let tier = if count <= TIER1_MAX_NODES {
        1
    } else if count <= TIER2_MAX_NODES {
        2
    } else {
        3
    };
    (
        tier,
        is_single_tail && count <= TINY_TAIL_MAX_NODES,
        is_pure_getter && count <= PURE_GETTER_MAX_NODES,
        !has_loop && count <= COMBINATOR_MAX_NODES,
    )
}

#[cfg(test)]
fn classify_body(tb: &TypedBody) -> u32 {
    classify_body_info(tb).0
}

/// Returns whether binding node `bnode` has its own address taken (`&param` / `&mut param` / autoref borrow) or is
/// directly assigned to (`param = ...` / `param += ...`) anywhere in `root` (zero heap allocations).
fn param_slot_addressed(tb: &TypedBody, root: u32, bnode: u32) -> bool {
    let body = &tb.body;
    let mut stack = [0u32; 384];
    let mut top = 1usize;
    stack[0] = root;
    while top > 0 {
        top -= 1;
        let n = stack[top];
        let kd = body.kind[n as usize];
        if kd == k::E_PATH {
            let r = body.res[n as usize];
            if res::class(r) == res::LOCAL && res::payload(r) == bnode {
                // Direct borrow or overloaded-deref adjustment before any builtin deref.
                if let Some(adjs) = tb.adj.get(&n)
                    && adjs
                        .iter()
                        .take_while(|a| !matches!(a, Adj::Deref { overloaded: false }))
                        .any(|a| matches!(a, Adj::Borrow { .. } | Adj::Deref { overloaded: true }))
                {
                    return true;
                }
                // Operand of `&param` / `&mut param` / `&raw param` or LHS of `param = ...` (through parens/fields).
                let mut cur = n;
                loop {
                    let p = body.parent[cur as usize];
                    if p == u32::MAX {
                        break;
                    }
                    match body.kind[p as usize] {
                        k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD => {
                            // If `cur` derefs before projecting (e.g. `(&self).field`), it borrows/mutates the
                            // pointee, not `self`'s stack slot.
                            if tb.adj.get(&cur).is_some_and(|a| matches!(a.first(), Some(Adj::Deref { .. }))) {
                                break;
                            }
                            cur = p;
                        }
                        k::E_REF => return true,
                        k::E_ASSIGN | k::E_ASSIGN_OP => {
                            if body.kid_list(p).first() == Some(&cur) {
                                return true;
                            }
                            break;
                        }
                        _ => break,
                    }
                }
            }
            continue;
        }
        for c in body.kid_list(n) {
            if top >= stack.len() {
                return true;
            }
            stack[top] = c;
            top += 1;
        }
    }
    false
}

/// Whether `def` is already active in `frames[..depth]` (cycle guard for recursive inlining).
#[inline]
fn inline_stack_has_def(frames: &[InlineFrame; PM_MAX_DEPTH], depth: usize, def: u32) -> bool {
    frames[..depth].iter().any(|f| f.def == def)
}

/// Returns the innermost active inline frame (`None` when lowering the outer caller).
#[inline]
fn active_inline_frame(frames: &[InlineFrame; PM_MAX_DEPTH], depth: u8) -> Option<InlineFrame> {
    (depth > 0).then(|| frames[depth as usize - 1])
}

impl Fx<'_, '_, '_> {
    /// Emits an early return of `v` from the innermost active inlined callee: stores `v` into the callee's `ret_dst`
    /// (respecting `parts_in` drop-before-store order), drops only the callee's own scopes/temporaries/partial args,
    /// and jumps to `exit_blk` (preserving the outer caller's control flow). Used by both `E_RETURN` and `E_TRY` (`?`).
    pub(crate) fn emit_inline_return_val(&mut self, v: Option<V>) -> R<()> {
        let frame = active_inline_frame(&self.inline_frames, self.inline_depth)
            .ok_or("emit_inline_return_val without active inline frame")?;
        if let Some(v) = v
            && let Some(d) = frame.ret_dst
        {
            let rtl = self.tl(frame.ret_ty)?;
            if self.parts_in(d, rtl.size) {
                self.drop_exit(frame.scope_depth, frame.marks)?;
                self.store_v(d, v, &rtl);
            } else {
                self.store_v(d, v, &rtl);
                self.drop_exit(frame.scope_depth, frame.marks)?;
            }
        } else {
            self.drop_exit(frame.scope_depth, frame.marks)?;
        }
        self.goto(frame.exit_blk);
        Ok(())
    }

    /// Lowers `return [expr]` inside an active inlined callee (`emit_inline_return_val`).
    pub(crate) fn inline_return_expr(&mut self, n: u32) -> R<V> {
        let frame = active_inline_frame(&self.inline_frames, self.inline_depth)
            .ok_or("inline_return_expr without active inline frame")?;
        let val = if self.fl(n) & k::F_HAS_VALUE != 0 {
            let rtl = self.tl(frame.ret_ty)?;
            let eval_dst = frame.ret_dst.filter(|&d| !self.parts_in(d, rtl.size));
            let (v, _) = self.expr_dest(self.kids(n)[0], eval_dst)?;
            Some(v)
        } else {
            None
        };
        self.emit_inline_return_val(val)?;
        Ok(V::Zst)
    }

    /// Attempts to inline an eligible callee `d<a..>(vals) -> ret` directly into the caller's `FuncBuilder`, driven
    /// solely by the centralized [`crate::OptPolicy`] (100% deterministic across shard counts).
    pub fn try_inline_leaf(&mut self, d: u32, a: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let policy = self.cx.opt_policy();
        if policy.inline_max_depth == 0 {
            return Ok(None);
        }
        let is_btree_caller = !self.args.is_empty()
            && self.cx.in_core_or_alloc(self.tb.def)
            && self.cx.path_str(self.tb.def).starts_with("alloc::collections::btree::");
        let mut core_comb_only = false;
        let (max_inline_tier, max_depth, max_caller) = if self.cx.is_pm_host || self.inline_root_user {
            (policy.inline_attr_tier as u32, policy.inline_max_depth as usize, policy.inline_user_max_caller as usize)
        } else if !self.args.is_empty()
            && self.tb.body.kind.len()
                <= if is_btree_caller {
                    (policy.inline_generic_max_caller as usize).max(BTREE_MAX_CALLER)
                } else {
                    policy.inline_generic_max_caller as usize
                }
        {
            (
                policy.inline_attr_tier as u32,
                policy.inline_max_depth as usize,
                if is_btree_caller {
                    (policy.inline_generic_max_caller as usize).max(BTREE_MAX_CALLER)
                } else {
                    policy.inline_generic_max_caller as usize
                },
            )
        } else if policy.inline_core_small
            && self.cx.in_core_or_alloc(self.tb.def)
            && self.tb.body.kind.len() <= CORE_MAX_CALLER
        {
            (
                policy.inline_attr_tier.min(1) as u32,
                (policy.inline_max_depth as usize).min(CORE_MAX_DEPTH),
                CORE_MAX_CALLER,
            )
        } else if policy.inline_user_combinator
            && self.inline_depth == 0
            && self.cx.in_core_or_alloc(self.tb.def)
            && self.tb.body.kind.len() <= CORE_COMBINATOR_MAX_CALLER
        {
            core_comb_only = true;
            (policy.inline_attr_tier as u32, 1, CORE_COMBINATOR_MAX_CALLER)
        } else {
            return Ok(None);
        };
        let depth = self.inline_depth as usize;
        let btree_callee = self.cx.in_core_or_alloc(d) && self.cx.path_str(d).starts_with("alloc::collections::btree::");
        let eff_max_depth = if btree_callee && !core_comb_only && policy.inline_auto_mode == 1 {
            max_depth.max(4).min(self.inline_frames.len())
        } else {
            max_depth
        };
        if self.cx.ceval.mode
            || self.coro.is_some()
            || self.promote
            || self.cx.small_reserve > 0
            || self.cx.inh_ctx
            || vals.len() > PM_MAX_PARAMS
            || depth >= eff_max_depth
            || self.tb.body.kind.len() > max_caller
            || (self.become_call.is_some() && self.become_call == self.cur_call)
            || inline_stack_has_def(&self.inline_frames, depth, d)
        {
            return Ok(None);
        }
        // Populate `ab::HEADER` once per def (deterministic across shards) and read all header flags in one load.
        let _ = self.cx.item_attr(d, "inline");
        let bits = self.cx.sh.bits(d);
        if bits & (ab::H_INLINE_NEVER | ab::H_COLD) != 0 {
            return Ok(None);
        }
        let has_inline = (bits & ab::H_INLINE) != 0;
        let has_inline_always = (bits & ab::H_INLINE_ALWAYS) != 0;
        // Demand-only user/Cargo-crate, small-generic (`<= 256`-node, depth < 2: unlocks `Range::next -> spec_next` &
        // `Iter::next -> post_inc_start`), and small `core`/`alloc` (`<= 160`-node, depth 0) combinator elision.
        let user_combinator = policy.inline_user_combinator
            && ((self.inline_root_user && depth < 2)
                || (depth < 2
                    && !self.args.is_empty()
                    && (is_btree_caller || self.tb.body.kind.len() <= GENERIC_COMBINATOR_MAX_CALLER))
                || core_comb_only);
        let btree_auto = !has_inline
            && !core_comb_only
            && policy.inline_auto_mode == 1
            && depth < eff_max_depth
            && btree_callee;
        let (max_tier, need_tiny, allow_combinator, need_pure_getter) = if has_inline {
            if max_inline_tier == 0 {
                return Ok(None);
            }
            if policy.inline_attr_tiny_only && user_combinator {
                // Keep non-generic `core`/`alloc` (`core_comb_only`) capped at tier 1 (`<= 24` nodes) so `std`
                // compile time stays `<= 0 ms`, while user/generic callers allow up to tier 2 (`<= 64`, `Iter::next`).
                let cap = if core_comb_only { max_inline_tier } else { max_inline_tier.max(2) };
                (cap, false, true, false)
            } else {
                (max_inline_tier, policy.inline_attr_tiny_only, false, false)
            }
        } else {
            if core_comb_only || policy.inline_auto_mode == 0 {
                return Ok(None);
            }
            if bits & (ab::H_NO_MANGLE | ab::H_EXPORT_NAME | ab::H_STD_INTERNAL) != 0 {
                return Ok(None);
            }
            if btree_auto {
                (if depth < 2 { 2u32 } else { 1u32 }, false, true, false)
            } else {
                (1u32, false, false, policy.inline_auto_mode == 1)
            }
        };
        // Fast-reject cached ineligible callees before touching def name/path strings (95%+ of repeated calls).
        if bits & ab::LEAF_KNOWN != 0 {
            let tier = (bits & ab::LEAF_TIER_MASK) >> ab::LEAF_TIER_SHIFT;
            let tiny_ok = (bits & ab::LEAF_TINY_TAIL) != 0;
            let comb_ok = (bits & ab::LEAF_COMBINATOR) != 0 && (bits & ab::LEAF_HAS_PANIC) == 0;
            if tier == 0
                || tier > max_tier
                || (need_tiny && !tiny_ok)
                || (core_comb_only && !comb_ok)
                || (allow_combinator && !tiny_ok && !comb_ok)
                || (need_pure_getter && (bits & ab::LEAF_PURE_GETTER) == 0)
                || (!has_inline && (bits & ab::LEAF_HAS_PANIC) != 0)
            {
                return Ok(None);
            }
        }
        if has_inline {
            if (need_tiny || allow_combinator)
                && matches!(self.cx.name_str(d), "fold" | "try_fold" | "rfold" | "try_rfold")
            {
                return Ok(None);
            }
            if allow_combinator
                && (is_panic_or_backtrace_path(self.cx.path_str(d))
                    || (core_comb_only && is_panic_or_backtrace_path(self.cx.path_str(self.tb.def))))
            {
                return Ok(None);
            }
        } else {
            if self.cx.name_str(d) == "drop" && self.cx.w.kind(self.cx.w.parent(d)) == dk::IMPL {
                return Ok(None);
            }
            if is_panic_or_backtrace_path(self.cx.path_str(d)) {
                return Ok(None);
            }
        }
        // Only inline already-checked bodies (Session is closed before lowering, so `sess.body(d)` is immutable).
        let Some(tb) = self.cx.sess.body(d) else {
            return Ok(None);
        };
        let info = self.cx.inline_body_info(d, &tb);
        if info.tier == 0
            || info.tier > max_tier
            || (need_tiny && !info.tiny_tail)
            || (core_comb_only && !(info.combinator && !info.has_panic))
            || (allow_combinator && !info.tiny_tail && !(info.combinator && !info.has_panic))
            || (need_pure_getter && !info.pure_getter)
            || (!has_inline && info.has_panic)
        {
            return Ok(None);
        }
        let callee_tc = self.cx.track_caller(d);
        let safe_tc_unchecked = callee_tc
            && has_inline
            && !info.has_panic
            && self.cx.in_core_or_alloc(d)
            && matches!(self.cx.name_str(d), "get_unchecked" | "get_unchecked_mut");
        // Match rustc -O0 backtrace frames (`m9`): inline `#[track_caller]` callees only when explicitly `#[inline(always)]`
        // (e.g. `Option::unwrap`), explicitly `#[inline]` on `is_pm_host`, or panic-free `core` `get_unchecked(_mut)`,
        // forwarding caller `Location` (never inside Default `-O0` small `core`/`alloc` combinator elision).
        if (callee_tc && (core_comb_only || !(has_inline && (self.cx.is_pm_host || has_inline_always || safe_tc_unchecked))))
            || (self.nounwind && !self.cx.cannot_unwind(d))
            || self.cx.legacy_const_generics(d).is_some()
        {
            return Ok(None);
        }
        // Zero-alloc overflow-check & crate-context parity check (`self.cx.inh_ctx` is false here).
        let krate = self.cx.f.krate.get(d as usize).copied().unwrap_or(u32::MAX);
        let own_ovf = self.cx.user_crate_ovf(krate);
        if a.is_empty() && own_ovf.is_some_and(|o| o != self.cx.user_ovf) {
            return Ok(None);
        }
        let callee_ovf = match own_ovf {
            Some(o) => o,
            None => self.cx.user_ovf || !self.cx.has_attr(d, "rustc_inherit_overflow_checks"),
        };
        if callee_ovf != self.cx.ovf {
            return Ok(None);
        }
        // Check callee signature matches the call's monomorphized argument and return types exactly.
        let sig = self.cx.w.ty_of.get(d as usize).copied().unwrap_or(0);
        if sig == 0 || self.cx.tkind(sig) != concorde_ty::consts::tk::FN_PTR {
            return Ok(None);
        }
        let lid = self.cx.ent(sig)[1];
        let sl = self.cx.list(lid);
        if sl.len() < 2 || sl[0] & concorde_ty::consts::fnh::VARIADIC != 0 {
            return Ok(None);
        }
        let (sig_ins, sig_ret) = (&sl[1..sl.len() - 1], sl[sl.len() - 1]);
        if sig_ins.len() != vals.len() || self.cx.mono(sig_ret, a).ok() != Some(ret) {
            return Ok(None);
        }
        if tb.ret != 0 && self.cx.mono(tb.ret, a).ok() != Some(ret) {
            return Ok(None);
        }
        // Collect parameter binding nodes into a stack array and verify zero-drop invariant.
        let body = &tb.body;
        let mut param_nodes = [0u32; PM_MAX_PARAMS];
        let mut n_params = 0usize;
        if let Some(pn) = body.first_of(0, k::PARAMS) {
            for c in body.kids(pn) {
                if n_params >= PM_MAX_PARAMS {
                    return Ok(None);
                }
                param_nodes[n_params] = if body.kind[c as usize] == k::SELF_PARAM { c } else { body.kid_list(c)[0] };
                n_params += 1;
            }
        }
        if n_params != vals.len() {
            return Ok(None);
        }
        for (&sig_p, &(_, pt)) in sig_ins.iter().zip(vals.iter()) {
            if self.cx.needs_drop(pt) || self.cx.mono(sig_p, a).ok() != Some(pt) {
                return Ok(None);
            }
        }
        let block = body.kids(0).into_iter().rev().find(|&c| body.kind[c as usize] == k::E_BLOCK).unwrap();
        // Single linear pass over the callee block: reject drop-bearing `STMT_LET` / inline asm, detect `E_RETURN`/`E_TRY`.
        let mut has_return = false;
        let end = body.end(block) as usize;
        for n in (block as usize)..end {
            let kd = body.kind[n];
            if matches!(kd, k::E_RETURN | k::E_TRY) {
                has_return = true;
            } else if kd == k::STMT_LET {
                let Some(&pat) = body.kid_list(n as u32).first() else { return Ok(None) };
                let pat_end = body.end(pat) as usize;
                for p in (pat as usize)..pat_end {
                    let is_root = p == pat as usize;
                    if (!is_root && body.kind[p] != k::PAT_IDENT) || body.res[p] != 0 {
                        continue;
                    }
                    if body.kind[p] == k::PAT_IDENT {
                        let sym = body.payload[p];
                        if self.cx.f.syms.get(sym as usize).map(String::as_str) == Some("__concorde_asm_id") {
                            return Ok(None);
                        }
                    }
                    let raw_ty = tb.pexp.get(p).copied().unwrap_or(0);
                    let raw_ty = if raw_ty == 0 { tb.ty.get(p).copied().unwrap_or(0) } else { raw_ty };
                    if raw_ty == 0 {
                        return Ok(None);
                    }
                    let Ok(lty) = self.cx.mono(raw_ty, a) else { return Ok(None) };
                    if self.cx.needs_drop(lty) {
                        return Ok(None);
                    }
                }
            }
        }
        let bkids = body.kid_list(block);
        let single_tail = (bkids.len() == 1 && body.kind[bkids[0] as usize] == k::STMT_EXPR)
            .then(|| body.kid_list(bkids[0]).first().copied())
            .flatten();
        let scan_root = single_tail.unwrap_or(block);

        // Snapshot IR/builder counts before mutating `self.b.m` so a failing inline attempt (e.g. a dead user caller
        // speculatively inlining a non-user `core`/`std` blanket impl) rolls back cleanly and falls back to `OP_CALL`.
        let saved_m = (self.b.m.n_ops, self.b.m.n_blocks, self.b.m.bound_words);
        let saved_aux = (
            self.flags.len(),
            self.panics.len(),
            self.pending_pads.len(),
            self.far_ops.len(),
            self.far_size,
            self.far_align,
            self.huge_ops.len(),
            self.huge_size,
            self.huge_align,
            self.terminate,
            self.sret_dst,
            self.sc_call_dst,
            self.cx.refs.as_ref().map_or(0, |r| r.log.len()),
        );
        let mut removed_built = [None; PM_MAX_PARAMS];
        let mut n_removed_built = 0usize;

        // Bind caller argument values to the callee's parameter nodes (zero-copy when not addressed/mutated).
        let mut callee_locals: FxMap<u32, (Pl, u32)> = FxMap::default();
        for (&bnode, &(v, pt)) in param_nodes[..n_params].iter().zip(vals.iter()) {
            if let V::Mem(q) = v
                && let Some(i) = self.built_args.iter().position(|&b| crate::expr::same_pl(b, q))
            {
                removed_built[n_removed_built] = Some(self.built_args.swap_remove(i));
                n_removed_built += 1;
            }
            let tl = self.tl(pt)?;
            let pl = if tl.size == 0 {
                Pl { b: Base::Fr(0), off: 0, meta: None }
            } else {
                let addr = param_slot_addressed(&tb, scan_root, bnode);
                match v {
                    V::Zst => Pl { b: Base::Fr(0), off: 0, meta: None },
                    V::Sc(s, _) if !addr => Pl { b: Base::Fr(s), off: 0, meta: None },
                    V::Mem(p) if !addr && p.meta.is_none() && matches!(p.b, Base::Fr(_) | Base::Far(_)) => p,
                    other => {
                        let p = self.obj(tl.size, tl.align);
                        self.store_v(p, other, &tl);
                        p
                    }
                }
            };
            callee_locals.insert(bnode, (pl, pt));
        }

        // Forward caller destination (sret or 8-byte scalar slot) straight into the inlined expression.
        let dst = match (self.sret_dst, self.sc_call_dst) {
            (Some((t, d)), _) if t == ret => {
                self.sret_dst = None;
                Some(d)
            }
            (_, Some((t, s))) if t == ret => {
                self.sc_call_dst = None;
                Some(Pl { b: Base::Fr(s), off: 0, meta: None })
            }
            _ => None,
        };
        let (rtl, ret_dst, exit_blk) = if has_return {
            let rtl = self.tl(ret)?;
            let rd = if rtl.size == 0 {
                None
            } else {
                Some(dst.unwrap_or_else(|| self.obj(rtl.size, rtl.align)))
            };
            (Some(rtl), rd, self.b.new_block())
        } else {
            (None, dst, Block(0))
        };

        // Capture caller `Location` before swapping `self.tb` if inlining a `#[track_caller]` callee (`Option::unwrap`).
        let tc_loc = if callee_tc { Some(self.caller_arg()?) } else { None };

        // Swap per-body state cleanly and always restore (even on Err).
        let saved_tb = std::mem::replace(&mut self.tb, tb);
        let saved_args = std::mem::replace(&mut self.args, a.to_vec());
        let saved_locals = std::mem::replace(&mut self.locals, callee_locals);
        let saved_tmemo = std::mem::take(&mut self.tmemo);
        let saved_lflag = std::mem::take(&mut self.lflag);
        let saved_loops = std::mem::take(&mut self.loops);
        let saved_clo = self.clo.take();
        let saved_move_cands = self.move_cands.take();
        let saved_site = std::mem::replace(&mut self.site, scan_root);
        let saved_site_tok = self.site_tok.take();
        let saved_caller_loc = std::mem::replace(&mut self.caller_loc, tc_loc);
        let saved_cur_call = self.cur_call.take();
        let saved_become_call = self.become_call.take();
        let saved_dest = self.dest.take();
        let saved_sc_dest = self.sc_dest.take();
        let saved_sret_dst = self.sret_dst.take();
        let saved_sc_call_dst = self.sc_call_dst.take();
        let saved_ext = (
            self.extending,
            self.place_ext,
            self.term_block,
            self.super_ext,
            self.hold_temps,
            self.promote_base,
            self.tail_level.take(),
            self.ext_at.take(),
        );
        let saved_edition = std::mem::replace(&mut self.edition, self.cx.edition_of(d));
        self.extending = false;
        self.place_ext = false;
        self.term_block = false;
        self.super_ext = false;
        self.hold_temps = false;
        self.promote_base = false;

        let scope_depth = self.scopes.len();
        let marks = (self.temps.len(), self.arg_ents.len());
        self.inline_frames[depth] = InlineFrame { def: d, ret_ty: ret, ret_dst, exit_blk, scope_depth, marks };
        self.inline_depth = (depth + 1) as u8;

        self.push_scope();
        let res = (|| -> R<V> {
            let v = if let Some(tail) = single_tail {
                self.expr_dest(tail, ret_dst)?.0
            } else {
                let last = bkids.len() - 1;
                for &s in &bkids[..last] {
                    self.stmt(s)?;
                }
                let last_s = bkids[last];
                if self.nk(last_s) == k::STMT_EXPR {
                    let ks = self.kids(last_s);
                    if ks.len() == 1 {
                        self.expr_dest(ks[0], ret_dst)?.0
                    } else {
                        self.stmt(last_s)?;
                        self.undef(ret)?
                    }
                } else {
                    self.stmt(last_s)?;
                    self.undef(ret)?
                }
            };
            if let Some(rtl) = rtl.as_ref() {
                if let Some(rd) = ret_dst {
                    self.store_v(rd, v, rtl);
                }
                self.flush_temps(marks.0)?;
                self.pop_scope()?;
                self.enter(exit_blk);
                Ok(self.finish_result(ret_dst, rtl))
            } else {
                self.flush_temps(marks.0)?;
                self.pop_scope()?;
                Ok(v)
            }
        })();
        if res.is_err() {
            self.temps.truncate(marks.0);
            self.arg_ents.truncate(marks.1);
            while self.scopes.len() > scope_depth {
                let _ = self.pop_scope_quiet();
            }
        }

        self.inline_depth = depth as u8;
        self.edition = saved_edition;
        (
            self.extending,
            self.place_ext,
            self.term_block,
            self.super_ext,
            self.hold_temps,
            self.promote_base,
            self.tail_level,
            self.ext_at,
        ) = saved_ext;
        self.sc_call_dst = saved_sc_call_dst;
        self.sret_dst = saved_sret_dst;
        self.sc_dest = saved_sc_dest;
        self.dest = saved_dest;
        self.become_call = saved_become_call;
        self.cur_call = saved_cur_call;
        self.caller_loc = saved_caller_loc;
        self.site_tok = saved_site_tok;
        self.site = saved_site;
        self.move_cands = saved_move_cands;
        self.clo = saved_clo;
        self.loops = saved_loops;
        self.lflag = saved_lflag;
        self.tmemo = saved_tmemo;
        self.locals = saved_locals;
        self.args = saved_args;
        self.tb = saved_tb;

        match res {
            Ok(v) => Ok(Some(v)),
            Err(_) => {
                // Roll back the failed inline attempt and fall back cleanly to emitting a normal `OP_CALL`.
                self.b.m.block_first_op.as_mut_slice()[saved_m.1..self.b.m.n_blocks].fill(0);
                (self.b.m.n_ops, self.b.m.n_blocks, self.b.m.bound_words) = saved_m;
                self.flags.truncate(saved_aux.0);
                self.panics.truncate(saved_aux.1);
                if self.pending_pads.len() > saved_aux.2 {
                    self.pending_pads.truncate(saved_aux.2);
                    self.pads.retain(|_, b| (b.0 as usize) < saved_m.1);
                }
                self.far_ops.truncate(saved_aux.3);
                self.far_size = saved_aux.4;
                self.far_align = saved_aux.5;
                self.huge_ops.truncate(saved_aux.6);
                self.huge_size = saved_aux.7;
                self.huge_align = saved_aux.8;
                self.terminate = saved_aux.9;
                self.sret_dst = saved_aux.10;
                self.sc_call_dst = saved_aux.11;
                if let Some(r) = self.cx.refs.as_mut() {
                    r.log.truncate(saved_aux.12);
                }
                for p in removed_built[..n_removed_built].iter().flatten() {
                    self.built_args.push(*p);
                }
                Ok(None)
            }
        }
    }

    /// Attempts to inline a small, panic-free, loop-free, return-free, zero-drop closure body (`<= 32` nodes, e.g.
    /// `|a, b| a + *b` in `Iterator::sum`, `|acc, &elt| f(acc, elt)` in `Copied::fold`, `hashbrown` `eq`/`hasher`)
    /// directly into the caller (including generic loop functions like `slice::Iter::fold` and `RawTable::find`).
    pub fn try_inline_closure(
        &mut self,
        clo_def: u32,
        key_args: &[u32],
        cty: u32,
        env_pl: Pl,
        vals: &[(V, u32)],
        ret: u32,
    ) -> R<Option<V>> {
        let policy = self.cx.opt_policy();
        let max_depth = policy.inline_max_depth as usize;
        if max_depth == 0 {
            return Ok(None);
        }
        let depth = self.inline_depth as usize;
        if depth >= max_depth {
            return Ok(None);
        }
        // At `depth == 0`, gate on user/Cargo callers or demand-instantiated generic callers (`Iter::fold`,
        // `RawTable::find`, `BTreeMap`); at `depth > 0` the root caller was already gated and `depth < max_depth` bounds it.
        if depth == 0 {
            let caller_ok = if self.cx.is_pm_host || self.inline_root_user {
                self.tb.body.kind.len() <= policy.inline_user_max_caller as usize
            } else {
                !self.args.is_empty()
                    && self.tb.body.kind.len() <= (policy.inline_generic_max_caller as usize).max(GENERIC_CLOSURE_MAX_CALLER)
            };
            if !caller_ok {
                return Ok(None);
            }
        }
        if self.cx.ceval.mode
            || self.coro.is_some()
            || self.promote
            || self.cx.small_reserve > 0
            || self.cx.inh_ctx
            || self.nounwind
            || vals.len() > PM_MAX_PARAMS
            || (self.become_call.is_some() && self.become_call == self.cur_call)
            || inline_stack_has_def(&self.inline_frames, depth, clo_def)
        {
            return Ok(None);
        }
        let Some(&(owner, node)) = self.cx.sess.closures.get(&clo_def) else {
            return Ok(None);
        };
        let Some(tb) = self.cx.sess.body(owner) else {
            return Ok(None);
        };
        let Some(cl) = tb.closures.iter().find(|c| c.node == node).cloned() else {
            return Ok(None);
        };
        if tb.body.flags[node as usize] & (k::F_ASYNC | k::F_GEN) != 0 {
            return Ok(None);
        }
        // Skip `FnOnce` closures whose environment needs drop (otherwise `own_captures` is a guaranteed no-op).
        if cl.kind == 2 && self.cx.needs_drop(cty) {
            return Ok(None);
        }
        // Exact overflow-checks parity with `lower_closure` (incl. `#[rustc_inherit_overflow_checks]` closures).
        let callee_ovf = self.cx.overflow_checks(&crate::inst::Key::new(crate::inst::kind::CLOSURE, clo_def, vec![]));
        if callee_ovf != self.cx.ovf {
            return Ok(None);
        }
        if cl.params.len() != vals.len() || self.cx.mono(cl.ret, key_args).ok() != Some(ret) {
            return Ok(None);
        }
        for (&cp, &(_, pt)) in cl.params.iter().zip(vals.iter()) {
            if self.cx.needs_drop(pt) || self.cx.mono(cp, key_args).ok() != Some(pt) {
                return Ok(None);
            }
        }

        let body = &tb.body;
        let kids = body.kid_list(node);
        let Some(&body_node) = kids.last() else {
            return Ok(None);
        };
        let mut param_pats = [0u32; PM_MAX_PARAMS];
        let mut n_params = 0usize;
        for &c in &kids[..kids.len() - 1] {
            if body.kind[c as usize] != k::PARAM {
                continue;
            }
            if n_params >= PM_MAX_PARAMS {
                return Ok(None);
            }
            let Some(&pat) = body.kid_list(c).first() else {
                return Ok(None);
            };
            if !closure_param_pat_ok(body, pat) {
                return Ok(None);
            }
            param_pats[n_params] = pat;
            n_params += 1;
        }
        if n_params != vals.len() || !closure_subtree_inlineable(body, body_node) {
            return Ok(None);
        }
        // Reject panic/backtrace calls, inline asm, and drop-bearing `let` locals inside the closure body.
        // Under `inline_attr_tiny_only` (Default / Size modes), also verify every call/op in the closure is provably
        // non-panicking (`closure_body_m9_safe`) so `m9` (`RUST_BACKTRACE=1`) never elides a closure stack frame.
        let end = body.end(body_node) as usize;
        for n in (body_node as usize)..end {
            if body.kind[n] == k::STMT_LET {
                let Some(&pat) = body.kid_list(n as u32).first() else { return Ok(None) };
                let sym = body.payload[pat as usize];
                if self.cx.f.syms.get(sym as usize).map(String::as_str) == Some("__concorde_asm_id") {
                    return Ok(None);
                }
                let raw_ty = tb.pexp.get(pat as usize).copied().unwrap_or(0);
                let raw_ty = if raw_ty == 0 { tb.ty.get(pat as usize).copied().unwrap_or(0) } else { raw_ty };
                if raw_ty == 0 {
                    return Ok(None);
                }
                let Ok(lty) = self.cx.mono(raw_ty, key_args) else { return Ok(None) };
                if self.cx.needs_drop(lty) {
                    return Ok(None);
                }
            }
        }
        if policy.inline_attr_tiny_only {
            if !closure_body_m9_safe(self.cx, &tb, body_node, key_args, true) {
                return Ok(None);
            }
        } else {
            for n in (body_node as usize)..end {
                match body.kind[n] {
                    k::E_PATH => {
                        let r = body.res[n];
                        if res::class(r) == res::DEF && is_panic_or_backtrace_path(self.cx.path_str(res::payload(r))) {
                            return Ok(None);
                        }
                    }
                    k::E_METHOD => {
                        if let Some(sym) = self.cx.f.syms.get(body.payload[n] as usize)
                            && (sym.contains("panic")
                                || sym.contains("unwrap")
                                || sym.contains("expect")
                                || sym.contains("backtrace"))
                        {
                            return Ok(None);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut offs = Vec::with_capacity(cl.caps.len());
        if !cl.caps.is_empty() {
            let ctl = self.tl(cty)?;
            for i in 0..cl.caps.len() {
                offs.push(self.field_off(&ctl, 0, i)?);
            }
        }

        // Snapshot IR/builder counts before mutating `self.b.m` for clean fallback rollback on `Err`.
        let saved_m = (self.b.m.n_ops, self.b.m.n_blocks, self.b.m.bound_words);
        let saved_aux = (
            self.flags.len(),
            self.panics.len(),
            self.pending_pads.len(),
            self.far_ops.len(),
            self.far_size,
            self.far_align,
            self.huge_ops.len(),
            self.huge_size,
            self.huge_align,
            self.terminate,
            self.sret_dst,
            self.sc_call_dst,
            self.cx.refs.as_ref().map_or(0, |r| r.log.len()),
        );
        let mut removed_built = [None; PM_MAX_PARAMS];
        let mut n_removed_built = 0usize;

        // Avoid taking `self.addr(env_pl)` for zero-capture closures (`|a, b| a + *b`) so caller slots stay unpoisoned.
        let env_ptr = if cl.caps.is_empty() { 0 } else { self.addr(env_pl) };

        let mut callee_locals: FxMap<u32, (Pl, u32)> = FxMap::default();
        let mut complex_params: [(u32, Pl, u32); PM_MAX_PARAMS] =
            [(0, Pl { b: Base::Fr(0), off: 0, meta: None }, 0); PM_MAX_PARAMS];
        let mut n_complex = 0usize;
        for (&pat, &(v, pt)) in param_pats[..n_params].iter().zip(vals.iter()) {
            if let V::Mem(q) = v
                && let Some(i) = self.built_args.iter().position(|&b| crate::expr::same_pl(b, q))
            {
                removed_built[n_removed_built] = Some(self.built_args.swap_remove(i));
                n_removed_built += 1;
            }
            let simple_ident = body.kind[pat as usize] == k::PAT_IDENT
                && body.res[pat as usize] == 0
                && body.flags[pat as usize] & (k::F_HAS_SUB | k::F_PAT_REF) == 0;
            let tl = self.tl(pt)?;
            let pl = if tl.size == 0 {
                Pl { b: Base::Fr(0), off: 0, meta: None }
            } else {
                let addr = !simple_ident || param_slot_addressed(&tb, body_node, pat);
                match v {
                    V::Zst => Pl { b: Base::Fr(0), off: 0, meta: None },
                    V::Sc(s, _) if !addr => Pl { b: Base::Fr(s), off: 0, meta: None },
                    V::Mem(p) if !addr && p.meta.is_none() && matches!(p.b, Base::Fr(_) | Base::Far(_)) => p,
                    other => {
                        let p = self.obj(tl.size, tl.align);
                        self.store_v(p, other, &tl);
                        p
                    }
                }
            };
            if simple_ident {
                callee_locals.insert(pat, (pl, pt));
            } else {
                complex_params[n_complex] = (pat, pl, pt);
                n_complex += 1;
            }
        }

        let ret_dst = match (self.sret_dst, self.sc_call_dst) {
            (Some((t, d)), _) if t == ret => {
                self.sret_dst = None;
                Some(d)
            }
            (_, Some((t, s))) if t == ret => {
                self.sc_call_dst = None;
                Some(Pl { b: Base::Fr(s), off: 0, meta: None })
            }
            _ => None,
        };

        let saved_tb = std::mem::replace(&mut self.tb, tb);
        let saved_args = std::mem::replace(&mut self.args, key_args.to_vec());
        let saved_locals = std::mem::replace(&mut self.locals, callee_locals);
        let saved_tmemo = std::mem::take(&mut self.tmemo);
        let saved_lflag = std::mem::take(&mut self.lflag);
        let saved_loops = std::mem::take(&mut self.loops);
        let saved_clo = self.clo.replace(CloEnv { info: cl, env_ptr, offs });
        let saved_move_cands = self.move_cands.take();
        let saved_site = std::mem::replace(&mut self.site, body_node);
        let saved_site_tok = self.site_tok.take();
        let saved_caller_loc = self.caller_loc.take();
        let saved_cur_call = self.cur_call.take();
        let saved_become_call = self.become_call.take();
        let saved_dest = self.dest.take();
        let saved_sc_dest = self.sc_dest.take();
        let saved_sret_dst = self.sret_dst.take();
        let saved_sc_call_dst = self.sc_call_dst.take();
        let saved_ext = (
            self.extending,
            self.place_ext,
            self.term_block,
            self.super_ext,
            self.hold_temps,
            self.promote_base,
            self.tail_level.take(),
            self.ext_at.take(),
        );
        let saved_edition = std::mem::replace(&mut self.edition, self.cx.edition_of(owner));
        self.extending = false;
        self.place_ext = false;
        self.term_block = false;
        self.super_ext = false;
        self.hold_temps = false;
        self.promote_base = false;

        let scope_depth = self.scopes.len();
        let marks = (self.temps.len(), self.arg_ents.len());
        self.inline_frames[depth] =
            InlineFrame { def: clo_def, ret_ty: ret, ret_dst, exit_blk: Block(0), scope_depth, marks };
        self.inline_depth = (depth + 1) as u8;

        self.push_scope();
        let res = (|| -> R<V> {
            for &(pat, pl, pt) in &complex_params[..n_complex] {
                self.bind_param(pat, pl, pt)?;
            }
            let (v, _) = self.expr_dest(body_node, ret_dst)?;
            self.flush_temps(marks.0)?;
            self.pop_scope()?;
            Ok(v)
        })();
        if res.is_err() {
            self.temps.truncate(marks.0);
            self.arg_ents.truncate(marks.1);
            while self.scopes.len() > scope_depth {
                self.pop_scope_quiet();
            }
        }

        self.inline_depth = depth as u8;
        self.edition = saved_edition;
        (
            self.extending,
            self.place_ext,
            self.term_block,
            self.super_ext,
            self.hold_temps,
            self.promote_base,
            self.tail_level,
            self.ext_at,
        ) = saved_ext;
        self.sc_call_dst = saved_sc_call_dst;
        self.sret_dst = saved_sret_dst;
        self.sc_dest = saved_sc_dest;
        self.dest = saved_dest;
        self.become_call = saved_become_call;
        self.cur_call = saved_cur_call;
        self.caller_loc = saved_caller_loc;
        self.site_tok = saved_site_tok;
        self.site = saved_site;
        self.move_cands = saved_move_cands;
        self.clo = saved_clo;
        self.loops = saved_loops;
        self.lflag = saved_lflag;
        self.tmemo = saved_tmemo;
        self.locals = saved_locals;
        self.args = saved_args;
        self.tb = saved_tb;

        match res {
            Ok(v) => Ok(Some(v)),
            Err(_) => {
                self.b.m.block_first_op.as_mut_slice()[saved_m.1..self.b.m.n_blocks].fill(0);
                (self.b.m.n_ops, self.b.m.n_blocks, self.b.m.bound_words) = saved_m;
                self.flags.truncate(saved_aux.0);
                self.panics.truncate(saved_aux.1);
                if self.pending_pads.len() > saved_aux.2 {
                    self.pending_pads.truncate(saved_aux.2);
                    self.pads.retain(|_, b| (b.0 as usize) < saved_m.1);
                }
                self.far_ops.truncate(saved_aux.3);
                self.far_size = saved_aux.4;
                self.far_align = saved_aux.5;
                self.huge_ops.truncate(saved_aux.6);
                self.huge_size = saved_aux.7;
                self.huge_align = saved_aux.8;
                self.terminate = saved_aux.9;
                self.sret_dst = saved_aux.10;
                self.sc_call_dst = saved_aux.11;
                if let Some(r) = self.cx.refs.as_mut() {
                    r.log.truncate(saved_aux.12);
                }
                for p in removed_built[..n_removed_built].iter().flatten() {
                    self.built_args.push(*p);
                }
                Ok(None)
            }
        }
    }
}

/// Checks whether `t` (peeling references) is a primitive scalar whose `PartialEq`/`Ord`/`Equivalent` cannot panic.
fn is_primitive_cmp_ty(cx: &mut crate::cx::Cx<'_>, mut t: u32) -> bool {
    use concorde_ty::consts::tk;
    while matches!(cx.tkind(t), tk::REF | tk::REF_MUT) {
        let Some(pt) = cx.pointee(t) else {
            return false;
        };
        t = pt;
    }
    matches!(cx.tkind(t), tk::INT | tk::UINT | tk::BOOL | tk::CHAR | tk::PTR_CONST | tk::PTR_MUT)
}

/// Checks whether resolving `def<args>` yields a provably non-panicking `core`/`alloc` item (never virtual `dyn`,
/// never user code, never panicking helpers) so inlining a closure calling it cannot elide an `m9` backtrace frame.
fn is_non_panicking_closure_call(cx: &mut crate::cx::Cx<'_>, def: u32, args: &[u32]) -> bool {
    let concorde_ty::solve_cpu::Instance::Item { def: d, args: a } = cx.resolve_instance(def, args) else {
        return false;
    };
    let path = cx.path_str(d);
    if is_panic_or_backtrace_path(path) {
        return false;
    }
    if !(path.starts_with("core::") || path.starts_with("alloc::")) {
        return false;
    }
    if cx.cannot_unwind(d) {
        return true;
    }
    let name = cx.name_str(d);
    if name.starts_with("wrapping_")
        || name.starts_with("saturating_")
        || name.starts_with("rotate_")
        || name.starts_with("count_")
        || name.starts_with("leading_")
        || name.starts_with("trailing_")
        || matches!(
            name,
            "swap_bytes"
                | "reverse_bits"
                | "to_ne_bytes"
                | "to_le_bytes"
                | "to_be_bytes"
                | "from_ne_bytes"
                | "from_le_bytes"
                | "from_be_bytes"
                | "as_ptr"
                | "as_mut_ptr"
                | "len"
                | "is_empty"
                | "addr"
                | "cast"
                | "cast_const"
                | "cast_mut"
                | "is_null"
                | "is_some"
                | "is_none"
                | "is_ok"
                | "is_err"
                | "as_ref"
                | "as_mut"
                | "copied"
        )
    {
        return true;
    }
    matches!(name, "eq" | "ne" | "equivalent" | "borrow" | "cmp" | "partial_cmp" | "lt" | "le" | "gt" | "ge")
        && !a.is_empty()
        && a.iter().all(|&t| is_primitive_cmp_ty(cx, t))
}

/// Verifies that every op/call inside a closure body is `m9`-safe (no unchecked indexing/div/rem, no overloaded
/// `Deref`, no virtual/user/panicking calls; allows 1-level forwarding to a non-panicking target closure such as
/// `Copied::fold` -> `Sum::sum` `|a, b| a + b`, rejecting `map_fold` wrapping any panicking closure).
fn closure_body_m9_safe(
    cx: &mut crate::cx::Cx<'_>,
    tb: &TypedBody,
    body_node: u32,
    key_args: &[u32],
    allow_closure_fwd: bool,
) -> bool {
    use concorde_ty::consts::tk;
    let body = &tb.body;
    let end = body.end(body_node) as usize;
    for n in (body_node as usize)..end {
        if tb
            .adj
            .get(&(n as u32))
            .is_some_and(|adjs| adjs.iter().any(|a| matches!(a, Adj::Deref { overloaded: true })))
        {
            return false;
        }
        match body.kind[n] {
            k::E_INDEX => return false,
            k::E_BINARY if matches!(body.flags[n] & k::F_OP_MASK, k::B_DIV | k::B_REM) => return false,
            k::E_ASSIGN_OP if matches!(body.flags[n] & k::F_OP_MASK, k::B_DIV | k::B_REM) => return false,
            k::E_PATH => {
                let r = body.res[n];
                if res::class(r) == res::DEF && is_panic_or_backtrace_path(cx.path_str(res::payload(r))) {
                    return false;
                }
            }
            k::E_CALL => {
                let Some(&callee) = body.kid_list(n as u32).first() else {
                    return false;
                };
                let raw_ct = tb.ty.get(callee as usize).copied().unwrap_or(0);
                if raw_ct == 0 {
                    return false;
                }
                let Ok(mut ct) = cx.mono(raw_ct, key_args) else {
                    return false;
                };
                while matches!(cx.tkind(ct), tk::REF | tk::REF_MUT) {
                    let Some(pt) = cx.pointee(ct) else {
                        return false;
                    };
                    ct = pt;
                }
                match cx.tkind(ct) {
                    tk::CLOSURE => {
                        if !allow_closure_fwd {
                            return false;
                        }
                        let e = cx.ent(ct);
                        let sub_def = e[1];
                        let sub_cargs = cx.list(e[2]);
                        let sub_key_args = &sub_cargs[..sub_cargs.len().saturating_sub(3)];
                        let Some(&(sub_owner, sub_node)) = cx.sess.closures.get(&sub_def) else {
                            return false;
                        };
                        let Some(sub_tb) = cx.sess.body(sub_owner) else {
                            return false;
                        };
                        let Some(&sub_body_node) = sub_tb.body.kid_list(sub_node).last() else {
                            return false;
                        };
                        if !closure_subtree_inlineable(&sub_tb.body, sub_body_node)
                            || !closure_body_m9_safe(cx, &sub_tb, sub_body_node, sub_key_args, false)
                        {
                            return false;
                        }
                    }
                    tk::FN_DEF => {
                        let e = cx.ent(ct);
                        let fargs = cx.list(e[2]);
                        if !is_non_panicking_closure_call(cx, e[1], &fargs) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            k::E_METHOD => {
                let Some((def, raw_args)) = tb.callee.get(&(n as u32)) else {
                    return false;
                };
                let Ok(margs) = raw_args.iter().map(|&x| cx.mono(x, key_args)).collect::<R<Vec<_>>>() else {
                    return false;
                };
                if !is_non_panicking_closure_call(cx, *def, &margs) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Checks whether a closure parameter pattern is simple enough for inline binding (`x`, `&x`, `(a, b)`, `_`).
fn closure_param_pat_ok(body: &concorde_check::ast::Body, pat: u32) -> bool {
    let end = body.end(pat) as usize;
    for n in (pat as usize)..end {
        let kd = body.kind[n];
        if is_syntax_only_kind(kd) {
            continue;
        }
        match kd {
            k::PAT_IDENT if body.res[n] == 0 && body.flags[n] & k::F_HAS_SUB == 0 => {}
            k::PAT_REF | k::PAT_TUPLE | k::PAT_WILD | k::PAT_PAREN => {}
            _ => return false,
        }
    }
    true
}

/// Checks whether a closure body subtree is small (`<= CLOSURE_MAX_NODES`), loop-free, return/try-free, and free of
/// nested closures or special blocks.
fn closure_subtree_inlineable(body: &concorde_check::ast::Body, body_node: u32) -> bool {
    let end = body.end(body_node) as usize;
    let mut count = 0usize;
    for n in (body_node as usize)..end {
        let kd = body.kind[n];
        if is_syntax_only_kind(kd) {
            continue;
        }
        count += 1;
        if count > CLOSURE_MAX_NODES {
            return false;
        }
        let fl = body.flags[n];
        match kd {
            k::E_BLOCK => {
                if fl & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY | k::F_BLOCK_LABEL) != 0 {
                    return false;
                }
            }
            k::STMT_LET => {
                if fl & k::F_SUPER != 0 || fl & k::F_LET_INIT == 0 || fl & k::F_LET_ELSE != 0 {
                    return false;
                }
                let Some(&pat) = body.kid_list(n as u32).first() else {
                    return false;
                };
                if body.kind[pat as usize] != k::PAT_IDENT
                    || body.res[pat as usize] != 0
                    || body.flags[pat as usize] & (k::F_HAS_SUB | k::F_PAT_REF) != 0
                {
                    return false;
                }
            }
            k::ARM => {
                if fl & k::F_HAS_GUARD != 0 {
                    return false;
                }
            }
            k::PAT_IDENT => {
                if fl & k::F_HAS_SUB != 0 {
                    return false;
                }
            }
            k::STMT_EXPR
            | k::STMT_SEMI
            | k::E_PATH
            | k::E_LIT
            | k::E_PAREN
            | k::E_FIELD
            | k::E_TUPLE_FIELD
            | k::E_REF
            | k::E_UNARY
            | k::E_BINARY
            | k::E_CAST
            | k::E_TUPLE
            | k::E_STRUCT
            | k::E_FIELD_INIT
            | k::E_ARRAY
            | k::E_INDEX
            | k::E_RANGE
            | k::E_CALL
            | k::E_METHOD
            | k::E_IF
            | k::E_MATCH
            | k::E_ASSIGN
            | k::E_ASSIGN_OP
            | k::PAT_WILD
            | k::PAT_PATH
            | k::PAT_TUPLE_STRUCT
            | k::PAT_STRUCT
            | k::PAT_FIELD
            | k::PAT_TUPLE
            | k::PAT_LIT
            | k::PAT_PAREN
            | k::PAT_REF
            | k::PAT_REST => {}
            _ => return false,
        }
    }
    count > 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_check::ast::Body;

    fn close(body: &mut Body, n: u32) {
        body.size[n as usize] = body.len() as u32 - n;
    }

    fn local_ref(body: &mut Body, parent: u32, bnode: u32) -> u32 {
        let p = body.push(k::E_PATH, 0, 0, parent, [0, 0]);
        body.res[p as usize] = res::make(res::LOCAL, bnode);
        p
    }

    /// Builds a synthetic `fn(x) { let a = x; if a { return x; } a }` body (with early `return` + `let` + `if`).
    fn build_early_return_body(extra_stmt: Option<u16>) -> (TypedBody, u32, u32) {
        let mut b = Body::default();
        let root = b.push(k::FN, 0, 0, u32::MAX, [0, 0]);
        let params = b.push(k::PARAMS, 0, 0, root, [0, 0]);
        let p0 = b.push(k::PARAM, 0, 0, params, [0, 0]);
        let pat_x = b.push(k::PAT_IDENT, 0, 0, p0, [0, 0]);
        close(&mut b, p0);
        close(&mut b, params);

        let blk = b.push(k::E_BLOCK, 0, 0, root, [0, 0]);
        // `let a = x;`
        let s_let = b.push(k::STMT_LET, k::F_LET_INIT, 0, blk, [0, 0]);
        let pat_a = b.push(k::PAT_IDENT, 0, 0, s_let, [0, 0]);
        let _init = local_ref(&mut b, s_let, pat_x);
        close(&mut b, s_let);

        // `if a { return x; }`
        let s_if = b.push(k::STMT_EXPR, 0, 0, blk, [0, 0]);
        let e_if = b.push(k::E_IF, 0, 0, s_if, [0, 0]);
        let _cond = local_ref(&mut b, e_if, pat_a);
        let then_blk = b.push(k::E_BLOCK, 0, 0, e_if, [0, 0]);
        let s_ret = b.push(k::STMT_SEMI, 0, 0, then_blk, [0, 0]);
        let e_ret = b.push(k::E_RETURN, k::F_HAS_VALUE, 0, s_ret, [0, 0]);
        let _ret_val = local_ref(&mut b, e_ret, pat_x);
        close(&mut b, e_ret);
        close(&mut b, s_ret);
        close(&mut b, then_blk);
        close(&mut b, e_if);
        close(&mut b, s_if);

        if let Some(bad_kind) = extra_stmt {
            let s_bad = b.push(k::STMT_SEMI, 0, 0, blk, [0, 0]);
            let _e = b.push(bad_kind, 0, 0, s_bad, [0, 0]);
            close(&mut b, s_bad);
        }

        // Tail: `a`
        let s_tail = b.push(k::STMT_EXPR, 0, 0, blk, [0, 0]);
        let _tail = local_ref(&mut b, s_tail, pat_a);
        close(&mut b, s_tail);
        close(&mut b, blk);
        close(&mut b, root);

        let n = b.len();
        let tb = TypedBody { body: b, ty: vec![0; n], pexp: vec![0; n], bm: vec![0; n], ..Default::default() };
        (tb, blk, pat_x)
    }

    #[test]
    fn pm_host_inline_accepts_early_return_try_for_while_and_let_else() {
        let (ok_tb, blk, pat_x) = build_early_return_body(None);
        assert_eq!(classify_body(&ok_tb), 1, "small early return + let + if must classify as tier 1");
        assert!(!param_slot_addressed(&ok_tb, blk, pat_x), "`return x` does not take `x`'s stack address");

        // `?` (`E_TRY`), `for`, `while`, `loop`, `break`, and `continue` are all accepted.
        for allowed in [k::E_TRY, k::E_FOR, k::E_WHILE, k::E_LOOP, k::E_BREAK, k::E_CONTINUE] {
            let (tb, _, _) = build_early_return_body(Some(allowed));
            assert!(classify_body(&tb) > 0, "kind {allowed} must be accepted for inlining");
        }

        // `let Some(v) = x else { return x; };` is accepted.
        let mut b = Body::default();
        let root = b.push(k::FN, 0, 0, u32::MAX, [0, 0]);
        let params = b.push(k::PARAMS, 0, 0, root, [0, 0]);
        let p0 = b.push(k::PARAM, 0, 0, params, [0, 0]);
        let pat_x = b.push(k::PAT_IDENT, 0, 0, p0, [0, 0]);
        close(&mut b, p0);
        close(&mut b, params);
        let blk = b.push(k::E_BLOCK, 0, 0, root, [0, 0]);
        let s_le = b.push(k::STMT_LET, k::F_LET_INIT | k::F_LET_ELSE, 0, blk, [0, 0]);
        let pat_v = b.push(k::PAT_IDENT, 0, 0, s_le, [0, 0]);
        let _init = local_ref(&mut b, s_le, pat_x);
        let else_blk = b.push(k::E_BLOCK, 0, 0, s_le, [0, 0]);
        let s_ret = b.push(k::STMT_SEMI, 0, 0, else_blk, [0, 0]);
        let e_ret = b.push(k::E_RETURN, k::F_HAS_VALUE, 0, s_ret, [0, 0]);
        let _rv = local_ref(&mut b, e_ret, pat_x);
        close(&mut b, e_ret);
        close(&mut b, s_ret);
        close(&mut b, else_blk);
        close(&mut b, s_le);
        let s_tail = b.push(k::STMT_EXPR, 0, 0, blk, [0, 0]);
        let _t = local_ref(&mut b, s_tail, pat_v);
        close(&mut b, s_tail);
        close(&mut b, blk);
        close(&mut b, root);
        let n = b.len();
        let le_tb = TypedBody { body: b, ty: vec![0; n], pexp: vec![0; n], bm: vec![0; n], ..Default::default() };
        assert_eq!(classify_body(&le_tb), 1, "`let .. else` with early return must classify as tier 1");

        // `if/while let` (`E_LET`), closures, and `await` remain rejected (tier 0).
        for disallowed in [k::E_LET, k::E_CLOSURE, k::E_AWAIT] {
            let (bad_tb, _, _) = build_early_return_body(Some(disallowed));
            assert_eq!(classify_body(&bad_tb), 0, "kind {disallowed} must be rejected");
        }
    }

    #[test]
    fn classify_body_tiers_scale_deterministically_by_node_count() {
        let make_chain = |n_adds: usize| -> TypedBody {
            let mut b = Body::default();
            let root = b.push(k::FN, 0, 0, u32::MAX, [0, 0]);
            let params = b.push(k::PARAMS, 0, 0, root, [0, 0]);
            let p0 = b.push(k::PARAM, 0, 0, params, [0, 0]);
            let pat_x = b.push(k::PAT_IDENT, 0, 0, p0, [0, 0]);
            close(&mut b, p0);
            close(&mut b, params);
            let blk = b.push(k::E_BLOCK, 0, 0, root, [0, 0]);
            let s_tail = b.push(k::STMT_EXPR, 0, 0, blk, [0, 0]);
            // Build `x + (x + (... + x))`: each E_BINARY adds 2 nodes (`E_BINARY` + `E_PATH`), plus root `STMT_EXPR` + final `E_PATH`.
            let mut open = Vec::with_capacity(n_adds);
            let mut parent = s_tail;
            for _ in 0..n_adds {
                let bin = b.push(k::E_BINARY, 0, 0, parent, [0, 0]);
                let _lhs = local_ref(&mut b, bin, pat_x);
                open.push(bin);
                parent = bin;
            }
            let _leaf = local_ref(&mut b, parent, pat_x);
            for bin in open.into_iter().rev() {
                close(&mut b, bin);
            }
            close(&mut b, s_tail);
            close(&mut b, blk);
            close(&mut b, root);
            let n = b.len();
            TypedBody { body: b, ty: vec![0; n], pexp: vec![0; n], bm: vec![0; n], ..Default::default() }
        };
        // `1 + 1 + 2*n_adds` counted nodes (`E_BINARY` is NOT a `pure_getter` since debug arithmetic can overflow):
        assert_eq!(
            classify_body_info(&make_chain(5)),
            (1, true, false, true),
            "12-node single-tail -> tier 1 + tiny_tail + combinator"
        );
        assert_eq!(
            classify_body_info(&make_chain(8)),
            (1, false, false, true),
            "18-node single-tail -> tier 1 + combinator (not tiny_tail)"
        );
        assert_eq!(
            classify_body_info(&make_chain(30)),
            (2, false, false, true),
            "62-node loop-free body -> tier 2 + combinator (<= 64, incl. slice::Iter::next)"
        );
        assert_eq!(
            classify_body_info(&make_chain(32)),
            (3, false, false, false),
            "66-node body -> tier 3, not combinator (> 64)"
        );
        assert_eq!(classify_body(&make_chain(40)), 3, "82 nodes -> tier 3 (<= 96)");
        assert_eq!(classify_body(&make_chain(50)), 0, "102 nodes -> tier 0 (> 96)");

        // ZST `const { assert!(...) }` (`F_CONST` + `ty::UNIT`, e.g. `btree::node::Handle::descend`) counts as a
        // 1-node compile-time no-op so the surrounding tiny body stays `combinator == true`.
        let mut cb = Body::default();
        let cr = cb.push(k::FN, 0, 0, u32::MAX, [0, 0]);
        let cp = cb.push(k::PARAMS, 0, 0, cr, [0, 0]);
        let cs = cb.push(k::SELF_PARAM, 0, 0, cp, [0, 0]);
        close(&mut cb, cs);
        close(&mut cb, cp);
        let cblk = cb.push(k::E_BLOCK, 0, 0, cr, [0, 0]);
        let cst0 = cb.push(k::STMT_SEMI, 0, 0, cblk, [0, 0]);
        let ccblk = cb.push(k::E_BLOCK, k::F_CONST, 0, cst0, [0, 0]);
        let cinner = cb.push(k::E_PATH, 0, 0, ccblk, [0, 0]);
        close(&mut cb, cinner);
        close(&mut cb, ccblk);
        close(&mut cb, cst0);
        let cst1 = cb.push(k::STMT_EXPR, 0, 0, cblk, [0, 0]);
        let cret = local_ref(&mut cb, cst1, cs);
        close(&mut cb, cret);
        close(&mut cb, cst1);
        close(&mut cb, cblk);
        close(&mut cb, cr);
        let cn = cb.len();
        let mut cty = vec![0; cn];
        cty[ccblk as usize] = concorde_ty::consts::ty::UNIT;
        let ctb = TypedBody { body: cb, ty: cty, pexp: vec![0; cn], bm: vec![0; cn], ..Default::default() };
        assert_eq!(classify_body_info(&ctb), (1, false, false, true));

        // Pure field getter `fn get(&self) -> T { &self.f }` (4 nodes) -> `(1, true, true, true)`.
        let mut gb = Body::default();
        let gr = gb.push(k::FN, 0, 0, u32::MAX, [0, 0]);
        let gp = gb.push(k::PARAMS, 0, 0, gr, [0, 0]);
        let gs = gb.push(k::SELF_PARAM, 0, 0, gp, [0, 0]);
        close(&mut gb, gs);
        close(&mut gb, gp);
        let gblk = gb.push(k::E_BLOCK, 0, 0, gr, [0, 0]);
        let gst = gb.push(k::STMT_EXPR, 0, 0, gblk, [0, 0]);
        let gref = gb.push(k::E_REF, 0, 0, gst, [0, 0]);
        let gf = gb.push(k::E_FIELD, 0, 0, gref, [0, 0]);
        let gpath = local_ref(&mut gb, gf, gs);
        close(&mut gb, gf);
        close(&mut gb, gref);
        close(&mut gb, gst);
        close(&mut gb, gblk);
        close(&mut gb, gr);
        let gn = gb.len();
        let mut gtb = TypedBody { body: gb, ty: vec![0; gn], pexp: vec![0; gn], bm: vec![0; gn], ..Default::default() };
        assert_eq!(classify_body_info(&gtb), (1, true, true, true), "field-ref getter must classify as pure_getter");
        // Overloaded `Deref::deref` can call user code & panic, so it must NOT classify as `pure_getter`.
        gtb.adj.insert(gpath, vec![Adj::Deref { overloaded: true }]);
        assert_eq!(
            classify_body_info(&gtb),
            (1, true, false, true),
            "overloaded Deref must disqualify pure_getter"
        );
    }

    #[test]
    fn free_fat_lto_panic_path_filter_protects_backtraces() {
        assert!(is_panic_or_backtrace_path("core::panicking::panic_fmt"));
        assert!(is_panic_or_backtrace_path("std::rt::begin_panic"));
        assert!(is_panic_or_backtrace_path("std::sys::backtrace::__rust_begin_short_backtrace"));
        assert!(is_panic_or_backtrace_path("core::option::unwrap_failed"));
        assert!(is_panic_or_backtrace_path("core::result::expect_failed"));
        assert!(!is_panic_or_backtrace_path("alloc::collections::btree::search::search_linear"));
        assert!(!is_panic_or_backtrace_path("core::fmt::Formatter::pad_integral"));
    }

    #[test]
    fn nested_inline_early_return_preserves_outer_control_flow() {
        // Simulate an outer caller invoking inlined `outer_inline` (def 10), which invokes nested inlined
        // `inner_inline` (def 20), where both callees contain early `return` statements targeting their own
        // `(ret_dst, exit_blk, scope_depth, marks)` frames without ever touching the outer caller's return path.
        let mut frames = [InlineFrame::EMPTY; PM_MAX_DEPTH];
        let mut depth = 0u8;

        // Outer caller: no active inline frame (`return` emits real function return).
        assert!(active_inline_frame(&frames, depth).is_none());

        // Enter `outer_inline` (def 10 -> exit_blk 100, ret_dst Fr(64), scope_depth 1, marks (2, 1)).
        let outer_dst = Pl { b: Base::Fr(64), off: 0, meta: None };
        assert!(!inline_stack_has_def(&frames, depth as usize, 10));
        frames[depth as usize] = InlineFrame {
            def: 10,
            ret_ty: 1,
            ret_dst: Some(outer_dst),
            exit_blk: Block(100),
            scope_depth: 1,
            marks: (2, 1),
        };
        depth += 1;
        assert!(inline_stack_has_def(&frames, depth as usize, 10));

        // Enter nested `inner_inline` (def 20 -> exit_blk 200, ret_dst Fr(80), scope_depth 2, marks (4, 1)).
        let inner_dst = Pl { b: Base::Fr(80), off: 0, meta: None };
        assert!(!inline_stack_has_def(&frames, depth as usize, 20));
        frames[depth as usize] = InlineFrame {
            def: 20,
            ret_ty: 2,
            ret_dst: Some(inner_dst),
            exit_blk: Block(200),
            scope_depth: 2,
            marks: (4, 1),
        };
        depth += 1;
        // Cycle guard blocks re-inlining either active callee (`10` or `20`).
        assert!(inline_stack_has_def(&frames, depth as usize, 10));
        assert!(inline_stack_has_def(&frames, depth as usize, 20));

        // Early `return` inside `inner_inline` targets ONLY `inner_inline`'s exit block & slot.
        let inner = active_inline_frame(&frames, depth).expect("inner frame");
        assert_eq!((inner.def, inner.exit_blk, inner.scope_depth, inner.marks), (20, Block(200), 2, (4, 1)));
        assert_eq!(inner.ret_dst.unwrap().b, Base::Fr(80));

        // Pop `inner_inline`: control resumes inside `outer_inline`, and def 20 can be inlined again later.
        depth -= 1;
        assert!(!inline_stack_has_def(&frames, depth as usize, 20));

        // Early `return` inside `outer_inline` targets ONLY `outer_inline`'s exit block & slot.
        let outer = active_inline_frame(&frames, depth).expect("outer frame");
        assert_eq!((outer.def, outer.exit_blk, outer.scope_depth, outer.marks), (10, Block(100), 1, (2, 1)));
        assert_eq!(outer.ret_dst.unwrap().b, Base::Fr(64));

        // Pop `outer_inline`: outer caller control flow is completely restored (`active_inline_frame == None`).
        depth -= 1;
        assert!(active_inline_frame(&frames, depth).is_none());
    }

    #[test]
    fn poly_ptr_builtin_whitelist_allows_layout_only_helpers_and_rejects_reflection() {
        assert!(is_safe_poly_ptr_builtin("core::ptr::non_null::{impl#2}::as_ptr"));
        assert!(is_safe_poly_ptr_builtin("core::ptr::non_null::{impl#2}::new_unchecked"));
        assert!(is_safe_poly_ptr_builtin("core::ptr::non_null::{impl#2}::cast"));
        assert!(is_safe_poly_ptr_builtin("core::ptr::non_null::{impl#2}::byte_add"));
        assert!(is_safe_poly_ptr_builtin("core::ptr::const_ptr::{impl#0}::add"));
        assert!(is_safe_poly_ptr_builtin("core::ptr::const_ptr::{impl#0}::cast_mut"));
        assert!(is_safe_poly_ptr_builtin("core::ptr::from_ref"));
        assert!(is_safe_poly_ptr_builtin("core::slice::{impl#0}::len"));
        assert!(is_safe_poly_ptr_builtin("core::slice::from_raw_parts"));
        assert!(is_safe_poly_ptr_builtin("core::result::{impl#0}::is_ok"));
        assert!(is_safe_poly_ptr_builtin("core::hint::likely"));
        assert!(!is_safe_poly_ptr_builtin("core::any::type_name"));
        assert!(!is_safe_poly_ptr_builtin("core::any::TypeId::of"));
        assert!(!is_safe_poly_ptr_builtin("core::ptr::drop_in_place"));
        assert!(!is_safe_poly_ptr_builtin("core::mem::size_of"));
    }

    #[test]
    fn closure_inline_classifier_accepts_tiny_arith_and_ref_pats_and_rejects_loops_returns_and_nested() {
        // 1. `|a, &b| a + *b`: simple param, `&b` ref param, tiny binary expr body -> eligible!
        let mut b = Body::default();
        let root = b.push(k::E_CLOSURE, 0, 0, u32::MAX, [0, 0]);
        let p0 = b.push(k::PARAM, 0, 0, root, [0, 0]);
        let pat0 = b.push(k::PAT_IDENT, 0, 0, p0, [0, 0]);
        close(&mut b, pat0);
        close(&mut b, p0);
        let p1 = b.push(k::PARAM, 0, 0, root, [0, 0]);
        let pat1_ref = b.push(k::PAT_REF, 0, 0, p1, [0, 0]);
        let pat1 = b.push(k::PAT_IDENT, 0, 0, pat1_ref, [0, 0]);
        close(&mut b, pat1);
        close(&mut b, pat1_ref);
        close(&mut b, p1);
        let bin = b.push(k::E_BINARY, k::B_ADD, 0, root, [0, 0]);
        let lhs = local_ref(&mut b, bin, pat0);
        close(&mut b, lhs);
        let deref = b.push(k::E_UNARY, k::U_DEREF, 0, bin, [0, 0]);
        let rhs = local_ref(&mut b, deref, pat1);
        close(&mut b, rhs);
        close(&mut b, deref);
        close(&mut b, bin);
        close(&mut b, root);
        assert!(closure_param_pat_ok(&b, pat0));
        assert!(closure_param_pat_ok(&b, pat1_ref));
        assert!(closure_subtree_inlineable(&b, bin));

        // 2. Reject early `return`, loops, and nested closures in closure body.
        for bad_kind in [k::E_RETURN, k::E_LOOP, k::E_WHILE, k::E_FOR, k::E_CLOSURE] {
            let mut b2 = Body::default();
            let blk = b2.push(k::E_BLOCK, 0, 0, u32::MAX, [0, 0]);
            let st = b2.push(k::STMT_EXPR, 0, 0, blk, [0, 0]);
            let bad = b2.push(bad_kind, 0, 0, st, [0, 0]);
            close(&mut b2, bad);
            close(&mut b2, st);
            close(&mut b2, blk);
            assert!(!closure_subtree_inlineable(&b2, blk), "kind {bad_kind} must be rejected");
        }
    }

    #[test]
    fn classify_body_accepts_dead_debug_assert_e_range_and_tuple_let() {
        // `fn(x) { if false { panic_placeholder }; let (a, _) = x; ..a }`:
        // Dead `if false` skips its body, `PAT_TUPLE` in `let`, and `E_RANGE` all classify cleanly as tier 1 combinator!
        let mut b = Body::default();
        let root = b.push(k::FN, 0, 0, u32::MAX, [0, 0]);
        let params = b.push(k::PARAMS, 0, 0, root, [0, 0]);
        let p0 = b.push(k::PARAM, 0, 0, params, [0, 0]);
        let pat_x = b.push(k::PAT_IDENT, 0, 0, p0, [0, 0]);
        close(&mut b, pat_x);
        close(&mut b, p0);
        close(&mut b, params);

        let blk = b.push(k::E_BLOCK, 0, 0, root, [0, 0]);
        // `if false { loop {} }` (dead `debug_assert!` shape — even a loop inside `if false` is skipped!)
        let s_dbg = b.push(k::STMT_SEMI, 0, 0, blk, [0, 0]);
        let e_if = b.push(k::E_IF, 0, 0, s_dbg, [0, 0]);
        let cond = b.push(k::E_LIT, 0, 0, e_if, [0, 0]);
        b.lit[cond as usize] = concorde_check::ast::lit::BOOL;
        b.litval[cond as usize] = 0;
        close(&mut b, cond);
        let dead_blk = b.push(k::E_BLOCK, 0, 0, e_if, [0, 0]);
        let dead_st = b.push(k::STMT_SEMI, 0, 0, dead_blk, [0, 0]);
        let dead_loop = b.push(k::E_LOOP, 0, 0, dead_st, [0, 0]);
        close(&mut b, dead_loop);
        close(&mut b, dead_st);
        close(&mut b, dead_blk);
        close(&mut b, e_if);
        close(&mut b, s_dbg);

        // `let (a, _) = x;`
        let s_let = b.push(k::STMT_LET, k::F_LET_INIT, 0, blk, [0, 0]);
        let tup = b.push(k::PAT_TUPLE, 0, 0, s_let, [0, 0]);
        let pat_a = b.push(k::PAT_IDENT, 0, 0, tup, [0, 0]);
        close(&mut b, pat_a);
        let pat_w = b.push(k::PAT_WILD, 0, 0, tup, [0, 0]);
        close(&mut b, pat_w);
        close(&mut b, tup);
        let init = local_ref(&mut b, s_let, pat_x);
        close(&mut b, init);
        close(&mut b, s_let);

        // `..a` (`E_RANGE`)
        let s_tail = b.push(k::STMT_EXPR, 0, 0, blk, [0, 0]);
        let rng = b.push(k::E_RANGE, 0, 0, s_tail, [0, 0]);
        let r_a = local_ref(&mut b, rng, pat_a);
        close(&mut b, r_a);
        close(&mut b, rng);
        close(&mut b, s_tail);
        close(&mut b, blk);
        close(&mut b, root);

        let n = b.len();
        let tb = TypedBody { body: b, ty: vec![0; n], pexp: vec![0; n], bm: vec![0; n], ..Default::default() };
        assert!(is_const_false_if(&tb.body, e_if));
        assert_eq!(classify_body_info(&tb), (1, false, false, true));
    }
}
