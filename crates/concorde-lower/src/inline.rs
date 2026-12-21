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

#[inline]
fn is_panic_method_sym(sym: &str) -> bool {
    sym.contains("panic") || sym.contains("unwrap") || sym.contains("expect") || sym.contains("backtrace")
}

#[inline]
fn has_overloaded_deref(tb: &TypedBody, n: u32) -> bool {
    tb.adj.get(&n).is_some_and(|adjs| adjs.iter().any(|a| matches!(a, Adj::Deref { overloaded: true })))
}

#[inline]
fn is_simple_ident_pat(body: &concorde_check::ast::Body, p: u32) -> bool {
    body.kind[p as usize] == k::PAT_IDENT
        && body.res[p as usize] == 0
        && body.flags[p as usize] & (k::F_HAS_SUB | k::F_PAT_REF) == 0
}

#[inline]
fn is_inlineable_expr_pat_kind(kd: u16) -> bool {
    matches!(
        kd,
        k::E_PATH | k::E_LIT | k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD | k::E_REF | k::E_UNARY | k::E_BINARY
        | k::E_CAST | k::E_TUPLE | k::E_STRUCT | k::E_FIELD_INIT | k::E_ARRAY | k::E_INDEX | k::E_RANGE
        | k::E_CALL | k::E_METHOD | k::E_IF | k::E_MATCH | k::E_ASSIGN | k::E_ASSIGN_OP
        | k::PAT_WILD | k::PAT_PATH | k::PAT_TUPLE_STRUCT | k::PAT_STRUCT | k::PAT_FIELD | k::PAT_TUPLE
        | k::PAT_LIT | k::PAT_PAREN | k::PAT_REF | k::PAT_REST
    )
}

/// Checks whether `STMT_LET` node `n` introduces inline-asm or any drop-bearing local binding under `args`.
fn stmt_let_has_drop_or_asm(cx: &mut crate::cx::Cx<'_>, tb: &TypedBody, n: u32, args: &[u32]) -> bool {
    let body = &tb.body;
    let Some(&pat) = body.kid_list(n).first() else { return true };
    for p in (pat as usize)..(body.end(pat) as usize) {
        let is_root = p == pat as usize;
        if (!is_root && body.kind[p] != k::PAT_IDENT) || body.res[p] != 0 {
            continue;
        }
        if body.kind[p] == k::PAT_IDENT
            && cx.f.syms.get(body.payload[p] as usize).map(String::as_str) == Some("__concorde_asm_id")
        {
            return true;
        }
        let raw_ty = tb.pexp.get(p).copied().unwrap_or(0);
        let raw_ty = if raw_ty == 0 { tb.ty.get(p).copied().unwrap_or(0) } else { raw_ty };
        if raw_ty == 0 || cx.mono(raw_ty, args).map_or(true, |lty| cx.needs_drop(lty)) {
            return true;
        }
    }
    false
}

#[inline]
fn node_is_panic_ref(cx: &crate::cx::Cx<'_>, body: &concorde_check::ast::Body, n: usize) -> bool {
    match body.kind[n] {
        k::E_PATH => {
            let r = body.res[n];
            res::class(r) == res::DEF && is_panic_or_backtrace_path(cx.path_str(res::payload(r)))
        }
        k::E_METHOD => cx.f.syms.get(body.payload[n] as usize).is_some_and(|s| is_panic_method_sym(s)),
        _ => false,
    }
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
        if node_is_panic_ref(cx, body, n) {
            return true;
        }
        n += 1;
    }
    false
}

/// Known layout/pointer-only `core` helpers whose behavior depends strictly on physical `(size, align, Primitive,
/// valid_range, !needs_drop)` and never on `TypeId`/`type_name` or trait dispatch on `T`.
#[inline]
fn is_safe_poly_ptr_builtin(path: &str) -> bool {
    const PTR_OPS: &[&str] = &[
        "add", "sub", "offset", "wrapping_add", "wrapping_sub", "wrapping_offset", "byte_add", "byte_sub",
        "byte_offset", "wrapping_byte_add", "wrapping_byte_sub", "wrapping_byte_offset", "is_null", "cast",
        "cast_const", "cast_mut", "addr", "with_addr", "read", "read_unaligned", "write", "write_unaligned",
        "copy_to", "copy_to_nonoverlapping", "copy_from", "copy_from_nonoverlapping", "sub_ptr", "offset_from",
        "byte_offset_from", "is_aligned", "align_offset",
    ];
    const TABLE: &[(&str, &[&str])] = &[
        ("core::ptr::non_null::", &[
            "as_ptr", "as_ref", "as_mut", "new_unchecked", "new", "cast", "dangling", "add", "sub", "offset",
            "byte_add", "byte_sub", "byte_offset", "addr", "from_ref", "from_mut", "read", "write",
            "copy_to", "copy_to_nonoverlapping", "copy_from", "copy_from_nonoverlapping", "offset_from",
            "sub_ptr", "as_slice_len", "as_non_null_ptr", "slice_from_raw_parts",
        ]),
        ("core::ptr::const_ptr::", PTR_OPS),
        ("core::ptr::mut_ptr::", PTR_OPS),
        ("core::ptr::", &[
            "null", "null_mut", "dangling", "dangling_mut", "from_ref", "from_mut", "addr_eq",
            "slice_from_raw_parts", "slice_from_raw_parts_mut", "read", "read_unaligned", "write",
            "write_unaligned", "copy", "copy_nonoverlapping", "swap", "swap_nonoverlapping", "write_bytes",
        ]),
        ("core::mem::manually_drop::", &["new", "into_inner"]),
        ("core::mem::maybe_uninit::", &[
            "new", "uninit", "as_ptr", "as_mut_ptr", "assume_init", "write", "assume_init_read",
            "assume_init_ref", "assume_init_mut",
        ]),
        ("core::mem::", &[
            "size_of", "align_of", "needs_drop", "forget", "replace", "swap", "transmute_copy",
            "size_of_val", "align_of_val",
        ]),
        ("core::slice::", &[
            "len", "is_empty", "as_ptr", "as_mut_ptr", "as_ptr_range", "as_mut_ptr_range", "from_raw_parts",
            "from_raw_parts_mut", "iter", "iter_mut", "first", "last",
        ]),
        ("core::option::", &["is_some", "is_none", "as_ref", "as_mut", "take", "replace", "copied", "ok_or"]),
        ("core::result::", &["is_ok", "is_err", "as_ref", "as_mut", "ok", "err", "copied"]),
        ("core::hint::", &["likely", "unlikely", "cold_path", "unreachable_unchecked", "black_box"]),
        ("core::intrinsics::", &[
            "size_of", "min_align_of", "needs_drop", "copy", "copy_nonoverlapping", "write_bytes",
            "forget", "black_box", "likely", "unlikely", "cold_path", "unreachable", "assume", "offset",
            "arith_offset", "ptr_offset_from", "ptr_offset_from_unsigned", "read_via_copy", "write_via_move",
        ]),
    ];
    let name = path.rsplit("::").next().unwrap_or("");
    TABLE.iter().find(|&&(pre, _)| path.starts_with(pre)).is_some_and(|&(_, names)| names.contains(&name))
}

/// Pure marker traits whose satisfaction is preserved identically by physical-layout canonicalization (`ShapeKey`).
fn is_poly_marker_trait(cx: &crate::cx::Cx<'_>, trait_def: u32) -> bool {
    use concorde_ty::solve_cpu::consts::lk;
    if let Some(&l) = cx.w.lang.get(trait_def as usize) {
        if matches!(l as u32, lk::SIZED | lk::META_SIZED | lk::POINTEE_SIZED | lk::COPY | lk::DESTRUCT) {
            return true;
        }
    }
    matches!(
        cx.path_str(trait_def),
        "core::marker::Send" | "core::marker::Sync" | "core::marker::Unpin" | "core::marker::Freeze"
    )
}

/// Clears every `tk::PARAM(idx)` bit in `mask` reachable from type `t` (returns `false` on unwalkable/const terms).
fn clear_ty_params(tcx: &concorde_ty::solve_cpu::Tcx, t: u32, mask: &mut u32, depth: u32) -> bool {
    use concorde_ty::consts::{CONST_TAG, tk};
    if t == 0 || t == u32::MAX {
        return true;
    }
    if t & CONST_TAG != 0 {
        return false;
    }
    if depth > 16 || (t as usize) >= tcx.n_ents() {
        return false;
    }
    let e = tcx.ent(t);
    if e[0] == tk::PARAM {
        if e[1] < 31 {
            *mask &= !(1u32 << e[1]);
        }
        return true;
    }
    let mut kids = Vec::new();
    tcx.kids(t, &mut kids);
    for k in kids {
        if !clear_ty_params(tcx, k, mask, depth + 1) {
            return false;
        }
    }
    true
}

/// Computes the per-parameter erasability bitmask (`bits 0..31`) from `def`'s header, ABI, attributes, and predicates
/// (allowing `OUTLIVES` + pure marker traits; clearing any parameter constrained by a non-marker trait or projection).
fn def_poly_header_mask(cx: &mut crate::cx::Cx<'_>, def: u32) -> u32 {
    use concorde_ty::consts::pk;
    let n_gen = cx.w.gen_total.get(def as usize).copied().unwrap_or(0) as usize;
    if n_gen == 0 || n_gen > 31 || (def as usize) >= cx.w.defs.len() {
        return 0;
    }
    let path = cx.path_str(def);
    if path.starts_with("core::any::") || path.starts_with("core::intrinsics::") || path.contains("type_name") || path.contains("type_id") {
        return 0;
    }
    if !matches!(cx.abi_name(def), None | Some("Rust" | "rust-cold")) {
        return 0;
    }
    let parent = cx.w.parent(def);
    let pk_parent = cx.w.kind(parent);
    if pk_parent == dk::TRAIT {
        return 0;
    }
    if pk_parent == dk::IMPL {
        let tr = cx.w.impl_trait.get(parent as usize).copied().unwrap_or(concorde_ty::consts::NONE);
        if tr != concorde_ty::consts::NONE && cx.path_str(tr) == "core::any::Any" {
            return 0;
        }
    }
    let _ = cx.item_attr(def, "no_mangle");
    if cx.sh.bits(def) & (ab::H_NO_MANGLE | ab::H_EXPORT_NAME | ab::H_STD_INTERNAL | ab::H_INTRINSIC) != 0 {
        return 0;
    }
    let mut mask = (1u32 << n_gen) - 1;
    let owners = if pk_parent == dk::IMPL { [def, parent] } else { [def, u32::MAX] };
    for owner in owners {
        if owner == u32::MAX {
            continue;
        }
        let preds = cx.w.preds_of(owner);
        let tcx = &cx.lc.tcx.solver.tcx;
        for p in preds {
            match p.kind {
                pk::HOST => {}
                pk::TRAIT if !p.neg => {
                    if is_poly_marker_trait(cx, p.b) {
                        continue;
                    }
                    if p.a == 0 {
                        return 0;
                    }
                    for &arg in tcx.list(p.a) {
                        if !clear_ty_params(tcx, arg, &mut mask, 0) {
                            return 0;
                        }
                    }
                }
                pk::PROJ if !p.neg => {
                    if !clear_ty_params(tcx, p.a, &mut mask, 0) || !clear_ty_params(tcx, p.b, &mut mask, 0) {
                        return 0;
                    }
                }
                _ => return 0,
            }
            if mask == 0 {
                return 0;
            }
        }
    }
    mask
}

/// Checks def-level header & predicate preconditions shared by pure-getter and widened `POLY_PTR_LEAF` checks.
fn def_poly_ptr_header_ok(cx: &mut crate::cx::Cx<'_>, def: u32) -> bool {
    def_poly_header_mask(cx, def) != 0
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

/// Deterministic bounded-depth (`<= 2` hops) check whether `cdef` is safe to call from a widened `POLY_PTR_LEAF` body
/// (no dependence on shard evaluation order -> 100% `CONCORDE_CHAOS` bit-identical).
fn is_safe_poly_callee(cx: &mut crate::cx::Cx<'_>, caller_def: u32, cdef: u32, depth: u8) -> bool {
    if cdef == caller_def || (cdef as usize) >= cx.w.defs.len() {
        return false;
    }
    if matches!(cx.w.kind(cdef), dk::STRUCT | dk::VARIANT) {
        return true;
    }
    let cpath = cx.path_str(cdef);
    if is_safe_poly_ptr_builtin(cpath) {
        return true;
    }
    if is_panic_or_backtrace_path(cpath)
        || cpath.contains("abort")
        || cpath.contains("fail")
        || cpath.contains("type_name")
        || cpath.contains("type_id")
    {
        return false;
    }
    // Any non-generic concrete function cannot observe caller type parameters `T` (guard against panic/backtrace frames).
    if cx.w.gen_total.get(cdef as usize).copied().unwrap_or(1) == 0 && !cx.track_caller(cdef) {
        if let Some(ctb) = cx.body_or_check(cdef) {
            return !body_has_panic_or_backtrace(cx, &ctb);
        }
        return false;
    }
    let Some(ctb) = cx.body_or_check(cdef) else {
        return false;
    };
    let (_, _, pure_getter, _) = classify_body_info(&ctb);
    if pure_getter && body_is_poly_ptr_pure(cx, cdef, &ctb) {
        return true;
    }
    depth < 2 && body_is_poly_ptr_leaf_depth(cx, cdef, &ctb, false, depth + 1)
}

/// Checks whether `def`'s body is eligible for pre-lowering physical `ShapeKey` polymorphization (`ab::POLY_PTR_LEAF`):
/// either a call-free `pure_getter` leaf OR a `<= 256`-node panic-free, non-reflecting helper whose calls only target
/// safe builtins, non-generic panic-free helpers, or bounded-depth `POLY_PTR_LEAF` functions.
fn body_is_poly_ptr_leaf(cx: &mut crate::cx::Cx<'_>, def: u32, tb: &TypedBody, pure_getter: bool) -> bool {
    body_is_poly_ptr_leaf_depth(cx, def, tb, pure_getter, 0)
}

fn body_is_poly_ptr_leaf_depth(
    cx: &mut crate::cx::Cx<'_>,
    def: u32,
    tb: &TypedBody,
    pure_getter: bool,
    depth: u8,
) -> bool {
    if pure_getter {
        return body_is_poly_ptr_pure(cx, def, tb);
    }
    if tb.unsupported.is_some()
        || !tb.closures.is_empty()
        || tb.body.len() > 512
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
            if counted > 256 {
                return false;
            }
        }
        // Guard EVERY overloaded operator / index / method callee recorded by the type checker!
        if let Some(&(cdef, _)) = tb.callee.get(&(n as u32))
            && !is_safe_poly_callee(cx, def, cdef, depth)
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
                if !matches!(cx.w.kind(cdef), dk::STRUCT | dk::VARIANT) && !is_safe_poly_callee(cx, def, cdef, depth) {
                    return false;
                }
            }
            k::E_PATH => {
                let r = body.res[n];
                match res::class(r) {
                    res::LOCAL => {}
                    res::DEF if matches!(cx.w.kind(res::payload(r)), dk::STRUCT | dk::VARIANT) => {}
                    res::DEF if matches!(cx.w.kind(res::payload(r)), dk::CONST | dk::ASSOC_CONST) => {
                        if !cx.path_str(res::payload(r)).starts_with("core::mem::SizedTypeProperties::") {
                            return false;
                        }
                    }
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

/// Computes the full pre-lowering `ShapeKey` erasability bitmask (`bits 0..31`) for generic `def`: combines
/// predicate-safe parameter bits (`def_poly_header_mask`) with body reflection/panic/unsizing safety.
pub(crate) fn compute_poly_param_mask(cx: &mut crate::cx::Cx<'_>, def: u32) -> u32 {
    let mask = def_poly_header_mask(cx, def);
    if mask == 0 {
        return 0;
    }
    let Some(tb) = cx.body_or_check(def) else {
        return 0;
    };
    if cx.inline_body_info(def, &tb).poly_ptr_leaf { mask } else { 0 }
}

impl BodyInfo {
    #[inline]
    fn from_bits(bits: u32) -> Self {
        Self {
            tier: (bits & ab::LEAF_TIER_MASK) >> ab::LEAF_TIER_SHIFT,
            has_panic: (bits & ab::LEAF_HAS_PANIC) != 0,
            tiny_tail: (bits & ab::LEAF_TINY_TAIL) != 0,
            pure_getter: (bits & ab::LEAF_PURE_GETTER) != 0,
            combinator: (bits & ab::LEAF_COMBINATOR) != 0,
            poly_ptr_leaf: (bits & ab::POLY_PTR_LEAF) != 0,
        }
    }

    #[inline]
    fn eligible(
        self,
        max_tier: u32,
        need_tiny: bool,
        core_comb_only: bool,
        allow_combinator: bool,
        need_pure_getter: bool,
        has_inline: bool,
    ) -> bool {
        let comb_ok = self.combinator && !self.has_panic;
        self.tier != 0
            && self.tier <= max_tier
            && (!need_tiny || self.tiny_tail)
            && (!core_comb_only || comb_ok)
            && (!allow_combinator || self.tiny_tail || comb_ok)
            && (!need_pure_getter || self.pure_getter)
            && (has_inline || !self.has_panic)
    }
}

impl crate::cx::Cx<'_> {
    pub fn inline_body_info(&mut self, def: u32, tb: &TypedBody) -> BodyInfo {
        let bits = self.sh.bits(def);
        if bits & ab::LEAF_KNOWN != 0 {
            return BodyInfo::from_bits(bits);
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
    let Some(pn) = body.first_of(0, k::PARAMS) else { return true };
    let mut np = 0usize;
    for c in body.kids(pn) {
        np += 1;
        if np > PM_MAX_PARAMS { return false; }
        let ck = body.kind[c as usize];
        if ck == k::SELF_PARAM { continue; }
        if ck != k::PARAM
            || body.flags[c as usize] & k::F_VARIADIC != 0
            || !body.kid_list(c).first().is_some_and(|&pat| is_simple_ident_pat(body, pat))
        {
            return false;
        }
    }
    true
}

#[inline]
fn is_syntax_only_kind(kd: u16) -> bool {
    matches!(
        kd,
        k::ATTR | k::LIFETIME | k::PATH_SEG | k::GENERIC_ARGS | k::ASSOC_BINDING | k::TY_PATH | k::TY_REF | k::TY_PTR
            | k::TY_TUPLE | k::TY_ARRAY | k::TY_SLICE | k::TY_NEVER | k::TY_INFER | k::TY_FN | k::TY_DYN | k::TY_IMPL
            | k::TY_PAREN
    )
}

fn classify_body_info(tb: &TypedBody) -> (u32, bool, bool, bool) {
    const NO: (u32, bool, bool, bool) = (0, false, false, false);
    if tb.unsupported.is_some() || !tb.closures.is_empty() || tb.body.kind.len() > PM_MAX_BODY_KINDS || !check_simple_params(tb) {
        return NO;
    }
    let body = &tb.body;
    let Some(block) = body.kids(0).into_iter().rev().find(|&c| body.kind[c as usize] == k::E_BLOCK) else { return NO };
    if body.flags[block as usize] != 0 || tb.adj.contains_key(&block) { return NO; }
    let bkids = body.kid_list(block);
    if bkids.is_empty() || bkids.len() > PM_MAX_STMTS { return NO; }
    let mut is_single_tail = bkids.len() == 1 && body.kind[bkids[0] as usize] == k::STMT_EXPR;
    let (mut is_pure_getter, mut has_loop) = (is_single_tail, false);
    let (mut stack, mut top, mut count) = ([0u32; 384], 0usize, 0usize);
    let push_slice = |stack: &mut [u32; 384], top: &mut usize, ks: &[u32]| -> bool {
        if *top + ks.len() > stack.len() { return false; }
        stack[*top..*top + ks.len()].copy_from_slice(ks);
        *top += ks.len();
        true
    };
    if !bkids.iter().all(|&c| matches!(body.kind[c as usize], k::STMT_EXPR | k::STMT_SEMI | k::STMT_LET))
        || !push_slice(&mut stack, &mut top, &bkids)
    {
        return NO;
    }
    while top > 0 {
        top -= 1;
        let n = stack[top];
        let kd = body.kind[n as usize];
        if is_syntax_only_kind(kd) { continue; }
        count += 1;
        if count > TIER3_MAX_NODES { return NO; }
        if matches!(kd, k::E_FOR | k::E_WHILE | k::E_LOOP) {
            (has_loop, is_single_tail) = (true, false);
        } else if matches!(kd, k::E_RETURN | k::E_TRY | k::E_BREAK | k::E_CONTINUE | k::STMT_LET) {
            is_single_tail = false;
        }
        if is_pure_getter
            && (!matches!(
                kd,
                k::E_BLOCK | k::STMT_EXPR | k::E_PATH | k::E_LIT | k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD
                    | k::E_REF | k::E_CAST | k::E_TUPLE | k::E_STRUCT | k::E_FIELD_INIT | k::E_ARRAY
            ) || has_overloaded_deref(tb, n))
        {
            is_pure_getter = false;
        }
        let fl = body.flags[n as usize];
        match kd {
            k::E_BLOCK => {
                if fl & k::F_CONST != 0
                    && fl & (k::F_ASYNC | k::F_GEN | k::F_TRY | k::F_BLOCK_LABEL) == 0
                    && tb.ty.get(n as usize).copied() == Some(concorde_ty::consts::ty::UNIT)
                {
                    continue;
                }
                if fl & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY | k::F_BLOCK_LABEL) != 0 { return NO; }
                let ks = body.kid_list(n);
                if !ks.iter().all(|&c| matches!(body.kind[c as usize], k::STMT_EXPR | k::STMT_SEMI | k::STMT_LET))
                    || !push_slice(&mut stack, &mut top, &ks)
                {
                    return NO;
                }
            }
            k::STMT_EXPR | k::STMT_SEMI => {
                let ks = body.kid_list(n);
                if ks.len() > 1 || !push_slice(&mut stack, &mut top, &ks) { return NO; }
            }
            k::STMT_LET => {
                if fl & k::F_SUPER != 0 || fl & k::F_LET_INIT == 0 { return NO; }
                let ks = body.kid_list(n);
                let idx = if fl & k::F_HAS_TY != 0 { 2 } else { 1 };
                let (Some(&pat), Some(&init)) = (ks.first(), ks.get(idx)) else { return NO };
                if fl & k::F_LET_ELSE != 0 {
                    let Some(&else_blk) = ks.get(idx + 1) else { return NO };
                    if ks.len() != idx + 2 || !push_slice(&mut stack, &mut top, &[pat, init, else_blk]) { return NO; }
                } else {
                    let pat_ok = is_simple_ident_pat(body, pat)
                        || body.kind[pat as usize] == k::PAT_WILD
                        || (body.kind[pat as usize] == k::PAT_TUPLE
                            && body.kid_list(pat).iter().all(|&c| is_simple_ident_pat(body, c) || body.kind[c as usize] == k::PAT_WILD));
                    if !pat_ok || !push_slice(&mut stack, &mut top, &[init]) { return NO; }
                }
            }
            k::ARM if fl & k::F_HAS_GUARD != 0 => return NO,
            k::PAT_IDENT if fl & k::F_HAS_SUB != 0 => return NO,
            k::PAT_IDENT => {}
            k::E_IF if is_const_false_if(body, n) => {}
            kd if kd == k::ARM
                || is_inlineable_expr_pat_kind(kd)
                || matches!(kd, k::E_RETURN | k::E_TRY | k::E_FOR | k::E_WHILE | k::E_LOOP | k::E_BREAK | k::E_CONTINUE) =>
            {
                if !push_slice(&mut stack, &mut top, &body.kid_list(n)) { return NO; }
            }
            _ => return NO,
        }
    }
    let tier = if count <= TIER1_MAX_NODES { 1 } else if count <= TIER2_MAX_NODES { 2 } else { 3 };
    (tier, is_single_tail && count <= TINY_TAIL_MAX_NODES, is_pure_getter && count <= PURE_GETTER_MAX_NODES, !has_loop && count <= COMBINATOR_MAX_NODES)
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

struct InlineSnap {
    m: (usize, usize, u64),
    flags: usize,
    panics: usize,
    pending_pads: usize,
    far: (usize, u32, u32),
    huge: (usize, u64, u32),
    terminate: [Option<Block>; 2],
    sret_dst: Option<(u32, Pl)>,
    sc_call_dst: Option<(u32, u32)>,
    refs_log: usize,
    removed_built: [Option<Pl>; PM_MAX_PARAMS],
    n_removed_built: usize,
}

impl Fx<'_, '_, '_> {
    fn snapshot_inline(&self) -> InlineSnap {
        InlineSnap {
            m: (self.b.m.n_ops, self.b.m.n_blocks, self.b.m.bound_words),
            flags: self.flags.len(),
            panics: self.panics.len(),
            pending_pads: self.pending_pads.len(),
            far: (self.far_ops.len(), self.far_size, self.far_align),
            huge: (self.huge_ops.len(), self.huge_size, self.huge_align),
            terminate: self.terminate,
            sret_dst: self.sret_dst,
            sc_call_dst: self.sc_call_dst,
            refs_log: self.cx.refs.as_ref().map_or(0, |r| r.log.len()),
            removed_built: [None; PM_MAX_PARAMS],
            n_removed_built: 0,
        }
    }

    fn rollback_inline(&mut self, snap: InlineSnap) {
        self.b.m.block_first_op.as_mut_slice()[snap.m.1..self.b.m.n_blocks].fill(0);
        (self.b.m.n_ops, self.b.m.n_blocks, self.b.m.bound_words) = snap.m;
        self.flags.truncate(snap.flags);
        self.panics.truncate(snap.panics);
        if self.pending_pads.len() > snap.pending_pads {
            self.pending_pads.truncate(snap.pending_pads);
            self.pads.retain(|_, b| (b.0 as usize) < snap.m.1);
        }
        self.far_ops.truncate(snap.far.0);
        (self.far_size, self.far_align) = (snap.far.1, snap.far.2);
        self.huge_ops.truncate(snap.huge.0);
        (self.huge_size, self.huge_align) = (snap.huge.1, snap.huge.2);
        self.terminate = snap.terminate;
        self.sret_dst = snap.sret_dst;
        self.sc_call_dst = snap.sc_call_dst;
        if let Some(r) = self.cx.refs.as_mut() {
            r.log.truncate(snap.refs_log);
        }
        for p in snap.removed_built[..snap.n_removed_built].iter().flatten() {
            self.built_args.push(*p);
        }
    }

    fn take_call_ret_dst(&mut self, ret: u32) -> Option<Pl> {
        match (self.sret_dst, self.sc_call_dst) {
            (Some((t, d)), _) if t == ret => {
                self.sret_dst = None;
                Some(d)
            }
            (_, Some((t, s))) if t == ret => {
                self.sc_call_dst = None;
                Some(Pl { b: Base::Fr(s), off: 0, meta: None })
            }
            _ => None,
        }
    }

    fn bind_inline_arg(&mut self, snap: &mut InlineSnap, v: V, pt: u32, addr: bool) -> R<Pl> {
        if let V::Mem(q) = v
            && let Some(i) = self.built_args.iter().position(|&b| crate::expr::same_pl(b, q))
        {
            snap.removed_built[snap.n_removed_built] = Some(self.built_args.swap_remove(i));
            snap.n_removed_built += 1;
        }
        let tl = self.tl(pt)?;
        if tl.size == 0 {
            return Ok(Pl { b: Base::Fr(0), off: 0, meta: None });
        }
        Ok(match v {
            V::Zst => Pl { b: Base::Fr(0), off: 0, meta: None },
            V::Sc(s, _) if !addr => Pl { b: Base::Fr(s), off: 0, meta: None },
            V::Mem(p) if !addr && p.meta.is_none() && matches!(p.b, Base::Fr(_) | Base::Far(_)) => p,
            other => {
                let p = self.obj(tl.size, tl.align);
                self.store_v(p, other, &tl);
                p
            }
        })
    }

    /// Swaps per-body `Fx` state, pushes `InlineFrame` & scope, executes `emit`, restores all state, and rolls back
    /// `snap` cleanly on `Err` so the caller can fall back to a normal `OP_CALL`.
    #[allow(clippy::too_many_arguments)]
    fn run_inlined_body(
        &mut self,
        snap: InlineSnap,
        depth: usize,
        frame_def: u32,
        tb: std::sync::Arc<TypedBody>,
        args: Vec<u32>,
        callee_locals: FxMap<u32, (Pl, u32)>,
        clo: Option<CloEnv>,
        site: u32,
        tc_loc: Option<u32>,
        edition: u16,
        ret: u32,
        ret_dst: Option<Pl>,
        exit_blk: Block,
        emit: impl FnOnce(&mut Self, (usize, usize)) -> R<V>,
    ) -> R<Option<V>> {
        let saved_tb = std::mem::replace(&mut self.tb, tb);
        let saved_args = std::mem::replace(&mut self.args, args);
        let saved_locals = std::mem::replace(&mut self.locals, callee_locals);
        let saved_tmemo = std::mem::take(&mut self.tmemo);
        let saved_lflag = std::mem::take(&mut self.lflag);
        let saved_loops = std::mem::take(&mut self.loops);
        let saved_clo = std::mem::replace(&mut self.clo, clo);
        let saved_move_cands = self.move_cands.take();
        let saved_site = std::mem::replace(&mut self.site, site);
        let saved_site_tok = self.site_tok.take();
        let saved_caller_loc = std::mem::replace(&mut self.caller_loc, tc_loc);
        let saved_cur_call = self.cur_call.take();
        let saved_become_call = self.become_call.take();
        let saved_dest = self.dest.take();
        let saved_sc_dest = self.sc_dest.take();
        let saved_sret_dst = self.sret_dst.take();
        let saved_sc_call_dst = self.sc_call_dst.take();
        let saved_ext = (
            self.extending, self.place_ext, self.term_block, self.super_ext,
            self.hold_temps, self.promote_base, self.tail_level.take(), self.ext_at.take(),
        );
        let saved_edition = std::mem::replace(&mut self.edition, edition);
        (self.extending, self.place_ext, self.term_block, self.super_ext, self.hold_temps, self.promote_base) =
            (false, false, false, false, false, false);

        let scope_depth = self.scopes.len();
        let marks = (self.temps.len(), self.arg_ents.len());
        self.inline_frames[depth] = InlineFrame { def: frame_def, ret_ty: ret, ret_dst, exit_blk, scope_depth, marks };
        self.inline_depth = (depth + 1) as u8;

        self.push_scope();
        let res = emit(self, marks);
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
            self.extending, self.place_ext, self.term_block, self.super_ext,
            self.hold_temps, self.promote_base, self.tail_level, self.ext_at,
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
                self.rollback_inline(snap);
                Ok(None)
            }
        }
    }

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

    fn inline_env_blocked(&self, depth: usize, def: u32, n_vals: usize) -> bool {
        self.cx.ceval.mode
            || self.coro.is_some()
            || self.promote
            || self.cx.small_reserve > 0
            || self.cx.inh_ctx
            || n_vals > PM_MAX_PARAMS
            || (self.become_call.is_some() && self.become_call == self.cur_call)
            || inline_stack_has_def(&self.inline_frames, depth, def)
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
        let gen_cap = (policy.inline_generic_max_caller as usize).max(if is_btree_caller { BTREE_MAX_CALLER } else { 0 });
        let (max_inline_tier, max_depth, max_caller) = if self.cx.is_pm_host || self.inline_root_user {
            (policy.inline_attr_tier as u32, policy.inline_max_depth as usize, policy.inline_user_max_caller as usize)
        } else if !self.args.is_empty() && self.tb.body.kind.len() <= gen_cap {
            (policy.inline_attr_tier as u32, policy.inline_max_depth as usize, gen_cap)
        } else if policy.inline_core_small && self.cx.in_core_or_alloc(self.tb.def) && self.tb.body.kind.len() <= CORE_MAX_CALLER {
            (policy.inline_attr_tier.min(1) as u32, (policy.inline_max_depth as usize).min(CORE_MAX_DEPTH), CORE_MAX_CALLER)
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
        // Cap accumulated caller IR ops so unrolled loops (e.g. `sha256::unroll::compress_block`) do not blow past
        // `NORMAL_MAX_OPS` (disabling peephole) and direct slot reach into multi-hundred-KiB functions.
        let max_caller_ops = if self.cx.is_pm_host || policy.inline_attr_tier >= 2 { 16384 } else { 3500 };
        if self.inline_env_blocked(depth, d, vals.len())
            || depth >= eff_max_depth
            || self.tb.body.kind.len() > max_caller
            || self.b.m.n_ops.saturating_sub(self.b.first_op()) >= max_caller_ops
        {
            return Ok(None);
        }
        let _ = self.cx.item_attr(d, "inline");
        let bits = self.cx.sh.bits(d);
        if bits & (ab::H_INLINE_NEVER | ab::H_COLD) != 0 {
            return Ok(None);
        }
        let (has_inline, has_inline_always) = ((bits & ab::H_INLINE) != 0, (bits & ab::H_INLINE_ALWAYS) != 0);
        let user_combinator = policy.inline_user_combinator
            && ((self.inline_root_user && depth < 2)
                || (depth < 2 && !self.args.is_empty() && (is_btree_caller || self.tb.body.kind.len() <= GENERIC_COMBINATOR_MAX_CALLER))
                || core_comb_only);
        let btree_auto = !has_inline && !core_comb_only && policy.inline_auto_mode == 1 && depth < eff_max_depth && btree_callee;
        let (max_tier, need_tiny, allow_combinator, need_pure_getter) = if has_inline {
            if max_inline_tier == 0 { return Ok(None); }
            if policy.inline_attr_tiny_only && user_combinator {
                (if core_comb_only { max_inline_tier } else { max_inline_tier.max(2) }, false, true, false)
            } else {
                (max_inline_tier, policy.inline_attr_tiny_only, false, false)
            }
        } else {
            if core_comb_only || policy.inline_auto_mode == 0 || bits & (ab::H_NO_MANGLE | ab::H_EXPORT_NAME | ab::H_STD_INTERNAL) != 0 {
                return Ok(None);
            }
            if btree_auto { (if depth < 2 { 2 } else { 1 }, false, true, false) } else { (1, false, false, policy.inline_auto_mode == 1) }
        };
        // Fast-reject cached ineligible callees before touching def name/path strings (95%+ of repeated calls).
        if bits & ab::LEAF_KNOWN != 0
            && !BodyInfo::from_bits(bits).eligible(max_tier, need_tiny, core_comb_only, allow_combinator, need_pure_getter, has_inline)
        {
            return Ok(None);
        }
        if has_inline {
            if (need_tiny || allow_combinator) && matches!(self.cx.name_str(d), "fold" | "try_fold" | "rfold" | "try_rfold") {
                return Ok(None);
            }
            if allow_combinator
                && (is_panic_or_backtrace_path(self.cx.path_str(d))
                    || (core_comb_only && is_panic_or_backtrace_path(self.cx.path_str(self.tb.def))))
            {
                return Ok(None);
            }
        } else if (self.cx.name_str(d) == "drop" && self.cx.w.kind(self.cx.w.parent(d)) == dk::IMPL)
            || is_panic_or_backtrace_path(self.cx.path_str(d))
        {
            return Ok(None);
        }
        let Some(tb) = self.cx.body_or_check(d) else { return Ok(None) };
        let info = self.cx.inline_body_info(d, &tb);
        if !info.eligible(max_tier, need_tiny, core_comb_only, allow_combinator, need_pure_getter, has_inline) {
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
            match body.kind[n] {
                k::E_RETURN | k::E_TRY => has_return = true,
                k::STMT_LET if stmt_let_has_drop_or_asm(self.cx, &tb, n as u32, a) => return Ok(None),
                _ => {}
            }
        }
        let bkids = body.kid_list(block);
        let single_tail = (bkids.len() == 1 && body.kind[bkids[0] as usize] == k::STMT_EXPR)
            .then(|| body.kid_list(bkids[0]).first().copied())
            .flatten();
        let scan_root = single_tail.unwrap_or(block);

        let mut snap = self.snapshot_inline();
        let mut callee_locals: FxMap<u32, (Pl, u32)> = FxMap::default();
        for (&bnode, &(v, pt)) in param_nodes[..n_params].iter().zip(vals.iter()) {
            let addr = param_slot_addressed(&tb, scan_root, bnode);
            let pl = self.bind_inline_arg(&mut snap, v, pt, addr)?;
            callee_locals.insert(bnode, (pl, pt));
        }

        let dst = self.take_call_ret_dst(ret);
        let (rtl, ret_dst, exit_blk) = if has_return {
            let rtl = self.tl(ret)?;
            let rd = (rtl.size > 0).then(|| dst.unwrap_or_else(|| self.obj(rtl.size, rtl.align)));
            (Some(rtl), rd, self.b.new_block())
        } else {
            (None, dst, Block(0))
        };
        let tc_loc = if callee_tc { Some(self.caller_arg()?) } else { None };
        let edition = self.cx.edition_of(d);

        self.run_inlined_body(
            snap, depth, d, tb, a.to_vec(), callee_locals, None, scan_root, tc_loc, edition, ret, ret_dst, exit_blk,
            |fx, marks| {
                let v = if let Some(tail) = single_tail {
                    fx.expr_dest(tail, ret_dst)?.0
                } else {
                    let last = bkids.len() - 1;
                    for &s in &bkids[..last] {
                        fx.stmt(s)?;
                    }
                    let last_s = bkids[last];
                    if fx.nk(last_s) == k::STMT_EXPR && fx.kids(last_s).len() == 1 {
                        let k0 = fx.kids(last_s)[0];
                        fx.expr_dest(k0, ret_dst)?.0
                    } else {
                        fx.stmt(last_s)?;
                        fx.undef(ret)?
                    }
                };
                if let Some(rtl) = rtl.as_ref() {
                    if let Some(rd) = ret_dst {
                        fx.store_v(rd, v, rtl);
                    }
                    fx.flush_temps(marks.0)?;
                    fx.pop_scope()?;
                    fx.enter(exit_blk);
                    Ok(fx.finish_result(ret_dst, rtl))
                } else {
                    fx.flush_temps(marks.0)?;
                    fx.pop_scope()?;
                    Ok(v)
                }
            },
        )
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
        if self.nounwind || self.inline_env_blocked(depth, clo_def, vals.len()) {
            return Ok(None);
        }
        let Some((owner, node)) = self.cx.sess.closure(clo_def) else { return Ok(None) };
        let Some(tb) = self.cx.body_or_check(owner) else { return Ok(None) };
        let Some(cl) = tb.closures.iter().find(|c| c.node == node).cloned() else { return Ok(None) };
        if tb.body.flags[node as usize] & (k::F_ASYNC | k::F_GEN) != 0
            || (cl.kind == 2 && self.cx.needs_drop(cty))
            || self.cx.overflow_checks(&crate::inst::Key::new(crate::inst::kind::CLOSURE, clo_def, vec![])) != self.cx.ovf
            || cl.params.len() != vals.len()
            || self.cx.mono(cl.ret, key_args).ok() != Some(ret)
        {
            return Ok(None);
        }
        for (&cp, &(_, pt)) in cl.params.iter().zip(vals.iter()) {
            if self.cx.needs_drop(pt) || self.cx.mono(cp, key_args).ok() != Some(pt) {
                return Ok(None);
            }
        }

        let body = &tb.body;
        let kids = body.kid_list(node);
        let Some(&body_node) = kids.last() else { return Ok(None) };
        let (mut param_pats, mut n_params) = ([0u32; PM_MAX_PARAMS], 0usize);
        for &c in &kids[..kids.len() - 1] {
            if body.kind[c as usize] != k::PARAM { continue; }
            if n_params >= PM_MAX_PARAMS { return Ok(None); }
            let Some(&pat) = body.kid_list(c).first().filter(|&&p| closure_param_pat_ok(body, p)) else { return Ok(None) };
            param_pats[n_params] = pat;
            n_params += 1;
        }
        if n_params != vals.len() || !closure_subtree_inlineable(body, body_node) {
            return Ok(None);
        }
        let end = body.end(body_node) as usize;
        if (body_node as usize..end).any(|n| body.kind[n] == k::STMT_LET && stmt_let_has_drop_or_asm(self.cx, &tb, n as u32, key_args)) {
            return Ok(None);
        }
        if policy.inline_attr_tiny_only {
            if !closure_body_m9_safe(self.cx, &tb, body_node, key_args, true) { return Ok(None); }
        } else if (body_node as usize..end).any(|n| node_is_panic_ref(self.cx, body, n)) {
            return Ok(None);
        }

        let mut offs = Vec::with_capacity(cl.caps.len());
        if !cl.caps.is_empty() {
            let ctl = self.tl(cty)?;
            for i in 0..cl.caps.len() {
                offs.push(self.field_off(&ctl, 0, i)?);
            }
        }

        let mut snap = self.snapshot_inline();
        // Avoid taking `self.addr(env_pl)` for zero-capture closures (`|a, b| a + *b`) so caller slots stay unpoisoned.
        let env_ptr = if cl.caps.is_empty() { 0 } else { self.addr(env_pl) };

        let mut callee_locals: FxMap<u32, (Pl, u32)> = FxMap::default();
        let mut complex_params = [(0u32, Pl { b: Base::Fr(0), off: 0, meta: None }, 0u32); PM_MAX_PARAMS];
        let mut n_complex = 0usize;
        for (&pat, &(v, pt)) in param_pats[..n_params].iter().zip(vals.iter()) {
            let simple_ident = is_simple_ident_pat(body, pat);
            let addr = !simple_ident || param_slot_addressed(&tb, body_node, pat);
            let pl = self.bind_inline_arg(&mut snap, v, pt, addr)?;
            if simple_ident {
                callee_locals.insert(pat, (pl, pt));
            } else {
                complex_params[n_complex] = (pat, pl, pt);
                n_complex += 1;
            }
        }

        let ret_dst = self.take_call_ret_dst(ret);
        let edition = self.cx.edition_of(owner);
        self.run_inlined_body(
            snap, depth, clo_def, tb, key_args.to_vec(), callee_locals,
            Some(CloEnv { info: cl, env_ptr, offs }), body_node, None, edition, ret, ret_dst, Block(0),
            |fx, marks| {
                for &(pat, pl, pt) in &complex_params[..n_complex] {
                    fx.bind_param(pat, pl, pt)?;
                }
                let (v, _) = fx.expr_dest(body_node, ret_dst)?;
                fx.flush_temps(marks.0)?;
                fx.pop_scope()?;
                Ok(v)
            },
        )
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
    if ["wrapping_", "saturating_", "rotate_", "count_", "leading_", "trailing_"].iter().any(|p| name.starts_with(p))
        || matches!(
            name,
            "swap_bytes" | "reverse_bits" | "to_ne_bytes" | "to_le_bytes" | "to_be_bytes"
                | "from_ne_bytes" | "from_le_bytes" | "from_be_bytes"
                | "as_ptr" | "as_mut_ptr" | "len" | "is_empty" | "addr" | "cast" | "cast_const" | "cast_mut"
                | "is_null" | "is_some" | "is_none" | "is_ok" | "is_err" | "as_ref" | "as_mut" | "copied"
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
    for n in (body_node as usize)..(body.end(body_node) as usize) {
        if has_overloaded_deref(tb, n as u32) {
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
                        let Some((sub_owner, sub_node)) = cx.sess.closure(sub_def) else {
                            return false;
                        };
                        let Some(sub_tb) = cx.body_or_check(sub_owner) else {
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
            k::E_BLOCK if fl & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY | k::F_BLOCK_LABEL) != 0 => return false,
            k::E_BLOCK | k::STMT_EXPR | k::STMT_SEMI => {}
            k::STMT_LET => {
                if fl & k::F_SUPER != 0 || fl & k::F_LET_INIT == 0 || fl & k::F_LET_ELSE != 0 {
                    return false;
                }
                let Some(&pat) = body.kid_list(n as u32).first() else { return false };
                if !is_simple_ident_pat(body, pat) {
                    return false;
                }
            }
            k::ARM if fl & k::F_HAS_GUARD != 0 => return false,
            k::ARM => {}
            k::PAT_IDENT if fl & k::F_HAS_SUB != 0 => return false,
            k::PAT_IDENT => {}
            _ if is_inlineable_expr_pat_kind(kd) => {}
            _ => return false,
        }
    }
    count > 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_check::ast::Body;

    #[derive(Default)]
    struct BB(Body);
    impl BB {
        fn node<R>(&mut self, kd: u16, fl: u32, p: u32, f: impl FnOnce(&mut Self, u32) -> R) -> (u32, R) {
            let n = self.0.push(kd, fl, 0, p, [0, 0]);
            let r = f(self, n);
            self.0.size[n as usize] = self.0.len() as u32 - n;
            (n, r)
        }
        fn leaf(&mut self, kd: u16, fl: u32, p: u32) -> u32 { self.0.push(kd, fl, 0, p, [0, 0]) }
        fn lref(&mut self, p: u32, b: u32) -> u32 {
            let n = self.leaf(k::E_PATH, 0, p);
            self.0.res[n as usize] = res::make(res::LOCAL, b);
            n
        }
        fn fn1<R>(self_param: bool, f: impl FnOnce(&mut Self, u32, u32) -> R) -> (TypedBody, u32, u32, R) {
            let mut bb = Self::default();
            let (_, (blk, px, r)) = bb.node(k::FN, 0, u32::MAX, |b, root| {
                let (_, px) = b.node(k::PARAMS, 0, root, |b, ps| {
                    if self_param { b.leaf(k::SELF_PARAM, 0, ps) } else { b.node(k::PARAM, 0, ps, |b, p0| b.leaf(k::PAT_IDENT, 0, p0)).1 }
                });
                let (blk, r) = b.node(k::E_BLOCK, 0, root, |b, blk| f(b, blk, px));
                (blk, px, r)
            });
            let n = bb.0.len();
            (TypedBody { body: bb.0, ty: vec![0; n], pexp: vec![0; n], bm: vec![0; n], ..Default::default() }, blk, px, r)
        }
    }

    fn build_early_return_body(extra_stmt: Option<u16>) -> (TypedBody, u32, u32) {
        let (tb, blk, px, _) = BB::fn1(false, |b, blk, px| {
            let (_, pa) = b.node(k::STMT_LET, k::F_LET_INIT, blk, |b, s| { let pa = b.leaf(k::PAT_IDENT, 0, s); b.lref(s, px); pa });
            b.node(k::STMT_EXPR, 0, blk, |b, s| {
                b.node(k::E_IF, 0, s, |b, eif| {
                    b.lref(eif, pa);
                    b.node(k::E_BLOCK, 0, eif, |b, tb| {
                        b.node(k::STMT_SEMI, 0, tb, |b, sr| { b.node(k::E_RETURN, k::F_HAS_VALUE, sr, |b, er| { b.lref(er, px); }); });
                    });
                });
            });
            if let Some(kd) = extra_stmt { b.node(k::STMT_SEMI, 0, blk, |b, s| { b.leaf(kd, 0, s); }); }
            b.node(k::STMT_EXPR, 0, blk, |b, s| { b.lref(s, pa); });
        });
        (tb, blk, px)
    }

    #[test]
    fn pm_host_inline_accepts_early_return_try_for_while_and_let_else() {
        let (ok_tb, blk, pat_x) = build_early_return_body(None);
        assert_eq!(classify_body(&ok_tb), 1, "small early return + let + if must classify as tier 1");
        assert!(!param_slot_addressed(&ok_tb, blk, pat_x), "`return x` does not take `x`'s stack address");

        for allowed in [k::E_TRY, k::E_FOR, k::E_WHILE, k::E_LOOP, k::E_BREAK, k::E_CONTINUE] {
            assert!(classify_body(&build_early_return_body(Some(allowed)).0) > 0, "kind {allowed} must be accepted for inlining");
        }
        let (le_tb, ..) = BB::fn1(false, |b, blk, px| {
            let (_, pv) = b.node(k::STMT_LET, k::F_LET_INIT | k::F_LET_ELSE, blk, |b, s| {
                let pv = b.leaf(k::PAT_IDENT, 0, s);
                b.lref(s, px);
                b.node(k::E_BLOCK, 0, s, |b, eb| {
                    b.node(k::STMT_SEMI, 0, eb, |b, sr| { b.node(k::E_RETURN, k::F_HAS_VALUE, sr, |b, er| { b.lref(er, px); }); });
                });
                pv
            });
            b.node(k::STMT_EXPR, 0, blk, |b, s| { b.lref(s, pv); });
        });
        assert_eq!(classify_body(&le_tb), 1, "`let .. else` with early return must classify as tier 1");
        for disallowed in [k::E_LET, k::E_CLOSURE, k::E_AWAIT] {
            assert_eq!(classify_body(&build_early_return_body(Some(disallowed)).0), 0, "kind {disallowed} must be rejected");
        }
    }

    #[test]
    fn classify_body_tiers_scale_deterministically_by_node_count() {
        let make_chain = |n_adds: usize| -> TypedBody {
            BB::fn1(false, |b, blk, px| {
                b.node(k::STMT_EXPR, 0, blk, |b, s| {
                    let mut open = Vec::with_capacity(n_adds);
                    let mut p = s;
                    for _ in 0..n_adds {
                        let bin = b.leaf(k::E_BINARY, 0, p);
                        b.lref(bin, px);
                        open.push(bin);
                        p = bin;
                    }
                    b.lref(p, px);
                    for bin in open.into_iter().rev() {
                        b.0.size[bin as usize] = b.0.len() as u32 - bin;
                    }
                });
            }).0
        };
        assert_eq!(classify_body_info(&make_chain(5)), (1, true, false, true));
        assert_eq!(classify_body_info(&make_chain(8)), (1, false, false, true));
        assert_eq!(classify_body_info(&make_chain(30)), (2, false, false, true));
        assert_eq!(classify_body_info(&make_chain(32)), (3, false, false, false));
        assert_eq!(classify_body(&make_chain(40)), 3);
        assert_eq!(classify_body(&make_chain(50)), 0);

        let (mut ctb, _, _, ccblk) = BB::fn1(true, |b, blk, cs| {
            let (_, ccblk) = b.node(k::STMT_SEMI, 0, blk, |b, s| b.node(k::E_BLOCK, k::F_CONST, s, |b, cb| { b.leaf(k::E_PATH, 0, cb); }).0);
            b.node(k::STMT_EXPR, 0, blk, |b, s| { b.lref(s, cs); });
            ccblk
        });
        ctb.ty[ccblk as usize] = concorde_ty::consts::ty::UNIT;
        assert_eq!(classify_body_info(&ctb), (1, false, false, true));

        let (mut gtb, _, _, gpath) = BB::fn1(true, |b, blk, gs| {
            b.node(k::STMT_EXPR, 0, blk, |b, s| b.node(k::E_REF, 0, s, |b, r| b.node(k::E_FIELD, 0, r, |b, f| b.lref(f, gs)).1).1).1
        });
        assert_eq!(classify_body_info(&gtb), (1, true, true, true));
        gtb.adj.insert(gpath, vec![Adj::Deref { overloaded: true }]);
        assert_eq!(classify_body_info(&gtb), (1, true, false, true));
    }

    #[test]
    fn free_fat_lto_panic_path_filter_protects_backtraces() {
        for p in [
            "core::panicking::panic_fmt",
            "std::rt::begin_panic",
            "std::sys::backtrace::__rust_begin_short_backtrace",
            "core::option::unwrap_failed",
            "core::result::expect_failed",
        ] {
            assert!(is_panic_or_backtrace_path(p));
        }
        assert!(!is_panic_or_backtrace_path("alloc::collections::btree::search::search_linear"));
        assert!(!is_panic_or_backtrace_path("core::fmt::Formatter::pad_integral"));
    }

    #[test]
    fn nested_inline_early_return_preserves_outer_control_flow() {
        let mut frames = [InlineFrame::EMPTY; PM_MAX_DEPTH];
        let mut depth = 0u8;
        let mk = |def, ret_ty, fr, blk, sd, marks| InlineFrame {
            def, ret_ty, ret_dst: Some(Pl { b: Base::Fr(fr), off: 0, meta: None }), exit_blk: Block(blk), scope_depth: sd, marks,
        };
        assert!(active_inline_frame(&frames, depth).is_none());
        assert!(!inline_stack_has_def(&frames, 0, 10));
        frames[0] = mk(10, 1, 64, 100, 1, (2, 1));
        depth = 1;
        assert!(inline_stack_has_def(&frames, depth as usize, 10));
        assert!(!inline_stack_has_def(&frames, depth as usize, 20));
        frames[1] = mk(20, 2, 80, 200, 2, (4, 1));
        depth = 2;
        assert!(inline_stack_has_def(&frames, depth as usize, 10) && inline_stack_has_def(&frames, depth as usize, 20));

        let inner = active_inline_frame(&frames, depth).expect("inner frame");
        assert_eq!((inner.def, inner.exit_blk, inner.scope_depth, inner.marks, inner.ret_dst.unwrap().b), (20, Block(200), 2, (4, 1), Base::Fr(80)));
        depth -= 1;
        assert!(!inline_stack_has_def(&frames, depth as usize, 20));
        let outer = active_inline_frame(&frames, depth).expect("outer frame");
        assert_eq!((outer.def, outer.exit_blk, outer.scope_depth, outer.marks, outer.ret_dst.unwrap().b), (10, Block(100), 1, (2, 1), Base::Fr(64)));
        depth -= 1;
        assert!(active_inline_frame(&frames, depth).is_none());
    }

    #[test]
    fn poly_ptr_builtin_whitelist_allows_layout_only_helpers_and_rejects_reflection() {
        for ok in [
            "core::ptr::non_null::{impl#2}::as_ptr", "core::ptr::non_null::{impl#2}::new_unchecked",
            "core::ptr::non_null::{impl#2}::cast", "core::ptr::non_null::{impl#2}::byte_add",
            "core::ptr::const_ptr::{impl#0}::add", "core::ptr::const_ptr::{impl#0}::cast_mut",
            "core::ptr::from_ref", "core::slice::{impl#0}::len", "core::slice::from_raw_parts",
            "core::result::{impl#0}::is_ok", "core::hint::likely", "core::mem::size_of",
            "core::mem::align_of", "core::mem::needs_drop",
        ] {
            assert!(is_safe_poly_ptr_builtin(ok));
        }
        for bad in [
            "core::any::type_name", "core::any::TypeId::of", "core::ptr::drop_in_place",
            "core::mem::maybe_uninit::assume_init_drop", "core::panicking::panic",
        ] {
            assert!(!is_safe_poly_ptr_builtin(bad));
        }
    }

    #[test]
    fn closure_inline_classifier_accepts_tiny_arith_and_ref_pats_and_rejects_loops_returns_and_nested() {
        let mut bb = BB::default();
        let (_, (pat0, pat1_ref, bin)) = bb.node(k::E_CLOSURE, 0, u32::MAX, |b, root| {
            let pat0 = b.node(k::PARAM, 0, root, |b, p| b.leaf(k::PAT_IDENT, 0, p)).1;
            let (pat1_ref, pat1) = b.node(k::PARAM, 0, root, |b, p| b.node(k::PAT_REF, 0, p, |b, r| b.leaf(k::PAT_IDENT, 0, r))).1;
            let (bin, _) = b.node(k::E_BINARY, k::B_ADD, root, |b, bin| {
                b.lref(bin, pat0);
                b.node(k::E_UNARY, k::U_DEREF, bin, |b, d| { b.lref(d, pat1); });
            });
            (pat0, pat1_ref, bin)
        });
        assert!(closure_param_pat_ok(&bb.0, pat0));
        assert!(closure_param_pat_ok(&bb.0, pat1_ref));
        assert!(closure_subtree_inlineable(&bb.0, bin));

        for bad_kind in [k::E_RETURN, k::E_LOOP, k::E_WHILE, k::E_FOR, k::E_CLOSURE] {
            let mut b2 = BB::default();
            let (blk, _) = b2.node(k::E_BLOCK, 0, u32::MAX, |b, blk| { b.node(k::STMT_EXPR, 0, blk, |b, st| { b.leaf(bad_kind, 0, st); }); });
            assert!(!closure_subtree_inlineable(&b2.0, blk), "kind {bad_kind} must be rejected");
        }
    }

    #[test]
    fn classify_body_accepts_dead_debug_assert_e_range_and_tuple_let() {
        let (tb, _, _, e_if) = BB::fn1(false, |b, blk, px| {
            let (_, e_if) = b.node(k::STMT_SEMI, 0, blk, |b, s| {
                b.node(k::E_IF, 0, s, |b, eif| {
                    let c = b.leaf(k::E_LIT, 0, eif);
                    b.0.lit[c as usize] = concorde_check::ast::lit::BOOL;
                    b.0.litval[c as usize] = 0;
                    b.node(k::E_BLOCK, 0, eif, |b, db| { b.node(k::STMT_SEMI, 0, db, |b, ds| { b.leaf(k::E_LOOP, 0, ds); }); });
                }).0
            });
            let (_, pa) = b.node(k::STMT_LET, k::F_LET_INIT, blk, |b, s| {
                let pa = b.node(k::PAT_TUPLE, 0, s, |b, t| { let pa = b.leaf(k::PAT_IDENT, 0, t); b.leaf(k::PAT_WILD, 0, t); pa }).1;
                b.lref(s, px);
                pa
            });
            b.node(k::STMT_EXPR, 0, blk, |b, s| { b.node(k::E_RANGE, 0, s, |b, r| { b.lref(r, pa); }); });
            e_if
        });
        assert!(is_const_false_if(&tb.body, e_if));
        assert_eq!(classify_body_info(&tb), (1, false, false, true));
    }
}
