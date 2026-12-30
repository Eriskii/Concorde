//! 100%-deterministic multi-tier `#[inline]` + "Free Fat-LTO" auto-inlining driven by [`crate::OptPolicy`].
//!
//! Each def's body is classified once per build into `(nodes, tier, has_loop, has_panic, tiny_tail, pure_getter,
//! combinator)` cached lock-free in `Shared::body_meta` (`0` = ineligible, `1` = `<= 24` nodes, `2` = `<= 64`,
//! `3` = `<= 128`, `4` = `<= 224` nodes).
//! Call sites read their budgets solely from `Cx::opt_policy()` (single source of truth in `worklist.rs`):
//! - `--fast` (`FAST`): inlining disabled (`inline_max_depth == 0`).
//! - Default (`DEFAULT`): `<= 16`-node single-tail `#[inline]` (`LEAF_TINY_TAIL`, excluding `fold*`) + `<= 10`-node
//!   call/branch/arithmetic/index-free non-`#[inline]` getters (`LEAF_PURE_GETTER`), preserving 100% `m9` parity.
//! - Size (`OS`/`OZ`): `LEAF_TINY_TAIL` + `LEAF_PURE_GETTER` (including small `core`/`alloc` callers).
//! - Release (`O1`/`O2`/`O3`/`-O4`) & `is_pm_host`: Tier-2/3/4 explicit `#[inline]` + loop-containing small
//!   `#[inline]`/`#[inline(always)]` helpers + Tier-2/3 Free Fat-LTO (`<= 32` / `<= 56` non-`#[inline]` nodes).

use crate::R;
use crate::expr::V;
use crate::fx::{Base, CloEnv, Fx, InlineFrame, Pl};
use crate::shared::{ab, bm};
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::Block;
use concorde_resolve::consts::{dk, res};


mod closure;
mod poly;
#[cfg(test)]
mod tests;

pub(crate) use poly::{POLY_DROP_FREE, POLY_NICHE_FREE, POLY_PARAM_BITS, compute_poly_param_mask};
use poly::body_is_poly_ptr_leaf;

pub(super) const PM_MAX_DEPTH: usize = 5;
const PURE_GETTER_MAX_NODES: usize = 10;
const TINY_TAIL_MAX_NODES: usize = 16;
const TIER1_MAX_NODES: usize = 24;
const AUTO2_MAX_NODES: u16 = 32;
pub(super) const CLOSURE_MAX_NODES: usize = 32;
const AUTO3_MAX_NODES: u16 = 56;
const COMBINATOR_MAX_NODES: usize = 64;
const TIER2_MAX_NODES: usize = 64;
const TIER3_MAX_NODES: usize = 128;
const TIER4_MAX_NODES: usize = 224;
const CORE_MAX_DEPTH: usize = 2;
const CORE_MAX_CALLER: usize = 320;
const GENERIC_COMBINATOR_MAX_CALLER: usize = 256;
pub(super) const GENERIC_CLOSURE_MAX_CALLER: usize = 512;
const BTREE_MAX_CALLER: usize = 1536;
const CORE_COMBINATOR_MAX_CALLER: usize = 160;
pub(super) const PM_MAX_PARAMS: usize = 6;
const PM_MAX_STMTS: usize = 32;
const PM_MAX_BODY_KINDS: usize = 768;

/// Cached per-def inline eligibility summary (`Shared::body_meta`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyInfo {
    pub nodes: u16,
    pub tier: u32,
    pub has_loop: bool,
    pub has_panic: bool,
    pub tiny_tail: bool,
    pub pure_getter: bool,
    pub combinator: bool,
    pub poly_ptr_leaf: bool,
}

#[inline]
pub(super) fn is_panic_or_backtrace_path(p: &str) -> bool {
    p.contains("panic") || p.contains("backtrace") || p.contains("unwrap_failed") || p.contains("expect_failed")
}

/// Whether `n` is `if false { ... }` (no `else`), e.g. an expanded `debug_assert!` when `debug_assertions` is off.
#[inline]
pub(super) fn is_const_false_if(body: &concorde_check::ast::Body, n: u32) -> bool {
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
pub(super) fn is_panic_method_sym(sym: &str) -> bool {
    sym.contains("panic") || sym.contains("unwrap") || sym.contains("expect") || sym.contains("backtrace")
}

#[inline]
pub(super) fn has_overloaded_deref(tb: &TypedBody, n: u32) -> bool {
    tb.adj.get(&n).is_some_and(|adjs| adjs.iter().any(|a| matches!(a, Adj::Deref { overloaded: true })))
}

#[inline]
pub(super) fn is_simple_ident_pat(body: &concorde_check::ast::Body, p: u32) -> bool {
    body.kind[p as usize] == k::PAT_IDENT
        && body.res[p as usize] == 0
        && body.flags[p as usize] & (k::F_HAS_SUB | k::F_PAT_REF) == 0
}

#[inline]
pub(super) fn is_inlineable_expr_pat_kind(kd: u16) -> bool {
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
pub(super) fn stmt_let_has_drop_or_asm(cx: &mut crate::cx::Cx<'_>, tb: &TypedBody, n: u32, args: &[u32]) -> bool {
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
pub(super) fn node_is_panic_ref(cx: &crate::cx::Cx<'_>, body: &concorde_check::ast::Body, n: usize) -> bool {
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
pub(super) fn body_has_panic_or_backtrace(cx: &crate::cx::Cx<'_>, tb: &TypedBody) -> bool {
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

#[inline]
fn tier_of_nodes(nodes: usize) -> u32 {
    if nodes == 0 || nodes > TIER4_MAX_NODES {
        0
    } else if nodes <= TIER1_MAX_NODES {
        1
    } else if nodes <= TIER2_MAX_NODES {
        2
    } else if nodes <= TIER3_MAX_NODES {
        3
    } else {
        4
    }
}

impl BodyInfo {
    #[inline]
    fn from_meta(meta: u16) -> Self {
        let nodes = meta & bm::NODES_MASK;
        Self {
            nodes,
            tier: tier_of_nodes(nodes as usize),
            has_loop: (meta & bm::HAS_LOOP) != 0,
            has_panic: (meta & bm::HAS_PANIC) != 0,
            tiny_tail: (meta & bm::TINY_TAIL) != 0,
            pure_getter: (meta & bm::PURE_GETTER) != 0,
            combinator: (meta & bm::COMBINATOR) != 0,
            poly_ptr_leaf: (meta & bm::POLY_PTR_LEAF) != 0,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eligible(
        self,
        max_tier: u32,
        need_tiny: bool,
        core_comb_only: bool,
        allow_combinator: bool,
        auto_mode: u8,
        btree_auto: bool,
        has_inline: bool,
        has_inline_always: bool,
        loop_max_nodes: u16,
        loop_always_only: bool,
    ) -> bool {
        if self.tier == 0 || self.nodes == 0 {
            return false;
        }
        if has_inline {
            if need_tiny {
                return self.tiny_tail;
            }
            let comb_ok = self.combinator && !self.has_panic;
            if core_comb_only {
                return comb_ok;
            }
            if allow_combinator {
                return self.tiny_tail || comb_ok;
            }
            if self.has_loop {
                return loop_max_nodes > 0
                    && (!loop_always_only || has_inline_always)
                    && self.nodes <= loop_max_nodes;
            }
            return self.tier <= max_tier;
        }
        if self.has_panic {
            return false;
        }
        if btree_auto {
            return self.tier <= max_tier && self.combinator;
        }
        match auto_mode {
            1 => self.pure_getter,
            2 => !self.has_loop && self.nodes <= AUTO2_MAX_NODES,
            3.. => !self.has_loop && self.nodes <= AUTO3_MAX_NODES,
            _ => false,
        }
    }
}

impl crate::cx::Cx<'_> {
    pub fn inline_body_info(&mut self, def: u32, tb: &TypedBody) -> BodyInfo {
        let meta = self.sh.inline_body_meta(def);
        if meta & bm::KNOWN != 0 {
            return BodyInfo::from_meta(meta);
        }
        // (Nodes 0: never inlined. `lower_item` writes the code of these functions in place of their bodies.)
        let (tier, nodes, has_loop, tiny_tail, pure_getter, combinator) = if self.x86_in_asm(def) {
            (0, 0, false, false, false, false)
        } else {
            classify_body_full(tb)
        };
        let has_panic =
            ((nodes > 0 && nodes <= 64) || combinator) && !pure_getter && body_has_panic_or_backtrace(self, tb);
        let poly_ptr_leaf = !has_panic && body_is_poly_ptr_leaf(self, def, tb, pure_getter);
        let packed = (nodes & bm::NODES_MASK)
            | if has_loop { bm::HAS_LOOP } else { 0 }
            | if has_panic { bm::HAS_PANIC } else { 0 }
            | if tiny_tail { bm::TINY_TAIL } else { 0 }
            | if pure_getter { bm::PURE_GETTER } else { 0 }
            | if combinator { bm::COMBINATOR } else { 0 }
            | if poly_ptr_leaf { bm::POLY_PTR_LEAF } else { 0 };
        self.sh.set_inline_body_meta(def, packed);
        self.sh.set_bits(
            def,
            ab::LEAF_KNOWN
                | (tier.min(3) << ab::LEAF_TIER_SHIFT)
                | if has_panic { ab::LEAF_HAS_PANIC } else { 0 }
                | if tiny_tail { ab::LEAF_TINY_TAIL } else { 0 }
                | if pure_getter { ab::LEAF_PURE_GETTER } else { 0 }
                | if combinator { ab::LEAF_COMBINATOR } else { 0 }
                | if poly_ptr_leaf { ab::POLY_PTR_LEAF } else { 0 },
        );
        BodyInfo { nodes, tier, has_loop, has_panic, tiny_tail, pure_getter, combinator, poly_ptr_leaf }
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
pub(super) fn is_syntax_only_kind(kd: u16) -> bool {
    matches!(
        kd,
        k::ATTR | k::LIFETIME | k::PATH_SEG | k::GENERIC_ARGS | k::ASSOC_BINDING | k::TY_PATH | k::TY_REF | k::TY_PTR
            | k::TY_TUPLE | k::TY_ARRAY | k::TY_SLICE | k::TY_NEVER | k::TY_INFER | k::TY_FN | k::TY_DYN | k::TY_IMPL
            | k::TY_PAREN
    )
}

pub(super) fn classify_body_info(tb: &TypedBody) -> (u32, bool, bool, bool) {
    let (tier, _, _, tiny_tail, pure_getter, combinator) = classify_body_full(tb);
    (tier, tiny_tail, pure_getter, combinator)
}

pub(super) fn classify_body_full(tb: &TypedBody) -> (u32, u16, bool, bool, bool, bool) {
    const NO: (u32, u16, bool, bool, bool, bool) = (0, 0, false, false, false, false);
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
    let (mut stack, mut top, mut count) = ([0u32; 768], 0usize, 0usize);
    let push_slice = |stack: &mut [u32; 768], top: &mut usize, ks: &[u32]| -> bool {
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
        if count > TIER4_MAX_NODES { return NO; }
        if matches!(kd, k::E_FOR | k::E_WHILE | k::E_LOOP) {
            (has_loop, is_single_tail) = (true, false);
        } else if matches!(kd, k::E_RETURN | k::E_TRY | k::E_BREAK | k::E_CONTINUE | k::STMT_LET | k::E_LET) {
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
            k::E_LET => {
                // Allow `if let` / `while let` (`Iterator::fold`/`find`/`any`/`all`) strictly in condition context.
                let ks = body.kid_list(n);
                let p = body.parent[n as usize];
                let in_cond = p != u32::MAX
                    && matches!(body.kind[p as usize], k::E_IF | k::E_WHILE | k::E_BINARY | k::E_PAREN);
                if !in_cond || ks.len() != 2 || !push_slice(&mut stack, &mut top, &ks) {
                    return NO;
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
    let tier = tier_of_nodes(count);
    (
        tier,
        count as u16,
        has_loop,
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
pub(super) fn param_slot_addressed(tb: &TypedBody, root: u32, bnode: u32) -> bool {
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

pub(super) struct InlineSnap {
    m: (usize, usize, u64),
    flags: usize,
    panics: usize,
    pending_pads: usize,
    far: (usize, usize, u32, u32),
    over_align_masks: usize,
    huge: (usize, u64, u32),
    terminate: [Option<Block>; 2],
    sret_dst: Option<(u32, Pl)>,
    sc_call_dst: Option<(u32, u32)>,
    refs_log: usize,
    removed_built: [Option<Pl>; PM_MAX_PARAMS],
    n_removed_built: usize,
}

impl Fx<'_, '_, '_> {
    pub(super) fn snapshot_inline(&self) -> InlineSnap {
        InlineSnap {
            m: (self.b.m.n_ops, self.b.m.n_blocks, self.b.m.bound_words),
            flags: self.flags.len(),
            panics: self.panics.len(),
            pending_pads: self.pending_pads.len(),
            far: (self.far_ops.len(), self.far_objs.len(), self.far_size, self.far_align),
            over_align_masks: self.over_align_masks.len(),
            huge: (self.huge_ops.len(), self.huge_size, self.huge_align),
            terminate: self.terminate,
            sret_dst: self.sret_dst,
            sc_call_dst: self.sc_call_dst,
            refs_log: self.cx.refs.as_ref().map_or(0, |r| r.log.len()),
            removed_built: [None; PM_MAX_PARAMS],
            n_removed_built: 0,
        }
    }

    pub(super) fn rollback_inline(&mut self, snap: InlineSnap) {
        self.b.m.block_first_op.as_mut_slice()[snap.m.1..self.b.m.n_blocks].fill(0);
        (self.b.m.n_ops, self.b.m.n_blocks, self.b.m.bound_words) = snap.m;
        self.flags.truncate(snap.flags);
        self.panics.truncate(snap.panics);
        if self.pending_pads.len() > snap.pending_pads {
            self.pending_pads.truncate(snap.pending_pads);
            self.pads.retain(|_, b| (b.0 as usize) < snap.m.1);
        }
        self.far_ops.truncate(snap.far.0);
        self.far_objs.truncate(snap.far.1);
        (self.far_size, self.far_align) = (snap.far.2, snap.far.3);
        self.over_align_masks.truncate(snap.over_align_masks);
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

    pub(super) fn take_call_ret_dst(&mut self, ret: u32) -> Option<Pl> {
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

    /// Whether sibling arguments (or closure captures) in an inlined call could mutate caller stack memory
    /// (`Base::Fr`/`Base::Far`), making direct `!was_built` aliasing of a by-value aggregate unsound (e.g.
    /// `s.mutate_and_read(s.a)` where `&mut self` mutates `s.a` before reading `c`).
    pub(super) fn inline_arg_may_alias(&mut self, vals: &[(V, u32)], idx: usize, has_caps: bool) -> bool {
        use concorde_ty::consts::tk;
        if has_caps {
            return true;
        }
        vals.iter().enumerate().any(|(j, &(_, ot))| {
            j != idx
                && !matches!(
                    self.cx.tkind(ot),
                    tk::BOOL | tk::CHAR | tk::INT | tk::UINT | tk::FLOAT | tk::NEVER | tk::FN_DEF | tk::FN_PTR
                )
        })
    }

    pub(super) fn bind_inline_arg(&mut self, snap: &mut InlineSnap, v: V, pt: u32, addr: bool, may_alias: bool) -> R<Pl> {
        let mut was_built = false;
        if let V::Mem(q) = v
            && let Some(i) = self.built_args.iter().position(|&b| crate::expr::same_pl(b, q))
        {
            snap.removed_built[snap.n_removed_built] = Some(self.built_args.swap_remove(i));
            snap.n_removed_built += 1;
            was_built = true;
        }
        let tl = self.tl(pt)?;
        if tl.size == 0 {
            return Ok(Pl { b: Base::Fr(0), off: 0, meta: None });
        }
        Ok(match v {
            V::Zst => Pl { b: Base::Fr(0), off: 0, meta: None },
            V::Sc(s, _) if !addr => Pl { b: Base::Fr(s), off: 0, meta: None },
            // A `built_args` place is already an exclusively owned object (freshly built by `arg_value` or a
            // single-use unaliased caller param/local), so even an addressed/mutated inlined param can reuse it
            // directly without a redundant stack copy (`intern_ty(kind)` -> `Hash::hash(&kind)`!).
            // For non-`built_args` stack locals (`Base::Fr`/`Base::Far`), direct reuse is only sound when no sibling
            // argument or closure capture can mutate caller stack memory (`!may_alias`).
            V::Mem(p)
                if p.meta.is_none()
                    && (was_built || (!addr && !may_alias && matches!(p.b, Base::Fr(_) | Base::Far(_)))) =>
            {
                p
            }
            other => {
                let p = self.obj(tl.size, tl.align);
                self.store_v(p, other, &tl);
                p
            }
        })
    }

    /// Swaps per-body `Fx` state with pooled `self.inline_scratch[depth]` (zero `FxMap`/`Vec` heap allocations per
    /// inlined call site), pushes `InlineFrame` & scope, executes `emit`, restores all state, and rolls back `snap`
    /// cleanly on `Err` so the caller can fall back to a normal `OP_CALL`.
    /// Callers pre-populate `self.inline_scratch[depth].locals` and `self.inline_scratch[depth].args`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_inlined_body(
        &mut self,
        snap: InlineSnap,
        depth: usize,
        frame_def: u32,
        tb: std::sync::Arc<TypedBody>,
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
        {
            let isc = &mut self.inline_scratch[depth];
            isc.tmemo.clear();
            isc.lflag.clear();
            isc.loops.clear();
            std::mem::swap(&mut self.args, &mut isc.args);
            std::mem::swap(&mut self.locals, &mut isc.locals);
            std::mem::swap(&mut self.tmemo, &mut isc.tmemo);
            std::mem::swap(&mut self.lflag, &mut isc.lflag);
            std::mem::swap(&mut self.loops, &mut isc.loops);
        }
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
        let saved_nrvo_local = self.nrvo_local.take();
        let saved_ext = (
            self.extending, self.place_ext, self.term_block, self.super_ext,
            self.hold_temps, self.promote_base, self.tail_level.take(), self.ext_at.take(),
        );
        let saved_edition = std::mem::replace(&mut self.edition, edition);
        (self.extending, self.place_ext, self.term_block, self.super_ext, self.hold_temps, self.promote_base) =
            (false, crate::fx::Under::Value, false, false, false, false);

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
        self.nrvo_local = saved_nrvo_local;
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
        {
            let isc = &mut self.inline_scratch[depth];
            std::mem::swap(&mut self.loops, &mut isc.loops);
            std::mem::swap(&mut self.lflag, &mut isc.lflag);
            std::mem::swap(&mut self.tmemo, &mut isc.tmemo);
            std::mem::swap(&mut self.locals, &mut isc.locals);
            std::mem::swap(&mut self.args, &mut isc.args);
        }
        self.tb = saved_tb;

        match res {
            Ok(v) => Ok(Some(v)),
            Err(_) => {
                self.rollback_inline(snap);
                Ok(None)
            }
        }
    }

    /// The value `v` of an inlined body, before the body's temporaries and scopes (what is above `depth` and `marks`)
    /// are dropped: copied to `dst` or an object of its own when it is still a place, which may lie in what the drops
    /// free (`*Box::new(x)`).
    pub(super) fn out_of_drops(&mut self, v: V, ret: u32, dst: Option<Pl>, depth: usize, marks: usize) -> R<V> {
        let V::Mem(p) = v else { return Ok(v) };
        let none_dropped = self.temps.len() <= marks && self.scopes[depth..].iter().all(|s| s.is_empty());
        if none_dropped || dst.is_some_and(|d| crate::expr::same_pl(d, p)) {
            return Ok(v);
        }
        let tl = self.tl(ret)?;
        if tl.size == 0 {
            return Ok(V::Zst);
        }
        let d = dst.unwrap_or_else(|| self.obj(tl.size, tl.align));
        self.store_v(d, v, &tl);
        Ok(self.finish_result(Some(d), &tl))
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
                let v = self.out_of_drops(v, frame.ret_ty, None, frame.scope_depth, frame.marks.0)?;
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

    pub(super) fn inline_env_blocked(&self, depth: usize, def: u32, n_vals: usize) -> bool {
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
        if self.cx.prov.is_none() {
            return Ok(None);
        }
        let policy = self.cx.opt_policy();
        if policy.inline_max_depth == 0 {
            return Ok(None);
        }
        let is_btree_caller = !self.args.is_empty()
            && self.cx.in_core_or_alloc(self.tb.def)
            && self.cx.path_str(self.tb.def).starts_with("alloc::collections::btree::");
        let mut core_comb_only = false;
        let mut core_small_caller = false;
        let gen_cap = (policy.inline_generic_max_caller as usize).max(if is_btree_caller { BTREE_MAX_CALLER } else { 0 });
        let mut user_tiny_only_big = false;
        let (max_inline_tier, max_depth, max_caller) = if self.cx.is_pm_host || self.inline_root_user {
            let cap = policy.inline_user_max_caller as usize;
            if !self.cx.is_pm_host
                && policy.inline_attr_tiny_only
                && !policy.inline_size_only
                && self.tb.body.kind.len() > cap
                && self.tb.body.kind.len() <= cap * 2
            {
                user_tiny_only_big = true;
                (policy.inline_attr_tier as u32, policy.inline_max_depth as usize, cap * 2)
            } else {
                (policy.inline_attr_tier as u32, policy.inline_max_depth as usize, cap)
            }
        } else if !self.args.is_empty() && self.tb.body.kind.len() <= gen_cap {
            (policy.inline_attr_tier as u32, policy.inline_max_depth as usize, gen_cap)
        } else if policy.inline_core_small && self.cx.in_core_or_alloc(self.tb.def) && self.tb.body.kind.len() <= CORE_MAX_CALLER {
            core_small_caller = true;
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
        let btree_callee = !core_comb_only
            && policy.inline_auto_mode == 1
            && self.cx.in_core_or_alloc(d)
            && self.cx.path_str(d).starts_with("alloc::collections::btree::");
        let eff_max_depth = if btree_callee {
            max_depth.max(4).min(self.inline_frames.len())
        } else {
            max_depth.min(self.inline_frames.len())
        };
        // Cap accumulated caller IR ops so unrolled loops (e.g. `sha256::unroll::compress_block`) do not blow past
        // mid-end/regalloc caps and direct slot reach into multi-hundred-KiB functions.
        let max_caller_ops = if self.cx.is_pm_host || policy.inline_attr_tier >= 4 {
            12288
        } else if policy.inline_attr_tier == 3 {
            8192
        } else if policy.inline_attr_tier == 2 || (!policy.mid_opt.any() && !policy.inline_size_only) {
            4096
        } else {
            3500
        };
        if self.inline_env_blocked(depth, d, vals.len())
            || depth >= eff_max_depth
            || self.tb.body.kind.len() > max_caller
            || self.b.m.n_ops.saturating_sub(self.b.first_op()) >= max_caller_ops
            // Stop AST-level inlining once `fr_top` nears the 4 KiB direct `i8` reach cliff so large callers avoid
            // `with_far_retry` double-lowering (both `-O0` `self-O0` and `-O1+` `func_frame_objs` preservation).
            || (!self.cx.is_pm_host && self.fr_top >= 3400)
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
            && !user_tiny_only_big
            && ((self.inline_root_user && depth < 2)
                || (depth < 2 && !self.args.is_empty() && (is_btree_caller || self.tb.body.kind.len() <= GENERIC_COMBINATOR_MAX_CALLER))
                || core_comb_only);
        let btree_auto = !has_inline && !core_comb_only && policy.inline_auto_mode == 1 && depth < eff_max_depth && btree_callee;
        let (max_tier, need_tiny, allow_combinator, eff_auto_mode) = if has_inline {
            if max_inline_tier == 0 { return Ok(None); }
            if policy.inline_size_only {
                // `-Os`/`-Oz`: inline tiny single-tail `#[inline]` wrappers (`<= 16` nodes) so eliminating standalone
                // wrapper prologues/epilogues/symbols/unwind entries strictly shrinks binary size.
                (1, true, false, 0)
            } else if policy.inline_attr_tiny_only && user_combinator {
                (if core_comb_only { max_inline_tier } else { max_inline_tier.max(2) }, false, true, 0)
            } else {
                (max_inline_tier, policy.inline_attr_tiny_only, false, 0)
            }
        } else {
            if core_comb_only || policy.inline_auto_mode == 0 || bits & (ab::H_NO_MANGLE | ab::H_EXPORT_NAME | ab::H_STD_INTERNAL) != 0 {
                return Ok(None);
            }
            if btree_auto {
                (if depth < 2 { 2 } else { 1 }, false, true, 1)
            } else {
                let am = if core_small_caller { policy.inline_auto_mode.min(1) } else { policy.inline_auto_mode };
                (1, false, false, am)
            }
        };
        let loop_max_nodes = if core_small_caller || policy.inline_size_only { 0 } else { policy.inline_loop_max_nodes };
        let loop_always_only = policy.inline_loop_always_only;
        // Fast-reject cached ineligible callees before touching def name/path strings (95%+ of repeated calls).
        let meta = self.cx.sh.inline_body_meta(d);
        if meta & bm::KNOWN != 0
            && !BodyInfo::from_meta(meta).eligible(
                max_tier,
                need_tiny,
                core_comb_only,
                allow_combinator,
                eff_auto_mode,
                btree_auto,
                has_inline,
                has_inline_always,
                loop_max_nodes,
                loop_always_only,
            )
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
        if !info.eligible(
            max_tier,
            need_tiny,
            core_comb_only,
            allow_combinator,
            eff_auto_mode,
            btree_auto,
            has_inline,
            has_inline_always,
            loop_max_nodes,
            loop_always_only,
        ) {
            return Ok(None);
        }
        let callee_tc = self.cx.track_caller(d);
        let safe_tc_unchecked = callee_tc
            && has_inline
            && !info.has_panic
            && self.cx.in_core_or_alloc(d)
            && (!policy.inline_attr_tiny_only
                || matches!(self.cx.name_str(d), "get_unchecked" | "get_unchecked_mut"));
        // Match rustc -O0 backtrace frames (`m9`): at `-O0` (`inline_attr_tiny_only`), inline `#[track_caller]`
        // callees only when `#[inline(always)]`, on `is_pm_host`, or panic-free `core` `get_unchecked(_mut)`; at
        // `-O1+`, allow any panic-free `#[inline] #[track_caller]` `core`/`alloc` combinator (`Option::unwrap_or_else`,
        // `Result::unwrap_or_else`, etc.), forwarding caller `Location` (`tc_loc`).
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
            None => self.cx.std_ovf(self.cx.user_ovf, |cx| Some(cx.has_attr(d, crate::cx::INHERIT_OVF))),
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
        // Single linear pass over the callee block: reject drop-bearing `STMT_LET`/`E_LET` / inline asm, detect `E_RETURN`/`E_TRY`.
        let mut has_return = false;
        let end = body.end(block) as usize;
        for n in (block as usize)..end {
            match body.kind[n] {
                k::E_RETURN | k::E_TRY => has_return = true,
                k::STMT_LET | k::E_LET if stmt_let_has_drop_or_asm(self.cx, &tb, n as u32, a) => return Ok(None),
                _ => {}
            }
        }
        let bkids = body.kid_list(block);
        let single_tail = (bkids.len() == 1 && body.kind[bkids[0] as usize] == k::STMT_EXPR)
            .then(|| body.kid_list(bkids[0]).first().copied())
            .flatten();
        let scan_root = single_tail.unwrap_or(block);

        let mut snap = self.snapshot_inline();
        self.inline_scratch[depth].locals.clear();
        for (idx, (&bnode, &(v, pt))) in param_nodes[..n_params].iter().zip(vals.iter()).enumerate() {
            let addr = param_slot_addressed(&tb, scan_root, bnode);
            let may_alias = self.inline_arg_may_alias(vals, idx, false);
            let pl = self.bind_inline_arg(&mut snap, v, pt, addr, may_alias)?;
            self.inline_scratch[depth].locals.insert(bnode, (pl, pt));
        }
        self.inline_scratch[depth].args.clear();
        self.inline_scratch[depth].args.extend_from_slice(a);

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
        let scope_depth = self.scopes.len();

        self.run_inlined_body(
            snap, depth, d, tb, None, scan_root, tc_loc, edition, ret, ret_dst, exit_blk,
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
                    let v = fx.out_of_drops(v, ret, ret_dst, scope_depth, marks.0)?;
                    fx.flush_temps(marks.0)?;
                    fx.pop_scope()?;
                    Ok(v)
                }
            },
        )
    }

}
