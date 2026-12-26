//! Closure call inlining (`try_inline_closure`) and `m9`-safe closure body classification.

use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::Block;
use concorde_resolve::consts::res;

use crate::R;
use crate::expr::V;
use crate::fx::{Base, CloEnv, Fx, Pl};

use super::{
    CLOSURE_MAX_NODES, GENERIC_CLOSURE_MAX_CALLER, PM_MAX_PARAMS, has_overloaded_deref, is_inlineable_expr_pat_kind,
    is_panic_or_backtrace_path, is_simple_ident_pat, is_syntax_only_kind, node_is_panic_ref, param_slot_addressed,
    stmt_let_has_drop_or_asm,
};

impl Fx<'_, '_, '_> {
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

        self.inline_scratch[depth].locals.clear();
        let mut complex_params = [(0u32, Pl { b: Base::Fr(0), off: 0, meta: None }, 0u32); PM_MAX_PARAMS];
        let mut n_complex = 0usize;
        let has_caps = !cl.caps.is_empty();
        for (idx, (&pat, &(v, pt))) in param_pats[..n_params].iter().zip(vals.iter()).enumerate() {
            let simple_ident = is_simple_ident_pat(body, pat);
            let addr = !simple_ident || param_slot_addressed(&tb, body_node, pat);
            let may_alias = self.inline_arg_may_alias(vals, idx, has_caps);
            let pl = self.bind_inline_arg(&mut snap, v, pt, addr, may_alias)?;
            if simple_ident {
                self.inline_scratch[depth].locals.insert(pat, (pl, pt));
            } else {
                complex_params[n_complex] = (pat, pl, pt);
                n_complex += 1;
            }
        }
        self.inline_scratch[depth].args.clear();
        self.inline_scratch[depth].args.extend_from_slice(key_args);

        let ret_dst = self.take_call_ret_dst(ret);
        let edition = self.cx.edition_of(owner);
        let scope_depth = self.scopes.len();
        self.run_inlined_body(
            snap, depth, clo_def, tb,
            Some(CloEnv { info: cl, env_ptr, offs }), body_node, None, edition, ret, ret_dst, Block(0),
            |fx, marks| {
                for &(pat, pl, pt) in &complex_params[..n_complex] {
                    fx.bind_param(pat, pl, pt)?;
                }
                let (v, _) = fx.expr_dest(body_node, ret_dst)?;
                let v = fx.out_of_drops(v, ret, ret_dst, scope_depth, marks.0)?;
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
pub(super) fn closure_param_pat_ok(body: &concorde_check::ast::Body, pat: u32) -> bool {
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
pub(super) fn closure_subtree_inlineable(body: &concorde_check::ast::Body, body_node: u32) -> bool {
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

