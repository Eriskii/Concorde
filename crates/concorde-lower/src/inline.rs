//! 100%-deterministic multi-tier `#[inline]` function inlining across all builds.
//!
//! Each `#[inline]` (non-`#[cold]`, non-`#[inline(never)]`) def's body is classified once per build into a size tier
//! (`0` = ineligible, `1` = `<= 24` nodes, `2` = `<= 64` nodes, `3` = `<= 96` nodes) cached in `Shared::attr_bits`.
//! Call sites select `(max_tier, max_depth, max_caller)` solely from `(Cx::is_pm_host, in_user_crates(caller),
//! !args.is_empty())`:
//! - Standalone proc-macro hosts (`is_pm_host`): tier `<= 3` (`96` nodes), depth `<= 4`, caller `<= 3072`.
//! - User/library crates & monomorphized generics: tier `<= 2` (`64` nodes), depth `<= 3`, caller `<= 1536`.
//! - Non-generic `std` roots: tier `<= 1` (`24` nodes), depth `<= 2`, caller `<= 512`.
//! Supports cycle-free nested calls, early `return` / `?` (`E_TRY`) via `[InlineFrame; 4]`, `for`/`while`/`loop`,
//! `let .. else`, `if`, guard-free `match`, `&&`/`||`, integer arithmetic, indexing, assignments, and zero-drop `let`.

use crate::R;
use crate::expr::V;
use crate::fx::{Base, Fx, InlineFrame, Pl};
use crate::shared::ab;
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::Block;
use concorde_resolve::consts::res;
use concorde_ty::solve_cpu::tcx::FxMap;

const PM_MAX_DEPTH: usize = 4;
const TIER1_MAX_NODES: usize = 24;
const TIER2_MAX_NODES: usize = 64;
const TIER3_MAX_NODES: usize = 96;
const PM_MAX_CALLER: usize = 3072;
const USER_MAX_DEPTH: usize = 3;
const USER_MAX_CALLER: usize = 1536;
const PM_MAX_PARAMS: usize = 6;
const PM_MAX_STMTS: usize = 18;
const PM_MAX_BODY_KINDS: usize = 384;

impl crate::cx::Cx<'_> {
    /// Whether `def` has `#[inline]` / `#[inline(always)]` (not `#[inline(never)]`) and is not `#[cold]`.
    pub fn is_inline_leaf_attr(&self, def: u32) -> bool {
        self.item_attr(def, "inline") && !self.item_attr(def, "cold")
    }

    /// Whether `def` has `#[inline(always)]` (not `#[inline(never)]`) and is not `#[cold]`.
    pub fn is_inline_always_attr(&self, def: u32) -> bool {
        self.item_attr(def, "inline_always") && !self.item_attr(def, "cold")
    }

    /// Cached per-def structural tier (`0` = ineligible, `1` = `<= 24` nodes, `2` = `<= 64` nodes, `3` = `<= 96` nodes).
    pub fn inline_body_tier(&self, def: u32, tb: &TypedBody) -> u32 {
        let bits = self.sh.bits(def);
        if bits & ab::LEAF_KNOWN != 0 {
            return (bits & ab::LEAF_TIER_MASK) >> ab::LEAF_TIER_SHIFT;
        }
        let tier = classify_body(tb);
        self.sh.set_bits(def, ab::LEAF_KNOWN | (tier << ab::LEAF_TIER_SHIFT));
        tier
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

/// Classifies `tb` into a deterministic inlining size tier (`0` = ineligible, `1` = `<= 24` nodes, `2` = `<= 64`
/// nodes, `3` = `<= 96` nodes), allowing nested calls, early `return`, `?` (`E_TRY`), `for`/`while`/`loop` with scoped
/// `break`/`continue`, `let ... else`, `if`, guard-free `match`, `&&`/`||`, integer arithmetic, indexing, assignments,
/// and simple `let`/expression statements (rejecting `if/while let`, `super let`, labeled blocks, closures, coroutines,
/// guarded/or patterns).
fn classify_body(tb: &TypedBody) -> u32 {
    if tb.unsupported.is_some() || !tb.closures.is_empty() || tb.body.kind.len() > PM_MAX_BODY_KINDS {
        return 0;
    }
    if !check_simple_params(tb) {
        return 0;
    }
    let body = &tb.body;
    let Some(block) = body.kids(0).into_iter().rev().find(|&c| body.kind[c as usize] == k::E_BLOCK) else {
        return 0;
    };
    if body.flags[block as usize] != 0 || tb.adj.contains_key(&block) {
        return 0;
    }
    let bkids = body.kid_list(block);
    if bkids.is_empty() || bkids.len() > PM_MAX_STMTS {
        return 0;
    }
    let mut stack = [0u32; 384];
    let mut top = 0usize;
    for c in bkids {
        if !matches!(body.kind[c as usize], k::STMT_EXPR | k::STMT_SEMI | k::STMT_LET) || top >= stack.len() {
            return 0;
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
            return 0;
        }
        let fl = body.flags[n as usize];
        match kd {
            k::E_BLOCK => {
                if fl & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY | k::F_BLOCK_LABEL) != 0 {
                    return 0;
                }
                let ks = body.kid_list(n);
                if top + ks.len() > stack.len() {
                    return 0;
                }
                for c in ks {
                    if !matches!(body.kind[c as usize], k::STMT_EXPR | k::STMT_SEMI | k::STMT_LET) {
                        return 0;
                    }
                    stack[top] = c;
                    top += 1;
                }
            }
            k::STMT_EXPR | k::STMT_SEMI => {
                let ks = body.kid_list(n);
                if ks.len() > 1 || top + ks.len() > stack.len() {
                    return 0;
                }
                for c in ks {
                    stack[top] = c;
                    top += 1;
                }
            }
            k::STMT_LET => {
                if fl & k::F_SUPER != 0 || fl & k::F_LET_INIT == 0 {
                    return 0;
                }
                let ks = body.kid_list(n);
                let Some(&pat) = ks.first() else { return 0 };
                let idx = if fl & k::F_HAS_TY != 0 { 2 } else { 1 };
                let Some(&init) = ks.get(idx) else { return 0 };
                if fl & k::F_LET_ELSE != 0 {
                    let Some(&else_blk) = ks.get(idx + 1) else { return 0 };
                    if ks.len() != idx + 2 || top + 3 > stack.len() {
                        return 0;
                    }
                    stack[top] = pat;
                    stack[top + 1] = init;
                    stack[top + 2] = else_blk;
                    top += 3;
                } else {
                    if body.kind[pat as usize] != k::PAT_IDENT
                        || body.res[pat as usize] != 0
                        || body.flags[pat as usize] & (k::F_HAS_SUB | k::F_PAT_REF) != 0
                        || top >= stack.len()
                    {
                        return 0;
                    }
                    stack[top] = init;
                    top += 1;
                }
            }
            k::ARM => {
                if fl & k::F_HAS_GUARD != 0 {
                    return 0;
                }
                let ks = body.kid_list(n);
                if top + ks.len() > stack.len() {
                    return 0;
                }
                for c in ks {
                    stack[top] = c;
                    top += 1;
                }
            }
            k::PAT_IDENT => {
                if fl & k::F_HAS_SUB != 0 {
                    return 0;
                }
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
                    return 0;
                }
                for c in ks {
                    stack[top] = c;
                    top += 1;
                }
            }
            _ => return 0,
        }
    }
    if count <= TIER1_MAX_NODES {
        1
    } else if count <= TIER2_MAX_NODES {
        2
    } else {
        3
    }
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

    /// Attempts to inline an eligible `#[inline]` function `d<a..>(vals) -> ret` directly into the caller's
    /// `FuncBuilder` (100% deterministic across shard counts). Returns `Ok(Some(v))` when inlined, `Ok(None)` to emit
    /// a normal call.
    pub fn try_inline_leaf(&mut self, d: u32, a: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let (max_tier, max_depth, max_caller) = if self.cx.is_pm_host {
            (3u32, PM_MAX_DEPTH, PM_MAX_CALLER)
        } else if self.cx.in_user_crates(self.tb.def) || !self.args.is_empty() {
            (2u32, USER_MAX_DEPTH, USER_MAX_CALLER)
        } else {
            return Ok(None);
        };
        let depth = self.inline_depth as usize;
        if self.cx.ceval.mode
            || self.coro.is_some()
            || self.promote
            || self.cx.small_reserve > 0
            || self.cx.inh_ctx
            || vals.len() > PM_MAX_PARAMS
            || depth >= max_depth
            || self.tb.body.kind.len() > max_caller
            || (self.become_call.is_some() && self.become_call == self.cur_call)
            || inline_stack_has_def(&self.inline_frames, depth, d)
        {
            return Ok(None);
        }
        // Single-atomic-load fast rejection for non-inline and over-tier defs (always deterministic).
        let bits = self.cx.sh.bits(d);
        if bits & ab::LEAF_KNOWN != 0 {
            let tier = (bits & ab::LEAF_TIER_MASK) >> ab::LEAF_TIER_SHIFT;
            if tier == 0 || tier > max_tier {
                return Ok(None);
            }
        }
        if bits & ab::HEADER != 0 && (bits & ab::H_INLINE == 0 || bits & ab::H_COLD != 0) {
            return Ok(None);
        }
        if !self.cx.is_inline_leaf_attr(d) {
            return Ok(None);
        }
        // Only inline already-checked bodies (Session is closed before lowering, so `sess.body(d)` is immutable).
        let Some(tb) = self.cx.sess.body(d) else {
            return Ok(None);
        };
        let tier = self.cx.inline_body_tier(d, &tb);
        if tier == 0 || tier > max_tier {
            return Ok(None);
        }
        let callee_tc = self.cx.track_caller(d);
        // Match rustc -O0 backtrace frames (`m9`): inline `#[track_caller]` callees only when `#[inline(always)]`
        // (e.g. `Option::unwrap`) or on standalone proc-macro hosts, forwarding the caller's exact `Location` slot.
        if (callee_tc && !self.cx.is_pm_host && !self.cx.is_inline_always_attr(d))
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
                    if body.kind[p] != k::PAT_IDENT || body.res[p] != 0 {
                        continue;
                    }
                    let sym = body.payload[p];
                    if self.cx.f.syms.get(sym as usize).map(String::as_str) == Some("__concorde_asm_id") {
                        return Ok(None);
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
        // `1 + 1 + 2*n_adds` counted nodes:
        assert_eq!(classify_body(&make_chain(5)), 1, "12 nodes -> tier 1 (<= 24)");
        assert_eq!(classify_body(&make_chain(20)), 2, "42 nodes -> tier 2 (<= 64)");
        assert_eq!(classify_body(&make_chain(40)), 3, "82 nodes -> tier 3 (<= 96)");
        assert_eq!(classify_body(&make_chain(50)), 0, "102 nodes -> tier 0 (> 96)");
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
}
