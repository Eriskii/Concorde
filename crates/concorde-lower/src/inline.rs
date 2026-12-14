//! Standalone proc-macro host `#[inline]` function inlining (`Cx::is_pm_host`).
//!
//! Normal builds (`!is_pm_host`) return in a single branch (`0` overhead, 100% deterministic across shards).
//! Standalone proc-macro host binaries (`!opts.keep && user_file.contains("concorde-pm-")`) enable cycle-free
//! (`depth <= 4`, active-frame stack `[InlineFrame; 4]`), zero-drop `#[inline]` inlining up to `40` expression nodes
//! (`2,048`-node callers), including nested calls, early `return` (redirected to the inlined callee's `exit_blk` via
//! `InlineFrame`), `if`, guard-free `match`, `&&`/`||`, integer arithmetic, indexing, assignments, and zero-drop `let`
//! statements, directly accelerating `-O0` host execution (`Logos`, `Reflect`, `Deserialize`, `ShaderType`, `Component`,
//! `SliceIter`, `Vec`, `BTreeMap`).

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
const PM_MAX_NODES: usize = 96;
const PM_MAX_CALLER: usize = 3072;
const PM_MAX_PARAMS: usize = 6;
const PM_MAX_STMTS: usize = 18;
const PM_MAX_BODY_KINDS: usize = 384;

impl crate::cx::Cx<'_> {
    /// Whether `def` has `#[inline]` / `#[inline(always)]` (not `#[inline(never)]`) and is not `#[cold]`.
    pub fn is_inline_leaf_attr(&self, def: u32) -> bool {
        self.item_attr(def, "inline") && !self.item_attr(def, "cold")
    }

    /// Cached per-def structural check: whether `tb` is eligible for proc-macro host inlining.
    pub fn is_inline_leaf_body(&self, def: u32, tb: &TypedBody) -> bool {
        let bits = self.sh.bits(def);
        if bits & ab::LEAF_KNOWN != 0 {
            return bits & ab::LEAF_OK != 0;
        }
        let ok = check_pm_host_body(tb);
        self.sh.set_bits(def, ab::LEAF_KNOWN | if ok { ab::LEAF_OK } else { 0 });
        ok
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

/// Standalone proc-macro host check: up to `96` expression nodes, allowing nested calls, early `return`, `?` (`E_TRY`),
/// `for`/`while`/`loop` with scoped `break`/`continue`, `let ... else`, `if`, guard-free `match`, `&&`/`||`, integer
/// arithmetic, indexing, assignments, and simple `let`/expression statements (still rejecting `if/while let`,
/// `super let`, labeled blocks, closures, coroutines, guarded/or patterns).
fn check_pm_host_body(tb: &TypedBody) -> bool {
    if tb.unsupported.is_some() || !tb.closures.is_empty() || tb.body.kind.len() > PM_MAX_BODY_KINDS {
        return false;
    }
    if !check_simple_params(tb) {
        return false;
    }
    let body = &tb.body;
    let Some(block) = body.kids(0).into_iter().rev().find(|&c| body.kind[c as usize] == k::E_BLOCK) else {
        return false;
    };
    if body.flags[block as usize] != 0 || tb.adj.contains_key(&block) {
        return false;
    }
    let bkids = body.kid_list(block);
    if bkids.is_empty() || bkids.len() > PM_MAX_STMTS {
        return false;
    }
    let mut stack = [0u32; 384];
    let mut top = 0usize;
    for c in bkids {
        if !matches!(body.kind[c as usize], k::STMT_EXPR | k::STMT_SEMI | k::STMT_LET) || top >= stack.len() {
            return false;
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
        if count > PM_MAX_NODES {
            return false;
        }
        let fl = body.flags[n as usize];
        match kd {
            k::E_BLOCK => {
                if fl & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY | k::F_BLOCK_LABEL) != 0 {
                    return false;
                }
                let ks = body.kid_list(n);
                if top + ks.len() > stack.len() {
                    return false;
                }
                for c in ks {
                    if !matches!(body.kind[c as usize], k::STMT_EXPR | k::STMT_SEMI | k::STMT_LET) {
                        return false;
                    }
                    stack[top] = c;
                    top += 1;
                }
            }
            k::STMT_EXPR | k::STMT_SEMI => {
                let ks = body.kid_list(n);
                if ks.len() > 1 || top + ks.len() > stack.len() {
                    return false;
                }
                for c in ks {
                    stack[top] = c;
                    top += 1;
                }
            }
            k::STMT_LET => {
                if fl & k::F_SUPER != 0 || fl & k::F_LET_INIT == 0 {
                    return false;
                }
                let ks = body.kid_list(n);
                let Some(&pat) = ks.first() else { return false };
                let idx = if fl & k::F_HAS_TY != 0 { 2 } else { 1 };
                let Some(&init) = ks.get(idx) else { return false };
                if fl & k::F_LET_ELSE != 0 {
                    let Some(&else_blk) = ks.get(idx + 1) else { return false };
                    if ks.len() != idx + 2 || top + 3 > stack.len() {
                        return false;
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
                        return false;
                    }
                    stack[top] = init;
                    top += 1;
                }
            }
            k::ARM => {
                if fl & k::F_HAS_GUARD != 0 {
                    return false;
                }
                let ks = body.kid_list(n);
                if top + ks.len() > stack.len() {
                    return false;
                }
                for c in ks {
                    stack[top] = c;
                    top += 1;
                }
            }
            k::PAT_IDENT => {
                if fl & k::F_HAS_SUB != 0 {
                    return false;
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
                    return false;
                }
                for c in ks {
                    stack[top] = c;
                    top += 1;
                }
            }
            _ => return false,
        }
    }
    true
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
    /// `FuncBuilder` during standalone proc-macro host builds (`Cx::is_pm_host`). Returns `Ok(Some(v))` when inlined,
    /// `Ok(None)` to emit a normal call.
    pub fn try_inline_leaf(&mut self, d: u32, a: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        if !self.cx.is_pm_host {
            return Ok(None);
        }
        let depth = self.inline_depth as usize;
        if self.cx.ceval.mode
            || self.coro.is_some()
            || self.promote
            || self.cx.small_reserve > 0
            || self.cx.inh_ctx
            || vals.len() > PM_MAX_PARAMS
            || depth >= PM_MAX_DEPTH
            || self.tb.body.kind.len() > PM_MAX_CALLER
            || (self.become_call.is_some() && self.become_call == self.cur_call)
            || inline_stack_has_def(&self.inline_frames, depth, d)
        {
            return Ok(None);
        }
        // Single-atomic-load fast rejection for non-inline and non-leaf defs.
        let bits = self.cx.sh.bits(d);
        if bits & ab::LEAF_KNOWN != 0 && bits & ab::LEAF_OK == 0 {
            return Ok(None);
        }
        if bits & ab::HEADER != 0 && (bits & ab::H_INLINE == 0 || bits & ab::H_COLD != 0) {
            return Ok(None);
        }
        if !self.cx.is_inline_leaf_attr(d) {
            return Ok(None);
        }
        // Only inline already-checked bodies (never trigger extra parsing/checking speculatively).
        let Some(tb) = self.cx.sess.body(d) else {
            return Ok(None);
        };
        if !self.cx.is_inline_leaf_body(d, &tb) {
            return Ok(None);
        }
        if self.cx.track_caller(d)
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

        // Bind caller argument values to the callee's parameter nodes (zero-copy when not addressed/mutated).
        let mut callee_locals: FxMap<u32, (Pl, u32)> = FxMap::default();
        for (&bnode, &(v, pt)) in param_nodes[..n_params].iter().zip(vals.iter()) {
            if let V::Mem(q) = v
                && let Some(i) = self.built_args.iter().position(|&b| crate::expr::same_pl(b, q))
            {
                self.built_args.swap_remove(i);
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

        res.map(Some)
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
        assert!(check_pm_host_body(&ok_tb), "early return + let + if must be eligible for pm_host inlining");
        assert!(!param_slot_addressed(&ok_tb, blk, pat_x), "`return x` does not take `x`'s stack address");

        // `?` (`E_TRY`), `for`, `while`, `loop`, `break`, and `continue` are all accepted for `is_pm_host` inlining.
        for allowed in [k::E_TRY, k::E_FOR, k::E_WHILE, k::E_LOOP, k::E_BREAK, k::E_CONTINUE] {
            let (tb, _, _) = build_early_return_body(Some(allowed));
            assert!(check_pm_host_body(&tb), "kind {allowed} must be accepted for pm_host inlining");
        }

        // `let Some(v) = x else { return x; };` is accepted for `is_pm_host` inlining.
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
        assert!(check_pm_host_body(&le_tb), "`let .. else` with early return must be accepted");

        // `if/while let` (`E_LET`), closures, and `await` remain rejected.
        for disallowed in [k::E_LET, k::E_CLOSURE, k::E_AWAIT] {
            let (bad_tb, _, _) = build_early_return_body(Some(disallowed));
            assert!(!check_pm_host_body(&bad_tb), "kind {disallowed} must be rejected");
        }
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
