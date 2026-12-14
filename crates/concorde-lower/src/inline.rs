//! Conservative branch-free `#[inline]` micro-leaf function inlining.
//!
//! Eliminates call overhead on tiny, zero-drop, zero-branch, call-free `#[inline]` getters and newtype wrappers
//! (`Deref::deref`, `AsRef::as_ref`, `NonNull::as_ptr`, `NonZero::get`, `Vec::len`, `ManuallyDrop::new`, scalar
//! `Clone::clone`, etc.) without growing IR ops/blocks or caller frames.

use crate::R;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::shared::ab;
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::res;
use concorde_ty::solve_cpu::tcx::FxMap;

/// Maximum nesting depth for micro-leaf inlining (1 = direct call only, no cascades).
const MAX_INLINE_DEPTH: usize = 1;
/// Maximum expression nodes in an inlinable branch-free micro-leaf body.
const MAX_LEAF_NODES: usize = 6;
/// Maximum AST node count of a caller eligible for micro-leaf inlining (prevents inflating large frames).
const MAX_CALLER_NODES: usize = 256;
/// Maximum parameters of an inlinable micro-leaf.
const MAX_LEAF_PARAMS: usize = 4;

impl crate::cx::Cx<'_> {
    /// Whether `def` has `#[inline]` / `#[inline(always)]` (not `#[inline(never)]`) and is not `#[cold]`.
    pub fn is_inline_leaf_attr(&self, def: u32) -> bool {
        self.item_attr(def, "inline") && !self.item_attr(def, "cold")
    }

    /// Cached per-def structural check: whether `tb` is a tiny branch-free, call-free micro-leaf body.
    pub fn is_inline_leaf_body(&self, def: u32, tb: &TypedBody) -> bool {
        let bits = self.sh.bits(def);
        if bits & ab::LEAF_KNOWN != 0 {
            return bits & ab::LEAF_OK != 0;
        }
        let ok = check_leaf_body(tb);
        self.sh.set_bits(def, ab::LEAF_KNOWN | if ok { ab::LEAF_OK } else { 0 });
        ok
    }
}

/// Checks whether `tb` is a tiny (`<= MAX_LEAF_NODES`), zero-statement, zero-branch, call-free single-tail-expression
/// micro-leaf body (zero extra blocks, zero heap allocations).
fn check_leaf_body(tb: &TypedBody) -> bool {
    if tb.unsupported.is_some() || !tb.closures.is_empty() || tb.body.kind.len() > 32 {
        return false;
    }
    let body = &tb.body;
    // All parameters must be simple `self` or plain `PAT_IDENT` bindings (at most `MAX_LEAF_PARAMS`).
    if let Some(pn) = body.first_of(0, k::PARAMS) {
        let mut np = 0usize;
        for c in body.kids(pn) {
            np += 1;
            if np > MAX_LEAF_PARAMS {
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
    let Some(block) = body.kids(0).into_iter().rev().find(|&c| body.kind[c as usize] == k::E_BLOCK) else {
        return false;
    };
    if body.flags[block as usize] != 0 || tb.adj.contains_key(&block) {
        return false;
    }
    let bkids = body.kid_list(block);
    if bkids.len() != 1 || body.kind[bkids[0] as usize] != k::STMT_EXPR {
        return false;
    }
    let skids = body.kid_list(bkids[0]);
    if skids.len() != 1 {
        return false;
    }
    let mut stack = [0u32; 16];
    let mut top = 1usize;
    stack[0] = skids[0];
    let mut count = 0usize;
    while top > 0 {
        top -= 1;
        let n = stack[top];
        let kd = body.kind[n as usize];
        // Skip type-only / path-segment / lifetime / attribute syntax subtrees.
        if matches!(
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
        ) {
            continue;
        }
        count += 1;
        if count > MAX_LEAF_NODES {
            return false;
        }
        let fl = body.flags[n as usize];
        match kd {
            k::E_BLOCK => {
                // Allow plain or `unsafe { expr }` single-tail blocks only.
                if fl & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY | k::F_BLOCK_LABEL) != 0 {
                    return false;
                }
                let ks = body.kid_list(n);
                if ks.len() != 1 || body.kind[ks[0] as usize] != k::STMT_EXPR || top >= stack.len() {
                    return false;
                }
                stack[top] = ks[0];
                top += 1;
            }
            k::STMT_EXPR => {
                let ks = body.kid_list(n);
                if ks.len() != 1 || top >= stack.len() {
                    return false;
                }
                stack[top] = ks[0];
                top += 1;
            }
            k::E_UNARY => {
                // Allow deref and `!`, reject `-` (may emit overflow panic block).
                if fl & 3 == k::U_NEG {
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
            k::E_BINARY => {
                // Only pure single-block bitwise and comparison ops (no `&&`/`||`, no div/arith panic blocks).
                let op = fl & k::F_OP_MASK;
                if !matches!(
                    op,
                    k::B_BITAND
                        | k::B_BITOR
                        | k::B_BITXOR
                        | k::B_EQ
                        | k::B_NE
                        | k::B_LT
                        | k::B_LE
                        | k::B_GT
                        | k::B_GE
                ) {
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
            k::E_TUPLE | k::E_STRUCT => {
                let ks = body.kid_list(n);
                if ks.len() > 2 || top + ks.len() > stack.len() {
                    return false;
                }
                for c in ks {
                    stack[top] = c;
                    top += 1;
                }
            }
            k::E_PATH
            | k::E_LIT
            | k::E_PAREN
            | k::E_FIELD
            | k::E_TUPLE_FIELD
            | k::E_REF
            | k::E_CAST
            | k::E_FIELD_INIT => {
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

/// Returns whether binding node `bnode` has its own address taken (`&param` / `&mut param` / autoref borrow) anywhere
/// in `tail` (zero heap allocations).
fn param_slot_addressed(tb: &TypedBody, tail: u32, bnode: u32) -> bool {
    let body = &tb.body;
    let mut stack = [0u32; 24];
    let mut top = 1usize;
    stack[0] = tail;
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
                // Operand of `&param` / `&mut param` / `&raw param` (through parens/field projections).
                let mut cur = n;
                loop {
                    let p = body.parent[cur as usize];
                    if p == u32::MAX {
                        break;
                    }
                    match body.kind[p as usize] {
                        k::E_PAREN | k::E_FIELD | k::E_TUPLE_FIELD => {
                            // If `cur` derefs before projecting (e.g. `(&self).field`), it borrows the pointee, not `self`'s slot.
                            if tb.adj.get(&cur).is_some_and(|a| matches!(a.first(), Some(Adj::Deref { .. }))) {
                                break;
                            }
                            cur = p;
                        }
                        k::E_REF => return true,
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

impl Fx<'_, '_, '_> {
    /// Attempts to inline a tiny branch-free `#[inline]` micro-leaf function `d<a..>(vals) -> ret` directly into
    /// the caller's `FuncBuilder`. Returns `Ok(Some(v))` when inlined, `Ok(None)` to emit a normal call.
    pub fn try_inline_leaf(&mut self, d: u32, a: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        if self.cx.ceval.mode
            || self.coro.is_some()
            || self.promote
            || self.cx.small_reserve > 0
            || self.cx.inh_ctx
            || vals.len() > MAX_LEAF_PARAMS
            || self.inline_stack.len() >= MAX_INLINE_DEPTH
            || self.tb.body.kind.len() > MAX_CALLER_NODES
            || (self.become_call.is_some() && self.become_call == self.cur_call)
            || self.inline_stack.contains(&d)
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
        let mut param_nodes = [0u32; MAX_LEAF_PARAMS];
        let mut n_params = 0usize;
        if let Some(pn) = body.first_of(0, k::PARAMS) {
            for c in body.kids(pn) {
                if n_params >= MAX_LEAF_PARAMS {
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
        let tail = body.kid_list(body.kid_list(block)[0])[0];

        // Bind caller argument values to the callee's parameter nodes (zero-copy when not addressed).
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
                let addr = param_slot_addressed(&tb, tail, bnode);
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

        // Swap per-body state cleanly and always restore (even on Err).
        let saved_tb = std::mem::replace(&mut self.tb, tb);
        let saved_args = std::mem::replace(&mut self.args, a.to_vec());
        let saved_locals = std::mem::replace(&mut self.locals, callee_locals);
        let saved_tmemo = std::mem::take(&mut self.tmemo);
        let saved_lflag = std::mem::take(&mut self.lflag);
        let saved_clo = self.clo.take();
        let saved_move_cands = self.move_cands.take();
        let saved_site = std::mem::replace(&mut self.site, tail);
        let saved_site_tok = self.site_tok.take();
        let saved_cur_call = self.cur_call.take();
        let saved_become_call = self.become_call.take();
        let saved_dest = self.dest.take();
        let saved_sc_dest = self.sc_dest.take();
        let saved_sret_dst = self.sret_dst.take();
        let saved_sc_call_dst = self.sc_call_dst.take();
        let saved_ext = (self.extending, self.place_ext, self.term_block);
        let saved_edition = std::mem::replace(&mut self.edition, self.cx.edition_of(d));
        self.extending = false;
        self.place_ext = false;
        self.term_block = false;
        self.inline_stack.push(d);

        self.push_scope();
        let tmark = self.temps.len();
        let res = self.expr_dest(tail, dst).and_then(|(v, _)| {
            self.flush_temps(tmark)?;
            self.pop_scope()?;
            Ok(v)
        });
        if res.is_err() {
            self.temps.truncate(tmark);
            let _ = self.pop_scope_quiet();
        }

        self.inline_stack.pop();
        self.edition = saved_edition;
        (self.extending, self.place_ext, self.term_block) = saved_ext;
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
        self.lflag = saved_lflag;
        self.tmemo = saved_tmemo;
        self.locals = saved_locals;
        self.args = saved_args;
        self.tb = saved_tb;

        res.map(Some)
    }
}
