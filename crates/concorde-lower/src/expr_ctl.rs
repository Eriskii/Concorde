//! Control flow: blocks, `if`, loops, `match`, `return`, `break`, `continue`, conditions with `let`.

use crate::R;
use crate::abi::RetAbi;
use crate::expr::V;
use crate::fx::{Fx, Pl, TRY_LABEL};
use crate::ty::TL;
use concorde_check::ast::{NONE, k};
use concorde_codegen::ir::Block;
use concorde_codegen::opcodes::*;
use concorde_layout::data::Variants;
use concorde_ty::consts::tk;
use std::rc::Rc;

impl Fx<'_, '_, '_> {
    /// Storage for the result of a control-flow expression of type `t` (none for zero-sized results).
    pub fn result_dst(&mut self, t: u32) -> R<(Option<Pl>, Rc<TL>)> {
        let tl = self.tl(t)?;
        let p = if tl.size == 0 { None } else { Some(self.obj(tl.size, tl.align)) };
        Ok((p, tl))
    }

    /// `result_dst` of node `n`: the place `expr_dest` gave its value, if any.
    pub fn result_dst_at(&mut self, n: u32, t: u32) -> R<(Option<Pl>, Rc<TL>)> {
        let tl = self.tl(t)?;
        if let Some(p) = self.take_dest(n, tl.size) {
            return Ok((Some(p), tl));
        }
        self.result_dst(t)
    }

    pub fn finish_result(&mut self, dst: Option<Pl>, tl: &TL) -> V {
        match dst {
            Some(p) => self.load_v(p, tl),
            None => V::Zst,
        }
    }

    /// Evaluates `n` for its value into `dst` (a zero-sized or absent destination just runs the code).
    pub fn expr_into(&mut self, n: u32, dst: Option<Pl>) -> R<()> {
        let (v, t) = self.expr_dest(n, dst)?;
        if let Some(d) = dst {
            let tl = self.tl(t)?;
            self.store_v(d, v, &tl);
        }
        Ok(())
    }

    pub fn block_expr(&mut self, n: u32) -> R<V> {
        if self.fl(n) & k::F_TRY != 0 {
            return self.try_block_expr(n);
        }
        // The block of an `async` / `gen` body being lowered has the coroutine's value type (its node is the coroutine).
        let t = match &self.coro {
            Some(c) if c.node == n => c.value_ty,
            _ => self.nty(n)?,
        };
        // Inline `const { .. }` blocks (including ZST `const { assert!(...) }`) must succeed at compile time.
        // Inside `ceval.mode`, lower the block body directly for the interpreter instead of recursing.
        if self.fl(n) & k::F_CONST != 0 && !self.cx.ceval.mode {
            let cv = self.cx.eval_anon(self.tb.def, n, &self.args, t)?;
            return self.cval_value(&cv, t)?.ok_or_else(|| "inline const result has the wrong size".into());
        }
        if self.cx.prov.as_ref().is_some_and(|p| !p.ex.inline_asms.is_empty()) && self.fl(n) & k::F_BLOCK_LABEL == 0 {
            let kids = self.kids(n);
            if let Some(idx) = self.inline_asm_id(&kids) {
                let _ = std::mem::take(&mut self.term_block);
                return self.lower_inline_asm(idx, &kids);
            }
        }
        let term = std::mem::take(&mut self.term_block);
        let (dst, tl) = self.result_dst_at(n, t)?;
        let kids = self.kids(n);
        let labeled = self.fl(n) & k::F_BLOCK_LABEL != 0;
        let end = labeled.then(|| self.b.new_block());
        if let Some(end) = end {
            let label = self.tb.body.payload[kids[0] as usize];
            let l = self.loop_cx(label, end, None, dst, self.scopes.len(), n);
            self.loops.push(l);
        }
        self.push_scope();
        // (What `super let`s hold for the statement around the block comes after this, `stmt`.)
        let held_mark = self.temps.len();
        let last_stmt_idx = kids.iter().rposition(|&c| self.nk(c) != k::LIFETIME);
        let nrvo = if !labeled
            && self.coro.is_none()
            && tl.size > 16
            && let Some(d) = dst
            && let Some(li) = last_stmt_idx
            && !self.parts_in(d, tl.size)
        {
            self.find_nrvo_local(&kids, li, t)?.map(|(let_i, pat)| (let_i, pat, d))
        } else {
            None
        };
        // Edition 2024 drops the tail's temporaries before the block's locals; older editions after them (they belong
        // to the enclosing statement or terminating scope).
        let mut tail = None;
        // A `let` initializer's extension reaches through the tail, not into the statements (but `super let`s).
        let ext = std::mem::replace(&mut self.extending, false);
        let saved_super = std::mem::replace(&mut self.super_ext, ext);
        for (i, &c) in kids.iter().enumerate() {
            if self.nk(c) == k::LIFETIME {
                continue;
            }
            if Some(i) == last_stmt_idx && self.nk(c) == k::STMT_EXPR {
                let Some(e) = self.flatten_tail_stmts(c)? else { continue };
                let mark = self.temps.len();
                let late = self.node_edition(n) < 2024;
                if late {
                    self.tail_level = Some(self.scopes.len().saturating_sub(2) as u32);
                }
                self.extending = ext;
                let r = self.expr_dest(e, dst);
                self.extending = false;
                if late {
                    self.tail_level = None;
                }
                let (v, vt) = r?;
                if let Some(d) = dst {
                    let vtl = self.tl(vt)?;
                    self.store_v(d, v, &vtl);
                }
                if late {
                    tail = Some(mark);
                } else {
                    self.flush_temps(mark)?;
                }
            } else if let Some((let_i, pat, d)) = nrvo && i == let_i {
                let saved_nrvo = self.nrvo_local.replace((pat, d));
                let r = self.stmt(c);
                self.nrvo_local = saved_nrvo;
                r?;
            } else {
                self.stmt(c)?;
            }
        }
        self.extending = ext;
        self.super_ext = saved_super;
        self.pop_scope()?;
        // Before 2024 the tail's temporaries are the enclosing statement's, dropped with its other ones in creation
        // order; a terminating scope (`term_into`) drops them here, with what its `super let`s hold.
        if term && (tail.is_some() || self.temps.len() > held_mark) {
            self.flush_temps(held_mark)?;
        }
        if let Some(end) = end {
            self.loops.pop();
            self.enter(end);
        }
        Ok(self.finish_result(dst, &tl))
    }

    /// The edition of node `n`'s span (its first token's: a macro's for the tokens it wrote), which decides
    /// rustc's edition-dependent scopes (2024's block tails and `if let` rescoping); the body's crate's when unknown.
    pub fn node_edition(&self, n: u32) -> u16 {
        match self.tb.body.tok.get(n as usize).copied() {
            Some(t) if t != NONE => self.cx.edition_of_tok(t).unwrap_or(self.edition),
            _ => self.edition,
        }
    }

    /// Unwraps a tail `STMT_EXPR` node (including a macro expansion that spliced multiple statements under it, such as
    /// `cfg_aliases! { .. }` in `nix/build.rs`), executing any leading statements and returning the trailing expression
    /// if one exists.
    pub(crate) fn flatten_tail_stmts(&mut self, c: u32) -> R<Option<u32>> {
        let kids = self.kids(c);
        let Some((&last, init)) = kids.split_last() else {
            return Ok(None);
        };
        if init.is_empty() && !matches!(self.nk(last), k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI) {
            return Ok(Some(last));
        }
        for &k_ in init {
            if matches!(self.nk(k_), k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI) {
                self.stmt(k_)?;
            } else {
                let mark = self.temps.len();
                let (v, t) = self.expr_t(k_)?;
                if self.cx.needs_drop(t) {
                    let tl = self.tl(t)?;
                    let p = self.v_place(v, &tl);
                    self.reg_temp(p, t);
                }
                self.flush_temps(mark)?;
            }
        }
        match self.nk(last) {
            k::STMT_LET | k::STMT_SEMI => {
                self.stmt(last)?;
                Ok(None)
            }
            k::STMT_EXPR => self.flatten_tail_stmts(last),
            _ => Ok(Some(last)),
        }
    }

    /// `expr_into` of a block that is a terminating scope (a branch, a loop body, a match arm): see `term_block`.
    pub fn term_into(&mut self, n: u32, dst: Option<Pl>) -> R<()> {
        self.term_block = self.nk(n) == k::E_BLOCK;
        let r = self.expr_into(n, dst);
        self.term_block = false;
        r
    }

    /// Detects a sound named-local tail return (`let [mut] x = ...; ...; x`) eligible for direct placement into the
    /// block's uninitialized destination `dst` (NRVO): eliminates both the local stack object and the final `OP_MEMCPY`.
    fn find_nrvo_local(&mut self, kids: &[u32], last_stmt_idx: usize, block_ty: u32) -> R<Option<(usize, u32)>> {
        use concorde_resolve::consts::res;
        let tail_stmt = kids[last_stmt_idx];
        if self.nk(tail_stmt) != k::STMT_EXPR {
            return Ok(None);
        }
        let tkids = self.kids(tail_stmt);
        if tkids.len() != 1 {
            return Ok(None);
        }
        let mut e = tkids[0];
        for _ in 0..8 {
            if self.tb.adj.get(&e).is_some_and(|a| !a.is_empty()) || self.tb.coerce_to.contains_key(&e) {
                return Ok(None);
            }
            if self.nk(e) == k::E_PAREN {
                e = self.kids(e)[0];
                continue;
            }
            break;
        }
        if self.nk(e) != k::E_PATH {
            return Ok(None);
        }
        let r = self.tb.body.res[e as usize];
        if res::class(r) != res::LOCAL {
            return Ok(None);
        }
        let pat = res::payload(r);
        if self.binding_root(pat) != pat {
            return Ok(None);
        }
        let mut found = None;
        for (i, &c) in kids[..last_stmt_idx].iter().enumerate() {
            if self.nk(c) != k::STMT_LET || self.fl(c) & (k::F_SUPER | k::F_LET_ELSE) != 0 {
                continue;
            }
            let lkids = self.kids(c);
            if lkids.first() != Some(&pat) {
                continue;
            }
            if self.nk(pat) != k::PAT_IDENT
                || self.tb.body.res[pat as usize] != 0
                || self.fl(pat) & k::F_HAS_SUB != 0
            {
                return Ok(None);
            }
            let raw_ty = self.tb.pexp[pat as usize];
            let local_ty = if raw_ty == 0 { self.nty(pat)? } else { self.mono(raw_ty)? };
            if local_ty != block_ty || self.binding_mode(pat, local_ty)? != 0 {
                return Ok(None);
            }
            found = Some(i);
            break;
        }
        let Some(let_idx) = found else { return Ok(None) };
        if !nrvo_stmts_safe(&self.tb.body, &kids[let_idx..=last_stmt_idx]) {
            return Ok(None);
        }
        Ok(Some((let_idx, pat)))
    }

    /// `try { stmts; value }`: `<R as Try>::from_output(value)` (a block without a tail: of `()`). A `?` inside
    /// breaks out of it with `<R as FromResidual<_>>::from_residual(residual)` (`try_expr`; the block is on `loops`
    /// with the label `TRY_LABEL`).
    fn try_block_expr(&mut self, n: u32) -> R<V> {
        let r = self.nty(n)?;
        let (dst, rtl) = self.result_dst_at(n, r)?;
        let end = self.b.new_block();
        let l = self.loop_cx(TRY_LABEL, end, None, dst, self.scopes.len(), n);
        self.loops.push(l);
        let kids = self.kids(n);
        self.push_scope();
        let tail = kids.iter().rev().copied().find(|&c| self.nk(c) != k::LIFETIME).filter(|&c| self.nk(c) == k::STMT_EXPR);
        for &c in &kids {
            if self.nk(c) != k::LIFETIME && Some(c) != tail {
                self.stmt(c)?;
            }
        }
        let mark = self.temps.len();
        let tail_expr = match tail {
            Some(c) => self.flatten_tail_stmts(c)?,
            None => None,
        };
        let val = match tail_expr {
            Some(e) => self.expr_t(e)?,
            None => (V::Zst, concorde_ty::consts::ty::UNIT),
        };
        let tr = self.cx.def_at("core::ops::try_trait::", "Try").ok_or("no core::ops::try_trait::Try")?;
        let w = self.cx.w;
        let fns = w.trait_fns.get(&tr).map_or(&[][..], |v| &v[..]);
        let from = fns.iter().copied().find(|&d| self.cx.name_str(d) == "from_output").ok_or("no Try::from_output")?;
        self.site = n;
        self.sret_dst = dst.filter(|&d| !self.parts_in(d, rtl.size)).map(|d| (r, d));
        let v = self.call_def(from, vec![r], vec![val], r);
        self.sret_dst = None;
        let v = v?;
        // The result must outlive the temporaries of the tail.
        if let Some(d) = dst {
            self.store_v(d, v, &rtl);
        }
        self.flush_temps(mark)?;
        self.pop_scope()?;
        self.loops.pop();
        self.enter(end);
        Ok(self.finish_result(dst, &rtl))
    }

    /// `cond` jumps to `t` when true and `f` when false; the current block ends and a fresh one starts.
    pub fn cond_jump(&mut self, c: u32, t: Block, f: Block) -> R<()> {
        self.cond_jump_inner(c, t, f, None)
    }

    /// Like [`Self::cond_jump`], when the caller guarantees the immediately following op is `t` (`fall_to_true = true`)
    /// or `f` (`fall_to_true = false`): eliminates unconditional `OP_BR` and dead unreachable blocks across `if`/`while`
    /// conditions and `&&`/`||` chains. Emits explicit `OP_BR` inside coroutine bodies as defense-in-depth alongside
    /// `coro_live.rs`'s implicit fallthrough edge handling.
    pub fn cond_jump_fall(&mut self, c: u32, t: Block, f: Block, fall_to_true: bool) -> R<()> {
        let fall = if self.coro.is_some() { None } else { Some(fall_to_true) };
        self.cond_jump_inner(c, t, f, fall)
    }

    fn cond_jump_inner(&mut self, c: u32, t: Block, f: Block, fall: Option<bool>) -> R<()> {
        match self.nk(c) {
            k::E_PAREN
                if self.tb.adj.get(&c).is_none_or(Vec::is_empty) && !self.tb.coerce_to.contains_key(&c) =>
            {
                self.cond_jump_inner(self.kids(c)[0], t, f, fall)
            }
            k::E_BINARY
                if matches!(self.fl(c) & k::F_OP_MASK, k::B_AND | k::B_OR)
                    && self.tb.adj.get(&c).is_none_or(Vec::is_empty)
                    && !self.tb.coerce_to.contains_key(&c) =>
            {
                let kids = self.kids(c);
                let is_and = (self.fl(c) & k::F_OP_MASK) == k::B_AND;
                if !self.is_pure_bool_branch(kids[0])? && self.nk(kids[0]) != k::E_LET {
                    let mark = self.temps.len();
                    let (v, _) = self.expr_t(kids[0])?;
                    let s = self.sc(v, TY_I8)?;
                    self.flush_temps(mark)?;
                    if is_and {
                        self.b.jmp_z(s, f);
                    } else {
                        self.b.jmp_nz(s, t);
                    }
                    self.cond_jump_inner(kids[1], t, f, fall)
                } else {
                    let m = self.b.new_block();
                    if is_and {
                        let f_in = if self.coro.is_some() { None } else { Some(true) };
                        self.cond_jump_inner(kids[0], m, f, f_in)?;
                    } else {
                        let f_in = if self.coro.is_some() { None } else { Some(false) };
                        self.cond_jump_inner(kids[0], t, m, f_in)?;
                    }
                    self.b.place(m);
                    self.cond_jump_inner(kids[1], t, f, fall)
                }
            }
            k::E_UNARY
                if self.fl(c) & 3 == k::U_NOT && {
                    let kid = self.kids(c)[0];
                    if self.tb.adj.get(&c).is_none_or(Vec::is_empty)
                        && self.tb.adj.get(&kid).is_none_or(Vec::is_empty)
                        && !self.tb.coerce_to.contains_key(&c)
                        && !self.tb.coerce_to.contains_key(&kid)
                    {
                        let tc = self.nty(c)?;
                        let tk = self.nty(kid)?;
                        self.cx.tkind(tc) == tk::BOOL && self.cx.tkind(tk) == tk::BOOL
                    } else {
                        false
                    }
                } =>
            {
                self.cond_jump_inner(self.kids(c)[0], f, t, fall.map(|ft| !ft))
            }
            k::E_LET => {
                let kids = self.kids(c);
                let (pat, scr) = (kids[0], kids[1]);
                let (pl, ty, origin) = self.scrutinee(scr, false)?;
                self.test_pat(pat, pl, ty, f)?;
                if let Some(crate::pat::Origin::Local(v, Some(path))) = &origin {
                    self.forget_variants(*v, path, pat, ty);
                }
                self.bind_pat(pat, pl, ty, origin)?;
                if fall != Some(true) {
                    self.goto(t);
                }
                Ok(())
            }
            // A condition that binds nothing is a terminating scope (the whole condition, or an operand of `&&` / `||`):
            // its temporaries are dropped before it branches.
            _ => {
                let mark = self.temps.len();
                let (v, _) = self.expr_t(c)?;
                let s = self.sc(v, TY_I8)?;
                self.flush_temps(mark)?;
                match fall {
                    Some(true) => self.b.jmp_z(s, f),
                    Some(false) => self.b.jmp_nz(s, t),
                    None => self.branch(s, t, f),
                }
                Ok(())
            }
        }
    }

    /// Flattens top-level `&&` chains (`E_BINARY` with `B_AND`, through `E_PAREN`) left-to-right.
    fn collect_and_clauses(&self, c: u32, out: &mut Vec<u32>) {
        match self.nk(c) {
            k::E_PAREN => self.collect_and_clauses(self.kids(c)[0], out),
            k::E_BINARY if self.fl(c) & k::F_OP_MASK == k::B_AND => {
                let kids = self.kids(c);
                self.collect_and_clauses(kids[0], out);
                self.collect_and_clauses(kids[1], out);
            }
            _ => out.push(c),
        }
    }

    /// Like `cond_jump` for conditions containing `let` (`if let`, `while let`, `match` `if let` guards, and `&&`
    /// let-chains): lowers clauses left-to-right with a per-clause failure ladder `fails[j] -> fails[j-1] -> .. -> f`
    /// so each failing clause drops ONLY its own scrutinee temps (when `drop_temps`) and earlier clauses' bindings in
    /// exact reverse creation order, never merging an uninitialized later binding's dead storage with a live path.
    pub fn cond_jump_let(&mut self, c: u32, t: Block, f: Block, drop_temps: bool) -> R<()> {
        let mut clauses = vec![];
        self.collect_and_clauses(c, &mut clauses);
        let k = clauses.len();
        let s0 = self.scopes.last().unwrap().len();
        let t0 = self.temps.len();
        let fails: Vec<Block> = (0..k).map(|_| self.b.new_block()).collect();
        let mut s_marks = Vec::with_capacity(k + 1);
        let mut t_marks = Vec::with_capacity(k + 1);
        s_marks.push(s0);
        t_marks.push(t0);
        for (j, &cl) in clauses.iter().enumerate() {
            let ok_j = if j + 1 == k { t } else { self.b.new_block() };
            if j + 1 < k {
                self.cond_jump_fall(cl, ok_j, fails[j], true)?;
            } else {
                self.cond_jump(cl, ok_j, fails[j])?;
            }
            s_marks.push(self.scopes.last().unwrap().len());
            t_marks.push(self.temps.len());
            if j + 1 < k {
                self.b.place(ok_j);
            }
        }
        let all_temps = self.temps.split_off(t0);
        let all_binds = self.scopes.last_mut().unwrap().split_off(s0);
        for j in (0..k).rev() {
            self.b.place(fails[j]);
            self.temps.extend_from_slice(&all_temps[..t_marks[j + 1] - t0]);
            self.scopes.last_mut().unwrap().extend_from_slice(&all_binds[..s_marks[j] - s0]);
            if drop_temps {
                let n_drop = t_marks[j + 1] - t_marks[j];
                for _ in 0..n_drop {
                    let e = self.temps.pop().unwrap();
                    self.drop_ent(e)?;
                    self.coro_flush_temp_end(&e);
                }
            }
            if j > 0 {
                let n_drop = s_marks[j] - s_marks[j - 1];
                for _ in 0..n_drop {
                    let e = self.scopes.last_mut().unwrap().pop().unwrap();
                    self.drop_ent(e)?;
                    self.coro_temp_end(&e);
                }
            }
            self.goto(if j > 0 { fails[j - 1] } else { f });
            self.temps.truncate(t0);
            self.scopes.last_mut().unwrap().truncate(s0);
        }
        self.temps.extend(all_temps);
        self.scopes.last_mut().unwrap().extend(all_binds);
        Ok(())
    }

    /// Evaluates a side-effect-free compile-time unsigned integer expression (`size_of::<T>()`, `align_of::<T>()`,
    /// primitive `::BITS`, literals, and single-tail `const { ... }` wrappers) for zero-cost dead-branch elision.
    fn try_const_u64(&mut self, n: u32) -> Option<u64> {
        if self.tb.adj.get(&n).is_some_and(|a| !a.is_empty()) {
            return None;
        }
        match self.nk(n) {
            k::E_PAREN => self.try_const_u64(self.kids(n)[0]),
            k::E_BLOCK if self.fl(n) & k::F_CONST != 0 => {
                let kids = self.kids(n);
                if kids.len() == 1 && self.nk(kids[0]) == k::STMT_EXPR {
                    let sk = self.kids(kids[0]);
                    if sk.len() == 1 {
                        return self.try_const_u64(sk[0]);
                    }
                }
                None
            }
            k::E_LIT if self.tb.body.lit[n as usize] == concorde_check::ast::lit::INT => {
                let ty = self.nty(n).ok()?;
                let (ir_ty, false) = self.cx.tint(ty)? else { return None };
                if ir_ty == TY_I128 {
                    return None;
                }
                let mask = if ir_ty == TY_I64 { u64::MAX } else { (1u64 << (8u32 << ir_ty)) - 1 };
                Some(self.tb.body.litval[n as usize] & mask)
            }
            k::E_CALL => {
                let kids = self.kids(n);
                if kids.len() != 1 {
                    return None;
                }
                let &(d, ref a) = self.tb.callee.get(&kids[0])?;
                if a.len() != 1 || !self.cx.in_core_or_alloc(d) {
                    return None;
                }
                let name = self.cx.name_str(d);
                if !matches!(name, "size_of" | "align_of" | "min_align_of" | "pref_align_of") {
                    return None;
                }
                let path = self.cx.path_str(d);
                if !matches!(
                    path,
                    "core::mem::size_of"
                        | "core::mem::align_of"
                        | "core::intrinsics::size_of"
                        | "core::intrinsics::align_of"
                        | "core::intrinsics::min_align_of"
                        | "core::intrinsics::pref_align_of"
                ) {
                    return None;
                }
                let raw = a[0];
                let ty = self.mono(raw).ok()?;
                let tl = self.tl(ty).ok()?;
                Some(if name == "size_of" { tl.l.size } else { tl.align.max(1) as u64 })
            }
            k::E_PATH => {
                use concorde_resolve::consts::dk;
                let ty = self.nty(n).ok()?;
                let (ir_ty, false) = self.cx.tint(ty)? else { return None };
                if ir_ty == TY_I128 {
                    return None;
                }
                let &(d, ref a) = self.tb.callee.get(&n)?;
                if a.is_empty()
                    && matches!(self.cx.w.kind(d), dk::CONST | dk::ASSOC_CONST)
                    && self.cx.in_core_or_alloc(d)
                    && self.cx.name_str(d) == "BITS"
                {
                    return match self.cx.path_str(d) {
                        "core::num::<impl u8>::BITS" | "core::num::<impl i8>::BITS" => Some(8),
                        "core::num::<impl u16>::BITS" | "core::num::<impl i16>::BITS" => Some(16),
                        "core::num::<impl u32>::BITS" | "core::num::<impl i32>::BITS" => Some(32),
                        "core::num::<impl u64>::BITS" | "core::num::<impl i64>::BITS" => Some(64),
                        "core::num::<impl u128>::BITS" | "core::num::<impl i128>::BITS" => Some(128),
                        "core::num::<impl usize>::BITS" | "core::num::<impl isize>::BITS" => Some(64),
                        _ => None,
                    };
                }
                None
            }
            _ => None,
        }
    }

    /// Evaluates a side-effect-free compile-time boolean condition (e.g. `T::IS_ZST`, `size_of::<T>() == 0`,
    /// `needs_drop::<T>()`, `const { ... }`, short-circuit `false && ..` / `true || ..`, or bool `CONST`/`ASSOC_CONST`)
    /// so `if_expr` elides dead monomorphization branches (`Vec`, `RawVec`, `slice`, `BTreeMap`, `hashbrown`, `std`).
    fn try_const_bool(&mut self, n: u32) -> Option<bool> {
        if self.tb.adj.get(&n).is_some_and(|a| !a.is_empty()) {
            return None;
        }
        match self.nk(n) {
            k::E_LIT if self.tb.body.lit[n as usize] == concorde_check::ast::lit::BOOL => {
                Some(self.tb.body.litval[n as usize] != 0)
            }
            k::E_PAREN => self.try_const_bool(self.kids(n)[0]),
            k::E_BLOCK if self.fl(n) & (k::F_ASYNC | k::F_GEN | k::F_TRY | k::F_BLOCK_LABEL) == 0 => {
                let kids = self.kids(n);
                if let Some(&last) = kids.last()
                    && self.nk(last) == k::STMT_EXPR
                    && kids[..kids.len() - 1]
                        .iter()
                        .all(|&s| self.nk(s) == k::STMT_SEMI && self.kids(s).is_empty())
                {
                    let sk = self.kids(last);
                    if sk.len() == 1 {
                        return self.try_const_bool(sk[0]);
                    }
                }
                None
            }
            k::E_UNARY
                if self.fl(n) & 3 == k::U_NOT && {
                    let kid = self.kids(n)[0];
                    self.tb.adj.get(&kid).is_none_or(Vec::is_empty)
                        && self.nty(n).ok() == Some(concorde_ty::consts::ty::BOOL)
                        && self.nty(kid).ok() == Some(concorde_ty::consts::ty::BOOL)
                } =>
            {
                Some(!self.try_const_bool(self.kids(n)[0])?)
            }
            k::E_BINARY => {
                let op = self.fl(n) & k::F_OP_MASK;
                let kids = self.kids(n);
                match op {
                    k::B_AND | k::B_OR => {
                        if self.has_let(kids[0]) || self.has_let(kids[1]) {
                            return None;
                        }
                        let lv = self.try_const_bool(kids[0])?;
                        if op == k::B_AND {
                            if !lv {
                                (!has_const_block(&self.tb.body, kids[1])).then_some(false)
                            } else {
                                self.try_const_bool(kids[1])
                            }
                        } else if lv {
                            (!has_const_block(&self.tb.body, kids[1])).then_some(true)
                        } else {
                            self.try_const_bool(kids[1])
                        }
                    }
                    k::B_EQ | k::B_NE | k::B_LT | k::B_LE | k::B_GT | k::B_GE => {
                        let lt = self.nty(kids[0]).ok()?;
                        let rt = self.nty(kids[1]).ok()?;
                        if lt != rt {
                            return None;
                        }
                        let (l_ir, false) = self.cx.tint(lt)? else { return None };
                        if l_ir == TY_I128 {
                            return None;
                        }
                        let lv = self.try_const_u64(kids[0])?;
                        let rv = self.try_const_u64(kids[1])?;
                        Some(match op {
                            k::B_EQ => lv == rv,
                            k::B_NE => lv != rv,
                            k::B_LT => lv < rv,
                            k::B_LE => lv <= rv,
                            k::B_GT => lv > rv,
                            _ => lv >= rv,
                        })
                    }
                    _ => None,
                }
            }
            k::E_CALL => {
                let kids = self.kids(n);
                if kids.len() != 1 {
                    return None;
                }
                let &(d, ref a) = self.tb.callee.get(&kids[0])?;
                if a.len() == 1
                    && self.cx.in_core_or_alloc(d)
                    && self.cx.name_str(d) == "needs_drop"
                    && matches!(self.cx.path_str(d), "core::mem::needs_drop" | "core::intrinsics::needs_drop")
                {
                    let raw = a[0];
                    let ty = self.mono(raw).ok()?;
                    return Some(self.cx.needs_drop(ty));
                }
                None
            }
            k::E_PATH if self.nty(n).ok() == Some(concorde_ty::consts::ty::BOOL) => {
                use concorde_resolve::consts::dk;
                let &(d, ref a) = self.tb.callee.get(&n)?;
                if !matches!(self.cx.w.kind(d), dk::CONST | dk::ASSOC_CONST) {
                    return None;
                }
                if self.cx.in_core_or_alloc(d) && self.cx.name_str(d) == "IS_ZST" && a.len() == 1 {
                    let raw = a[0];
                    let ty = self.mono(raw).ok()?;
                    return Some(self.tl(ty).ok()?.size == 0);
                }
                let (_, args) = self.mono_callee(n).ok()??;
                let concorde_ty::solve_cpu::Instance::Item { def: rd, args: ra } =
                    self.cx.resolve_instance(d, &args)
                else {
                    return None;
                };
                let cv = self.cx.eval_const(rd, &ra).ok()?;
                (cv.bytes.len() == 1).then(|| cv.bytes[0] != 0)
            }
            _ => None,
        }
    }

    pub fn if_expr(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        let (dst, tl) = self.result_dst_at(n, t)?;
        let kids = self.kids(n);
        let has_else = self.fl(n) & k::F_HAS_ELSE != 0;
        let npairs = if has_else { (kids.len() - 1) / 2 } else { kids.len() / 2 };
        let mut first_live = 0usize;
        if npairs >= 1 && !self.in_coro() && !self.cx.ceval.mode {
            while first_live < npairs {
                let cond = kids[2 * first_live];
                if self.has_let(cond) {
                    break;
                }
                match self.try_const_bool(cond) {
                    Some(false) => {
                        if has_const_block(&self.tb.body, kids[2 * first_live + 1]) {
                            break;
                        }
                        first_live += 1;
                    }
                    Some(true) => {
                        let tail_has_const = ((first_live + 1)..npairs).any(|j| {
                            has_const_block(&self.tb.body, kids[2 * j])
                                || has_const_block(&self.tb.body, kids[2 * j + 1])
                        }) || (has_else && has_const_block(&self.tb.body, *kids.last().unwrap()));
                        if !tail_has_const {
                            self.term_into(kids[2 * first_live + 1], dst)?;
                            return Ok(self.finish_result(dst, &tl));
                        }
                        break;
                    }
                    None => break,
                }
            }
            if first_live == npairs {
                return if has_else {
                    self.term_into(*kids.last().unwrap(), dst)?;
                    Ok(self.finish_result(dst, &tl))
                } else {
                    Ok(V::Zst)
                };
            }
        }
        let end = self.b.new_block();
        for i in first_live..npairs {
            let (cond, blk) = (kids[2 * i], kids[2 * i + 1]);
            let (then, next) = (self.b.new_block(), self.b.new_block());
            self.push_scope();
            let mark = self.temps.len();
            let is_let = self.has_let(cond);
            let late = is_let && self.node_edition(n) < 2024;
            if is_let {
                self.tail_level = Some(self.scopes.len().saturating_sub(2) as u32);
            }
            let ext = std::mem::replace(&mut self.extending, false);
            let r = if is_let {
                self.cond_jump_let(cond, then, next, !late)
            } else {
                self.cond_jump_fall(cond, then, next, true)
            };
            self.extending = ext;
            self.tail_level = None;
            r?;
            let has_ents = self.temps.len() > mark;
            let has_binds = !self.scopes.last().unwrap().is_empty();
            let ents = if has_ents { self.temps[mark..].to_vec() } else { Vec::new() };
            let binds = if !is_let && has_binds { self.scopes.last().unwrap().clone() } else { Vec::new() };
            self.b.place(then);
            if !is_let && has_ents {
                self.temps.truncate(mark);
                self.drop_ents(&ents)?;
            }
            self.term_into(blk, dst)?;
            if is_let && !late {
                if has_ents || !self.scopes.last().unwrap().is_empty() {
                    let s = self.scopes.last().unwrap().clone();
                    self.drop_ents(&by_seq(&s, &ents))?;
                }
                self.pop_scope_quiet();
            } else {
                self.pop_scope()?;
            }
            self.goto(end);
            self.b.place(next);
            if is_let {
                if !late {
                    self.temps.truncate(mark);
                }
            } else if has_ents || !binds.is_empty() {
                self.temps.truncate(mark);
                self.drop_ents(&by_seq(&binds, &ents))?;
            }
        }
        if has_else {
            self.term_into(*kids.last().unwrap(), dst)?;
        }
        self.enter(end);
        Ok(self.finish_result(dst, &tl))
    }

    pub fn loop_expr(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        let (dst, tl) = self.result_dst_at(n, t)?;
        let raw_kids = self.kids(n);
        let has_label = self.fl(n) & k::F_LABEL != 0;
        let label = if has_label { self.tb.body.payload[raw_kids[0] as usize] } else { NONE };
        let start = usize::from(raw_kids.first().is_some_and(|&c| self.nk(c) == k::LIFETIME));
        let kids_owned: Vec<u32>;
        let kids: &[u32] = if raw_kids[start..].iter().all(|&c| self.nk(c) != k::LIFETIME) {
            &raw_kids[start..]
        } else {
            kids_owned = raw_kids.into_iter().filter(|&c| self.nk(c) != k::LIFETIME).collect();
            &kids_owned
        };
        let (head, done) = (self.b.new_block(), self.b.new_block());
        let depth = self.scopes.len();
        let mut exit_ents = vec![];
        match self.nk(n) {
            k::E_LOOP => {
                let l = self.loop_cx(label, done, Some(head), dst, depth, n);
                self.loops.push(l);
                self.enter(head);
                self.term_into(kids[0], None)?;
                self.goto(head);
            }
            k::E_WHILE => {
                let l = self.loop_cx(label, done, Some(head), None, depth, n);
                self.loops.push(l);
                self.enter(head);
                let body = self.b.new_block();
                self.push_scope();
                let mark = self.temps.len();
                // The condition's temporaries are dropped before the body (a plain condition) or at the end of each
                // iteration (`while let`: a `match` in the loop body), and when the loop ends (at `done`).
                let is_let = self.has_let(kids[0]);
                if is_let {
                    self.tail_level = Some(self.scopes.len().saturating_sub(2) as u32);
                }
                let r = if is_let {
                    self.cond_jump_let(kids[0], body, done, true)
                } else {
                    self.cond_jump_fall(kids[0], body, done, true)
                };
                self.tail_level = None;
                r?;
                let ents = self.temps[mark..].to_vec();
                self.b.place(body);
                if !is_let {
                    self.temps.truncate(mark);
                    self.drop_ents(&ents)?;
                }
                self.term_into(kids[1], None)?;
                if is_let {
                    // The bindings and scrutinee temporaries of each `let`, the last `let`'s first.
                    let s = self.scopes.last().unwrap().clone();
                    self.drop_ents(&by_seq(&s, &ents))?;
                    self.pop_scope_quiet();
                    self.temps.truncate(mark);
                } else {
                    self.pop_scope()?;
                    exit_ents = ents;
                }
                self.goto(head);
            }
            _ => return self.for_loop(n, label, &kids, done, head, dst, tl),
        }
        self.loops.pop();
        self.b.place(done);
        self.drop_ents(&exit_ents)?;
        Ok(self.finish_result(dst, &tl))
    }

    fn find_loop(&self, label: u32, want_label: bool) -> R<usize> {
        for i in (0..self.loops.len()).rev() {
            let l = &self.loops[i];
            if want_label {
                if l.label == label {
                    return Ok(i);
                }
            } else if l.cont.is_some() {
                return Ok(i);
            }
        }
        Err("break or continue outside of a loop".into())
    }

    pub fn break_expr(&mut self, n: u32) -> R<V> {
        let kids = self.kids(n);
        let labeled = self.fl(n) & k::F_LABEL != 0;
        let label = if labeled { self.tb.body.payload[kids[0] as usize] } else { NONE };
        let li = self.find_loop(label, labeled)?;
        let (depth, brk, marks) = (self.loops[li].depth, self.loops[li].brk, self.loops[li].marks);
        if self.fl(n) & k::F_HAS_VALUE != 0 {
            let v = *kids.last().unwrap();
            let res = self.loops[li].res;
            // A value being made at the result place (a block's tail made in place, `break 'a` out of it) is dropped
            // first: the value broken out with goes there after the drops.
            let vt = self.nty(v)?;
            let size = self.tl(vt)?.size;
            if let Some(d) = res
                && self.parts_in(d, size)
            {
                let (x, t) = self.expr_t(v)?;
                self.drop_exit(depth, marks)?;
                let tl = self.tl(t)?;
                self.store_v(d, x, &tl);
                self.goto(brk);
                return Ok(V::Zst);
            }
            self.expr_into(v, res)?;
        }
        self.drop_exit(depth, marks)?;
        self.goto(brk);
        Ok(V::Zst)
    }

    pub fn continue_expr(&mut self, n: u32) -> R<V> {
        let kids = self.kids(n);
        let labeled = self.fl(n) & k::F_LABEL != 0;
        let label = if labeled { self.tb.body.payload[kids[0] as usize] } else { NONE };
        let li = self.find_loop(label, labeled)?;
        let (depth, cont) = (self.loops[li].depth, self.loops[li].cont.ok_or("continue to a block")?);
        let marks = self.loops[li].marks;
        self.drop_exit(depth, marks)?;
        self.goto(cont);
        Ok(V::Zst)
    }

    pub fn return_expr(&mut self, n: u32) -> R<V> {
        if self.inline_depth > 0 {
            return self.inline_return_expr(n);
        }
        let v = if self.fl(n) & k::F_HAS_VALUE != 0 {
            let dst = match self.ret_place()? {
                Some(d) => {
                    let size = self.tl(self.ret_ty)?.size;
                    (!self.parts_in(d, size)).then_some(d)
                }
                None => None,
            };
            let (v, t) = self.expr_dest(self.kids(n)[0], dst)?;
            Some((v, t))
        } else {
            None
        };
        self.emit_return(v)?;
        Ok(V::Zst)
    }

    /// `become f(..)`: an explicit tail call (`emit_call`, `tail_call`). A callee that is no call the lowerer emits
    /// as one (an intrinsic, say) is called, then its result returned.
    pub fn become_expr(&mut self, n: u32) -> R<V> {
        let mut c = self.kids(n)[0];
        while self.nk(c) == k::E_PAREN {
            c = self.kids(c)[0];
        }
        if !matches!(self.nk(c), k::E_CALL | k::E_METHOD) {
            return Err("`become` of something other than a call".into());
        }
        self.become_call = Some(c);
        let r = self.expr_t(c);
        let pending = self.become_call.take().is_some();
        let (v, t) = r?;
        if pending {
            self.emit_return(Some((v, t)))?;
        }
        Ok(V::Zst)
    }

    /// Where the function's result goes when it is returned through memory (the sret pointer's place), for
    /// `expr_dest`.
    pub fn ret_place(&mut self) -> R<Option<Pl>> {
        let Some(s) = self.sret else { return Ok(None) };
        if self.in_coro() {
            return Ok(None);
        }
        let rt = self.ret_ty;
        let rtl = self.tl(rt)?;
        Ok((self.ret_abi_of(&rtl) == RetAbi::Ind).then(|| self.deref_slot(s)))
    }

    /// Stages the result, runs the drops of every open scope, and returns.
    pub fn emit_return(&mut self, v: Option<(V, u32)>) -> R<()> {
        // A coroutine's value completes it (`coro.rs`).
        if self.in_coro() {
            return self.coro_complete(v);
        }
        self.emit_ret_value(v, true)
    }

    /// Returns `v` (of the fn's return type), dropping every live entry first when `drop`.
    pub fn emit_ret_value(&mut self, v: Option<(V, u32)>, drop: bool) -> R<()> {
        if self.c_abi {
            return self.emit_ret_value_c(v, drop);
        }
        let rt = self.ret_ty;
        let rtl = self.tl(rt)?;
        let abi = self.ret_abi_of(&rtl);
        enum StagedRet {
            None,
            Scalar(u8, concorde_codegen::ir::Slot),
            Multi([concorde_codegen::ir::Slot; 8], usize),
        }
        let mut staged = StagedRet::None;
        // A value being made in the sret place when the function returns early (`return` inside the value returned:
        // `Ok(Foo { x: Bar(..), a: return Err(..) })`) is dropped before the result is stored there.
        let mut late = None;
        let need_stage = drop
            && !(self.temps.is_empty() && self.arg_ents.is_empty() && self.scopes.iter().all(|s| s.is_empty()));
        if let Some((v, _)) = v {
            match abi {
                RetAbi::Zst => {}
                RetAbi::W8 => {
                    if let Some(ty) = rtl.sc && matches!(ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR) {
                        // `OP_RETI` stencils cover `INT_TYS128` (not `TY_PTR`); `TY_I64` is identical 8-byte width.
                        let reti_ty = if ty == TY_PTR { TY_I64 } else { ty };
                        let s = match v {
                            V::Sc(s, vty) if vty == ty && !need_stage => s,
                            V::Sc(s, vty) if vty == ty => {
                                let tmp = self.tmp(ty);
                                self.b.copy(ty, tmp, s);
                                tmp
                            }
                            _ => {
                                let p = self.v_place(v, &rtl);
                                self.ld(p, ty)
                            }
                        };
                        staged = StagedRet::Scalar(reti_ty, s);
                    } else if !need_stage
                        && let V::Mem(p) = v
                        && p.meta.is_none()
                        && let crate::fx::Base::Fr(o) = p.b
                        && rtl.size == 8
                        && (o + p.off).is_multiple_of(8)
                        && o + p.off + 8 <= crate::place::reach(TY_I64)
                    {
                        staged = StagedRet::Scalar(TY_I64, o + p.off);
                    } else {
                        let w = self.word(v, rtl.size)?;
                        let s = match v {
                            V::Sc(s0, _) if need_stage && w == s0 => {
                                let tmp = self.tmp(TY_I64);
                                self.b.copy(TY_I64, tmp, w);
                                tmp
                            }
                            _ => w,
                        };
                        staged = StagedRet::Scalar(TY_I64, s);
                    }
                }
                RetAbi::W16 => {
                    if !need_stage
                        && let V::Mem(p) = v
                        && p.meta.is_none()
                        && let crate::fx::Base::Fr(o) = p.b
                        && rtl.size == 16
                        && (o + p.off).is_multiple_of(8)
                        && o + p.off + 16 <= crate::place::reach(TY_I64)
                    {
                        staged = StagedRet::Scalar(TY_I128, o + p.off);
                    } else {
                        let w = self.dword(v, rtl.size)?;
                        let s = match v {
                            V::Sc(s0, TY_I128) if need_stage && w == s0 => {
                                let tmp = self.tmp(TY_I128);
                                self.b.copy(TY_I64, tmp, w);
                                self.b.copy(TY_I64, tmp + 8, w + 8);
                                tmp
                            }
                            _ => w,
                        };
                        staged = StagedRet::Scalar(TY_I128, s);
                    }
                }
                RetAbi::W24 | RetAbi::W32 | RetAbi::W40 | RetAbi::W48 | RetAbi::W56 | RetAbi::W64 => {
                    let n = abi.words() as usize;
                    if !need_stage
                        && let V::Mem(p) = v
                        && p.meta.is_none()
                        && let crate::fx::Base::Fr(o) = p.b
                        && rtl.size == (n as u32) * 8
                        && (o + p.off).is_multiple_of(8)
                        && o + p.off + rtl.size <= crate::place::reach(TY_I64)
                    {
                        let slot = o + p.off;
                        let mut ws = [0 as concorde_codegen::ir::Slot; 8];
                        for (k, w) in ws[..n].iter_mut().enumerate() {
                            *w = slot + (k as u32) * 8;
                        }
                        staged = StagedRet::Multi(ws, n);
                    } else {
                        let ws = self.stage_ret_words(v, rtl.size, n)?;
                        staged = StagedRet::Multi(ws, n);
                    }
                }
                RetAbi::Ind => {
                    let sret = self.sret.ok_or("sret missing")?;
                    let dst = self.deref_slot(sret);
                    if drop && self.parts_in(dst, rtl.size) {
                        late = Some((dst, v));
                    } else {
                        self.store_v(dst, v, &rtl);
                    }
                    // System V AMD64 requires `sret` callees to return the hidden destination pointer in `rax`.
                    if self.cx.target.arch == concorde_load::Arch::X86_64 {
                        staged = StagedRet::Scalar(TY_I64, sret);
                    }
                }
            }
        }
        if drop {
            self.drop_live()?;
        }
        if let Some((dst, v)) = late {
            self.store_v(dst, v, &rtl);
        }
        match staged {
            StagedRet::Scalar(ty, s) => self.b.ret_val(ty, s),
            StagedRet::Multi(ws, n) => {
                for (k, &s) in ws[..n].iter().enumerate() {
                    self.b.op(OP_ARG, TY_I64, k as u16, 0, s, 0);
                }
                self.b.ret();
            }
            StagedRet::None => self.b.ret(),
        }
        self.b.block();
        Ok(())
    }
}

impl Fx<'_, '_, '_> {
    /// `e?`: `match Try::branch(e) { Continue(v) => v, Break(r) => return FromResidual::from_residual(r) }`.
    pub fn try_expr(&mut self, n: u32) -> R<V> {
        let (v, t) = self.expr_t(self.kids(n)[0])?;
        if let Some(out) = self.try_expr_direct_fast(v, t)? {
            return Ok(out);
        }
        let lang = self.cx.sess.lang.clone();
        let out_alias = self.cx.f.lookup("core::ops::try_trait::Try::Output");
        let res_alias = self.cx.f.lookup("core::ops::try_trait::Try::Residual");
        let (oa, ra) = (self.cx.tcx().alias(out_alias, &[t]), self.cx.tcx().alias(res_alias, &[t]));
        let (out_t, res_t) = (self.cx.norm(oa)?, self.cx.norm(ra)?);
        let cf = self.cx.f.lookup("core::ops::control_flow::ControlFlow");
        let cf_t = self.cx.tcx().adt(cf, &[res_t, out_t]);
        let branch = self.cx.trait_fn(lang.try_, "branch")?;
        let r = self.call_def(branch, vec![t], vec![(v, t)], cf_t)?;
        let ctl = self.tl(cf_t)?;
        let cp = self.v_place(r, &ctl);
        let vi = self.variant_index(cp, cf_t)?;
        let zero = self.konst(TY_I64, 0);
        let (cont, brk) = (self.b.new_block(), self.b.new_block());
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, vi, zero, cont);
        self.goto(brk);
        self.b.place(brk);
        let rp = self.field_pl(cp, cf_t, 1, 0)?;
        let rtl = self.tl(res_t)?;
        let rv = self.load_v(rp, &rtl);
        let from = self.cx.trait_fn(lang.from_residual, "from_residual")?;
        // Inside a `try` block the residual goes to the block's value, else to the function's.
        match self.loops.iter().rposition(|l| l.label == TRY_LABEL) {
            Some(li) => {
                let (node, res, depth, brk, marks) = (
                    self.loops[li].node,
                    self.loops[li].res,
                    self.loops[li].depth,
                    self.loops[li].brk,
                    self.loops[li].marks,
                );
                let bt = self.nty(node)?;
                let btl = self.tl(bt)?;
                self.sret_dst = res.filter(|&d| !self.parts_in(d, btl.size)).map(|d| (bt, d));
                let rr = self.call_def(from, vec![bt, res_t], vec![(rv, res_t)], bt);
                self.sret_dst = None;
                let rr = rr?;
                if let Some(d) = res {
                    self.store_v(d, rr, &btl);
                }
                self.drop_exit(depth, marks)?;
                self.goto(brk);
            }
            None if self.inline_depth > 0 => {
                let frame = self.inline_frames[self.inline_depth as usize - 1];
                let ret = frame.ret_ty;
                let rtl = self.tl(ret)?;
                self.sret_dst = frame.ret_dst.filter(|&d| !self.parts_in(d, rtl.size)).map(|d| (ret, d));
                let rr = self.call_def(from, vec![ret, res_t], vec![(rv, res_t)], ret);
                self.sret_dst = None;
                let rr = rr?;
                self.emit_inline_return_val(Some(rr))?;
            }
            None => {
                // Inside a coroutine body, `self.ret_ty` is the state wrapper (`Poll<Ret>` / `CoroutineState<Y, Ret>`),
                // while `emit_return` (`coro_complete`) takes the coroutine's logical output `c.value_ty` (`Ret`).
                let ret = if self.in_coro() { self.coro.as_ref().unwrap().value_ty } else { self.ret_ty };
                let ret_sz = self.tl(ret)?.size;
                self.sret_dst = self.ret_place()?.filter(|&d| !self.parts_in(d, ret_sz)).map(|d| (ret, d));
                let rr = self.call_def(from, vec![ret, res_t], vec![(rv, res_t)], ret);
                self.sret_dst = None;
                let rr = rr?;
                self.emit_return(Some((rr, ret)))?;
            }
        }
        self.b.place(cont);
        let op = self.field_pl(cp, cf_t, 0, 0)?;
        let otl = self.tl(out_t)?;
        Ok(self.load_v(op, &otl))
    }

    /// Zero-`bl` direct lowering for `Option<T>? -> Option<U>` and same-error `Result<T, E>? -> Result<U, E>`.
    fn try_expr_direct_fast(&mut self, v: V, t: u32) -> R<Option<V>> {
        if self.in_coro()
            || self.cx.ceval.mode
            || self.cx.opt_policy().inline_max_depth == 0
            || self.loops.iter().any(|l| l.label == TRY_LABEL)
        {
            return Ok(None);
        }
        let ret_t = if self.inline_depth > 0 {
            self.inline_frames[self.inline_depth as usize - 1].ret_ty
        } else {
            self.ret_ty
        };
        if self.cx.tkind(t) != tk::ADT || self.cx.tkind(ret_t) != tk::ADT {
            return Ok(None);
        }
        let (te, re) = (self.cx.ent(t), self.cx.ent(ret_t));
        if te[1] != re[1] {
            return Ok(None);
        }
        let (ok_var, err_var, ok_t, err_t, is_cf) = match self.cx.path_str(te[1]) {
            "core::option::Option" => {
                let l = self.cx.list(te[2]);
                if l.len() != 1 {
                    return Ok(None);
                }
                (1usize, 0usize, l[0], None, false)
            }
            "core::result::Result" => {
                let (l, rl) = (self.cx.list(te[2]), self.cx.list(re[2]));
                if l.len() != 2 || rl.len() != 2 || l[1] != rl[1] {
                    return Ok(None);
                }
                (0usize, 1usize, l[0], Some(l[1]), false)
            }
            "core::ops::control_flow::ControlFlow" => {
                let (l, rl) = (self.cx.list(te[2]), self.cx.list(re[2]));
                if l.len() != 2 || rl.len() != 2 || l[0] != rl[0] {
                    return Ok(None);
                }
                // `ControlFlow<B, C>`: variant 0 = `Continue(C)`, variant 1 = `Break(B)`.
                (0usize, 1usize, l[1], Some(l[0]), true)
            }
            _ => return Ok(None),
        };
        let (tl, ret_tl, otl) = (self.tl(t)?, self.tl(ret_t)?, self.tl(ok_t)?);
        let etl = match err_t {
            Some(et) => Some(self.tl(et)?),
            None => None,
        };
        if tl.l.uninhabited
            || ret_tl.l.uninhabited
            || otl.l.uninhabited
            || etl.as_ref().is_some_and(|e| e.l.uninhabited)
            || !matches!(&tl.l.variants, Variants::Multiple { .. })
            || !matches!(&ret_tl.l.variants, Variants::Multiple { .. })
        {
            return Ok(None);
        }
        // Wave 119 fast path: zero-spill `ControlFlow<B, ()>?` (`ContinueNiche` / `UnitBool`) — `rustc`'s `TypeVisitor`
        // hot path! Zero `v_place`, zero tag-store/load, and direct scalar `Break` pass-through!
        if is_cf && otl.l.size == 0 {
            use crate::item::fast::{ControlFlowScalar, control_flow_scalar};
            match control_flow_scalar(&tl) {
                Some(ControlFlowScalar::ContinueNiche { ty: vty, cont_val })
                    if ret_t == t
                        || matches!(
                            control_flow_scalar(&ret_tl),
                            Some(ControlFlowScalar::ContinueNiche { ty: rty, cont_val: rcv })
                                if rcv == cont_val
                                    && ret_tl.size == tl.size
                                    && (rty == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(rty, TY_PTR | TY_I64)))
                        ) =>
                {
                    let rty = ret_tl.sc.unwrap_or(vty);
                    let s = self.sc(v, vty)?;
                    let cont = self.b.new_block();
                    self.jmp_eq_imm(vty, s, cont_val, cont);
                    let rr = V::Sc(s, rty);
                    if self.inline_depth > 0 {
                        self.emit_inline_return_val(Some(rr))?;
                    } else {
                        self.emit_return(Some((rr, ret_t)))?;
                    }
                    self.b.place(cont);
                    return Ok(Some(V::Zst));
                }
                Some(ControlFlowScalar::UnitBool) => {
                    let s = self.sc(v, TY_I8)?;
                    let cont = self.b.new_block();
                    self.jmp_eq_imm(TY_I8, s, 0, cont);
                    let rr = match control_flow_scalar(&ret_tl) {
                        Some(ControlFlowScalar::UnitBool) => V::Sc(self.konst(TY_I8, 1), TY_I8),
                        Some(ControlFlowScalar::BreakNiche { ty: rty, brk_val }) => {
                            V::Sc(self.konst(rty, brk_val), rty)
                        }
                        _ => {
                            let rp = self.obj(ret_tl.size, ret_tl.align);
                            self.set_variant(rp, ret_t, err_var)?;
                            self.load_v(rp, &ret_tl)
                        }
                    };
                    if self.inline_depth > 0 {
                        self.emit_inline_return_val(Some(rr))?;
                    } else {
                        self.emit_return(Some((rr, ret_t)))?;
                    }
                    self.b.place(cont);
                    return Ok(Some(V::Zst));
                }
                _ => {}
            }
        }
        // Wave 117/118 fast path: for scalar niche-encoded `Option<T>? -> Option<U>` AND `Result<T, ZstErr>? -> Result<U, ZstErr>`
        // (`Option<&T>`, `Result<Ty<'tcx>, ErrorGuaranteed>`, `Result<&T, ()>`, `Option<NonZero>`, `Option<bool>`, etc.),
        // test the scalar directly with ZERO `v_place` stack allocation, ZERO tag-store/tag-load round-trip, and ZERO
        // `None`/`Err` stack materialization!
        let err_is_zst = etl.as_ref().is_none_or(|e| e.size == 0);
        if err_is_zst
            && let Some((vty, niche_start)) = crate::item::fast::niche_untagged_scalar(&tl, ok_var, err_var)
            && otl.size == tl.size
            && let Some(oty) = otl.sc
            && (oty == vty || (matches!(vty, TY_PTR | TY_I64) && matches!(oty, TY_PTR | TY_I64)))
        {
            let s = self.sc(v, vty)?;
            let cont = self.b.new_block();
            self.jmp_ne_imm(vty, s, niche_start, cont);
            let rr = if ret_tl.l.size == 0 {
                V::Zst
            } else if let Some((rty, ret_ns)) = crate::item::fast::niche_untagged_scalar(&ret_tl, ok_var, err_var) {
                V::Sc(self.konst(rty, ret_ns), rty)
            } else {
                let direct_dst = if ret_tl.sc.is_none() {
                    let cand = if self.inline_depth > 0 {
                        self.inline_frames[self.inline_depth as usize - 1].ret_dst
                    } else {
                        self.ret_place()?
                    };
                    cand.filter(|&d| !self.parts_in(d, ret_tl.size))
                } else {
                    None
                };
                let rp = direct_dst.unwrap_or_else(|| self.obj(ret_tl.size, ret_tl.align));
                self.set_variant(rp, ret_t, err_var)?;
                self.load_v(rp, &ret_tl)
            };
            if self.inline_depth > 0 {
                self.emit_inline_return_val(Some(rr))?;
            } else {
                self.emit_return(Some((rr, ret_t)))?;
            }
            self.b.place(cont);
            return Ok(Some(V::Sc(s, oty)));
        }

        let cp = self.v_place(v, &tl);
        let vi = self.variant_index(cp, t)?;
        let ok_tag = self.konst(TY_I64, ok_var as u64);
        let cont = self.b.new_block();
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, vi, ok_tag, cont);
        let rr = if ret_tl.l.size == 0 {
            V::Zst
        } else if err_is_zst
            && let Some((rty, ret_ns)) = crate::item::fast::niche_untagged_scalar(&ret_tl, ok_var, err_var)
        {
            V::Sc(self.konst(rty, ret_ns), rty)
        } else {
            let direct_dst = if ret_tl.sc.is_none() {
                let cand = if self.inline_depth > 0 {
                    self.inline_frames[self.inline_depth as usize - 1].ret_dst
                } else {
                    self.ret_place()?
                };
                cand.filter(|&d| !self.parts_in(d, ret_tl.size) && !crate::expr::same_pl(cp, d))
            } else {
                None
            };
            let rp = direct_dst.unwrap_or_else(|| self.obj(ret_tl.size, ret_tl.align));
            if let Some(etl) = etl && etl.size > 0 {
                let src_err = self.field_pl(cp, t, err_var, 0)?;
                let dst_err = self.field_pl_raw(rp, ret_t, err_var, 0)?;
                self.copy(dst_err, src_err, etl.size);
            }
            self.set_variant(rp, ret_t, err_var)?;
            self.load_v(rp, &ret_tl)
        };
        if self.inline_depth > 0 {
            self.emit_inline_return_val(Some(rr))?;
        } else {
            self.emit_return(Some((rr, ret_t)))?;
        }
        self.b.place(cont);
        let op = self.field_pl(cp, t, ok_var, 0)?;
        Ok(Some(self.load_v(op, &otl)))
    }
}

/// Returns whether `stmts` (from the candidate NRVO `let` through the tail `STMT_EXPR`) has no early return, `?`,
/// `become`, labeled `break`/`continue`, or outer-loop `break`/`continue` that could overwrite or bypass `dst`.
/// Inner loops (`for`/`while`/`loop`) may use unlabeled `break`/`continue` freely.
fn nrvo_stmts_safe(body: &concorde_check::ast::Body, stmts: &[u32]) -> bool {
    let mut stack = [(0u32, 0u16); 512];
    let mut top = 0usize;
    for &s in stmts {
        if top >= stack.len() {
            return false;
        }
        stack[top] = (s, 0);
        top += 1;
    }
    while top > 0 {
        top -= 1;
        let (n, loop_depth) = stack[top];
        let kd = body.kind[n as usize];
        let fl = body.flags[n as usize];
        match kd {
            k::E_RETURN | k::E_TRY | k::E_BECOME => return false,
            k::E_BREAK | k::E_CONTINUE if (fl & k::F_LABEL) != 0 || loop_depth == 0 => return false,
            k::E_LOOP => {
                let nd = loop_depth.saturating_add(1);
                for c in body.children(n) {
                    if body.kind[c as usize] == k::ATTR {
                        continue;
                    }
                    if top >= stack.len() {
                        return false;
                    }
                    stack[top] = (c, nd);
                    top += 1;
                }
            }
            k::E_WHILE | k::E_FOR => {
                let kids = body.kid_list(n);
                let last = kids.len().saturating_sub(1);
                for (idx, &c) in kids.iter().enumerate() {
                    if top >= stack.len() {
                        return false;
                    }
                    let nd = if idx == last { loop_depth.saturating_add(1) } else { loop_depth };
                    stack[top] = (c, nd);
                    top += 1;
                }
            }
            _ => {
                for c in body.children(n) {
                    if body.kind[c as usize] == k::ATTR {
                        continue;
                    }
                    if top >= stack.len() {
                        return false;
                    }
                    stack[top] = (c, loop_depth);
                    top += 1;
                }
            }
        }
    }
    true
}

/// Whether subtree `root` contains a `const { ... }` block (which Rust still requires to be evaluated for
/// post-monomorphization errors even inside a dead branch).
#[inline]
fn has_const_block(body: &concorde_check::ast::Body, root: u32) -> bool {
    let end = body.end(root) as usize;
    (root as usize..end).any(|i| body.kind[i] == k::E_BLOCK && body.flags[i] & k::F_CONST != 0)
}

/// The entries of `a` and `b` in creation order (`drop_ents` drops them newest first).
fn by_seq(a: &[crate::fx::DropEnt], b: &[crate::fx::DropEnt]) -> Vec<crate::fx::DropEnt> {
    let mut v: Vec<_> = a.iter().chain(b).copied().collect();
    v.sort_by_key(|e| e.seq);
    v
}

#[cfg(test)]
mod tests {
    use super::nrvo_stmts_safe;
    use concorde_check::ast::{Body, k};

    fn mk_body(nodes: &[(u16, u32, u32)]) -> Body {
        let mut b = Body::default();
        for &(kind, flags, size) in nodes {
            b.kind.push(kind);
            b.flags.push(flags);
            b.size.push(size);
        }
        b
    }

    #[test]
    fn nrvo_stmts_safe_accepts_inner_loop_breaks_and_rejects_exits() {
        // 1. Straight-line `let` + `stmt` + tail `expr` -> safe.
        let b = mk_body(&[(k::STMT_LET, 0, 1), (k::STMT_SEMI, 0, 1), (k::STMT_EXPR, 0, 1)]);
        assert!(nrvo_stmts_safe(&b, &[0, 1, 2]));

        // 2. Inner `for` / `while` / `loop` body with unlabeled `break` and `continue` -> safe.
        // E_FOR [pat(1), iter(2), E_BLOCK(3) [E_CONTINUE(4), E_BREAK(5)]]
        let b_for = mk_body(&[
            (k::E_FOR, 0, 6),
            (k::PAT_IDENT, 0, 1),
            (k::E_PATH, 0, 1),
            (k::E_BLOCK, 0, 3),
            (k::E_CONTINUE, 0, 1),
            (k::E_BREAK, 0, 1),
        ]);
        assert!(nrvo_stmts_safe(&b_for, &[0]));

        // E_LOOP [E_BLOCK [E_BREAK]] -> safe.
        let b_loop = mk_body(&[(k::E_LOOP, 0, 3), (k::E_BLOCK, 0, 2), (k::E_BREAK, 0, 1)]);
        assert!(nrvo_stmts_safe(&b_loop, &[0]));

        // 3. Rejects early `return`, `?`, `become`.
        assert!(!nrvo_stmts_safe(&mk_body(&[(k::STMT_SEMI, 0, 2), (k::E_RETURN, 0, 1)]), &[0]));
        assert!(!nrvo_stmts_safe(&mk_body(&[(k::STMT_SEMI, 0, 2), (k::E_TRY, 0, 1)]), &[0]));
        assert!(!nrvo_stmts_safe(&mk_body(&[(k::STMT_SEMI, 0, 2), (k::E_BECOME, 0, 1)]), &[0]));

        // 4. Rejects outer `break` / `continue` at `loop_depth == 0`.
        assert!(!nrvo_stmts_safe(&mk_body(&[(k::STMT_SEMI, 0, 2), (k::E_BREAK, 0, 1)]), &[0]));
        assert!(!nrvo_stmts_safe(&mk_body(&[(k::STMT_SEMI, 0, 2), (k::E_CONTINUE, 0, 1)]), &[0]));

        // 5. Rejects labeled `break 'lbl` even inside an inner loop.
        let b_lbl = mk_body(&[(k::E_LOOP, 0, 3), (k::E_BLOCK, 0, 2), (k::E_BREAK, k::F_LABEL, 1)]);
        assert!(!nrvo_stmts_safe(&b_lbl, &[0]));

        // 6. Rejects `break` inside `while` condition (targets enclosing loop, NOT the `while` itself!).
        let b_wcond = mk_body(&[(k::E_WHILE, 0, 3), (k::E_BREAK, 0, 1), (k::E_BLOCK, 0, 1)]);
        assert!(!nrvo_stmts_safe(&b_wcond, &[0]));
    }
}
