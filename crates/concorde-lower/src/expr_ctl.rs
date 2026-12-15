//! Control flow: blocks, `if`, loops, `match`, `return`, `break`, `continue`, conditions with `let`.

use crate::R;
use crate::abi::Abi;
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
        // `const { .. }` runs at compile time; one of a zero-sized type (`const { assert!(..) }`) leaves nothing to
        // do at run time. Others are their value, evaluated at compile time (`ceval.rs`: a const heap allocation of
        // `ThinBox::new_unsize_zst`'s), else where they stand.
        if self.fl(n) & k::F_CONST != 0 {
            if self.tl(t)?.size == 0 {
                return Ok(V::Zst);
            }
            if let Some(v) = self.const_block_evaluated(n, t)? {
                return Ok(v);
            }
        }
        if !self.cx.prov.ex.inline_asms.is_empty() && self.fl(n) & k::F_BLOCK_LABEL == 0 {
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
        let end = self.b.new_block();
        if labeled {
            let label = self.tb.body.payload[kids[0] as usize];
            let l = self.loop_cx(label, end, None, dst, self.scopes.len(), n);
            self.loops.push(l);
        }
        self.push_scope();
        // (What `super let`s hold for the statement around the block comes after this, `stmt`.)
        let held_mark = self.temps.len();
        let stmts: Vec<u32> = kids.iter().copied().filter(|&c| self.nk(c) != k::LIFETIME).collect();
        // Edition 2024 drops the tail's temporaries before the block's locals; older editions after them (they belong
        // to the enclosing statement or terminating scope).
        let mut tail = None;
        // A `let` initializer's extension reaches through the tail, not into the statements (but `super let`s).
        let ext = std::mem::replace(&mut self.extending, false);
        let saved_super = std::mem::replace(&mut self.super_ext, ext);
        for (i, &c) in stmts.iter().enumerate() {
            if i + 1 == stmts.len() && self.nk(c) == k::STMT_EXPR {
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
        if labeled {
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

    /// `try { stmts; value }`: `<R as Try>::from_output(value)` (a block without a tail: of `()`). A `?` inside
    /// breaks out of it with `<R as FromResidual<_>>::from_residual(residual)` (`try_expr`; the block is on `loops`
    /// with the label `TRY_LABEL`).
    fn try_block_expr(&mut self, n: u32) -> R<V> {
        let r = self.nty(n)?;
        let (dst, rtl) = self.result_dst(r)?;
        let end = self.b.new_block();
        let l = self.loop_cx(TRY_LABEL, end, None, dst, self.scopes.len(), n);
        self.loops.push(l);
        let kids = self.kids(n);
        self.push_scope();
        let stmts: Vec<u32> = kids.iter().copied().filter(|&c| self.nk(c) != k::LIFETIME).collect();
        let tail = stmts.last().copied().filter(|&c| self.nk(c) == k::STMT_EXPR);
        for &c in &stmts {
            if Some(c) != tail {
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
        let v = self.call_def(from, vec![r], vec![val], r)?;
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
        match self.nk(c) {
            k::E_PAREN => self.cond_jump(self.kids(c)[0], t, f),
            k::E_BINARY if matches!(self.fl(c) & k::F_OP_MASK, k::B_AND | k::B_OR) => {
                let kids = self.kids(c);
                let m = self.b.new_block();
                if self.fl(c) & k::F_OP_MASK == k::B_AND {
                    self.cond_jump(kids[0], m, f)?;
                } else {
                    self.cond_jump(kids[0], t, m)?;
                }
                self.b.place(m);
                self.cond_jump(kids[1], t, f)
            }
            k::E_UNARY
                if self.fl(c) & 3 == k::U_NOT && {
                    let t = self.nty(c)?;
                    self.cx.tkind(t) == tk::BOOL
                } =>
            {
                self.cond_jump(self.kids(c)[0], f, t)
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
                self.goto(t);
                Ok(())
            }
            // A condition that binds nothing is a terminating scope (the whole condition, or an operand of `&&` / `||`):
            // its temporaries are dropped before it branches.
            _ => {
                let mark = self.temps.len();
                let (v, _) = self.expr_t(c)?;
                let s = self.sc(v, TY_I8)?;
                self.flush_temps(mark)?;
                self.branch(s, t, f);
                Ok(())
            }
        }
    }

    /// Evaluates a side-effect-free compile-time boolean condition (e.g. `T::IS_ZST`, `!T::IS_ZST`, or a bool
    /// `ASSOC_CONST`/`CONST`) so `if_expr` can elide dead monomorphization branches (`slice::Iter::next`, `Vec`,
    /// `BTreeMap`, `hashbrown`).
    fn try_const_bool(&mut self, n: u32) -> Option<bool> {
        if self.tb.adj.get(&n).is_some_and(|a| !a.is_empty()) {
            return None;
        }
        match self.nk(n) {
            k::E_LIT if self.tb.body.lit[n as usize] == concorde_check::ast::lit::BOOL => {
                Some(self.tb.body.litval[n as usize] != 0)
            }
            k::E_PAREN => self.try_const_bool(self.kids(n)[0]),
            k::E_UNARY
                if self.fl(n) & 3 == k::U_NOT && self.nty(n).ok() == Some(concorde_ty::consts::ty::BOOL) =>
            {
                Some(!self.try_const_bool(self.kids(n)[0])?)
            }
            k::E_PATH if self.nty(n).ok() == Some(concorde_ty::consts::ty::BOOL) => {
                use concorde_resolve::consts::dk;
                let (d, a) = self.tb.callee.get(&n).cloned()?;
                if !matches!(self.cx.w.kind(d), dk::CONST | dk::ASSOC_CONST) {
                    return None;
                }
                if self.cx.in_core_or_alloc(d) && self.cx.name_str(d) == "IS_ZST" && a.len() == 1 {
                    let ty = self.mono(a[0]).ok()?;
                    return Some(self.tl(ty).ok()?.size == 0);
                }
                let args = a.iter().map(|&x| self.mono(x)).collect::<R<Vec<_>>>().ok()?;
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
        if npairs == 1
            && !self.in_coro()
            && !self.cx.ceval.mode
            && !self.has_let(kids[0])
            && let Some(val) = self.try_const_bool(kids[0])
        {
            let dead = if val { has_else.then(|| kids[2]) } else { Some(kids[1]) };
            let dead_has_const = dead.is_some_and(|root| {
                let body = &self.tb.body;
                let end = body.end(root) as usize;
                (root as usize..end).any(|i| body.kind[i] == k::E_BLOCK && body.flags[i] & k::F_CONST != 0)
            });
            if !dead_has_const {
                if val {
                    self.term_into(kids[1], dst)?;
                    return Ok(self.finish_result(dst, &tl));
                } else if has_else {
                    self.term_into(kids[2], dst)?;
                    return Ok(self.finish_result(dst, &tl));
                } else {
                    return Ok(V::Zst);
                }
            }
        }
        let end = self.b.new_block();
        for i in 0..npairs {
            let (cond, blk) = (kids[2 * i], kids[2 * i + 1]);
            let (then, next) = (self.b.new_block(), self.b.new_block());
            self.push_scope();
            let mark = self.temps.len();
            // A plain condition is a terminating scope: its temporaries are dropped before either branch. An `if let`'s
            // live on past the bindings: to the end of the then-block or before the `else` in 2024, to the end of the
            // whole `if`/`else` (the enclosing statement's) before 2024.
            let is_let = self.has_let(cond);
            if is_let {
                self.tail_level = Some(self.scopes.len().saturating_sub(2) as u32);
            }
            // The condition is not an extending context; the branches are.
            let ext = std::mem::replace(&mut self.extending, false);
            let r = self.cond_jump(cond, then, next);
            self.extending = ext;
            self.tail_level = None;
            r?;
            let ents = self.temps[mark..].to_vec();
            // What the lets of a chain bound before a later condition failed is dropped on the way to `else`.
            let binds = self.scopes.last().unwrap().clone();
            self.b.place(then);
            if !is_let {
                self.temps.truncate(mark);
                self.drop_ents(&ents)?;
            }
            self.term_into(blk, dst)?;
            let late = is_let && self.node_edition(n) < 2024;
            if is_let && !late {
                // 2024: each `let` of a chain is a scope of its own: its bindings, then its scrutinee's temporaries,
                // the last `let`'s first (creation order, newest first).
                let s = self.scopes.last().unwrap().clone();
                self.drop_ents(&by_seq(&s, &ents))?;
                self.pop_scope_quiet();
            } else {
                self.pop_scope()?;
            }
            self.goto(end);
            self.b.place(next);
            if late {
                self.drop_ents(&binds)?;
            } else {
                self.temps.truncate(mark);
                self.drop_ents(&by_seq(&binds, &ents))?;
            }
        }
        if has_else {
            self.term_into(*kids.last().unwrap(), dst)?;
        } else if let Some(d) = dst {
            // `if` without `else` has type `()`: nothing to store.
            let _ = d;
        }
        self.enter(end);
        Ok(self.finish_result(dst, &tl))
    }

    pub fn loop_expr(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        let (dst, tl) = self.result_dst_at(n, t)?;
        let kids = self.kids(n);
        let label = if self.fl(n) & k::F_LABEL != 0 { self.tb.body.payload[kids[0] as usize] } else { NONE };
        let kids: Vec<u32> = kids.into_iter().filter(|&c| self.nk(c) != k::LIFETIME).collect();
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
                // A let chain's failure first drops what its earlier lets bound.
                let fail = if is_let { self.b.new_block() } else { done };
                let r = self.cond_jump(kids[0], body, fail);
                self.tail_level = None;
                r?;
                let ents = self.temps[mark..].to_vec();
                let binds = self.scopes.last().unwrap().clone();
                if is_let {
                    self.b.place(fail);
                    self.drop_ents(&by_seq(&binds, &ents))?;
                    self.goto(done);
                }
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
                }
                self.goto(head);
                exit_ents = ents;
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
        Ok((Abi::of(&rtl) == Abi::Ind).then(|| self.deref_slot(s)))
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
        let rt = self.ret_ty;
        let rtl = self.tl(rt)?;
        let abi = Abi::of(&rtl);
        let mut staged: Option<(u8, concorde_codegen::ir::Slot)> = None;
        // A value being made in the sret place when the function returns early (`return` inside the value returned:
        // `Ok(Foo { x: Bar(..), a: return Err(..) })`) is dropped before the result is stored there.
        let mut late = None;
        if let Some((v, _)) = v {
            match abi {
                Abi::Zst => {}
                Abi::W8 => {
                    let need_stage = drop
                        && !(self.temps.is_empty()
                            && self.arg_ents.is_empty()
                            && self.scopes.iter().all(|s| s.is_empty()));
                    if let Some(ty) = rtl.sc
                        && matches!(ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
                    {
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
                        staged = Some((reti_ty, s));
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
                        staged = Some((TY_I64, s));
                    }
                }
                Abi::W16 => {
                    let need_stage = drop
                        && !(self.temps.is_empty()
                            && self.arg_ents.is_empty()
                            && self.scopes.iter().all(|s| s.is_empty()));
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
                    staged = Some((TY_I128, s));
                }
                Abi::Ind => {
                    let sret = self.sret.ok_or("sret missing")?;
                    let dst = self.deref_slot(sret);
                    if drop && self.parts_in(dst, rtl.size) {
                        late = Some((dst, v));
                    } else {
                        self.store_v(dst, v, &rtl);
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
            Some((ty, s)) => self.b.ret_val(ty, s),
            None => self.b.ret(),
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
                let rr = self.call_def(from, vec![bt, res_t], vec![(rv, res_t)], bt)?;
                if let Some(d) = res {
                    let btl = self.tl(bt)?;
                    self.store_v(d, rr, &btl);
                }
                self.drop_exit(depth, marks)?;
                self.goto(brk);
            }
            None if self.inline_depth > 0 => {
                let ret = self.inline_frames[self.inline_depth as usize - 1].ret_ty;
                let rr = self.call_def(from, vec![ret, res_t], vec![(rv, res_t)], ret)?;
                self.emit_inline_return_val(Some(rr))?;
            }
            None => {
                // Inside a coroutine body, `self.ret_ty` is the state wrapper (`Poll<Ret>` / `CoroutineState<Y, Ret>`),
                // while `emit_return` (`coro_complete`) takes the coroutine's logical output `c.value_ty` (`Ret`).
                let ret = if self.in_coro() { self.coro.as_ref().unwrap().value_ty } else { self.ret_ty };
                let rr = self.call_def(from, vec![ret, res_t], vec![(rv, res_t)], ret)?;
                self.emit_return(Some((rr, ret)))?;
            }
        }
        self.b.place(cont);
        let op = self.field_pl(cp, cf_t, 0, 0)?;
        let otl = self.tl(out_t)?;
        Ok(self.load_v(op, &otl))
    }

    /// Zero-`bl` direct lowering for `Option<T>? -> Option<U>` and same-error `Result<T, E>? -> Result<U, E>`,
    /// bypassing `Try::branch`, `FromResidual::from_residual`, `ControlFlow` temporaries, and `Try::Output`/`Residual`
    /// normalization while preserving exact drop order and `m9` backtrace semantics.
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
        let def = self.cx.ent(t)[1];
        if def != self.cx.ent(ret_t)[1] {
            return Ok(None);
        }
        let path = self.cx.path_str(def);
        if path == "core::option::Option" {
            let lid = self.cx.ent(t)[2];
            let ok_t = {
                let l = self.cx.list(lid);
                if l.len() == 1 { l[0] } else { 0 }
            };
            if ok_t == 0 {
                return Ok(None);
            }
            let tl = self.tl(t)?;
            let ret_tl = self.tl(ret_t)?;
            let otl = self.tl(ok_t)?;
            if tl.l.uninhabited
                || ret_tl.l.uninhabited
                || otl.l.uninhabited
                || !matches!(&tl.l.variants, Variants::Multiple { .. })
                || !matches!(&ret_tl.l.variants, Variants::Multiple { .. })
            {
                return Ok(None);
            }
            let cp = self.v_place(v, &tl);
            let vi = self.variant_index(cp, t)?;
            let one = self.konst(TY_I64, 1);
            let (cont, brk) = (self.b.new_block(), self.b.new_block());
            self.b.jmp_cmp(OP_JMP_EQ, TY_I64, vi, one, cont);
            self.goto(brk);
            self.b.place(brk);
            let rr = if ret_tl.l.size == 0 {
                V::Zst
            } else {
                let rp = self.obj(ret_tl.size, ret_tl.align);
                self.set_variant(rp, ret_t, 0)?;
                self.load_v(rp, &ret_tl)
            };
            if self.inline_depth > 0 {
                self.emit_inline_return_val(Some(rr))?;
            } else {
                self.emit_return(Some((rr, ret_t)))?;
            }
            self.b.place(cont);
            let op = self.field_pl(cp, t, 1, 0)?;
            return Ok(Some(self.load_v(op, &otl)));
        }
        if path == "core::result::Result" {
            let lid = self.cx.ent(t)[2];
            let (ok_t, err_t) = {
                let l = self.cx.list(lid);
                if l.len() == 2 { (l[0], l[1]) } else { (0, 0) }
            };
            let ret_lid = self.cx.ent(ret_t)[2];
            let ret_err_t = {
                let l = self.cx.list(ret_lid);
                if l.len() == 2 { l[1] } else { 0 }
            };
            if ok_t == 0 || err_t == 0 || err_t != ret_err_t {
                return Ok(None);
            }
            let tl = self.tl(t)?;
            let ret_tl = self.tl(ret_t)?;
            let otl = self.tl(ok_t)?;
            let etl = self.tl(err_t)?;
            if tl.l.uninhabited
                || ret_tl.l.uninhabited
                || otl.l.uninhabited
                || etl.l.uninhabited
                || !matches!(&tl.l.variants, Variants::Multiple { .. })
                || !matches!(&ret_tl.l.variants, Variants::Multiple { .. })
            {
                return Ok(None);
            }
            let cp = self.v_place(v, &tl);
            let vi = self.variant_index(cp, t)?;
            let zero = self.konst(TY_I64, 0);
            let (cont, brk) = (self.b.new_block(), self.b.new_block());
            self.b.jmp_cmp(OP_JMP_EQ, TY_I64, vi, zero, cont);
            self.goto(brk);
            self.b.place(brk);
            let rr = if ret_tl.l.size == 0 {
                V::Zst
            } else {
                let rp = self.obj(ret_tl.size, ret_tl.align);
                if etl.size > 0 {
                    let src_err = self.field_pl(cp, t, 1, 0)?;
                    let dst_err = self.field_pl(rp, ret_t, 1, 0)?;
                    self.copy(dst_err, src_err, etl.size);
                }
                self.set_variant(rp, ret_t, 1)?;
                self.load_v(rp, &ret_tl)
            };
            if self.inline_depth > 0 {
                self.emit_inline_return_val(Some(rr))?;
            } else {
                self.emit_return(Some((rr, ret_t)))?;
            }
            self.b.place(cont);
            let op = self.field_pl(cp, t, 0, 0)?;
            return Ok(Some(self.load_v(op, &otl)));
        }
        Ok(None)
    }
}

/// The entries of `a` and `b` in creation order (`drop_ents` drops them newest first).
fn by_seq(a: &[crate::fx::DropEnt], b: &[crate::fx::DropEnt]) -> Vec<crate::fx::DropEnt> {
    let mut v: Vec<_> = a.iter().chain(b).copied().collect();
    v.sort_by_key(|e| e.seq);
    v
}
