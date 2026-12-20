//! Control flow: blocks and statements, `if` and `let` chains, `match`, loops, `break` / `continue` / `return`.

use crate::build::{B, Exit, Gave, Op, SmallU32};
use crate::ir::*;
use concorde_check::ast::k;

/// The scope depth of the body's outermost scope (its parameters): a `return` kills every scope above it.
const FN_SCOPES: usize = 1;

impl B<'_, '_> {
    fn label_of(&self, n: u32) -> u32 {
        match self.kids_all(n).into_iter().find(|&c| self.kind(c) == k::LIFETIME) {
            Some(l) => self.tb.body.payload[l as usize],
            None => NONE,
        }
    }

    /// Children including `LIFETIME` labels (not attributes).
    fn kids_all(&self, n: u32) -> concorde_check::ast::Kids {
        self.tb.body.kid_list(n)
    }

    /// Assigns value `v` to the merge value `r` of a construct (a branch's result): `v` is used, `r` written.
    pub(crate) fn merge_into(&mut self, v: u32, r: u32, node: u32) {
        self.def_val(r, node);
        self.use_val(v, node);
        self.flow_same(v, r);
    }

    /// Splits into `(then, else)` blocks, enters `then`, and returns `else`.
    fn branch(&mut self) -> u32 {
        let (then_b, else_b) = (self.new_block(), self.new_block());
        self.goto(then_b);
        self.goto(else_b);
        self.enter(then_b);
        else_b
    }

    /// Connects reachable block `from` to `to` without changing `(self.cur, self.reachable)`.
    fn goto_from(&mut self, from: u32, to: u32) {
        let (cur, reach) = (self.cur, self.reachable);
        self.cur = from;
        self.reachable = true;
        self.goto(to);
        (self.cur, self.reachable) = (cur, reach);
    }

    fn stmt_effect(&mut self, e: u32, s: u32) -> Result<(), Gave> {
        self.push_stmt_temps();
        let r = self.effect(e);
        self.pop_stmt_temps(s);
        r
    }

    pub fn block_expr(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let fl = self.fl(n);
        if fl & (k::F_ASYNC | k::F_GEN) != 0 {
            return self.closure(n, ty);
        }
        self.block_body(n, ty)
    }

    /// Evaluates block `n`'s statements and tail expression directly (bypassing the `F_ASYNC`/`F_GEN` closure hook).
    pub(crate) fn block_body(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let fl = self.fl(n);
        if fl & k::F_CONST != 0 {
            return Ok(Op::val(NONE, ty));
        }
        let labeled = fl & k::F_BLOCK_LABEL != 0;
        let (r, brk) = if labeled { (self.val_for(ty), self.new_block()) } else { (NONE, NONE) };
        if labeled {
            let label = self.label_of(n);
            self.k.exits.push(Exit { label, brk, cont: NONE, val: r, scope_depth: self.depth() });
        }
        self.push_scope();
        let mut stmts = SmallU32::default();
        for c in self.kids_all(n) {
            if !matches!(self.kind(c), k::LIFETIME | k::ATTR) {
                stmts.push(c);
            }
        }
        let mut tail = None;
        for (i, &s) in stmts.iter().enumerate() {
            let last = i + 1 == stmts.len();
            match self.kind(s) {
                k::STMT_LET => self.let_stmt(s)?,
                k::STMT_SEMI => {
                    if let Some(&e) = self.kids(s).last() {
                        self.stmt_effect(e, s)?;
                    }
                }
                kd @ (k::STMT_EXPR | k::E_LIT..=k::E_USE) if kd != k::ARM => {
                    let e = if kd == k::STMT_EXPR { self.kids(s).last().copied() } else { Some(s) };
                    if let Some(e) = e {
                        if last {
                            tail = Some(self.adj(e)?);
                        } else {
                            self.stmt_effect(e, s)?;
                        }
                    }
                }
                // Items, unexpanded macro statements.
                _ => {}
            }
        }
        // The tail's value is taken out before the block's locals die.
        let v = match tail {
            Some(o) => self.consume(o, n),
            None => NONE,
        };
        self.pop_scope(n);
        if labeled {
            self.k.exits.pop();
            self.merge_into(v, r, n);
            self.goto(brk);
            self.enter(brk);
            return Ok(Op::val(r, ty));
        }
        Ok(Op::val(v, ty))
    }

    fn let_stmt(&mut self, s: u32) -> Result<(), Gave> {
        let r = self.let_stmt_in(s);
        // A type written with `'static` makes the bindings' regions `'static`: what they hold must outlive the body.
        if self.fl(s) & k::F_HAS_TY != 0 && self.names_static(s) {
            if let Some(pat) = self.first_pat(s) {
                for &b in self.bindings(pat).as_slice() {
                    let l = self.local(b);
                    let v = self.ir.locals[l as usize].val;
                    if v != NONE {
                        self.ir.param_vals.push(v);
                    }
                }
            }
        }
        r
    }

    /// Whether the type written in `let` statement `s` names `'static`.
    fn names_static(&self, s: u32) -> bool {
        let st = self.cx.f.sym_static;
        (s..self.tb.body.end(s)).any(|x| {
            self.kind(x) == k::LIFETIME
                && self.tb.body.payload[x as usize] == st
                && matches!(self.kind(self.tb.body.parent[x as usize]), k::TY_PATH..=k::TY_TYPEOF | k::PATH_SEG)
        })
    }

    fn let_stmt_in(&mut self, s: u32) -> Result<(), Gave> {
        let fl = self.fl(s);
        let kids = self.kids(s);
        let Some(pi) = kids.iter().position(|&c| crate::build::is_pat(self.kind(c))) else { return Ok(()) };
        let pat = kids[pi];
        let mut rest = kids[pi + 1..]
            .iter()
            .copied()
            .filter(|&c| !(k::TY_PATH..=k::TY_TYPEOF).contains(&self.kind(c)));
        let init = if fl & k::F_LET_INIT != 0 { rest.next() } else { None };
        let els = if fl & k::F_LET_ELSE != 0 { rest.next() } else { None };
        let is_super = fl & k::F_SUPER != 0;
        let saved_super = self.super_scope;
        let cur_super = if is_super {
            saved_super.or_else(|| (self.k.scope_marks.len() > 2).then_some(self.k.scope_marks.len() - 1))
        } else {
            None
        };
        self.super_scope = cur_super;
        let Some(init) = init else {
            // Declared without a value: its bindings start uninitialized.
            for &b in self.bindings(pat).as_slice() {
                let l = self.local(b);
                self.declare(l);
                let path = self.ir.locals[l as usize].path;
                self.pt(op::DECL, path, 0, b);
            }
            self.super_scope = saved_super;
            return Ok(());
        };
        let saved_init = self.let_init;
        self.let_init = init;
        self.push_stmt_temps();
        // `let (p0, p1, ...) = (e0, e1, ...);`: keep each element's loans separate instead of merging all elements
        // through one tuple aggregate value (which would falsely tie `p1` to borrows in `e0`).
        if els.is_none()
            && self.kind(pat) == k::PAT_TUPLE
            && self.kind(init) == k::E_TUPLE
            && !self.tb.padj.contains_key(&pat)
            && !self.k.has_adj.get(init as usize).copied().unwrap_or(false)
        {
            let pk = self.kids(pat);
            let ik = self.kids(init);
            if pk.len() == ik.len() && pk.iter().all(|&p| self.kind(p) != k::PAT_REST) {
                let mut ops = Vec::with_capacity(ik.len());
                for &e in ik.iter() {
                    match self.adj(e) {
                        Ok(o) => ops.push(o),
                        Err(err) => {
                            self.let_init = saved_init;
                            self.super_scope = saved_super;
                            self.pop_stmt_temps(s);
                            return Err(err);
                        }
                    }
                }
                self.let_init = saved_init;
                let mut res = Ok(());
                for (&p, o) in pk.iter().zip(ops) {
                    if let Err(err) = self.bind_pat(p, o, true) {
                        res = Err(err);
                        break;
                    }
                }
                self.super_scope = saved_super;
                self.pop_stmt_temps(s);
                return res;
            }
        }
        let o = match self.adj(init) {
            Ok(o) => o,
            Err(e) => {
                self.let_init = saved_init;
                self.super_scope = saved_super;
                self.pop_stmt_temps(s);
                return Err(e);
            }
        };
        self.let_init = saved_init;
        if let Some(e) = els {
            self.inspect(&o, s);
            let ok = self.branch();
            self.super_scope = saved_super;
            if let Err(err) = self.effect(e) {
                self.pop_stmt_temps(s);
                return Err(err);
            }
            self.unreachable();
            self.enter(ok);
            self.super_scope = cur_super;
        }
        let r = self.bind_pat(pat, o, true);
        self.super_scope = saved_super;
        self.pop_stmt_temps(s);
        r
    }

    /// A shallow read of a scrutinee place (its discriminant).
    pub fn inspect(&mut self, o: &Op, node: u32) {
        if let crate::build::OpK::P(p) = &o.k
            && let Root::Local(_) = p.root
        {
            let id = self.place_id(p);
            self.pt(op::ACCESS, id, acc::INSPECT, node);
        }
    }

    /// Branches on condition `c` (a `bool`, a `let`, a `&&` chain of them): goes on in the branch where it holds and
    /// returns the block where it does not.
    pub fn cond(&mut self, c: u32) -> Result<u32, Gave> {
        match self.kind(c) {
            k::E_PAREN => {
                let x = self.kids(c)[0];
                self.cond(x)
            }
            k::E_LET => {
                let kids = self.kids(c);
                let (pat, scrut) = (kids[0], kids[1]);
                let o = self.adj(scrut)?;
                self.inspect(&o, c);
                let else_b = self.branch();
                self.bind_pat(pat, o, true)?;
                Ok(else_b)
            }
            k::E_BINARY if self.fl(c) & k::F_OP_MASK == k::B_AND && self.has_let(c) => {
                let kids = self.kids(c);
                let e1 = self.cond(kids[0])?;
                let e2 = self.cond(kids[1])?;
                let else_b = self.new_block();
                self.goto_from(e1, else_b);
                self.goto_from(e2, else_b);
                Ok(else_b)
            }
            _ => {
                let v = self.val_node(c)?;
                self.use_val(v, c);
                Ok(self.branch())
            }
        }
    }

    fn has_let(&self, c: u32) -> bool {
        let end = self.tb.body.end(c);
        (c..end).any(|x| self.kind(x) == k::E_LET)
    }

    /// A condition evaluated where no branch follows (a stray `let`): both outcomes join.
    pub fn cond_bool(&mut self, c: u32) -> Result<u32, Gave> {
        self.push_scope();
        let else_b = self.cond(c)?;
        self.pop_scope(c);
        let join = self.new_block();
        self.goto(join);
        self.goto_from(else_b, join);
        self.enter(join);
        Ok(NONE)
    }

    pub fn if_expr(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let has_else = self.fl(n) & k::F_HAS_ELSE != 0;
        let pairs = if has_else { (kids.len() - 1) / 2 } else { kids.len() / 2 };
        let r = self.val_for(ty);
        let join = self.new_block();
        for i in 0..pairs {
            let (c, blk) = (kids[2 * i], kids[2 * i + 1]);
            self.push_scope();
            let else_b = self.cond(c)?;
            let v = self.val_node(blk)?;
            self.merge_into(v, r, blk);
            self.pop_scope(blk);
            self.goto(join);
            self.cur = else_b;
            self.reachable = true;
        }
        if has_else {
            let e = *kids.last().unwrap();
            let v = self.val_node(e)?;
            self.merge_into(v, r, e);
        }
        self.goto(join);
        self.enter(join);
        Ok(Op::val(r, ty))
    }

    pub fn match_expr(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kids = self.kids(n);
        let o = self.adj(kids[0])?;
        self.inspect(&o, n);
        let mut arms = SmallU32::default();
        for &c in &kids[1..] {
            if self.kind(c) == k::ARM {
                arms.push(c);
            }
        }
        let r = self.val_for(ty);
        if arms.is_empty() {
            self.unreachable();
            return Ok(Op::val(r, ty));
        }
        let join = self.new_block();
        let mut blocks = SmallU32::default();
        for _ in arms.iter() {
            blocks.push(self.new_block());
        }
        for &b in blocks.iter() {
            self.goto(b);
        }
        for (i, &arm) in arms.iter().enumerate() {
            self.enter(blocks[i]);
            self.push_scope();
            let ak = self.kids(arm);
            let has_guard = self.fl(arm) & k::F_HAS_GUARD != 0;
            let pat = ak[0];
            if has_guard && ak.len() >= 3 {
                // During a guard, pattern bindings read/borrow without moving out of the scrutinee so a false guard
                // leaves the scrutinee intact for subsequent arms; the real move happens only when the guard succeeds.
                self.bind_pat_guard(pat, o.clone(), true)?;
                let else_b = self.cond(ak[1])?;
                if let Some(&next) = blocks.get(i + 1) {
                    self.goto_from(else_b, next);
                }
                self.bind_pat(pat, o.clone(), false)?;
            } else {
                self.bind_pat(pat, o.clone(), true)?;
            }
            let body = *ak.last().unwrap();
            let v = self.val_node(body)?;
            self.merge_into(v, r, body);
            self.pop_scope(arm);
            self.goto(join);
        }
        self.enter(join);
        Ok(Op::val(r, ty))
    }

    pub fn loop_expr(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let kd = self.kind(n);
        let label = if self.fl(n) & k::F_LABEL != 0 { self.label_of(n) } else { NONE };
        let mut kids = SmallU32::default();
        for c in self.kids(n) {
            if self.kind(c) != k::LIFETIME {
                kids.push(c);
            }
        }
        let r = self.val_for(ty);
        let (brk, header) = (self.new_block(), self.new_block());
        match kd {
            k::E_LOOP | k::E_WHILE => {
                self.goto(header);
                self.enter(header);
                self.k.exits.push(Exit { label, brk, cont: header, val: r, scope_depth: self.depth() });
                if kd == k::E_LOOP {
                    self.effect(kids[0])?;
                    self.goto(header);
                    self.k.exits.pop();
                } else {
                    self.push_scope();
                    let else_b = self.cond(kids[0])?;
                    self.effect(kids[1])?;
                    self.pop_scope(n);
                    self.goto(header);
                    self.k.exits.pop();
                    self.goto_from(else_b, brk);
                }
            }
            _ => {
                // `for pat in iter { body }`: the iterator lives through the loop (`next(&mut iter)` each time).
                let (pat, iter, body) = (kids[0], kids[1], kids[2]);
                let iter_ty = self.nty(iter);
                let pty = match self.pexp(pat) { 0 => self.nty(pat), t => t };
                // Iterating by reference (`&slice`, `&mut vec`) yields `&T`/`&mut T` whose `TOP` is the outer borrow
                // and `INNER` is `T`'s regions; preserve the two buckets separately so `*elem` does not inherit `TOP`.
                let ref_iter = matches!(self.cx.tys.kind(iter_ty), concorde_ty::consts::tk::REF | concorde_ty::consts::tk::REF_MUT)
                    && matches!(self.cx.tys.kind(pty), concorde_ty::consts::tk::REF | concorde_ty::consts::tk::REF_MUT);
                let it = self.val_node(iter)?;
                let iv = self.fold_val(&[it], iter_ty, iter, !ref_iter);
                self.goto(header);
                self.enter(header);
                let item = self.fold_vals(&[iv], pty, n, !ref_iter);
                let body_b = self.new_block();
                self.goto(body_b);
                self.goto(brk);
                self.enter(body_b);
                self.k.exits.push(Exit { label, brk, cont: header, val: r, scope_depth: self.depth() });
                self.push_scope();
                self.bind_pat(pat, item, true)?;
                self.effect(body)?;
                self.pop_scope(n);
                self.goto(header);
                self.k.exits.pop();
            }
        }
        self.unreachable();
        self.cur = brk;
        self.reachable = true;
        Ok(Op::val(r, ty))
    }

    pub fn jump_expr(&mut self, n: u32) -> Result<(), Gave> {
        let kd = self.kind(n);
        let expr = self.kids(n).into_iter().find(|&c| self.kind(c) != k::LIFETIME);
        match kd {
            k::E_RETURN | k::E_BECOME | k::E_YEET => {
                let v = expr.map_or(Ok(NONE), |c| self.val_node(c))?;
                if kd == k::E_RETURN {
                    let rv = self.ir.ret_val;
                    self.merge_into(v, rv, n);
                } else {
                    self.use_val(v, n);
                }
                self.kill_open_stmt_temps(n);
                self.kill_scopes_above(FN_SCOPES, n);
                let exit = self.ir.exit;
                self.jump(exit);
            }
            k::E_BREAK | k::E_CONTINUE => {
                let label = if self.fl(n) & k::F_LABEL != 0 { self.label_of(n) } else { NONE };
                let Some(t) =
                    self.k.exits.iter().rposition(|e| if label != NONE { e.label == label } else { e.cont != NONE })
                else {
                    return Err("break without a target");
                };
                let Exit { brk, cont, val, scope_depth, .. } = self.k.exits[t];
                let dst = if kd == k::E_BREAK {
                    let v = expr.map_or(Ok(NONE), |c| self.val_node(c))?;
                    self.merge_into(v, val, n);
                    brk
                } else {
                    cont
                };
                self.kill_scopes_above(scope_depth, n);
                self.jump(dst);
            }
            _ => {}
        }
        Ok(())
    }
}
