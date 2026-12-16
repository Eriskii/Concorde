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
    fn merge_into(&mut self, v: u32, r: u32, node: u32) {
        self.def_val(r, node);
        self.use_val(v, node);
        self.flow_same(v, r);
    }

    pub fn block_expr(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let fl = self.fl(n);
        if fl & (k::F_ASYNC | k::F_GEN) != 0 {
            return self.closure(n, ty);
        }
        if fl & k::F_CONST != 0 {
            return Ok(Op::val(NONE, ty));
        }
        let labeled = fl & k::F_BLOCK_LABEL != 0;
        let (r, brk) = if labeled { (self.val_for(ty), self.new_block()) } else { (NONE, NONE) };
        if labeled {
            let label = self.label_of(n);
            self.exits.push(Exit { label, brk, cont: NONE, val: r, scope_depth: self.depth() });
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
                        self.push_stmt_temps();
                        let r = self.effect(e);
                        self.pop_stmt_temps(s);
                        r?;
                    }
                }
                k::STMT_EXPR => {
                    if let Some(&e) = self.kids(s).last() {
                        if last {
                            tail = Some(self.adj(e)?);
                        } else {
                            self.push_stmt_temps();
                            let r = self.effect(e);
                            self.pop_stmt_temps(s);
                            r?;
                        }
                    }
                }
                kd if (k::E_LIT..=k::E_USE).contains(&kd) && kd != k::ARM => {
                    if last {
                        tail = Some(self.adj(s)?);
                    } else {
                        self.push_stmt_temps();
                        let r = self.effect(s);
                        self.pop_stmt_temps(s);
                        r?;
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
            self.exits.pop();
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
            let kids = self.kids(s);
            if let Some(&pat) = kids.iter().find(|&&c| crate::build::is_pat(self.kind(c))) {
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
        let end = self.tb.body.end(s);
        let st = self.cx.f.sym_static;
        (s..end).any(|x| {
            self.kind(x) == k::LIFETIME
                && self.tb.body.payload[x as usize] == st
                && (k::TY_PATH..=k::TY_TYPEOF).contains(&self.kind(self.tb.body.parent[x as usize]))
                || self.kind(x) == k::LIFETIME
                    && self.tb.body.payload[x as usize] == st
                    && self.kind(self.tb.body.parent[x as usize]) == k::PATH_SEG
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
        let saved_super = self.super_let;
        self.super_let = is_super;
        let Some(init) = init else {
            // Declared without a value: its bindings start uninitialized.
            for &b in self.bindings(pat).as_slice() {
                let l = self.local(b);
                self.declare(l);
                let path = self.ir.locals[l as usize].path;
                self.pt(op::DECL, path, 0, b);
            }
            self.super_let = saved_super;
            return Ok(());
        };
        let saved_init = self.let_init;
        self.let_init = init;
        self.push_stmt_temps();
        let o = match self.adj(init) {
            Ok(o) => o,
            Err(e) => {
                self.let_init = saved_init;
                self.super_let = saved_super;
                self.pop_stmt_temps(s);
                return Err(e);
            }
        };
        self.let_init = saved_init;
        if let Some(e) = els {
            self.inspect(&o, s);
            let ok = self.new_block();
            let fail = self.new_block();
            self.goto(ok);
            self.goto(fail);
            self.enter(fail);
            self.super_let = saved_super;
            if let Err(err) = self.effect(e) {
                self.pop_stmt_temps(s);
                return Err(err);
            }
            self.unreachable();
            self.enter(ok);
            if is_super {
                self.super_let = true;
            }
        }
        let r = self.bind_pat(pat, o, true);
        self.super_let = saved_super;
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
                let then_b = self.new_block();
                let else_b = self.new_block();
                self.goto(then_b);
                self.goto(else_b);
                self.enter(then_b);
                self.bind_pat(pat, o, true)?;
                Ok(else_b)
            }
            k::E_BINARY if self.fl(c) & k::F_OP_MASK == k::B_AND && self.has_let(c) => {
                let kids = self.kids(c);
                let e1 = self.cond(kids[0])?;
                let e2 = self.cond(kids[1])?;
                let else_b = self.new_block();
                let (cur, reach) = (self.cur, self.reachable);
                for e in [e1, e2] {
                    self.cur = e;
                    self.reachable = true;
                    self.goto(else_b);
                }
                self.cur = cur;
                self.reachable = reach;
                Ok(else_b)
            }
            _ => {
                let v = self.val_node(c)?;
                self.use_val(v, c);
                let then_b = self.new_block();
                let else_b = self.new_block();
                self.goto(then_b);
                self.goto(else_b);
                self.enter(then_b);
                Ok(else_b)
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
        self.cur = else_b;
        self.reachable = true;
        self.goto(join);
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
                    let (cur, reach) = (self.cur, self.reachable);
                    self.cur = else_b;
                    self.reachable = true;
                    self.goto(next);
                    self.cur = cur;
                    self.reachable = reach;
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
        let brk = self.new_block();
        let header = self.new_block();
        match kd {
            k::E_LOOP => {
                self.goto(header);
                self.enter(header);
                self.exits.push(Exit { label, brk, cont: header, val: r, scope_depth: self.depth() });
                self.effect(kids[0])?;
                self.goto(header);
                self.exits.pop();
            }
            k::E_WHILE => {
                self.goto(header);
                self.enter(header);
                self.exits.push(Exit { label, brk, cont: header, val: r, scope_depth: self.depth() });
                self.push_scope();
                let else_b = self.cond(kids[0])?;
                self.effect(kids[1])?;
                self.pop_scope(n);
                self.goto(header);
                self.exits.pop();
                self.cur = else_b;
                self.reachable = true;
                self.goto(brk);
            }
            _ => {
                // `for pat in iter { body }`: the iterator lives through the loop (`next(&mut iter)` each time).
                let (pat, iter, body) = (kids[0], kids[1], kids[2]);
                let it = self.val_node(iter)?;
                let ity = self.nty(iter);
                let iv = self.val_for(ity);
                self.def_val(iv, iter);
                self.use_val(it, iter);
                self.flow(it, crate::sig::ALL, iv, crate::sig::ALL);
                self.goto(header);
                self.enter(header);
                let pty = self.tb.pexp.get(pat as usize).copied().filter(|&t| t != 0).unwrap_or(self.nty(pat));
                let item = self.val_for(pty);
                self.def_val(item, n);
                self.use_val(iv, n);
                self.flow(iv, crate::sig::ALL, item, crate::sig::ALL);
                let body_b = self.new_block();
                self.goto(body_b);
                self.goto(brk);
                self.enter(body_b);
                self.exits.push(Exit { label, brk, cont: header, val: r, scope_depth: self.depth() });
                self.push_scope();
                self.bind_pat(pat, Op::val(item, pty), true)?;
                self.effect(body)?;
                self.pop_scope(n);
                self.goto(header);
                self.exits.pop();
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
                let v = match expr {
                    Some(c) => self.val_node(c)?,
                    None => NONE,
                };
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
                let target =
                    self.exits.iter().rposition(|e| if label != NONE { e.label == label } else { e.cont != NONE });
                let Some(t) = target else { return Err("break without a target") };
                let (brk, cont, val, depth) =
                    (self.exits[t].brk, self.exits[t].cont, self.exits[t].val, self.exits[t].scope_depth);
                if kd == k::E_BREAK {
                    let v = match expr {
                        Some(c) => self.val_node(c)?,
                        None => NONE,
                    };
                    self.merge_into(v, val, n);
                    self.kill_scopes_above(depth, n);
                    self.jump(brk);
                } else {
                    self.kill_scopes_above(depth, n);
                    self.jump(cont);
                }
            }
            _ => {}
        }
        Ok(())
    }
}
