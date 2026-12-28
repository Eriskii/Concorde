//! Control flow: blocks and statements, `if` and `let` chains, `match`, loops, `break` / `continue` / `return`.

use crate::build::{
    B, Exit, Gave, Op, OpK, SmallU32, VF_REF_ONLY_TOP, VF_SPLIT_FUTURE, VF_SPLIT_FUTURE_ITER, VF_SPLIT_ITER,
};
use crate::ir::*;
use concorde_check::ast::k;

/// Split-bucket value flags preserved across `if` / `match` merges when every reachable value-producing branch has them.
const BRANCH_SPLIT_FLAGS: u8 = VF_SPLIT_FUTURE | VF_SPLIT_ITER | VF_SPLIT_FUTURE_ITER | VF_REF_ONLY_TOP;

/// The scope depth of the body's outermost scope (its parameters): a `return` kills every scope above it.
const FN_SCOPES: usize = 1;

impl B<'_, '_> {
    fn label_of(&self, n: u32) -> u32 {
        match self.kids(n).into_iter().find(|&c| self.kind(c) == k::LIFETIME) {
            Some(l) => self.tb.body.payload[l as usize],
            None => NONE,
        }
    }

    fn match_arms(&self, n: u32) -> SmallU32 {
        let mut arms = SmallU32::default();
        for &c in &self.kids(n)[1..] {
            if self.kind(c) == k::ARM {
                arms.push(c);
            }
        }
        arms
    }

    /// Assigns value `v` to the merge value `r` of a construct (a branch's result): `v` is used, `r` written.
    pub(crate) fn merge_into(&mut self, v: u32, r: u32, node: u32) {
        if r == self.ir.ret_val && r != NONE && v != NONE {
            if self.has_val_flag(v, VF_SPLIT_FUTURE) {
                if self.ret_split_future_state == 0 {
                    self.ret_split_future_state = 1;
                }
            } else {
                self.ret_split_future_state = 2;
            }
            if self.has_val_flag(v, VF_SPLIT_FUTURE_ITER) {
                self.ret_has_split_future_iter = true;
            }
            if let Some((tv, elems, n)) = self.last_tuple_vals
                && tv == v
                && self.ret_tuple_state == 0
            {
                self.ret_tuple_state = 1;
                self.ret_tuple_vals = Some((elems, n));
            } else {
                self.ret_tuple_state = 2;
                self.ret_tuple_vals = None;
            }
        }
        if r != NONE && v != NONE && r != self.ir.ret_val && !self.k.tuple_elem_vals.is_empty() {
            if let Some((src_elems, n)) = self.tuple_elems(v) {
                if !self.k.tuple_elem_poison.contains(&r) {
                    if let Some((dst_elems, dn)) = self.tuple_elems(r) {
                        if dn == n {
                            for j in 0..n as usize {
                                if src_elems[j] != NONE && dst_elems[j] != NONE {
                                    self.flow_same(src_elems[j], dst_elems[j]);
                                }
                            }
                        } else {
                            self.poison_tuple_elems(r);
                        }
                    } else {
                        let mut dst_elems = [NONE; 8];
                        for j in 0..n as usize {
                            let mv = self.new_val();
                            dst_elems[j] = mv;
                            if src_elems[j] != NONE {
                                self.flow_same(src_elems[j], mv);
                            }
                        }
                        self.set_tuple_elems(r, dst_elems, n);
                    }
                }
            } else {
                self.poison_tuple_elems(r);
            }
        }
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
        for c in self.kids(n).into_iter().filter(|&c| !matches!(self.kind(c), k::LIFETIME | k::ATTR)) {
            stmts.push(c);
        }
        let mut tail = None;
        for (i, &s) in stmts.iter().enumerate() {
            match self.kind(s) {
                k::STMT_LET => self.let_stmt(s)?,
                k::STMT_SEMI => {
                    if let Some(&e) = self.kids(s).last() {
                        self.stmt_effect(e, s)?;
                    }
                }
                kd @ (k::STMT_EXPR | k::E_LIT..=k::E_USE) if kd != k::ARM => {
                    if let Some(e) = if kd == k::STMT_EXPR { self.kids(s).last().copied() } else { Some(s) } {
                        if i + 1 == stmts.len() {
                            tail = Some(self.adj(e)?);
                        } else {
                            self.stmt_effect(e, s)?;
                        }
                    }
                }
                _ => {}
            }
        }
        let v = match tail { Some(o) => self.consume(o, n), None => NONE };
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
        let r = self.let_stmt_body(s, pat, init, els, saved_init, saved_super, cur_super);
        self.let_init = saved_init;
        self.super_scope = saved_super;
        self.pop_stmt_temps(s);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn let_stmt_body(
        &mut self,
        s: u32,
        pat: u32,
        init: u32,
        els: Option<u32>,
        saved_init: u32,
        saved_super: Option<usize>,
        cur_super: Option<usize>,
    ) -> Result<(), Gave> {
        // `let (p0, p1, ...) = (e0, e1, ...);` or `let (p0, p1, ...) = match ... { ... => (e0, e1, ...) };`:
        // keep each element's loans separate instead of merging all elements through one tuple aggregate value.
        if els.is_none() && self.kind(pat) == k::PAT_TUPLE && !self.tb.padj.contains_key(&pat) && !self.has_adj(init) {
            let pk = self.kids(pat);
            if pk.iter().all(|&p| self.kind(p) != k::PAT_REST) {
                let mut tuple_ops = None;
                if self.kind(init) == k::E_TUPLE && pk.len() == self.kids(init).len() {
                    let ik = self.kids(init);
                    let mut ops = Vec::with_capacity(ik.len());
                    for &e in ik.iter() {
                        ops.push(self.adj(e)?);
                    }
                    tuple_ops = Some(ops);
                } else if self.kind(init) == k::E_MATCH && self.can_match_tuple_arms(init, pk.len()) {
                    let e = self.cx.tys.ent(self.nty(init));
                    let elem_tys = if e[0] == concorde_ty::consts::tk::TUPLE { self.cx.tys.list(e[1]) } else { &[] };
                    if elem_tys.len() == pk.len() {
                        let mut tys = SmallU32::default();
                        for &t in elem_tys {
                            tys.push(t);
                        }
                        tuple_ops = Some(self.match_tuple_expr(init, tys.as_slice())?);
                    }
                }
                if let Some(ops) = tuple_ops {
                    self.let_init = saved_init;
                    for (&p, o) in pk.iter().zip(ops) {
                        self.bind_pat(p, o, true)?;
                    }
                    return Ok(());
                }
            }
        }
        // `let (.., fut, ..) = &[mut] r;` where `r` is already `&[mut] T` and `padj >= 2` peels both refs:
        // cancel the outer `E_REF` against the first builtin `padj` peel so `r.TOP` and `r.INNER` stay split
        // instead of merging through a temporary `&[mut] (&[mut] T)` reference (e.g. `tokio::join!`).
        if els.is_none()
            && self.is_non_raw_ref(init)
            && !self.has_adj(init)
            && self.tb.padj.get(&pat).copied().unwrap_or(0) >= 2
            && self.tb.pderef.get(&pat).copied().unwrap_or(0) & 1 == 0
            && let Some(&inner) = self.kids(init).first()
            && matches!(self.cx.tys.kind(self.nty(inner)), concorde_ty::consts::tk::REF | concorde_ty::consts::tk::REF_MUT)
        {
            let is_mut = self.fl(init) & k::F_REF_MUT != 0;
            let o = self.adj(inner)?;
            self.let_init = saved_init;
            if is_mut && let OpK::P(ref p) = o.k {
                self.check_mutable(p, init, true);
            }
            return self.bind_pat_skip_ref(pat, o, true, if is_mut { 2 } else { 1 });
        }
        let o = self.adj(init)?;
        self.let_init = saved_init;
        if let Some(e) = els {
            self.inspect(&o, s);
            let ok = self.branch();
            self.super_scope = saved_super;
            self.effect(e)?;
            self.unreachable();
            self.enter(ok);
            self.super_scope = cur_super;
        }
        self.bind_pat(pat, o, true)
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
        let pairs = if has_else { kids.len().saturating_sub(1) / 2 } else { kids.len() / 2 };
        let r = self.val_for(ty);
        let join = self.new_block();
        let mut split_flags = BRANCH_SPLIT_FLAGS;
        let mut saw_branch_val = false;
        for i in 0..pairs {
            let (c, blk) = (kids[2 * i], kids[2 * i + 1]);
            self.push_scope();
            let else_b = self.cond(c)?;
            let v = self.val_node(blk)?;
            if self.reachable && v != NONE {
                saw_branch_val = true;
                split_flags &= self.val_flags(v);
            }
            self.merge_into(v, r, blk);
            self.pop_scope(blk);
            self.goto(join);
            self.cur = else_b;
            self.reachable = true;
        }
        if has_else {
            let e = *kids.last().unwrap();
            let v = self.val_node(e)?;
            if self.reachable && v != NONE {
                saw_branch_val = true;
                split_flags &= self.val_flags(v);
            }
            self.merge_into(v, r, e);
        }
        if saw_branch_val && split_flags != 0 && r != NONE {
            self.set_val_flag(r, split_flags);
        }
        self.goto(join);
        self.enter(join);
        Ok(Op::val(r, ty))
    }

    /// Whether `pat` can be bound element-wise against a `len`-element tuple scrutinee (`PAT_TUPLE` of `len`
    /// non-rest subpatterns, `PAT_WILD`, `PAT_PAREN`, or `PAT_OR` of such patterns).
    fn can_bind_tuple_pat(&self, pat: u32, len: usize) -> bool {
        if self.tb.padj.contains_key(&pat) {
            return false;
        }
        match self.kind(pat) {
            k::PAT_WILD => true,
            k::PAT_PAREN => self.first_pat(pat).is_some_and(|c| self.can_bind_tuple_pat(c, len)),
            k::PAT_TUPLE => {
                let pk = self.kids(pat);
                pk.len() == len && pk.iter().all(|&c| self.kind(c) != k::PAT_REST)
            }
            k::PAT_OR => self
                .kids(pat)
                .iter()
                .filter(|&&c| crate::build::is_pat(self.kind(c)))
                .all(|&a| self.can_bind_tuple_pat(a, len)),
            _ => false,
        }
    }

    fn bind_tuple_pat(&mut self, pat: u32, ops: &[Op], declare: bool, may_move: bool) -> Result<(), Gave> {
        match self.kind(pat) {
            k::PAT_WILD => Ok(()),
            k::PAT_PAREN => {
                if let Some(c) = self.first_pat(pat) {
                    self.bind_tuple_pat(c, ops, declare, may_move)?;
                }
                Ok(())
            }
            k::PAT_TUPLE => {
                let pk = self.kids(pat);
                for (&p, o) in pk.iter().zip(ops.iter()) {
                    if may_move {
                        self.bind_pat(p, o.clone(), declare)?;
                    } else {
                        self.bind_pat_guard(p, o.clone(), declare)?;
                    }
                }
                Ok(())
            }
            k::PAT_OR => self.for_pat_or(pat, |this, a, first| this.bind_tuple_pat(a, ops, declare && first, may_move)),
            _ => Ok(()),
        }
    }

    fn eval_match_arms(
        &mut self,
        arms: &[u32],
        tuple_ops: Option<&[Op]>,
        scrut_op: Option<&Op>,
        mut eval_body: impl FnMut(&mut Self, u32) -> Result<(), Gave>,
    ) -> Result<(), Gave> {
        let join = self.new_block();
        let mut blocks = SmallU32::default();
        for _ in arms {
            blocks.push(self.new_block());
        }
        for &b in blocks.iter() {
            self.goto(b);
        }
        for (i, &arm) in arms.iter().enumerate() {
            self.enter(blocks[i]);
            self.push_scope();
            let ak = self.kids(arm);
            let pat = ak[0];
            let has_guard = self.fl(arm) & k::F_HAS_GUARD != 0 && ak.len() >= 3;
            let bind = |this: &mut Self, declare: bool, may_move: bool| -> Result<(), Gave> {
                if let Some(ops) = tuple_ops {
                    this.bind_tuple_pat(pat, ops, declare, may_move)
                } else if may_move {
                    this.bind_pat(pat, scrut_op.unwrap().clone(), declare)
                } else {
                    this.bind_pat_guard(pat, scrut_op.unwrap().clone(), declare)
                }
            };
            if has_guard {
                // Freeze scrutinee place(s) with a shared borrow across the guard (`FakeBorrow` / E0510).
                let mut guard_borrows = SmallU32::default();
                let scrut_slice = tuple_ops.unwrap_or_else(|| std::slice::from_ref(scrut_op.unwrap()));
                for eo in scrut_slice {
                    if matches!(eo.k, OpK::P(_)) {
                        guard_borrows.push(self.borrow(eo.clone(), false, None, ak[1], false));
                    }
                }
                bind(self, true, false)?;
                let else_b = self.cond(ak[1])?;
                for &gb in guard_borrows.iter() {
                    self.use_val(gb, ak[1]);
                }
                if !guard_borrows.is_empty() {
                    let (cur, reach) = (self.cur, self.reachable);
                    self.enter(else_b);
                    for &gb in guard_borrows.iter() {
                        self.use_val(gb, ak[1]);
                    }
                    (self.cur, self.reachable) = (cur, reach);
                }
                if let Some(&next) = blocks.get(i + 1) {
                    self.goto_from(else_b, next);
                }
                bind(self, false, true)?;
            } else {
                bind(self, true, true)?;
            }
            eval_body(self, *ak.last().unwrap())?;
            self.pop_scope(arm);
            self.goto(join);
        }
        self.enter(join);
        Ok(())
    }

    pub fn match_expr(&mut self, n: u32, ty: u32) -> Result<Op, Gave> {
        let scrut = self.kids(n)[0];
        let arms = self.match_arms(n);
        let tuple_ops: Option<Vec<Op>> = if self.kind(scrut) == k::E_TUPLE && !self.has_adj(scrut) {
            let ek = self.kids(scrut);
            if !ek.is_empty()
                && arms.iter().all(|&arm| self.kids(arm).first().is_some_and(|&pat| self.can_bind_tuple_pat(pat, ek.len())))
            {
                let mut ops = Vec::with_capacity(ek.len());
                for &e in &ek {
                    let eo = self.adj(e)?;
                    self.inspect(&eo, n);
                    let eo = if let OpK::P(ref p) = eo.k
                        && let Root::Local(l) = p.root
                        && !self.ir.locals[l as usize].mutable
                    {
                        let ty = eo.ty;
                        let v = self.consume(eo, e);
                        Op::val(v, ty)
                    } else {
                        eo
                    };
                    ops.push(eo);
                }
                Some(ops)
            } else {
                None
            }
        } else {
            None
        };
        let o = if tuple_ops.is_none() {
            let o = self.adj(scrut)?;
            self.inspect(&o, n);
            Some(o)
        } else {
            None
        };
        let r = self.val_for(ty);
        if arms.is_empty() {
            self.unreachable();
            return Ok(Op::val(r, ty));
        }
        let mut split_flags = BRANCH_SPLIT_FLAGS;
        let mut saw_arm_val = false;
        self.eval_match_arms(arms.as_slice(), tuple_ops.as_deref(), o.as_ref(), |this, body| {
            let v = this.val_node(body)?;
            if this.reachable && v != NONE {
                saw_arm_val = true;
                split_flags &= this.val_flags(v);
            }
            this.merge_into(v, r, body);
            Ok(())
        })?;
        if saw_arm_val && split_flags != 0 && r != NONE {
            self.set_val_flag(r, split_flags);
        }
        Ok(Op::val(r, ty))
    }

    /// Unwraps a plain single-tail `{ expr }` block (no statements/async/gen/unsafe/const/try).
    fn unwrap_simple_block(&self, mut n: u32) -> u32 {
        for _ in 0..4 {
            if self.kind(n) == k::E_BLOCK
                && self.fl(n) & (k::F_ASYNC | k::F_GEN | k::F_CONST | k::F_TRY) == 0
                && !self.has_adj(n)
            {
                let ks = self.kids(n);
                if ks.len() == 1 {
                    let c = ks[0];
                    if self.kind(c) == k::STMT_EXPR {
                        if let Some(&e) = self.kids(c).last() {
                            n = e;
                            continue;
                        }
                    } else if !matches!(self.kind(c), k::STMT_LET | k::STMT_SEMI | k::LIFETIME) {
                        n = c;
                        continue;
                    }
                }
            }
            break;
        }
        n
    }

    fn can_match_tuple_arms(&self, n: u32, arity: usize) -> bool {
        let kids = self.kids(n);
        let mut saw_arm = false;
        for &c in &kids[1..] {
            if self.kind(c) != k::ARM {
                continue;
            }
            saw_arm = true;
            let Some(&body) = self.kids(c).last() else { return false };
            let inner = self.unwrap_simple_block(body);
            if self.kind(inner) != k::E_TUPLE || self.has_adj(inner) || self.kids(inner).len() != arity {
                return false;
            }
        }
        saw_arm
    }

    fn match_tuple_expr(&mut self, n: u32, elem_tys: &[u32]) -> Result<Vec<Op>, Gave> {
        let arms = self.match_arms(n);
        let o = self.adj(self.kids(n)[0])?;
        self.inspect(&o, n);
        let rs: Vec<u32> = elem_tys.iter().map(|&et| self.val_for(et)).collect();
        self.eval_match_arms(arms.as_slice(), None, Some(&o), |this, arm_body| {
            let body = this.unwrap_simple_block(arm_body);
            let ek = this.kids(body);
            for (&e, &rv) in ek.iter().zip(rs.iter()) {
                let v = this.val_node(e)?;
                this.merge_into(v, rv, e);
            }
            Ok(())
        })?;
        Ok(rs.into_iter().zip(elem_tys.iter().copied()).map(|(v, t)| Op::val(v, t)).collect())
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
                let zip = self.for_zip_pair(pat, iter);
                let (pairs_buf, n_pairs) = match zip {
                    Some((p0, p1, a, b)) => ([(p0, a), (p1, b)], 2usize),
                    None => ([(pat, iter), (0, 0)], 1usize),
                };
                let mut evals = [(0u32, 0u8, 0u32); 2];
                for i in 0..n_pairs {
                    evals[i] = self.eval_for_iter(pairs_buf[i].1, pairs_buf[i].0)?;
                }
                self.goto(header);
                self.enter(header);
                let mut items = [Op::none(), Op::none()];
                for i in 0..n_pairs {
                    items[i] = self.yield_for_item(evals[i].0, evals[i].1, evals[i].2, n);
                }
                let body_b = self.new_block();
                self.goto(body_b);
                self.goto(brk);
                self.enter(body_b);
                self.k.exits.push(Exit { label, brk, cont: header, val: r, scope_depth: self.depth() });
                self.push_scope();
                for i in 0..n_pairs {
                    self.bind_pat(pairs_buf[i].0, std::mem::replace(&mut items[i], Op::none()), true)?;
                }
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

    /// Detects `for (p0, p1) in iter::zip(a, b)` or `for (p0, p1) in a.zip(b)` so `p0` and `p1` do not merge loans.
    fn for_zip_pair(&self, pat: u32, iter: u32) -> Option<(u32, u32, u32, u32)> {
        if self.kind(pat) != k::PAT_TUPLE || self.tb.padj.contains_key(&pat) {
            return None;
        }
        let pk = self.kids(pat);
        if pk.len() != 2 || pk.iter().any(|&p| self.kind(p) == k::PAT_REST) || self.has_adj(iter) {
            return None;
        }
        let ik = self.kids(iter);
        let wk = self.shared.well_known(self.cx);
        match self.kind(iter) {
            k::E_CALL if ik.len() == 3 => {
                let (def, ctor) = self.call_callee(iter, ik[0], true);
                (!ctor && def.is_some_and(|d| crate::cache::WellKnown::has(&wk.zip_fns, d)))
                    .then_some((pk[0], pk[1], ik[1], ik[2]))
            }
            k::E_METHOD if ik.len() == 3 => self
                .tb
                .callee
                .get(&iter)
                .is_some_and(|&(d, _)| crate::cache::WellKnown::has(&wk.zip_fns, d))
                .then_some((pk[0], pk[1], ik[0], ik[2])),
            _ => None,
        }
    }

    fn eval_for_iter(&mut self, iter: u32, pat: u32) -> Result<(u32, u8, u32), Gave> {
        let iter_ty = self.nty(iter);
        let pty = match self.pexp(pat) { 0 => self.nty(pat), t => t };
        let ref_mut_iter = self.cx.tys.kind(iter_ty) == concorde_ty::consts::tk::REF_MUT && {
            let inner = self.cx.tys.ent(iter_ty)[1];
            let ik = self.cx.tys.kind(inner);
            ik == concorde_ty::consts::tk::PARAM
                || (ik == concorde_ty::consts::tk::ADT
                    && self.shared.adt_implements_iter(self.cx, self.cx.tys.ent(inner)[1]))
        };
        let ref_iter = !ref_mut_iter
            && matches!(self.cx.tys.kind(iter_ty), concorde_ty::consts::tk::REF | concorde_ty::consts::tk::REF_MUT)
            && matches!(self.cx.tys.kind(pty), concorde_ty::consts::tk::REF | concorde_ty::consts::tk::REF_MUT);
        let it = self.val_node(iter)?;
        let is_split_fut_iter = self.has_val_flag(it, VF_SPLIT_FUTURE_ITER);
        let split_iter = !ref_iter
            && !ref_mut_iter
            && !is_split_fut_iter
            && (self.shared.well_known(self.cx).is_split_iter_adapter(self.cx, iter_ty)
                || self.has_val_flag(it, VF_SPLIT_ITER));
        let inner_only_iter = ref_mut_iter
            || (!ref_iter
                && !split_iter
                && self.cx.tys.kind(iter_ty) == concorde_ty::consts::tk::ADT
                && self.shared.iter_adt_inner_only(self.cx, self.cx.tys.ent(iter_ty)[1]));
        let iv = self.fold_val(&[it], iter_ty, iter, false);
        let mode = if split_iter { 1 } else if inner_only_iter { 2 } else { 0 };
        Ok((iv, mode, pty))
    }

    fn yield_for_item(&mut self, iv: u32, mode: u8, pty: u32, n: u32) -> Op {
        match mode {
            1 => self.flow_to(iv, crate::sig::TOP, iv, pty, n, crate::sig::TOP),
            2 => self.flow_to(iv, crate::sig::INNER, iv, pty, n, crate::sig::ALL),
            _ => self.fold_vals(&[iv], pty, n, false),
        }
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
