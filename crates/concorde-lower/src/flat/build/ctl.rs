//! The walk's control flow and statements: block expressions, `if` and its conditions, `let` and expression
//! statements, return (`expr_ctl.rs`, `stmt.rs` of the lowerer). No drops: a value that needs one stops the walk.

use super::{B, Fb, Sv, bail};
use crate::flat::prog::{NONE, op};
use concorde_check::ast::k;
use concorde_codegen::opcodes::*;
use concorde_ty::consts::tk;

impl Fb<'_, '_, '_> {
    /// `Fx::result_dst`: a frame object for the result of a control-flow expression (none when zero-sized), and its
    /// size and scalar class.
    fn result_dst(&mut self, t: u32) -> B<(u32, super::Tl)> {
        let l = self.tl(t)?;
        let dst = if l.size == 0 { NONE } else { self.ins(op::OBJ, &[l.size, l.align], 32)? };
        Ok((dst, l))
    }

    fn finish_result(&mut self, dst: u32, l: super::Tl) -> B<u32> {
        if dst == NONE {
            return self.ins(op::ZST, &[], 0);
        }
        self.ins(op::LOAD_V, &[dst, l.size, l.sc], 32)
    }

    /// `Fx::expr_into`: `n`'s value stored into `dst` (or only computed).
    fn expr_into(&mut self, n: u32, dst: u32) -> B<()> {
        let v = self.expr_t(n)?;
        if dst != NONE {
            let vl = self.tl(v.t)?;
            self.ins(op::STORE_V, &[dst, v.i, vl.size], 32)?;
        }
        Ok(())
    }

    pub(super) fn block_expr(&mut self, n: u32) -> B<u32> {
        let fl = self.fl(n);
        if fl & k::F_TRY != 0 {
            return Err(bail!());
        }
        let t = self.nty(n)?;
        if fl & k::F_CONST != 0 && self.tl(t)?.size == 0 {
            return self.ins(op::ZST, &[], 0);
        }
        let (dst, l) = self.result_dst(t)?;
        if fl & k::F_BLOCK_LABEL != 0 {
            return Err(bail!());
        }
        self.new_block()?;
        let tb = self.tb;
        let body = &tb.body;
        let is_stmt = |c: &u32| !matches!(body.kind[*c as usize], k::LIFETIME | k::ATTR);
        let last = body.children(n).filter(is_stmt).last();
        for c in body.children(n).filter(is_stmt) {
            if Some(c) == last && self.nk(c) == k::STMT_EXPR {
                let e = self.kid(c, 0)?;
                self.expr_into(e, dst)?;
            } else {
                self.stmt(c)?;
            }
        }
        self.finish_result(dst, l)
    }

    fn stmt(&mut self, c: u32) -> B<()> {
        match self.nk(c) {
            k::STMT_LET => self.let_stmt(c),
            k::STMT_EXPR | k::STMT_SEMI => {
                let e = self.kid(c, 0)?;
                let v = self.expr_t(e)?;
                if self.cx.needs_drop(v.t) {
                    return Err(bail!());
                }
                Ok(())
            }
            _ => Err(bail!()),
        }
    }

    fn let_stmt(&mut self, c: u32) -> B<()> {
        let fl = self.fl(c);
        if fl & k::F_LET_ELSE != 0 {
            return Err(bail!());
        }
        let pat = self.kid(c, 0)?;
        let init =
            if fl & k::F_LET_INIT != 0 { Some(self.kid(c, if fl & k::F_HAS_TY != 0 { 2 } else { 1 })?) } else { None };
        let pe = self.tb.pexp[pat as usize];
        let t = if pe == 0 { self.nty(pat)? } else { self.mono(pe)? };
        let simple = self.nk(pat) == k::PAT_IDENT
            && self.tb.body.res[pat as usize] == 0
            && self.fl(pat) & k::F_HAS_SUB == 0
            && self.binding_mode(pat, t)? == 0;
        if !simple {
            return Err(bail!());
        }
        // `declare_local`.
        let l = self.tl(t)?;
        let pl = self.ins(op::OBJ, &[l.size, l.align], 32)?;
        self.sc.locals.insert(pat, (pl, t));
        if self.cx.needs_drop(t) {
            return Err(bail!());
        }
        if let Some(e) = init {
            self.expr_into(e, pl)?;
        }
        Ok(())
    }

    pub(super) fn if_expr(&mut self, n: u32) -> B<u32> {
        let t = self.nty(n)?;
        let (dst, l) = self.result_dst(t)?;
        let tb = self.tb;
        let kids: Vec<u32> = tb.body.children(n).filter(|&c| tb.body.kind[c as usize] != k::ATTR).collect();
        let has_else = self.fl(n) & k::F_HAS_ELSE != 0;
        let npairs = if has_else { (kids.len() - 1) / 2 } else { kids.len() / 2 };
        let end = self.new_block()?;
        for i in 0..npairs {
            let (cond, blk) = (kids[2 * i], kids[2 * i + 1]);
            let (then, next) = (self.new_block()?, self.new_block()?);
            self.cond_jump(cond, then, next)?;
            self.place(then)?;
            self.expr_into(blk, dst)?;
            self.goto(end)?;
            self.place(next)?;
        }
        if has_else {
            self.expr_into(*kids.last().ok_or(bail!())?, dst)?;
        }
        self.enter(end)?;
        self.finish_result(dst, l)
    }

    /// `Fx::cond_jump`: to `t` when `c` holds, else to `f`; a fresh block starts.
    fn cond_jump(&mut self, c: u32, t: u32, f: u32) -> B<()> {
        match self.nk(c) {
            k::E_PAREN => {
                let x = self.kid(c, 0)?;
                self.cond_jump(x, t, f)
            }
            k::E_BINARY if matches!(self.fl(c) & k::F_OP_MASK, k::B_AND | k::B_OR) => {
                let (a, b) = (self.kid(c, 0)?, self.kid(c, 1)?);
                let m = self.new_block()?;
                if self.fl(c) & k::F_OP_MASK == k::B_AND {
                    self.cond_jump(a, m, f)?;
                } else {
                    self.cond_jump(a, t, m)?;
                }
                self.place(m)?;
                self.cond_jump(b, t, f)
            }
            k::E_UNARY
                if self.fl(c) & 3 == k::U_NOT && {
                    let ty = self.nty(c)?;
                    self.cx.tkind(ty) == tk::BOOL
                } =>
            {
                let x = self.kid(c, 0)?;
                self.cond_jump(x, f, t)
            }
            k::E_LET => Err(bail!()),
            _ => {
                let v = self.expr_t(c)?;
                let s = self.sc(v.i, TY_I8 as u32)?;
                self.branch(s, t, f)
            }
        }
    }

    /// `Fx::emit_return` (no drops in the flat path yet).
    pub(super) fn emit_return(&mut self, v: Option<Sv>) -> B<()> {
        let l = self.tl(self.ret_ty)?;
        let vi = v.map_or(NONE, |v| v.i);
        self.ins(op::RET, &[vi, l.size, l.align], 128)?;
        Ok(())
    }
}
