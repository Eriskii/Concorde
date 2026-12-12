//! The walk's expressions: literals, paths, calls, blocks and statements (`expr.rs`, `call.rs`, `expr_ctl.rs`,
//! `stmt.rs` of the lowerer).

use super::{B, Fb, Sv, bail};
use crate::flat::prog::{NO_SC, NONE, op};
use crate::inst::Key;
use concorde_check::ast::{k, lit};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::Instance;

impl Fb<'_, '_, '_> {
    pub(super) fn expr_raw(&mut self, n: u32) -> B<u32> {
        match self.nk(n) {
            k::E_LIT => self.lit(n),
            k::E_PATH => self.path_value(n),
            k::E_PAREN => {
                let c = self.kid(n, 0)?;
                Ok(self.expr_t(c)?.i)
            }
            k::E_CALL | k::E_METHOD => self.call(n),
            k::E_BLOCK => self.block_expr(n),
            _ => Err(bail!()),
        }
    }

    pub(super) fn lit(&mut self, n: u32) -> B<u32> {
        let t = self.nty(n)?;
        let body = &self.tb.body;
        let (class, val) = (body.lit[n as usize], body.litval[n as usize]);
        let l = self.tl(t)?;
        let sc = l.sc;
        let bits = match class {
            lit::INT | lit::CHAR | lit::BYTE | lit::BOOL => {
                if sc == NO_SC || sc == TY_I128 as u32 {
                    return Err(bail!());
                }
                if sc == TY_F32 as u32 || sc == TY_F64 as u32 {
                    let f = val as f64;
                    if sc == TY_F32 as u32 { (f as f32).to_bits() as u64 } else { f.to_bits() }
                } else {
                    val
                }
            }
            lit::FLOAT => {
                if sc == NO_SC || sc == TY_I128 as u32 {
                    return Err(bail!());
                }
                let f = f64::from_bits(val);
                if sc == TY_F32 as u32 { (f as f32).to_bits() as u64 } else { f.to_bits() }
            }
            _ => return Err(bail!()),
        };
        self.ins(op::CONST, &[sc, bits as u32, (bits >> 32) as u32], 16)
    }

    pub(super) fn path_value(&mut self, n: u32) -> B<u32> {
        let r = self.tb.body.res[n as usize];
        let t = self.nty(n)?;
        if let Some((d, a)) = self.tb.callee.get(&n) {
            match self.cx.w.kind(*d) {
                dk::CONST | dk::ASSOC_CONST => {
                    let mut args = Vec::with_capacity(a.len());
                    for &x in a {
                        args.push(self.mono(x)?);
                    }
                    return self.const_inst(*d, args, t);
                }
                dk::FN | dk::ASSOC_FN => return self.ins(op::ZST, &[], 0),
                dk::VARIANT | dk::STRUCT => return Err(bail!()),
                _ => {}
            }
        }
        if res::class(r) != res::DEF {
            return Err(bail!());
        }
        let d = res::payload(r);
        match self.cx.w.kind(d) {
            dk::FN | dk::ASSOC_FN => self.ins(op::ZST, &[], 0),
            dk::CONST | dk::ASSOC_CONST => {
                let mut args = vec![];
                if let Some((_, a)) = self.tb.callee.get(&n) {
                    for &x in a {
                        args.push(self.mono(x)?);
                    }
                }
                self.const_inst(d, args, t)
            }
            _ => Err(bail!()),
        }
    }

    pub(super) fn const_inst(&mut self, def: u32, args: Vec<u32>, t: u32) -> B<u32> {
        let (d, a) = match self.cx.lc.tcx.solver.resolve_instance(def, &args, 0) {
            Instance::Item { def, args } => (def, args),
            _ => return Err(bail!()),
        };
        let f = self.cx.func_id(self.m, Key::item(d, a));
        self.emit_call(f.0, &[], t)
    }

    // Calls (`call.rs`).

    pub(super) fn call(&mut self, n: u32) -> B<u32> {
        let tb = self.tb;
        let ret = self.nty(n)?;
        if self.nk(n) == k::E_METHOD {
            let (def, a) = tb.callee.get(&n).ok_or(bail!())?;
            let mut args = Vec::with_capacity(a.len());
            for &x in a {
                args.push(self.mono(x)?);
            }
            let mut vals = Vec::with_capacity(4);
            for c in tb.body.children(n) {
                let ck = self.nk(c);
                if ck != k::ATTR && ck != k::PATH_SEG {
                    vals.push(self.expr_t(c)?);
                }
            }
            return self.call_def(*def, args, &vals, ret);
        }
        let callee = self.kid(n, 0)?;
        let ct = self.nty(callee)?;
        if self.cx.tkind(ct) != tk::FN_DEF {
            return Err(bail!());
        }
        let e = self.cx.ent(ct);
        let args = self.cx.list(e[2]);
        let mut vals = Vec::with_capacity(4);
        for c in tb.body.children(n).filter(|&c| tb.body.kind[c as usize] != k::ATTR).skip(1) {
            vals.push(self.expr_t(c)?);
        }
        self.call_def(e[1], args, &vals, ret)
    }

    pub(super) fn call_def(&mut self, def: u32, args: Vec<u32>, vals: &[Sv], ret: u32) -> B<u32> {
        let w = self.cx.w;
        if matches!(w.kind(def), dk::STRUCT | dk::VARIANT) || self.cx.is_foreign(def) {
            return Err(bail!());
        }
        if let Some(path) = self.cx.f.paths.get(def as usize)
            && (path.starts_with("core::intrinsics::")
                || path.starts_with("alloc::intrinsics::")
                || path == "core::ptr::drop_glue")
        {
            return Err(bail!());
        }
        let (d, a) = match self.cx.lc.tcx.solver.resolve_instance(def, &args, 0) {
            Instance::Item { def, args } => (def, args),
            _ => return Err(bail!()),
        };
        if self.cx.track_caller(d) {
            return Err(bail!());
        }
        let f = self.cx.func_id(self.m, Key::item(d, a));
        self.emit_call(f.0, vals, ret)
    }

    /// `Fx::emit_call` of function `fid` with arguments `vals` and a result of type `ret`.
    pub(super) fn emit_call(&mut self, fid: u32, vals: &[Sv], ret: u32) -> B<u32> {
        if vals.len() > crate::flat::twin::MAX_ARGS as usize - 1 {
            return Err(bail!());
        }
        let r = self.tl(ret)?;
        let mut w: Vec<u32> = Vec::with_capacity(6 + 3 * vals.len());
        w.extend_from_slice(&[fid, r.size, r.align, r.sc, 0, vals.len() as u32]);
        for v in vals {
            let l = self.tl(v.t)?;
            w.extend_from_slice(&[v.i, l.size, l.align]);
        }
        w[4] = (self.cx.tkind(ret) == tk::NEVER) as u32;
        self.ins(op::CALL, &w, 64 + 64 * vals.len() as u32)
    }

    /// `Fx::emit_return` (no drops in the flat path yet).
    pub(super) fn emit_return(&mut self, v: Option<Sv>) -> B<()> {
        let l = self.tl(self.ret_ty)?;
        let vi = v.map_or(NONE, |v| v.i);
        self.ins(op::RET, &[vi, l.size, l.align], 128)?;
        Ok(())
    }

    // Blocks and statements (`expr_ctl.rs`, `stmt.rs`).

    pub(super) fn block_expr(&mut self, n: u32) -> B<u32> {
        let fl = self.fl(n);
        if fl & k::F_TRY != 0 {
            return Err(bail!());
        }
        let t = self.nty(n)?;
        if fl & k::F_CONST != 0 && self.tl(t)?.size == 0 {
            return self.ins(op::ZST, &[], 0);
        }
        let l = self.tl(t)?;
        let dst = if l.size == 0 { NONE } else { self.ins(op::OBJ, &[l.size, l.align], 32)? };
        if fl & k::F_BLOCK_LABEL != 0 {
            return Err(bail!());
        }
        self.ins(op::NEW_BLOCK, &[], 0)?;
        let tb = self.tb;
        let body = &tb.body;
        let is_stmt = |c: &u32| !matches!(body.kind[*c as usize], k::LIFETIME | k::ATTR);
        let last = body.children(n).filter(is_stmt).last();
        for c in body.children(n).filter(is_stmt) {
            if Some(c) == last && self.nk(c) == k::STMT_EXPR {
                let e = self.kid(c, 0)?;
                let v = self.expr_t(e)?;
                if dst != NONE {
                    let vl = self.tl(v.t)?;
                    self.ins(op::STORE_V, &[dst, v.i, vl.size], 32)?;
                }
            } else {
                self.stmt(c)?;
            }
        }
        if dst == NONE {
            return self.ins(op::ZST, &[], 0);
        }
        self.ins(op::LOAD_V, &[dst, l.size, l.sc], 32)
    }

    pub(super) fn stmt(&mut self, c: u32) -> B<()> {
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

    pub(super) fn let_stmt(&mut self, c: u32) -> B<()> {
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
            let v = self.expr_t(e)?;
            let vl = self.tl(v.t)?;
            self.ins(op::STORE_V, &[pl, v.i, vl.size], 32)?;
        }
        Ok(())
    }
}
