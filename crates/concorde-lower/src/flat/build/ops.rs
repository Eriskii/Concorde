//! The walk's operators and casts: negation and `!`, arithmetic with Rust's checks (their panic blocks), comparisons,
//! `&&`/`||`, numeric and pointer casts (`expr_ops.rs`, `expr_cast.rs` of the lowerer).

use super::{B, Fb, O, Sv, bail};
use crate::expr_ops::{bits, int_info};
use crate::flat::prog::{NO_SC, op};
use concorde_check::ast::{k, lit};
use concorde_codegen::opcodes::*;
use concorde_ty::consts::tk;

fn min_value(ty: u8) -> u64 {
    match ty {
        TY_I8 => 0x80,
        TY_I16 => 0x8000,
        TY_I32 => 0x8000_0000,
        _ => 0x8000_0000_0000_0000,
    }
}

impl Fb<'_, '_, '_> {
    fn tint(&mut self, t: u32) -> Option<(u8, bool)> {
        let (kd, e) = (self.cx.tkind(t), self.cx.ent(t));
        int_info(kd, e)
    }

    /// `f32` and `f64` (`Fx::tfloat`; `f16` and `f128` have their own lowering, which stops the walk).
    fn tfloat(&mut self, t: u32) -> Option<u8> {
        if self.cx.tkind(t) != tk::FLOAT {
            return None;
        }
        match self.cx.ent(t)[1] {
            1 => Some(TY_F32),
            2 => Some(TY_F64),
            _ => None,
        }
    }

    /// `f16` or `f128` (`Fx::is_f16`, `Fx::is_f128`): their arithmetic, comparisons and casts stop the walk.
    pub(super) fn is_half_or_quad(&mut self, t: u32) -> bool {
        self.cx.tkind(t) == tk::FLOAT && matches!(self.cx.ent(t)[1], 0 | 3)
    }

    fn sc_of(&mut self, v: u32, ty: u8) -> B<u32> {
        self.sc(v, ty as u32)
    }

    fn int_conv(&mut self, s: u32, from: u8, to: u8, signed: bool) -> B<u32> {
        self.ins(op::INT_CONV, &[s, from as u32, to as u32, signed as u32], 32)
    }

    pub(super) fn unary(&mut self, n: u32) -> B<u32> {
        let opr = self.fl(n) & 3;
        let c = self.kid(n, 0)?;
        if opr == k::U_NEG
            && let Some(v) = self.neg_lit(c)?
        {
            return Ok(v);
        }
        let v = self.expr_t(c)?;
        let t = v.t;
        if opr == k::U_NEG {
            if self.is_half_or_quad(t) {
                return Err(bail!());
            }
            if let Some(fty) = self.tfloat(t) {
                let a = self.sc_of(v.i, fty)?;
                let d = self.tmp(fty)?;
                self.op(OP_FNEG, fty, 0, O::I(d), O::I(a), O::L(0))?;
                return Ok(d);
            }
            let (ty, _) = self.tint(t).ok_or(bail!())?;
            let a = self.sc_of(v.i, ty)?;
            if ty != TY_I128 {
                let mn = self.konst(ty, min_value(ty))?;
                let pb = self.panic_block("panic_const::panic_const_neg_overflow", &[])?;
                self.jmp_cmp(OP_JMP_EQ, ty, a, mn, pb)?;
            }
            let d = self.tmp(ty)?;
            self.op(OP_NEG, ty, 0, O::I(d), O::I(a), O::L(0))?;
            return Ok(d);
        }
        let (ty, _) = self.tint(t).ok_or(bail!())?;
        let a = self.sc_of(v.i, ty)?;
        let d = self.tmp(ty)?;
        if self.cx.tkind(t) == tk::BOOL {
            let one = self.konst(TY_I8, 1)?;
            self.op(OP_XOR, TY_I8, 0, O::I(d), O::I(a), O::I(one))?;
        } else {
            self.op(OP_NOT, ty, 0, O::I(d), O::I(a), O::L(0))?;
        }
        Ok(d)
    }

    /// `-<integer literal>`: one constant, without an overflow check (`Fx::neg_lit`).
    fn neg_lit(&mut self, opn: u32) -> B<Option<u32>> {
        let mut c = opn;
        while self.nk(c) == k::E_PAREN {
            c = self.kid(c, 0)?;
        }
        if self.nk(c) != k::E_LIT || self.tb.body.lit[c as usize] != lit::INT {
            return Ok(None);
        }
        let t = self.nty(c)?;
        let Some((ty, _)) = self.tint(t) else { return Ok(None) };
        let val = self.tb.body.litval[c as usize];
        if ty == TY_I128 {
            return Err(bail!());
        }
        let mask = if bits(ty) >= 64 { u64::MAX } else { (1u64 << bits(ty)) - 1 };
        Ok(Some(self.konst(ty, val.wrapping_neg() & mask)?))
    }

    fn is_scalar_ty(&mut self, t: u32) -> bool {
        matches!(self.cx.tkind(t), tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::PTR_CONST | tk::PTR_MUT)
    }

    pub(super) fn binary(&mut self, n: u32) -> B<u32> {
        let opr = self.fl(n) & k::F_OP_MASK;
        let (a, b) = (self.kid(n, 0)?, self.kid(n, 1)?);
        if opr == k::B_AND || opr == k::B_OR {
            return self.short_circuit(opr == k::B_AND, a, b);
        }
        let lt = self.ety(a)?;
        let rt = self.ety(b)?;
        if !(self.is_scalar_ty(lt) && self.is_scalar_ty(rt)) {
            return Err(bail!());
        }
        let lv = self.expr_t(a)?;
        let rv = self.expr_t(b)?;
        let sty = self.tl(lt)?.sc;
        if sty == NO_SC {
            return Err(bail!());
        }
        let rty = self.tl(rt)?.sc;
        if rty == NO_SC {
            return Err(bail!());
        }
        let (l, r) = (self.sc(lv.i, sty)?, self.sc(rv.i, rty)?);
        if (k::B_EQ..=k::B_GE).contains(&opr) {
            return self.compare(opr, lt, l, r);
        }
        // An operator on a generic operand without the instantiating crate's overflow checks wraps (`Fx::binary`):
        // the lowerer's only.
        let raw = self.tb.ty[a as usize];
        if raw != 0 && !self.is_scalar_ty(raw) && self.cx.user_ovf == self.cx.inh_ctx {
            return Err(bail!());
        }
        self.arith(opr, lt, l, rt, r)
    }

    fn compare(&mut self, opr: u32, t: u32, l: u32, r: u32) -> B<u32> {
        if self.is_half_or_quad(t) {
            return Err(bail!());
        }
        let d = self.tmp(TY_I8)?;
        if let Some(fty) = self.tfloat(t) {
            let code = match opr {
                k::B_EQ => OP_FCMP_EQ,
                k::B_NE => OP_FCMP_NE,
                k::B_LT => OP_FCMP_LT,
                k::B_LE => OP_FCMP_LE,
                k::B_GT => OP_FCMP_GT,
                _ => OP_FCMP_GE,
            };
            self.op(code, fty, 0, O::I(d), O::I(l), O::I(r))?;
            return Ok(d);
        }
        let (ty, signed) = self.tint(t).ok_or(bail!())?;
        let (code, swap) = match (opr, signed) {
            (k::B_EQ, _) => (OP_ICMP_EQ, false),
            (k::B_NE, _) => (OP_ICMP_NE, false),
            (k::B_LT, false) => (OP_ICMP_ULT, false),
            (k::B_LE, false) => (OP_ICMP_ULE, false),
            (k::B_GT, false) => (OP_ICMP_ULT, true),
            (k::B_GE, false) => (OP_ICMP_ULE, true),
            (k::B_LT, true) => (OP_ICMP_SLT, false),
            (k::B_LE, true) => (OP_ICMP_SLE, false),
            (k::B_GT, true) => (OP_ICMP_SLT, true),
            _ => (OP_ICMP_SLE, true),
        };
        let (x, y) = if swap { (r, l) } else { (l, r) };
        self.op(code, ty, 0, O::I(d), O::I(x), O::I(y))?;
        Ok(d)
    }

    /// `Fx::arith` on two scalars (the shift's right operand has its own type `rt`).
    fn arith(&mut self, opr: u32, lt: u32, l: u32, rt: u32, r: u32) -> B<u32> {
        if self.is_half_or_quad(lt) {
            return Err(bail!());
        }
        if let Some(fty) = self.tfloat(lt) {
            let code = match opr {
                k::B_ADD => OP_FADD,
                k::B_SUB => OP_FSUB,
                k::B_MUL => OP_FMUL,
                k::B_DIV => OP_FDIV,
                _ => return Err(bail!()),
            };
            return self.bin_new(code, fty, l, r);
        }
        let (ty, signed) = self.tint(lt).ok_or(bail!())?;
        if ty == TY_I128 && matches!(opr, k::B_ADD | k::B_SUB | k::B_MUL | k::B_DIV | k::B_REM) {
            return Err(bail!());
        }
        let d = self.tmp(ty)?;
        match opr {
            k::B_ADD | k::B_SUB | k::B_MUL => {
                let code = match (opr, signed) {
                    (k::B_ADD, false) => OP_ADDOVF_U,
                    (k::B_ADD, true) => OP_ADDOVF_S,
                    (k::B_SUB, false) => OP_SUBOVF_U,
                    (k::B_SUB, true) => OP_SUBOVF_S,
                    (_, false) => OP_MULOVF_U,
                    (_, true) => OP_MULOVF_S,
                };
                let p = self.ins(op::PAIR, &[ty as u32], 32)?;
                self.op(code, ty, 0, O::I(p), O::I(l), O::I(r))?;
                let lang = match opr {
                    k::B_ADD => "panic_const::panic_const_add_overflow",
                    k::B_SUB => "panic_const::panic_const_sub_overflow",
                    _ => "panic_const::panic_const_mul_overflow",
                };
                let pb = self.panic_block(lang, &[])?;
                let flag = self.ins(op::FLAG, &[p, ty as u32], 0)?;
                self.jmp_nz(flag, pb)?;
                self.copy(ty, d, p)?;
            }
            k::B_DIV | k::B_REM => {
                let zero = self.konst(ty, 0)?;
                let div = opr == k::B_DIV;
                let lang =
                    if div { "panic_const::panic_const_div_by_zero" } else { "panic_const::panic_const_rem_by_zero" };
                let pb = self.panic_block(lang, &[])?;
                self.jmp_cmp(OP_JMP_EQ, ty, r, zero, pb)?;
                if signed {
                    let m1 = self.konst(ty, u64::MAX)?;
                    let ok = self.new_block()?;
                    self.jmp_cmp(OP_JMP_NE, ty, r, m1, ok)?;
                    let mn = self.konst(ty, min_value(ty))?;
                    let lang = if div {
                        "panic_const::panic_const_div_overflow"
                    } else {
                        "panic_const::panic_const_rem_overflow"
                    };
                    let pb = self.panic_block(lang, &[])?;
                    self.jmp_cmp(OP_JMP_EQ, ty, l, mn, pb)?;
                    self.enter(ok)?;
                }
                let code = match (div, signed) {
                    (true, false) => OP_UDIV,
                    (true, true) => OP_SDIV,
                    (false, false) => OP_UREM,
                    (false, true) => OP_SREM,
                };
                self.op(code, ty, 0, O::I(d), O::I(l), O::I(r))?;
            }
            k::B_SHL | k::B_SHR => {
                let (rty, _) = self.tint(rt).ok_or(bail!())?;
                if rty != TY_I128 {
                    let lim = self.konst(rty, (bits(ty) - 1) as u64)?;
                    let lang = if opr == k::B_SHL {
                        "panic_const::panic_const_shl_overflow"
                    } else {
                        "panic_const::panic_const_shr_overflow"
                    };
                    let pb = self.panic_block(lang, &[])?;
                    self.jmp_cmp(OP_JMP_ULT, rty, lim, r, pb)?;
                }
                if ty == TY_I128 {
                    return Err(bail!());
                }
                let r2 = self.int_conv(r, rty, if rty == TY_I128 { TY_I64 } else { ty }, false)?;
                let code = if opr == k::B_SHL {
                    OP_SHL
                } else if signed {
                    OP_ASHR
                } else {
                    OP_LSHR
                };
                self.op(code, ty, 0, O::I(d), O::I(l), O::I(r2))?;
            }
            k::B_BITAND => self.op(OP_AND, ty, 0, O::I(d), O::I(l), O::I(r))?,
            k::B_BITOR => self.op(OP_OR, ty, 0, O::I(d), O::I(l), O::I(r))?,
            k::B_BITXOR => self.op(OP_XOR, ty, 0, O::I(d), O::I(l), O::I(r))?,
            _ => return Err(bail!()),
        }
        Ok(d)
    }

    /// `Fx::assign_op` on scalars (an overloaded one stops the walk).
    pub(super) fn assign_op(&mut self, n: u32) -> B<u32> {
        let opr = self.fl(n) & k::F_OP_MASK;
        let (a, b) = (self.kid(n, 0)?, self.kid(n, 1)?);
        let lt = self.ety(a)?;
        let rt = self.ety(b)?;
        // (`Fx::assign_op`: builtin only where the checker saw scalars.)
        let (raw_a, raw_b) = (self.tb.ty[a as usize], self.tb.ty[b as usize]);
        if !(self.is_scalar_ty(lt) && self.is_scalar_ty(rt) && self.is_scalar_ty(raw_a) && self.is_scalar_ty(raw_b)) {
            return Err(bail!());
        }
        let rv = self.expr_t(b)?;
        let sty = self.tl(lt)?.sc;
        if sty == NO_SC {
            return Err(bail!());
        }
        let rty = self.tl(rt)?.sc;
        if rty == NO_SC {
            return Err(bail!());
        }
        let r = self.sc(rv.i, rty)?;
        let pl = self.place_adj(a)?;
        let l = self.ld(pl.i, sty as u8)?;
        let d = self.arith(opr, lt, l, rt, r)?;
        let ty = self.result_sc(lt)?;
        self.st(pl.i, ty, d)?;
        self.ins(op::ZST, &[], 0)
    }

    /// The IR type of `arith`'s result for a left operand of type `lt`.
    fn result_sc(&mut self, lt: u32) -> B<u8> {
        if let Some(f) = self.tfloat(lt) {
            return Ok(f);
        }
        Ok(self.tint(lt).ok_or(bail!())?.0)
    }

    /// `a && b`, `a || b`: the right side only when it decides.
    fn short_circuit(&mut self, is_and: bool, l: u32, r: u32) -> B<u32> {
        let res = self.tmp(TY_I8)?;
        let lv = self.expr_t(l)?;
        let ls = self.sc_of(lv.i, TY_I8)?;
        self.copy(TY_I8, res, ls)?;
        let (rhs, done) = (self.new_block()?, self.new_block()?);
        if is_and {
            self.jmp_nz(ls, rhs)?;
        } else {
            self.jmp_z(ls, rhs)?;
        }
        self.goto(done)?;
        self.place(rhs)?;
        let rv = self.expr_t(r)?;
        let rs = self.sc_of(rv.i, TY_I8)?;
        self.copy(TY_I8, res, rs)?;
        self.enter(done)?;
        Ok(res)
    }

    /// `Fx::cast`: numeric conversions and pointer casts (unsizing, enum and fn-item casts stop the walk).
    pub(super) fn cast(&mut self, n: u32) -> B<u32> {
        let e = self.kid(n, 0)?;
        let v = self.expr_t(e)?;
        let (st, tt) = (v.t, self.nty(n)?);
        if st == tt {
            return Ok(v.i);
        }
        let (sk, tk_) = (self.cx.tkind(st), self.cx.tkind(tt));
        if matches!(sk, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
            && matches!(tk_, tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT)
        {
            let (fp, tp) = (self.cx.pointee(st).ok_or(bail!())?, self.cx.pointee(tt).ok_or(bail!())?);
            if self.cx.is_unsized(tp) && !self.cx.is_unsized(fp) || self.cx.is_upcast(fp, tp) {
                return Err(bail!());
            }
            let (fat_s, fat_t) = (self.cx.is_fat(st), self.cx.is_fat(tt));
            if fat_s && !fat_t {
                // `ptr_parts`: the data pointer (and the metadata, loaded and unused).
                let pl = self.deref_place(v, tp)?;
                let thin = self.thin(pl)?;
                return self.ins(op::BORROW, &[thin], 0);
            }
            return Ok(v.i);
        }
        if sk == tk::ADT || sk == tk::FN_DEF {
            return Err(bail!());
        }
        // `Fx::scalar_cast`: `f128`, then `f16`, have their own casts.
        if self.is_half_or_quad(st) || self.is_half_or_quad(tt) {
            return Err(bail!());
        }
        let (sfl, tfl) = (self.tfloat(st), self.tfloat(tt));
        let sint = self.tint(st);
        let tint = self.tint(tt);
        let src = self.tl(st)?.sc;
        if src == NO_SC {
            return Err(bail!());
        }
        let s = self.sc(v.i, src)?;
        match (sint, sfl, tint, tfl) {
            (Some((a, sg)), _, Some((b, _)), _) => self.int_conv(s, a, b, sg),
            // `i128` to and from floats: through compiler-rt (`wide_ops.rs`).
            (Some((TY_I128, _)), _, _, Some(_)) | (_, Some(_), Some((TY_I128, _)), _) => Err(bail!()),
            (Some((a, sg)), _, _, Some(f)) => {
                let d = self.tmp(f)?;
                let s2 = if a == TY_I8 || a == TY_I16 || a == TY_I32 { self.int_conv(s, a, TY_I64, sg)? } else { s };
                self.op(if sg { OP_SITOFP } else { OP_UITOFP }, f, TY_I64 as u16, O::I(d), O::I(s2), O::L(0))?;
                Ok(d)
            }
            (_, Some(f), Some((b, sg)), _) => self.float_to_int(s, f, b, sg),
            (_, Some(_), _, Some(b)) => {
                let d = self.tmp(b)?;
                self.op(if b == TY_F64 { OP_FPEXT } else { OP_FPTRUNC }, b, 0, O::I(d), O::I(s), O::L(0))?;
                Ok(d)
            }
            _ => Err(bail!()),
        }
    }

    /// The place `pl` of a fat pointer's pointee without its metadata (the thin pointer `ptr_parts` gives).
    fn thin(&mut self, pl: Sv) -> B<u32> {
        self.ins(op::FIELD, &[pl.i, 0, 0], 0)
    }

    /// Float to integer, saturating at the narrow type's range (`FPTOSI`/`FPTOUI` saturate at 64 bits).
    fn float_to_int(&mut self, s: u32, f: u8, b: u8, sg: bool) -> B<u32> {
        let w = if matches!(b, TY_I8 | TY_I16 | TY_I32) { TY_I64 } else { b };
        let d = self.tmp(w)?;
        self.op(if sg { OP_FPTOSI } else { OP_FPTOUI }, w, (f == TY_F64) as u16, O::I(d), O::I(s), O::L(0))?;
        if w == b {
            return Ok(d);
        }
        let nb = bits(b);
        let (mx, mn): (u64, u64) =
            if sg { ((1u64 << (nb - 1)) - 1, (-(1i64 << (nb - 1))) as u64) } else { ((1u64 << nb) - 1, 0) };
        let (cmx, cmn) = (self.konst(TY_I64, mx)?, self.konst(TY_I64, mn)?);
        let lt = if sg { OP_JMP_SLT } else { OP_JMP_ULT };
        let (hi, lo, done) = (self.new_block()?, self.new_block()?, self.new_block()?);
        self.jmp_cmp(lt, TY_I64, cmx, d, hi)?;
        if sg {
            self.jmp_cmp(lt, TY_I64, d, cmn, lo)?;
        }
        self.goto(done)?;
        self.place(hi)?;
        self.copy(TY_I64, d, cmx)?;
        self.goto(done)?;
        self.place(lo)?;
        self.copy(TY_I64, d, cmn)?;
        self.goto(done)?;
        self.place(done)?;
        self.int_conv(d, w, b, sg)
    }
}
