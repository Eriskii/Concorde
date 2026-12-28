//! Operators: arithmetic with Rust's checks, comparisons, casts, assignments, references.

use crate::R;
use crate::expr::V;
use crate::fx::{Fx, Pl};
use crate::place::tsize;
use concorde_check::ast::k;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

/// `(IR type, signed)` of an integer-like Rust type; bool, char and pointers count as unsigned.
pub fn int_info(kind: u32, e: [u32; 4]) -> Option<(u8, bool)> {
    let w = |i: u32| match i {
        0 => TY_I8,
        1 => TY_I16,
        2 => TY_I32,
        3 => TY_I64,
        4 => TY_I128,
        _ => TY_I64,
    };
    match kind {
        tk::INT => Some((w(e[1]), true)),
        tk::UINT => Some((w(e[1]), false)),
        tk::BOOL => Some((TY_I8, false)),
        tk::CHAR => Some((TY_I32, false)),
        tk::PTR_CONST | tk::PTR_MUT | tk::FN_PTR => Some((TY_I64, false)),
        _ => None,
    }
}

pub fn bits(ty: u8) -> u32 {
    tsize(ty) * 8
}

/// The smallest value of a signed integer IR type, as its bits.
pub(crate) fn min_value(ty: u8) -> u64 {
    match ty {
        TY_I8 => 0x80,
        TY_I16 => 0x8000,
        TY_I32 => 0x8000_0000,
        _ => 0x8000_0000_0000_0000,
    }
}

impl Fx<'_, '_, '_> {
    pub fn int_conv(&mut self, s: Slot, from: u8, to: u8, signed: bool) -> Slot {
        if from == to || (from == TY_I64 && to == TY_I64) {
            return s;
        }
        if tsize(to) < tsize(from) && s + tsize(to) > crate::place::reach(to) {
            // `Trunc` reads its source at the narrow width (its low bytes): out of that width's direct reach, load
            // them through the slot's address instead.
            return self.ld(Pl { b: crate::fx::Base::Fr(s), off: 0, meta: None }, to);
        }
        let d = self.tmp(to);
        if tsize(to) > tsize(from) {
            self.b.op(if signed { OP_SEXT } else { OP_ZEXT }, to, from as u16, d, s, 0);
        } else {
            self.b.op(OP_TRUNC, to, 0, d, s, 0);
        }
        d
    }

    pub fn unary(&mut self, n: u32) -> R<V> {
        let op = self.fl(n) & 3;
        if op == k::U_NEG
            && let Some(v) = self.neg_lit(self.kids(n)[0])?
        {
            return Ok(v);
        }
        let (v, t) = self.expr_t(self.kids(n)[0])?;
        // An overloaded `-` / `!`: `Neg::neg`, `Not::not` of a struct or enum or a reference (`!ip`, `-vector`, `-&x`).
        if matches!(self.cx.tkind(t), tk::ADT | tk::REF | tk::REF_MUT) {
            let (tr, name) =
                if op == k::U_NEG { (self.cx.sess.lang.neg, "neg") } else { (self.cx.sess.lang.not, "not") };
            let f = self.cx.trait_fn(tr, name)?;
            let ret = self.nty(n)?;
            return self.call_def(f, vec![t], vec![(v, t)], ret);
        }
        if op == k::U_NEG {
            if self.is_f16(t) {
                return self.neg_f16(v);
            }
            if self.is_f128(t) {
                return self.neg_f128(v);
            }
            if let Some(fty) = self.cx.tfloat(t) {
                let a = self.sc(v, fty)?;
                let d = self.take_sc_dest(n, fty);
                self.b.op(OP_FNEG, fty, 0, d, a, 0);
                return Ok(V::Sc(d, fty));
            }
            let (ty, _) = self.cx.tint(t).ok_or("neg of a non-number")?;
            let a = self.sc(v, ty)?;
            if ty != TY_I128 && self.cx.ovf {
                let mn = self.konst(ty, min_value(ty));
                let pb = self.panic_block("panic_const::panic_const_neg_overflow", &[]);
                self.b.jmp_cmp(OP_JMP_EQ, ty, a, mn, pb);
            }
            let d = self.take_sc_dest(n, ty);
            self.b.op(OP_NEG, ty, 0, d, a, 0);
            return Ok(V::Sc(d, ty));
        }
        let (ty, _) = self.cx.tint(t).ok_or("`!` of a non-integer")?;
        let a = self.sc(v, ty)?;
        let d = self.take_sc_dest(n, ty);
        if self.cx.tkind(t) == tk::BOOL {
            self.b.imm(OP_XORI, TY_I8, d, a, 1);
        } else {
            self.b.op(OP_NOT, ty, 0, d, a, 0);
        }
        Ok(V::Sc(d, ty))
    }

    /// `-<integer literal>` (through parentheses) is one negative constant, as rustc folds it (THIR's `Literal { neg:
    /// true }`): no overflow check, so `-2147483648i32` and `-128i8` are their type's minimum.
    fn neg_lit(&mut self, op: u32) -> R<Option<V>> {
        let mut c = op;
        while self.nk(c) == k::E_PAREN {
            c = self.kids(c)[0];
        }
        if self.nk(c) != k::E_LIT || self.tb.body.lit[c as usize] != concorde_check::ast::lit::INT {
            return Ok(None);
        }
        let t = self.nty(c)?;
        let Some((ty, _)) = self.cx.tint(t) else { return Ok(None) };
        let val = self.tb.body.litval[c as usize];
        if ty == TY_I128 {
            let v = self.lit128(c).unwrap_or(val as u128);
            return Ok(Some(V::Sc(self.konst128(v.wrapping_neg()), ty)));
        }
        let mask = if bits(ty) >= 64 { u64::MAX } else { (1u64 << bits(ty)) - 1 };
        Ok(Some(V::Sc(self.konst(ty, val.wrapping_neg() & mask), ty)))
    }

    /// Returns the masked `u64` value of an unadjusted integer literal (through unadjusted parentheses) for direct
    /// immediate arithmetic/shift/division emission (zero side effects).
    fn int_lit_u64(&self, mut n: u32, ty: u8) -> Option<u64> {
        while self.nk(n) == k::E_PAREN && !self.tb.adj.contains_key(&n) {
            n = self.kids(n)[0];
        }
        if self.nk(n) != k::E_LIT
            || self.tb.body.lit[n as usize] != concorde_check::ast::lit::INT
            || self.tb.adj.contains_key(&n)
        {
            return None;
        }
        let val = self.tb.body.litval[n as usize];
        let mask = if bits(ty) >= 64 { u64::MAX } else { (1u64 << bits(ty)) - 1 };
        Some(val & mask)
    }

    /// Returns the masked `u32` value of an unadjusted integer literal (through unadjusted parentheses) for direct
    /// `OP_ADDI`/`OP_SUBI`/`OP_ANDI`/`OP_ORI` emission.
    fn int_lit_u32(&self, n: u32, ty: u8) -> Option<u32> {
        self.int_lit_u64(n, ty).filter(|&v| v <= u32::MAX as u64).map(|v| v as u32)
    }

    /// Returns `(ir_ty, signed, imm)` if `op` with literal `rhs` can emit panic-free const div/rem/shift.
    fn const_div_rem_shift_args(&mut self, op: u32, lt: u32, rt: u32, rhs: u32) -> Option<(u8, bool, u64)> {
        if !matches!(op, k::B_DIV | k::B_REM | k::B_SHL | k::B_SHR)
            || (lt != rt && !matches!(op, k::B_SHL | k::B_SHR))
        {
            return None;
        }
        let (ty, signed) = self.cx.tint(lt).filter(|&(t, _)| t <= TY_I64)?;
        let (rty, _) = self.cx.tint(rt).filter(|&(t, _)| t <= TY_I64)?;
        let imm = self.int_lit_u64(rhs, rty)?;
        let ok = match op {
            k::B_SHL | k::B_SHR => imm < bits(ty) as u64,
            k::B_DIV | k::B_REM => {
                let all_ones = if bits(ty) >= 64 { u64::MAX } else { (1u64 << bits(ty)) - 1 };
                imm != 0 && (!signed || imm != all_ones)
            }
            _ => false,
        };
        ok.then_some((ty, signed, imm))
    }

    /// Emits panic-free constant division, remainder (with power-of-two `OP_LSHRI`/`OP_ANDI` strength reduction for
    /// unsigned), or shift (`OP_SHLI`/`OP_LSHRI`/`OP_ASHRI`) directly into `d`. Caller must check
    /// `Self::const_div_rem_shift_ok(op, ty, signed, imm)` first.
    fn emit_const_div_rem_shift(&mut self, op: u32, ty: u8, signed: bool, d: Slot, l: Slot, imm: u64) {
        match op {
            k::B_SHL | k::B_SHR => {
                if imm == 0 {
                    self.b.copy(ty, d, l);
                } else {
                    let code = if op == k::B_SHL {
                        OP_SHLI
                    } else if signed {
                        OP_ASHRI
                    } else {
                        OP_LSHRI
                    };
                    self.b.imm(code, ty, d, l, imm as u32);
                }
            }
            k::B_DIV | k::B_REM => {
                if !signed && imm.is_power_of_two() {
                    if op == k::B_DIV {
                        if imm == 1 {
                            self.b.copy(ty, d, l);
                        } else {
                            self.b.imm(OP_LSHRI, ty, d, l, imm.trailing_zeros());
                        }
                    } else if imm == 1 {
                        self.b.konst(ty, d, 0);
                    } else if imm - 1 < 65536 {
                        self.b.imm(OP_ANDI, ty, d, l, (imm - 1) as u32);
                    } else {
                        let m = self.konst(ty, imm - 1);
                        self.b.bin(OP_AND, ty, d, l, m);
                    }
                } else {
                    let c = self.konst(ty, imm);
                    let code = match (op == k::B_DIV, signed) {
                        (true, false) => OP_UDIV,
                        (true, true) => OP_SDIV,
                        (false, false) => OP_UREM,
                        (false, true) => OP_SREM,
                    };
                    self.b.bin(code, ty, d, l, c);
                }
            }
            _ => unreachable!(),
        }
    }

    /// `l op r` on two scalars of the same type (the shift's right operand has its own type).
    pub fn arith(&mut self, op: u32, lt: u32, l: Slot, rt: u32, r: Slot) -> R<V> {
        self.arith_into(op, lt, l, rt, r, None)
    }

    fn arith_into(&mut self, op: u32, lt: u32, l: Slot, rt: u32, r: Slot, dst: Option<Slot>) -> R<V> {
        if self.is_f16(lt) {
            return self.arith_f16(op, l, r);
        }
        if self.is_f128(lt) {
            return self.arith_f128(op, l, r);
        }
        if let Some(fty) = self.cx.tfloat(lt) {
            let code = match op {
                k::B_ADD => OP_FADD,
                k::B_SUB => OP_FSUB,
                k::B_MUL => OP_FMUL,
                k::B_DIV => OP_FDIV,
                // `%` is C's `fmod` (LLVM's `frem`).
                k::B_REM => {
                    let imp = self.import_c(if fty == TY_F32 { "fmodf" } else { "fmod" });
                    self.b.op(OP_ARGF, fty, 0, 0, l, 0);
                    self.b.op(OP_ARGF, fty, 1, 0, r, 0);
                    self.b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
                    let d = dst.unwrap_or_else(|| self.tmp(fty));
                    self.b.op(OP_RETVALF, fty, 0, d, 0, 0);
                    return Ok(V::Sc(d, fty));
                }
                _ => return Err("float operator".into()),
            };
            let d = dst.unwrap_or_else(|| self.tmp(fty));
            self.b.bin(code, fty, d, l, r);
            return Ok(V::Sc(d, fty));
        }
        let (ty, signed) = self.cx.tint(lt).ok_or_else(|| format!("arithmetic on {}", self.cx.show(lt)))?;
        if ty == TY_I128 && matches!(op, k::B_ADD | k::B_SUB | k::B_MUL | k::B_DIV | k::B_REM) {
            return self.arith128(op, signed, l, r);
        }
        let d = dst.unwrap_or_else(|| self.tmp(ty));
        match op {
            // Without overflow checks (`Cx::ovf`): wrapping.
            k::B_ADD | k::B_SUB | k::B_MUL if ty != TY_I128 && !self.cx.ovf => {
                let code = match op {
                    k::B_ADD => OP_ADD,
                    k::B_SUB => OP_SUB,
                    _ => OP_MUL,
                };
                self.b.bin(code, ty, d, l, r);
            }
            k::B_ADD | k::B_SUB | k::B_MUL if ty != TY_I128 => {
                let code = match (op, signed) {
                    (k::B_ADD, false) => OP_ADDOVF_U,
                    (k::B_ADD, true) => OP_ADDOVF_S,
                    (k::B_SUB, false) => OP_SUBOVF_U,
                    (k::B_SUB, true) => OP_SUBOVF_S,
                    (_, false) => OP_MULOVF_U,
                    (_, true) => OP_MULOVF_S,
                };
                let p = self.b.pair_slot(ty);
                self.b.bin(code, ty, p, l, r);
                let lang = match op {
                    k::B_ADD => "panic_const::panic_const_add_overflow",
                    k::B_SUB => "panic_const::panic_const_sub_overflow",
                    _ => "panic_const::panic_const_mul_overflow",
                };
                let pb = self.panic_block(lang, &[]);
                self.b.jmp_nz(p + tsize(ty), pb);
                self.b.copy(ty, d, p);
            }
            k::B_DIV | k::B_REM => {
                let zero = self.konst(ty, 0);
                let div = op == k::B_DIV;
                let lang =
                    if div { "panic_const::panic_const_div_by_zero" } else { "panic_const::panic_const_rem_by_zero" };
                let pb = self.panic_block(lang, &[]);
                self.b.jmp_cmp(OP_JMP_EQ, ty, r, zero, pb);
                if signed {
                    let m1 = self.konst(ty, u64::MAX);
                    let ok = self.b.new_block();
                    self.b.jmp_cmp(OP_JMP_NE, ty, r, m1, ok);
                    let mn = self.konst(ty, min_value(ty));
                    let lang = if div {
                        "panic_const::panic_const_div_overflow"
                    } else {
                        "panic_const::panic_const_rem_overflow"
                    };
                    let pb = self.panic_block(lang, &[]);
                    self.b.jmp_cmp(OP_JMP_EQ, ty, l, mn, pb);
                    self.enter(ok);
                }
                let code = match (op == k::B_DIV, signed) {
                    (true, false) => OP_UDIV,
                    (true, true) => OP_SDIV,
                    (false, false) => OP_UREM,
                    (false, true) => OP_SREM,
                };
                self.b.bin(code, ty, d, l, r);
            }
            k::B_SHL | k::B_SHR => {
                let (rty, _) = self.cx.tint(rt).ok_or("shift amount")?;
                // Without overflow checks (`Cx::ovf`) the amount is taken modulo the width (rustc's `Shl`/`Shr`).
                let r = if self.cx.ovf {
                    r
                } else if rty == TY_I128 {
                    let lo = self.tmp(TY_I64);
                    self.b.copy(TY_I64, lo, r);
                    let m = self.konst(TY_I64, (bits(ty) - 1) as u64);
                    let d = self.konst128(0);
                    self.b.bin(OP_AND, TY_I64, d, lo, m);
                    d
                } else {
                    let m = self.konst(rty, (bits(ty) - 1) as u64);
                    self.b.bin_new(OP_AND, rty, r, m)
                };
                if rty != TY_I128 && self.cx.ovf {
                    let lim = self.konst(rty, (bits(ty) - 1) as u64);
                    let lang = if op == k::B_SHL {
                        "panic_const::panic_const_shl_overflow"
                    } else {
                        "panic_const::panic_const_shr_overflow"
                    };
                    let pb = self.panic_block(lang, &[]);
                    self.b.jmp_cmp(OP_JMP_ULT, rty, lim, r, pb);
                }
                if ty == TY_I128 {
                    let v = self.shift128(op == k::B_SHL, signed, l, r, rty);
                    return Ok(V::Sc(v, ty));
                }
                let r2 = if rty == TY_I128 {
                    self.int_conv(r, rty, TY_I64, false)
                } else {
                    self.int_conv(r, rty, ty, false)
                };
                let code = if op == k::B_SHL {
                    OP_SHL
                } else if signed {
                    OP_ASHR
                } else {
                    OP_LSHR
                };
                self.b.bin(code, ty, d, l, r2);
            }
            k::B_BITAND => self.b.bin(OP_AND, ty, d, l, r),
            k::B_BITOR => self.b.bin(OP_OR, ty, d, l, r),
            k::B_BITXOR => self.b.bin(OP_XOR, ty, d, l, r),
            _ => return Err(format!("operator {op}")),
        }
        Ok(V::Sc(d, ty))
    }

    pub fn compare(&mut self, op: u32, t: u32, l: Slot, r: Slot) -> R<V> {
        self.compare_into(op, t, l, r, None)
    }

    fn compare_into(&mut self, op: u32, t: u32, l: Slot, r: Slot, dst: Option<Slot>) -> R<V> {
        if self.is_f16(t) {
            let (a, b) = (self.half_to(l, TY_F32), self.half_to(r, TY_F32));
            return self.compare_into(op, concorde_ty::consts::ty::FLOAT0 + 1, a, b, dst);
        }
        if self.is_f128(t) {
            return self.compare_f128(op, l, r);
        }
        let d = dst.unwrap_or_else(|| self.tmp(TY_I8));
        if let Some(fty) = self.cx.tfloat(t) {
            let code = match op {
                k::B_EQ => OP_FCMP_EQ,
                k::B_NE => OP_FCMP_NE,
                k::B_LT => OP_FCMP_LT,
                k::B_LE => OP_FCMP_LE,
                k::B_GT => OP_FCMP_GT,
                _ => OP_FCMP_GE,
            };
            self.b.bin(code, fty, d, l, r);
            return Ok(V::Sc(d, TY_I8));
        }
        let (ty, signed) = self.cx.tint(t).ok_or_else(|| format!("comparison of {}", self.cx.show(t)))?;
        let (code, swap) = match (op, signed) {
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
        let (a, b) = if swap { (r, l) } else { (l, r) };
        self.b.bin(code, ty, d, a, b);
        Ok(V::Sc(d, TY_I8))
    }

    pub fn binary(&mut self, n: u32) -> R<V> {
        let op = self.fl(n) & k::F_OP_MASK;
        let kids = self.kids(n);
        if op == k::B_AND || op == k::B_OR {
            return self.short_circuit(n, op == k::B_AND, kids[0], kids[1]);
        }
        let lt = self.ety(kids[0])?;
        let rt = self.ety(kids[1])?;
        if !(self.cx.is_scalar_ty(lt) && self.cx.is_scalar_ty(rt)) {
            return self.overloaded_binary(n, op, kids[0], kids[1], lt, rt);
        }
        // Direct immediate fast-path: emit `OP_ADDI`/`OP_SUBI` (unchecked `TY_I8..=TY_I64`, `imm <= u32::MAX`) and
        // `OP_ANDI`/`OP_ORI`/`OP_XORI` (`TY_I8..=TY_I64`, `imm < 256` for `TY_I8`, `< 65536` otherwise) without
        // allocating a temp slot + `OP_CONST`.
        if lt == rt
            && matches!(op, k::B_ADD | k::B_SUB | k::B_BITAND | k::B_BITOR | k::B_BITXOR)
            && let Some((ty, _)) = self.cx.tint(lt)
            && ty <= TY_I64
        {
            let raw = self.tb.ty[kids[0] as usize];
            let ovf = if raw != 0 && !self.cx.is_scalar_ty(raw) {
                self.cx.user_ovf != self.cx.inh_ctx
            } else {
                self.cx.ovf
            };
            let bit_lim = if ty == TY_I8 { 255 } else { 65535 };
            let (code, lim) = match op {
                k::B_ADD if !ovf => (OP_ADDI, u32::MAX),
                k::B_SUB if !ovf => (OP_SUBI, u32::MAX),
                k::B_BITAND => (OP_ANDI, bit_lim),
                k::B_BITOR => (OP_ORI, bit_lim),
                k::B_BITXOR => (OP_XORI, bit_lim),
                _ => (0, 0),
            };
            if code != 0
                && let Some((other, imm)) = self
                    .int_lit_u32(kids[1], ty)
                    .filter(|&v| v <= lim)
                    .map(|imm| (kids[0], imm))
                    .or_else(|| {
                        (op != k::B_SUB)
                            .then(|| self.int_lit_u32(kids[0], ty).filter(|&v| v <= lim).map(|imm| (kids[1], imm)))
                            .flatten()
                    })
            {
                let (ov, _) = self.expr_t(other)?;
                let s = self.sc(ov, ty)?;
                let d = self.take_sc_dest(n, ty);
                self.b.imm(code, ty, d, s, imm);
                return Ok(V::Sc(d, ty));
            }
        }
        if let Some((ty, signed, imm)) = self.const_div_rem_shift_args(op, lt, rt, kids[1]) {
            let (lv, _) = self.expr_t(kids[0])?;
            let l = self.sc(lv, ty)?;
            let d = self.take_sc_dest(n, ty);
            self.emit_const_div_rem_shift(op, ty, signed, d, l, imm);
            return Ok(V::Sc(d, ty));
        }
        let (lv, _) = self.expr_t(kids[0])?;
        let (rv, _) = self.expr_t(kids[1])?;
        // Fat raw pointers compare as (address, metadata) pairs, the address first.
        if (k::B_EQ..=k::B_GE).contains(&op) && self.cx.is_fat(lt) && self.cx.is_fat(rt) {
            let (la, lm) = self.ptr_parts(lv, lt)?;
            let (ra, rm) = self.ptr_parts(rv, rt)?;
            let (lm, rm) = (lm.ok_or("fat pointer without metadata")?, rm.ok_or("fat pointer without metadata")?);
            let u = concorde_ty::consts::ty::UINT0 + 5;
            let ea = self.b.cmp_new(OP_ICMP_EQ, TY_I64, la, ra);
            let by_meta = self.compare(op, u, lm, rm)?;
            let by_addr = self.compare(op, u, la, ra)?;
            let (bm, ba) = (self.sc(by_meta, TY_I8)?, self.sc(by_addr, TY_I8)?);
            let res = self.tmp(TY_I8);
            let (eq_blk, ne_blk, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
            self.b.jmp_nz(ea, eq_blk);
            self.goto(ne_blk);
            self.b.place(eq_blk);
            self.b.copy(TY_I8, res, bm);
            self.goto(done);
            self.b.place(ne_blk);
            // Different addresses: `==` is false, `!=` true, the others order by address.
            if op == k::B_EQ || op == k::B_NE {
                self.set_flag(res, (op == k::B_NE) as u64);
            } else {
                self.b.copy(TY_I8, res, ba);
            }
            self.goto(done);
            self.b.place(done);
            return Ok(V::Sc(res, TY_I8));
        }
        let sty = self.tl(lt)?.sc.ok_or("scalar")?;
        let rty = self.tl(rt)?.sc.ok_or("scalar")?;
        let (l, r) = (self.sc(lv, sty)?, self.sc(rv, rty)?);
        if (k::B_EQ..=k::B_GE).contains(&op) {
            let dst = self.take_sc_dest_opt(n, TY_I8);
            return self.compare_into(op, lt, l, r, dst);
        }
        let dst = self.take_sc_dest_opt(n, sty);
        // An operator on a generic operand (`a + b` with `T: Add`, here `T = u8`) is a call of `<u8 as Add>::add` in
        // rustc's MIR, whose `#[rustc_inherit_overflow_checks]` takes the instantiating crate's overflow checks
        // (`Cx::inherit_ctx`), not those of the crate that defines this fn.
        let raw = self.tb.ty[kids[0] as usize];
        if raw != 0 && !self.cx.is_scalar_ty(raw) {
            let own = std::mem::replace(&mut self.cx.ovf, self.cx.user_ovf != self.cx.inh_ctx);
            let v = self.arith_into(op, lt, l, rt, r, dst);
            self.cx.ovf = own;
            return v;
        }
        self.arith_into(op, lt, l, rt, r, dst)
    }

    /// Flattens a contiguous same-operator `&&` or `||` chain (through `E_PAREN`, stopping at any node with
    /// adjustments or coercions) left-to-right so `((a && b) && c) && d` compiles to a single short-circuit cascade
    /// instead of chained `bool` phis + redundant `tst + b.eq` hops on mismatch.
    fn collect_short_circuit_chain(&self, c: u32, op_kind: u32, out: &mut Vec<u32>) {
        flatten_short_circuit_chain(
            c,
            op_kind,
            |n| self.nk(n),
            |n| self.fl(n),
            |n| {
                let ks = self.kids(n);
                (ks[0], ks.get(1).copied().unwrap_or(0))
            },
            |n| self.tb.adj.get(&n).is_some_and(|a| !a.is_empty()) || self.tb.coerce_to.contains_key(&n),
            out,
        );
    }

    /// Whether `c` is a pure boolean `&&`/`||`/`!` tree (no adjustments/coercions) that `cond_jump` can route
    /// directly without materializing an intermediate `bool` temp.
    pub(crate) fn is_pure_bool_branch(&mut self, mut c: u32) -> R<bool> {
        loop {
            if self.tb.adj.get(&c).is_some_and(|a| !a.is_empty()) || self.tb.coerce_to.contains_key(&c) {
                return Ok(false);
            }
            match self.nk(c) {
                k::E_PAREN => c = self.kids(c)[0],
                k::E_BINARY if matches!(self.fl(c) & k::F_OP_MASK, k::B_AND | k::B_OR) => return Ok(true),
                k::E_UNARY if (self.fl(c) & 3) == k::U_NOT => {
                    let kid = self.kids(c)[0];
                    if self.tb.adj.get(&kid).is_some_and(|a| !a.is_empty()) || self.tb.coerce_to.contains_key(&kid) {
                        return Ok(false);
                    }
                    let tc = self.nty(c)?;
                    let tk = self.nty(kid)?;
                    return Ok(self.cx.tkind(tc) == tk::BOOL && self.cx.tkind(tk) == tk::BOOL);
                }
                _ => return Ok(false),
            }
        }
    }

    /// `l && r`, `l || r`. Each operand is a terminating scope (rustc): its temporaries are dropped right after it.
    /// Flattens chains (`a && b && c && d`, `(a || b) && c`) into a single `short_blk` + `done` block so mismatching
    /// clauses jump straight to `short_blk` with zero intermediate `bool` phis or redundant `tst + b.eq` hops.
    fn short_circuit(&mut self, n: u32, is_and: bool, l: u32, r: u32) -> R<V> {
        let op_kind = if is_and { k::B_AND } else { k::B_OR };
        let mut clauses = Vec::with_capacity(4);
        self.collect_short_circuit_chain(l, op_kind, &mut clauses);
        self.collect_short_circuit_chain(r, op_kind, &mut clauses);

        let res = self.take_sc_dest(n, TY_I8);
        let short_blk = self.b.new_block();
        let done = self.b.new_block();

        let last = clauses.pop().expect("short_circuit has >= 2 clauses");
        for c in clauses {
            if self.is_pure_bool_branch(c)? {
                let next = self.b.new_block();
                if is_and {
                    self.cond_jump_fall(c, next, short_blk, true)?;
                } else {
                    self.cond_jump_fall(c, short_blk, next, false)?;
                }
                self.b.place(next);
            } else {
                let mark = self.temps.len();
                let (v, _) = self.expr_t(c)?;
                let s = self.sc(v, TY_I8)?;
                self.flush_temps(mark)?;
                if is_and {
                    self.b.jmp_z(s, short_blk);
                } else {
                    self.b.jmp_nz(s, short_blk);
                }
            }
        }

        let mark = self.temps.len();
        let (rv, _) = self.expr_t(last)?;
        let rs = self.sc(rv, TY_I8)?;
        self.b.copy(TY_I8, res, rs);
        self.flush_temps(mark)?;
        self.goto(done);

        self.b.place(short_blk);
        self.b.konst(TY_I8, res, u64::from(!is_and));
        self.enter(done);
        Ok(V::Sc(res, TY_I8))
    }

    pub fn assign(&mut self, n: u32) -> R<V> {
        let kids = self.kids(n);
        if self.is_assignee_pattern(kids[0]) {
            return self.destructure_assign(kids[0], kids[1]);
        }
        let (v, t) = self.expr_t(kids[1])?;
        let tl = self.tl(t)?;
        let (pl, pt) = self.place_adj(kids[0])?;
        let mut v = v;
        let local =
            self.nk(kids[0]) == k::E_PATH && self.root_local(kids[0]).is_some_and(|r| self.lflag.contains_key(&r));
        if self.cx.needs_drop(pt) && self.unwinds && !local {
            // rustc's in-place `DropAndReplace`: evaluate `rhs` into `np`, drop `pl` IN PLACE at its original address
            // (never moving `*ptr` to a stack temporary, preserving `Pin` / Tokio intrusive-list address invariants),
            // then store `np` into `pl` on BOTH normal return and the unwind landing pad (so a panicking drop still
            // leaves `new_val` in `pl` with zero double-drop).
            let np = self.obj(tl.size, tl.align);
            self.store_v(np, v, &tl);
            let set_flag = self.cap_ent_flag(kids[0]);
            let mut clear_flags = Vec::new();
            if !self.part_flags.is_empty()
                && let Some((var, path)) = self.move_path(kids[0])
                && !path.is_empty()
                && let Some(&whole) = self.lflag.get(&var)
                && let Some(parts) = self.part_flags.get(&whole)
            {
                clear_flags.extend(parts.iter().filter(|(p, _)| p.starts_with(&path)).map(|&(_, f)| f));
            }
            let rpad = self.unwind_replace_pad(pl, np, tl.size, set_flag, clear_flags);
            let saved_override = self.unwind_override.replace(rpad);
            let dr = self.drop_assigned(kids[0], pl, pt);
            self.unwind_override = saved_override;
            dr?;
            self.copy(pl, np, tl.size);
            self.set_flag_for(kids[0]);
            return Ok(V::Zst);
        }
        if self.cx.needs_drop(pt) {
            // A local: its old value is dropped in place (its flag cleared first), the new one a temporary of the
            // statement meanwhile, so a landing pad drops it.
            let pending = if self.unwinds && self.cx.needs_drop(t) {
                let np = self.obj(tl.size, tl.align);
                self.store_v(np, v, &tl);
                let flag = self.flag_slot();
                self.set_flag(flag, 1);
                let e = self.new_ent(np, t, flag);
                self.temps.push(e);
                Some((np, e))
            } else {
                None
            };
            self.drop_assigned(kids[0], pl, pt)?;
            if let Some((np, e)) = pending {
                self.set_flag(e.flag, 0);
                self.temps.retain(|x| x.seq != e.seq);
                v = self.load_v(np, &tl);
            }
        }
        self.store_v(pl, v, &tl);
        self.set_flag_for(kids[0]);
        Ok(V::Zst)
    }

    /// A destructuring assignment, rustc's desugaring `{ let (lhs0, lhs1) = rhs; a = lhs0; b = lhs1; }`: the right
    /// side into a temporary, then each target assigned (old value dropped) from its part, left to right; parts that
    /// `_` leaves are dropped after the assignments.
    fn destructure_assign(&mut self, lhs: u32, rhs: u32) -> R<V> {
        // `_ = place;`, `(_, ..) = place;`: rustc's `let _ = place;` moves nothing out of a place (a wildcard binds
        // nothing), so the place is evaluated (an index still checks its bounds) and stays as it is (syn's
        // `parenthesized!` writes `_ = $content;` and goes on using the group's buffer).
        if self.is_place(rhs) && self.tb.adj.get(&rhs).is_none_or(|a| a.is_empty()) && self.assigns_nothing(lhs) {
            self.place_raw(rhs)?;
            return Ok(V::Zst);
        }
        let (v, t) = self.expr_t(rhs)?;
        let tl = self.tl(t)?;
        let tp = self.obj(tl.size, tl.align);
        self.store_v(tp, v, &tl);
        let mut left = vec![];
        self.destructure(lhs, tp, t, &mut left)?;
        for (pl, ty) in left {
            self.drop_value(pl, ty)?;
        }
        Ok(V::Zst)
    }

    fn destructure(&mut self, lhs: u32, pl: Pl, t: u32, left: &mut Vec<(Pl, u32)>) -> R<()> {
        match self.nk(lhs) {
            k::E_PAREN => self.destructure(self.kids(lhs)[0], pl, t, left),
            k::E_INFER => {
                if self.cx.needs_drop(t) {
                    left.push((pl, t));
                }
                Ok(())
            }
            k::E_TUPLE => {
                let ftys = self.field_tys(t, 0)?;
                let kids = self.kids(lhs);
                let at = self.rest_fields(&kids, ftys.len())?;
                for (i, &fi) in at.iter().enumerate() {
                    let fp = self.field_pl(pl, t, 0, i)?;
                    match fi {
                        Some(c) => self.destructure(c, fp, ftys[i], left)?,
                        None if self.cx.needs_drop(ftys[i]) => left.push((fp, ftys[i])),
                        None => {}
                    }
                }
                Ok(())
            }
            k::E_ARRAY => {
                let (et, len) = self.array_parts(t)?;
                let kids = self.kids(lhs);
                let at = self.rest_fields(&kids, len as usize)?;
                let es = self.tl(et)?.size;
                for (i, &fi) in at.iter().enumerate() {
                    let ep = pl.at(i as u32 * es);
                    match fi {
                        Some(c) => self.destructure(c, ep, et, left)?,
                        None if self.cx.needs_drop(et) => left.push((ep, et)),
                        None => {}
                    }
                }
                Ok(())
            }
            k::E_CALL | k::E_STRUCT => {
                let kids = self.kids(lhs);
                let r = self.tb.body.res[kids[0] as usize];
                let def = match res::class(r) {
                    res::DEF if matches!(self.cx.w.kind(res::payload(r)), dk::STRUCT | dk::VARIANT) => res::payload(r),
                    _ => self.cx.ent(t)[1],
                };
                let vi = self.cx.variant_of_def(def);
                let ftys = self.field_tys(t, vi)?;
                let fields: &[u32] = self.cx.f.fields.get(&def).map_or(&[], Vec::as_slice);
                let mut given = vec![false; ftys.len()];
                // A tuple struct's `..` (`T(a, .., b) = ..`): the parts after it are the last fields.
                let pos: Vec<Option<u32>> =
                    if self.nk(lhs) == k::E_CALL { self.rest_fields(&kids[1..], ftys.len())? } else { vec![] };
                for &c in kids[1..].iter() {
                    if self.nk(lhs) == k::E_CALL && self.is_rest(c) {
                        continue;
                    }
                    let (fi, target) = if self.nk(lhs) == k::E_CALL {
                        (pos.iter().position(|&p| p == Some(c)).ok_or("field out of range in an assignee")?, c)
                    } else if self.nk(c) == k::E_FIELD_INIT {
                        let fi = (self.tb.body)
                            .field_pos(c, fields, |f| self.cx.w.defs[f as usize].name)
                            .ok_or("unknown field in a struct assignee")?;
                        // A shorthand field (`S { x } = ..`) assigns the place `x` itself.
                        let target = self.kids(c).first().copied().unwrap_or(c);
                        (fi, target)
                    } else {
                        // `S { .., }`'s rest: the fields not named stay in the temporary.
                        continue;
                    };
                    let fp = self.field_pl(pl, t, vi, fi)?;
                    *given.get_mut(fi).ok_or("field out of range in an assignee")? = true;
                    if target == c && self.nk(c) == k::E_FIELD_INIT {
                        self.assign_part(c, fp, ftys[fi])?;
                    } else {
                        self.destructure(target, fp, ftys[fi], left)?;
                    }
                }
                for (fi, g) in given.into_iter().enumerate() {
                    if !g && self.cx.needs_drop(ftys[fi]) {
                        let fp = self.field_pl(pl, t, vi, fi)?;
                        left.push((fp, ftys[fi]));
                    }
                }
                Ok(())
            }
            _ => self.assign_part(lhs, pl, t),
        }
    }

    /// Whether assignee `lhs` assigns no place: only `_`, `..` and tuples, arrays and structs of those.
    fn assigns_nothing(&self, lhs: u32) -> bool {
        match self.nk(lhs) {
            k::E_INFER => true,
            k::E_PAREN => self.assigns_nothing(self.kids(lhs)[0]),
            k::E_TUPLE | k::E_ARRAY => self.kids(lhs).into_iter().all(|c| self.is_rest(c) || self.assigns_nothing(c)),
            k::E_CALL => self.kids(lhs)[1..].iter().all(|&c| self.is_rest(c) || self.assigns_nothing(c)),
            // `S { f: _, .. }`: a field with its own assignee; a shorthand field (`S { x }`) assigns `x`.
            k::E_STRUCT => self.kids(lhs)[1..].iter().all(|&c| {
                self.nk(c) != k::E_FIELD_INIT || self.kids(c).first().is_some_and(|&a| self.assigns_nothing(a))
            }),
            _ => false,
        }
    }

    /// `..` in an assignee (`(a, .., b) = ..`).
    fn is_rest(&self, c: u32) -> bool {
        self.nk(c) == k::E_RANGE && self.kids(c).is_empty()
    }

    /// The assignee part of each of `n` fields of a tuple, array or tuple struct assignee with parts `kids` (one may be
    /// `..`: the parts after it are the last fields); `None` for a field `..` skips.
    fn rest_fields(&self, kids: &[u32], n: usize) -> R<Vec<Option<u32>>> {
        let mut at = vec![None; n];
        match kids.iter().position(|&c| self.is_rest(c)) {
            None if kids.len() == n => kids.iter().enumerate().for_each(|(i, &c)| at[i] = Some(c)),
            Some(r) if kids.len() - 1 <= n => {
                for (i, &c) in kids[..r].iter().enumerate() {
                    at[i] = Some(c);
                }
                let after = &kids[r + 1..];
                for (j, &c) in after.iter().enumerate() {
                    at[n - after.len() + j] = Some(c);
                }
            }
            _ => return Err(format!("an assignee of {} parts for {n}", kids.len())),
        }
        Ok(at)
    }

    /// `target = <the part at pl>`: moves the part out of the temporary into the place `target` names.
    fn assign_part(&mut self, target: u32, pl: Pl, t: u32) -> R<()> {
        let tl = self.tl(t)?;
        let v = self.load_v(pl, &tl);
        // `target` is an assignee place inside `T(a, b) = ..` / `S { a } = ..`: the checker typed the outer
        // expression as a value and may have recorded a reborrow (`[Deref, Borrow]`) on a reference place, so
        // `place_adj` would store into a temporary copy instead of `target` itself.
        let (dpl, dt) = self.place_raw(target)?;
        if self.cx.needs_drop(dt) {
            self.drop_assigned(target, dpl, dt)?;
        }
        self.store_v(dpl, v, &tl);
        self.set_flag_for(target);
        Ok(())
    }

    pub fn assign_op(&mut self, n: u32) -> R<V> {
        let op = self.fl(n) & k::F_OP_MASK;
        let kids = self.kids(n);
        let lt = self.ety(kids[0])?;
        let rt = self.ety(kids[1])?;
        // Builtin only where the checker saw scalars: rustc decides at type-check time, so `x += y` on a
        // `T: AddAssign` is `AddAssign::add_assign` (left operand first) even in the instance where `T` is `i32`
        // (a builtin compound assignment evaluates the right one first).
        let (raw_l, raw_r) = (self.tb.ty[kids[0] as usize], self.tb.ty[kids[1] as usize]);
        if !(self.cx.is_scalar_ty(lt)
            && self.cx.is_scalar_ty(rt)
            && self.cx.is_scalar_ty(raw_l)
            && self.cx.is_scalar_ty(raw_r))
        {
            return self.overloaded_assign_op(op, kids[0], kids[1], lt, rt);
        }
        if let Some((ty, signed, imm)) = self.const_div_rem_shift_args(op, lt, rt, kids[1]) {
            let (pl, _) = self.place_adj(kids[0])?;
            let l = self.ld(pl, ty);
            let d = self.tmp(ty);
            self.emit_const_div_rem_shift(op, ty, signed, d, l, imm);
            self.st(pl, ty, d);
            return Ok(V::Zst);
        }
        let (rv, _) = self.expr_t(kids[1])?;
        let sty = self.tl(lt)?.sc.ok_or("scalar")?;
        let rty = self.tl(rt)?.sc.ok_or("scalar")?;
        let r = self.sc(rv, rty)?;
        let (pl, _) = self.place_adj(kids[0])?;
        let l = self.ld(pl, sty);
        let v = self.arith(op, lt, l, rt, r)?;
        let V::Sc(d, ty) = v else { return Err("compound assignment result".into()) };
        self.st(pl, ty, d);
        Ok(V::Zst)
    }
}

/// Iteratively flattens a same-operator `&&` or `||` expression tree left-to-right (stripping `E_PAREN`, stopping at
/// opposite operators or nodes with adjustments/coercions).
fn flatten_short_circuit_chain(
    mut c: u32,
    op_kind: u32,
    nk: impl Fn(u32) -> u16,
    fl: impl Fn(u32) -> u32,
    kids: impl Fn(u32) -> (u32, u32),
    has_adj: impl Fn(u32) -> bool,
    out: &mut Vec<u32>,
) {
    let mut stack = Vec::new();
    loop {
        if !has_adj(c) {
            match nk(c) {
                k::E_PAREN => {
                    c = kids(c).0;
                    continue;
                }
                k::E_BINARY if (fl(c) & k::F_OP_MASK) == op_kind => {
                    let (lhs, rhs) = kids(c);
                    stack.push(rhs);
                    c = lhs;
                    continue;
                }
                _ => {}
            }
        }
        out.push(c);
        match stack.pop() {
            Some(next) => c = next,
            None => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave107_flatten_short_circuit_chain_preserves_order_opposite_op_and_adj_barriers() {
        // Nodes:
        //   0..=3: leaf comparisons (a, b, c, d)
        //   4: (0 && 1)
        //   5: paren(4)
        //   6: (5 && 2)
        //   7: (6 && 3)             -> flattens to [0, 1, 2, 3]
        //   8: (0 || 1)
        //   9: (8 && 2)             -> flattens to [8, 2] (stops at opposite op `||`)
        //  10: (0 && 1) with adj    -> barrier stops flattening at 10
        //  11: (10 && 2)            -> flattens to [10, 2]
        let kinds = [
            k::E_LIT, k::E_LIT, k::E_LIT, k::E_LIT,
            k::E_BINARY, k::E_PAREN, k::E_BINARY, k::E_BINARY,
            k::E_BINARY, k::E_BINARY, k::E_BINARY, k::E_BINARY,
        ];
        let flags = [
            0, 0, 0, 0,
            k::B_AND, 0, k::B_AND, k::B_AND,
            k::B_OR, k::B_AND, k::B_AND, k::B_AND,
        ];
        let children: [(u32, u32); 12] = [
            (0, 0), (0, 0), (0, 0), (0, 0),
            (0, 1), (4, 0), (5, 2), (6, 3),
            (0, 1), (8, 2), (0, 1), (10, 2),
        ];
        let run = |root: u32, op: u32| {
            let mut out = Vec::new();
            flatten_short_circuit_chain(
                root,
                op,
                |n| kinds[n as usize],
                |n| flags[n as usize],
                |n| children[n as usize],
                |n| n == 10,
                &mut out,
            );
            out
        };
        assert_eq!(run(7, k::B_AND), vec![0, 1, 2, 3]);
        assert_eq!(run(9, k::B_AND), vec![8, 2]);
        assert_eq!(run(11, k::B_AND), vec![10, 2]);
        assert_eq!(run(8, k::B_OR), vec![0, 1]);
    }
}
