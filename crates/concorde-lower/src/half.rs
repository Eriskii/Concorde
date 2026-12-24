//! `f16`: values are their 16 bits (an `I16` slot). Arithmetic and comparisons widen to `f32` and narrow the result
//! back, which gives the correctly rounded `f16` result for `+ - * / %` (`f32` has more than twice `f16`'s precision
//! plus two bits) and exact comparisons; conversions use `fcvt` through machine instructions (`IR.md`, "Machine
//! instructions"), so `f64 as f16` rounds once, as rustc's does. An integer goes through `f32` exactly (an integer that
//! `f32` would round is beyond `f16`'s range either way).

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_ty::consts::{tk, ty};

/// `fmov s0, w0`, `fmov w0, s0` (the low half of `s0` is `h0`), and `fcvt` between `h0` and `s0`/`d0`.
const FMOV_S0_W0: u32 = 0x1E27_0000;
const FMOV_W0_S0: u32 = 0x1E26_0000;
const FCVT_S0_H0: u32 = 0x1EE2_4000;
const FCVT_D0_H0: u32 = 0x1EE2_C000;
const FCVT_H0_S0: u32 = 0x1E23_C000;
const FCVT_H0_D0: u32 = 0x1E63_C000;

const F32: u32 = ty::FLOAT0 + 1;

/// The `f16` nearest to `x` (ties to even), as bits: a literal's value (the flat body keeps it as an `f64`).
pub fn f16_bits(x: f64) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 48) & 0x8000) as u16;
    let a = x.abs();
    if a.is_nan() {
        return sign | 0x7E00;
    }
    if a >= 65520.0 {
        return sign | 0x7C00;
    }
    // Scale so that one unit in the last place of the result is 1, round to nearest even, and rebuild.
    let e = if a < f64::MIN_POSITIVE { -1022 } else { ((a.to_bits() >> 52) as i32) - 1023 };
    let e = e.max(-14);
    let ulp = 2f64.powi(e - 10);
    let q = a / ulp;
    let mut m = q.floor();
    let rest = q - m;
    if rest > 0.5 || (rest == 0.5 && m % 2.0 == 1.0) {
        m += 1.0;
    }
    let v = m * ulp;
    if v >= 65520.0 {
        return sign | 0x7C00;
    }
    if v < 2f64.powi(-14) {
        return sign | (v / 2f64.powi(-24)) as u16;
    }
    let ve = ((v.to_bits() >> 52) as i32) - 1023;
    let frac = ((v / 2f64.powi(ve) - 1.0) * 1024.0) as u16;
    sign | (((ve + 15) as u16) << 10) | frac
}

impl Fx<'_, '_, '_> {
    pub fn is_f16(&mut self, t: u32) -> bool {
        self.cx.tkind(t) == tk::FLOAT && self.cx.ent(t)[1] == 0
    }

    /// A call of compiler_builtins' `path` on the scalar in slot `a`; its result is a scalar of type `rty`. `None` when
    /// the program has no such function.
    fn half_call(&mut self, path: &str, aty: u8, a: Slot, rty: u8) -> Option<Slot> {
        let def = self.cx.f.def(path)?;
        let fid = self.cx.func_id(self.b.m, crate::inst::Key::item(def, vec![]));
        let float = |ty| matches!(ty, TY_F32 | TY_F64);
        let d = self.tmp(rty);
        if self.cx.is_c_abi_def(def) {
            // An `f16` travels as its bits in a general register, `f32` and `f64` in `xmm0`.
            self.b.op(if float(aty) { OP_ARGF } else { OP_ARG }, aty, 0, 0, a, 0);
            self.b.op(OP_CALL, TY_I64, 0, 0, fid.0, self.b.unwind);
            self.b.op(if float(rty) { OP_RETVALF } else { OP_RETVAL }, rty, 0, d, 0, 0);
        } else {
            // Const evaluation calls it by the internal convention: every scalar as a zero-extended word.
            let w = self.tmp(TY_I64);
            let z = self.konst(TY_I64, 0);
            self.b.copy(TY_I64, w, z);
            self.b.copy(aty, w, a);
            let r = crate::abi::emit_call_for(&mut self.b, true, fid, &[(TY_I64, w)], Some(TY_I64)).unwrap();
            self.b.copy(rty, d, r);
        }
        Some(d)
    }

    /// The `f16` in slot `s` as an `F32` or `F64` (exact).
    pub fn half_to(&mut self, s: Slot, fty: u8) -> Slot {
        if self.cx.target.arch == concorde_load::Arch::X86_64 {
            let path = if fty == TY_F32 {
                "compiler_builtins::float::extend::__extendhfsf2"
            } else {
                "compiler_builtins::float::extend::__extendhfdf2"
            };
            if let Some(d) = self.half_call(path, TY_I16, s, fty) {
                return d;
            }
        }
        self.b.op(OP_ARG, TY_I16, 0, 0, s, 0);
        self.b.insn(FMOV_S0_W0);
        self.b.insn(if fty == TY_F32 { FCVT_S0_H0 } else { FCVT_D0_H0 });
        let d = self.tmp(fty);
        self.b.op(OP_RETVALF, fty, 0, d, 0, 0);
        d
    }

    /// The `F32` or `F64` in slot `s` rounded to an `f16`.
    pub fn half_from(&mut self, s: Slot, fty: u8) -> Slot {
        if self.cx.target.arch == concorde_load::Arch::X86_64 {
            let path = if fty == TY_F32 {
                "compiler_builtins::float::trunc::__truncsfhf2"
            } else {
                "compiler_builtins::float::trunc::__truncdfhf2"
            };
            if let Some(d) = self.half_call(path, fty, s, TY_I16) {
                return d;
            }
        }
        self.b.op(OP_ARGF, fty, 0, 0, s, 0);
        self.b.insn(if fty == TY_F32 { FCVT_H0_S0 } else { FCVT_H0_D0 });
        self.b.insn(FMOV_W0_S0);
        let d = self.tmp(TY_I16);
        self.b.op(OP_RETVAL, TY_I16, 0, d, 0, 0);
        d
    }

    pub fn neg_f16(&mut self, v: V) -> R<V> {
        let a = self.sc(v, TY_I16)?;
        let m = self.konst(TY_I16, 0x8000);
        let d = self.tmp(TY_I16);
        self.b.bin(OP_XOR, TY_I16, d, a, m);
        Ok(V::Sc(d, TY_I16))
    }

    pub fn arith_f16(&mut self, op: u32, l: Slot, r: Slot) -> R<V> {
        let (a, b) = (self.half_to(l, TY_F32), self.half_to(r, TY_F32));
        let v = self.arith(op, F32, a, F32, b)?;
        let s = self.sc(v, TY_F32)?;
        Ok(V::Sc(self.half_from(s, TY_F32), TY_I16))
    }

    /// `v as tt` where the source or the target is `f16`.
    pub fn cast_f16(&mut self, v: V, st: u32, tt: u32) -> R<V> {
        if self.is_f16(st) && self.is_f16(tt) {
            return Ok(v);
        }
        if self.is_f16(st) {
            let s = self.sc(v, TY_I16)?;
            if self.cx.tfloat(tt) == Some(TY_F64) {
                return Ok(V::Sc(self.half_to(s, TY_F64), TY_F64));
            }
            let f = self.half_to(s, TY_F32);
            return self.num_cast(V::Sc(f, TY_F32), F32, tt);
        }
        let (s, fty) = match self.cx.tfloat(st) {
            Some(fty) => (self.sc(v, fty)?, fty),
            None => {
                let w = self.num_cast(v, st, F32)?;
                (self.sc(w, TY_F32)?, TY_F32)
            }
        };
        Ok(V::Sc(self.half_from(s, fty), TY_I16))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn literal_rounding() {
        for (x, b) in [
            (0.0, 0x0000u16),
            (-0.0, 0x8000),
            (1.0, 0x3C00),
            (0.1, 0x2E66),
            (65504.0, 0x7BFF),
            (65519.0, 0x7BFF),
            (65520.0, 0x7C00),
            (5.960464477539063e-8, 0x0001),
            (6.103515625e-5, 0x0400),
            (1.0009765625, 0x3C01),
            (1.00048828125, 0x3C00),
            (1.00146484375, 0x3C02),
            (f64::INFINITY, 0x7C00),
            (-2.5, 0xC100),
        ] {
            assert_eq!(super::f16_bits(x), b, "{x}");
        }
    }
}
