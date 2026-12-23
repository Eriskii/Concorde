//! Floating-point stencils (f32 uses s registers, f64 d registers; values live in frame slots like everything else).

use super::asm::*;
use super::{FP_TYS, Gen, INT_TYS};
use crate::opcodes::*;

fn dbl(ty: u8) -> bool {
    ty == TY_F64
}

fn fsz(ty: u8) -> u32 {
    if ty == TY_F64 { 3 } else { 2 }
}

pub fn define(g: &mut Gen) {
    for (code, name) in [(OP_FADD, "fadd"), (OP_FSUB, "fsub"), (OP_FMUL, "fmul"), (OP_FDIV, "fdiv")] {
        g.each_ty(code, &FP_TYS, |ty, a| {
            a.ldf(fsz(ty), 0, SP, S_A).ldf(fsz(ty), 1, SP, S_B);
            a.fop(name, dbl(ty), 0, 0, 1);
            a.stf(fsz(ty), 0, SP, S_D);
        });
    }
    for (code, name) in [(OP_FNEG, "fneg"), (OP_FSQRT, "fsqrt")] {
        g.each_ty(code, &FP_TYS, |ty, a| {
            a.ldf(fsz(ty), 0, SP, S_A);
            a.fop(name, dbl(ty), 0, 0, 0);
            a.stf(fsz(ty), 0, SP, S_D);
        });
    }
    // IEEE-correct conditions (unordered compares false except for `!=`).
    for (code, cond) in
        [(OP_FCMP_EQ, EQ), (OP_FCMP_NE, NE), (OP_FCMP_LT, MI), (OP_FCMP_LE, LS), (OP_FCMP_GT, GT), (OP_FCMP_GE, GE)]
    {
        g.each_ty(code, &FP_TYS, |ty, a| {
            a.ldf(fsz(ty), 0, SP, S_A).ldf(fsz(ty), 1, SP, S_B);
            a.fcmp(dbl(ty), 0, 1);
            a.cset(0, cond);
            a.st(0, 0, SP, S_D);
        });
    }
    // int -> float: ty = destination float type, sub = source integer type index.
    for (code, signed) in [(OP_SITOFP, true), (OP_UITOFP, false)] {
        for &dst in &FP_TYS {
            for &src in &INT_TYS {
                let mut a = Asm::new();
                let s = TY_LOG2[src as usize] as u32;
                a.ld(s, if signed { Ext::SignX } else { Ext::Zero }, 0, SP, S_A);
                a.cvtf(signed, dbl(dst), true, 0, 0);
                a.stf(fsz(dst), 0, SP, S_D);
                g.def(code, dst, src, a);
            }
        }
    }
    // float -> int (saturating, NaN -> 0 like Rust `as`): ty = destination int type, sub = 0 (f32) / 1 (f64).
    for (code, signed) in [(OP_FPTOSI, true), (OP_FPTOUI, false)] {
        for &dst in &INT_TYS {
            for (sub, &src) in FP_TYS.iter().enumerate() {
                let mut a = Asm::new();
                let s = TY_LOG2[dst as usize] as u32;
                a.ldf(fsz(src), 0, SP, S_A);
                a.fcvtz(signed, dbl(src), s == 3, 0, 0);
                if s < 2 {
                    // Clamp the 32-bit result to the narrow type's range.
                    let bits = 8 << s;
                    if signed {
                        a.movz(false, 1, (1 << (bits - 1)) - 1);
                        a.cmp(false, 0, 1);
                        a.csel(false, 0, 0, 1, LT);
                        a.movn_w(1, (1 << (bits - 1)) - 1);
                        a.cmp(false, 0, 1);
                        a.csel(false, 0, 0, 1, GT);
                    } else {
                        a.movz(false, 1, (1 << bits) - 1);
                        a.cmp(false, 0, 1);
                        a.csel(false, 0, 0, 1, LO);
                    }
                }
                a.st(s, 0, SP, S_D);
                g.def(code, dst, sub as u8, a);
            }
        }
    }
    let mut a = Asm::new();
    a.ldf(2, 0, SP, S_A).fcvt(true, 0, 0);
    a.stf(3, 0, SP, S_D);
    g.def(OP_FPEXT, TY_F64, 0, a);
    let mut a = Asm::new();
    a.ldf(3, 0, SP, S_A).fcvt(false, 0, 0);
    a.stf(2, 0, SP, S_D);
    g.def(OP_FPTRUNC, TY_F32, 0, a);

    // Branchless FP select (`OP_SELECT`, sub 0): `d = (cond_byte(a) != 0) ? *(ty*)(b) : *(ty*)(b + sizeof(ty))`.
    // Load `cond` into `w0` (`cons = 1`) so preceding `OP_ICMP_*`/`OP_FCMP_*` forwards `w0` without spilling.
    for &ty in &FP_TYS {
        let d = dbl(ty);
        let plus = if d { S_PLUS8 } else { S_PLUS4 };
        let mut a = Asm::new();
        a.ld(0, Ext::Zero, 0, SP, S_A);
        a.ldf(fsz(ty), 0, SP, S_B).ldf(fsz(ty), 1, SP, S_B | plus);
        a.cmp_imm0(false, 0);
        a.fcsel(d, 0, 0, 1, NE);
        a.stf(fsz(ty), 0, SP, S_D);
        g.def(OP_SELECT, ty, 0, a);
    }

    // Fused FP multiply-add / multiply-sub (`OP_MADD` / `OP_MSUB`, sub 0): `d = acc(b) +/- lhs(a) * rhs(a + sz)`.
    for (code, is_sub) in [(OP_MADD, false), (OP_MSUB, true)] {
        for &ty in &FP_TYS {
            let d = dbl(ty);
            let plus = if d { S_PLUS8 } else { S_PLUS4 };
            let mut a = Asm::new();
            a.ldf(fsz(ty), 0, SP, S_A)
                .ldf(fsz(ty), 1, SP, S_A | plus)
                .ldf(fsz(ty), 2, SP, S_B);
            a.fmadd_sub(is_sub, d, 0, 0, 1, 2);
            a.stf(fsz(ty), 0, SP, S_D);
            g.def(code, ty, 0, a);
        }
    }
}
