//! Integer stencils: arithmetic, immediates, extensions, overflow-checked ops, compares.
//!
//! Convention: operands are loaded from frame slots (`[sp, #slot]`) into x0/x1 (x2/x3 for the high words of
//! 128-bit values), the result is stored back. Narrow types compute in w registers on zero- or sign-extended loads.

use super::asm::*;
use super::{Gen, INT_TYS, INT_TYS128};
use crate::opcodes::*;

fn sz(ty: u8) -> u32 {
    TY_LOG2[ty as usize] as u32
}

/// Load operand from slot `src` into register `rt` (extended per `ext`; 128-bit uses rt and rt+1).
pub fn ldv(a: &mut Asm, ty: u8, ext: Ext, rt: u32, src: u8) {
    let s = sz(ty);
    if s == 4 {
        a.ld(3, Ext::Zero, rt, SP, src);
        a.ld(3, Ext::Zero, rt + 1, SP, src | S_PLUS8);
    } else {
        a.ld(s, ext, rt, SP, src);
    }
}

/// Store register `rt` (and rt+1 for 128-bit) into slot `src`.
pub fn stv(a: &mut Asm, ty: u8, rt: u32, src: u8) {
    let s = sz(ty);
    if s == 4 {
        a.st(3, rt, SP, src);
        a.st(3, rt + 1, SP, src | S_PLUS8);
    } else {
        a.st(s, rt, SP, src);
    }
}

/// Signed ops need sign-extended narrow operands.
fn sext_for(ty: u8) -> Ext {
    if sz(ty) < 2 { Ext::SignW } else { Ext::Zero }
}

fn bin(g: &mut Gen, code: u8, name: &'static str, ext: Ext) {
    g.each_ty(code, &INT_TYS, |ty, a| {
        let e = if ext == Ext::SignW { sext_for(ty) } else { Ext::Zero };
        ldv(a, ty, e, 0, S_A);
        ldv(a, ty, e, 1, S_B);
        a.alu(name, sz(ty) == 3, 0, 0, 1);
        stv(a, ty, 0, S_D);
    });
}

fn divrem(g: &mut Gen, code: u8, signed: bool, rem: bool) {
    g.each_ty(code, &INT_TYS, |ty, a| {
        let e = if signed { sext_for(ty) } else { Ext::Zero };
        let sf = sz(ty) == 3;
        ldv(a, ty, e, 0, S_A);
        ldv(a, ty, e, 1, S_B);
        let div = if signed { "sdiv" } else { "udiv" };
        if rem {
            a.alu(div, sf, 2, 0, 1);
            a.msub(sf, 0, 2, 1, 0);
        } else {
            a.alu(div, sf, 0, 0, 1);
        }
        stv(a, ty, 0, S_D);
    });
}

fn wide_pair(g: &mut Gen, code: u8, lo: &'static str, hi: &'static str) {
    let mut a = Asm::new();
    ldv(&mut a, TY_I128, Ext::Zero, 0, S_A);
    ldv(&mut a, TY_I128, Ext::Zero, 2, S_B);
    a.alu(lo, true, 0, 0, 2);
    a.alu(hi, true, 1, 1, 3);
    stv(&mut a, TY_I128, 0, S_D);
    g.def(code, TY_I128, 0, a);
}

fn imm_ops(g: &mut Gen) {
    // AddI/SubI: variant 0 = imm fits 12 bits, variant 1 = general 32-bit immediate (rule RULE_B12).
    for (code, name, sub) in [(OP_ADDI, "add", false), (OP_SUBI, "sub", true)] {
        for &ty in &INT_TYS {
            let sf = sz(ty) == 3;
            let mut a = Asm::new();
            ldv(&mut a, ty, Ext::Zero, 0, S_A);
            a.addsub_imm(sub, false, sf, 0, 0, 0, false);
            a.hole(K_ADD12, S_B);
            stv(&mut a, ty, 0, S_D);
            g.def(code, ty, 0, a);
            let mut a = Asm::new();
            ldv(&mut a, ty, Ext::Zero, 0, S_A);
            a.movz_hole(false, 1, 0, S_B).movk_hole(false, 1, 1, S_B);
            a.alu(name, sf, 0, 0, 1);
            stv(&mut a, ty, 0, S_D);
            g.def(code, ty, 1, a);
        }
    }
    // AndI/OrI/XorI: immediate < 65536. Shifts: immediate < width.
    for (code, name, ext, chk) in [
        (OP_ANDI, "and", Ext::Zero, true),
        (OP_ORI, "orr", Ext::Zero, true),
        (OP_XORI, "eor", Ext::Zero, true),
        (OP_SHLI, "lslv", Ext::Zero, false),
        (OP_LSHRI, "lsrv", Ext::Zero, false),
        (OP_ASHRI, "asrv", Ext::SignW, false),
    ] {
        g.each_ty(code, &INT_TYS, |ty, a| {
            let e = if ext == Ext::SignW { sext_for(ty) } else { Ext::Zero };
            ldv(a, ty, e, 0, S_A);
            if chk {
                a.movz_hole(false, 1, 0, S_B);
                a.holes.last_mut().unwrap().kind = K_MOVW0_CHK;
            } else {
                a.movz_hole(false, 1, 0, S_B);
            }
            a.alu(name, sz(ty) == 3, 0, 0, 1);
            stv(a, ty, 0, S_D);
        });
    }
}

fn unary_and_ext(g: &mut Gen) {
    g.each_ty(OP_NEG, &INT_TYS128, |ty, a| {
        if sz(ty) == 4 {
            ldv(a, ty, Ext::Zero, 0, S_A);
            a.alu("subs", true, 0, ZR, 0);
            a.alu("sbc", true, 1, ZR, 1);
        } else {
            ldv(a, ty, Ext::Zero, 0, S_A);
            a.alu("sub", sz(ty) == 3, 0, ZR, 0);
        }
        stv(a, ty, 0, S_D);
    });
    g.each_ty(OP_NOT, &INT_TYS128, |ty, a| {
        ldv(a, ty, Ext::Zero, 0, S_A);
        a.alu("orn", true, 0, ZR, 0);
        if sz(ty) == 4 {
            a.alu("orn", true, 1, ZR, 1);
        }
        stv(a, ty, 0, S_D);
    });
    // Trunc: little-endian, so storing the low bytes of the source slot is enough.
    for &ty in &INT_TYS {
        for src in 0..5u8 {
            let mut a = Asm::new();
            let s = sz(ty);
            a.ld(s, Ext::Zero, 0, SP, S_A);
            a.st(s, 0, SP, S_D);
            g.def(OP_TRUNC, ty, src, a);
        }
    }
    // ZExt / SExt: ty = destination, sub = source type index.
    for (code, signed) in [(OP_ZEXT, false), (OP_SEXT, true)] {
        for &dst in &INT_TYS128 {
            for &src in &INT_TYS {
                if sz(src) >= sz(dst) {
                    continue;
                }
                let mut a = Asm::new();
                a.ld(sz(src), if signed { Ext::SignX } else { Ext::Zero }, 0, SP, S_A);
                if sz(dst) == 4 {
                    a.st(3, 0, SP, S_D);
                    if signed {
                        a.asr63(1, 0);
                        a.st(3, 1, SP, S_D | S_PLUS8);
                    } else {
                        a.st(3, ZR, SP, S_D | S_PLUS8);
                    }
                } else {
                    a.st(sz(dst), 0, SP, S_D);
                }
                g.def(code, dst, src, a);
            }
        }
    }
}

fn overflow(g: &mut Gen) {
    // (code, signed, kind) ; result at D, flag byte at D + size.
    for (code, signed, kind) in [
        (OP_ADDOVF_U, false, "add"),
        (OP_ADDOVF_S, true, "add"),
        (OP_SUBOVF_U, false, "sub"),
        (OP_SUBOVF_S, true, "sub"),
        (OP_MULOVF_U, false, "mul"),
        (OP_MULOVF_S, true, "mul"),
    ] {
        g.each_ty(code, &INT_TYS, |ty, a| {
            let s = sz(ty);
            let e = if signed { sext_for(ty) } else { Ext::Zero };
            ldv(a, ty, e, 0, S_A);
            ldv(a, ty, e, 1, S_B);
            let flag_src = S_D | [S_PLUS1, S_PLUS2, S_PLUS4, S_PLUS8][s as usize];
            match s {
                0 | 1 => {
                    let alu = match kind {
                        "add" => "add",
                        "sub" => "sub",
                        _ => "mul",
                    };
                    a.alu(alu, false, 0, 0, 1);
                    a.ext(signed, if s == 0 { 8 } else { 16 }, false, 2, 0);
                    a.cmp(false, 0, 2);
                    a.cset(3, NE);
                }
                2 => match kind {
                    "mul" => {
                        a.mulx(if signed { "smull" } else { "umull" }, 0, 0, 1);
                        a.cmp_ext32(signed, 0, 0);
                        a.cset(3, NE);
                    }
                    _ => {
                        a.alu(if kind == "add" { "adds" } else { "subs" }, false, 0, 0, 1);
                        a.cset(
                            3,
                            if signed {
                                VS
                            } else if kind == "add" {
                                HS
                            } else {
                                LO
                            },
                        );
                    }
                },
                _ => match kind {
                    "mul" => {
                        a.mulx(if signed { "smulh" } else { "umulh" }, 2, 0, 1);
                        a.alu("mul", true, 0, 0, 1);
                        if signed {
                            a.cmp_asr(2, 0, 63);
                        } else {
                            a.cmp_imm0(true, 2);
                        }
                        a.cset(3, NE);
                    }
                    _ => {
                        a.alu(if kind == "add" { "adds" } else { "subs" }, true, 0, 0, 1);
                        a.cset(
                            3,
                            if signed {
                                VS
                            } else if kind == "add" {
                                HS
                            } else {
                                LO
                            },
                        );
                    }
                },
            }
            stv(a, ty, 0, S_D);
            a.st(0, 3, SP, flag_src);
        });
    }
    // Scalar-dest flag-setting variants (`TY_I32 | TY_I64`) paired immediately with `OP_BR_OVF`:
    // - `sub = 2`: `ldr r0, [sp, #a]; ldr r1, [sp, #b]; adds/subs r0, r0, r1; str r0, [sp, #d]` (4w; NZCV live)
    // - `sub = 3`: `ldr r0, [sp, #a]; adds/subs r0, r0, #imm12; str r0, [sp, #d]` (3w; `op.b` = `#imm12`, NZCV live)
    for (code, is_sub) in [(OP_ADDOVF_U, false), (OP_ADDOVF_S, false), (OP_SUBOVF_U, true), (OP_SUBOVF_S, true)] {
        for &ty in &[TY_I32, TY_I64] {
            let sf = sz(ty) == 3;
            let mut a = Asm::new();
            ldv(&mut a, ty, Ext::Zero, 0, S_A);
            ldv(&mut a, ty, Ext::Zero, 1, S_B);
            a.alu(if is_sub { "subs" } else { "adds" }, sf, 0, 0, 1);
            stv(&mut a, ty, 0, S_D);
            g.def(code, ty, 2, a);

            let mut a = Asm::new();
            ldv(&mut a, ty, Ext::Zero, 0, S_A);
            a.addsub_imm(is_sub, true, sf, 0, 0, 0, false);
            a.hole(K_ADD12, S_B);
            stv(&mut a, ty, 0, S_D);
            g.def(code, ty, 3, a);
        }
    }
}

/// Emit loads + compare for kind (0 eq, 1 ne, 2 ult, 3 ule, 4 slt, 5 sle); returns the condition that holds when
/// the comparison is true.
pub fn emit_cmp(a: &mut Asm, ty: u8, kind: u8) -> u32 {
    let signed = kind >= 4;
    let s = sz(ty);
    if s == 4 {
        ldv(a, ty, Ext::Zero, 0, S_A);
        ldv(a, ty, Ext::Zero, 2, S_B);
        return match kind {
            0 | 1 => {
                a.cmp(true, 0, 2);
                a.ccmp(1, 3, 0, EQ);
                if kind == 0 { EQ } else { NE }
            }
            2 | 4 => {
                a.cmp(true, 0, 2);
                a.alu("sbcs", true, ZR, 1, 3);
                if signed { LT } else { LO }
            }
            _ => {
                a.cmp(true, 2, 0);
                a.alu("sbcs", true, ZR, 3, 1);
                if signed { GE } else { HS }
            }
        };
    }
    let e = if signed { sext_for(ty) } else { Ext::Zero };
    ldv(a, ty, e, 0, S_A);
    ldv(a, ty, e, 1, S_B);
    a.cmp(s == 3, 0, 1);
    match kind {
        0 => EQ,
        1 => NE,
        2 => LO,
        3 => LS,
        4 => LT,
        _ => LE,
    }
}

/// Emit load + immediate compare (`0..4096` in `S_B`, `K_ADD12`) for kind (0 eq, 1 ne, 2 ult, 3 ule, 4 slt, 5 sle);
/// returns the condition that holds when the comparison is true.
pub fn emit_cmp_imm(a: &mut Asm, ty: u8, kind: u8) -> u32 {
    let signed = kind >= 4;
    let s = sz(ty);
    let e = if signed { sext_for(ty) } else { Ext::Zero };
    ldv(a, ty, e, 0, S_A);
    a.addsub_imm(true, true, s == 3, ZR, 0, 0, false);
    a.hole(K_ADD12, S_B);
    match kind {
        0 => EQ,
        1 => NE,
        2 => LO,
        3 => LS,
        4 => LT,
        _ => LE,
    }
}

/// Types supporting immediate `#imm12` compare (`sub = 1`): unsigned/eq includes `TY_PTR`, signed uses `INT_TYS`.
pub const CMP_IMM_UTYS: [u8; 5] = [TY_I8, TY_I16, TY_I32, TY_I64, TY_PTR];

fn compares(g: &mut Gen) {
    for (i, code) in
        [OP_ICMP_EQ, OP_ICMP_NE, OP_ICMP_ULT, OP_ICMP_ULE, OP_ICMP_SLT, OP_ICMP_SLE].into_iter().enumerate()
    {
        g.each_ty(code, &INT_TYS128, |ty, a| {
            let c = emit_cmp(a, ty, i as u8);
            a.cset(0, c);
            a.st(0, 0, SP, S_D);
        });
        let imm_tys: &[u8] = if i < 4 { &CMP_IMM_UTYS } else { &INT_TYS };
        for &ty in imm_tys {
            let mut a = Asm::new();
            let c = emit_cmp_imm(&mut a, ty, i as u8);
            a.cset(0, c);
            a.st(0, 0, SP, S_D);
            g.def(code, ty, 1, a);
        }
    }
}

pub fn define(g: &mut Gen) {
    bin(g, OP_ADD, "add", Ext::Zero);
    bin(g, OP_SUB, "sub", Ext::Zero);
    bin(g, OP_MUL, "mul", Ext::Zero);
    bin(g, OP_AND, "and", Ext::Zero);
    bin(g, OP_OR, "orr", Ext::Zero);
    bin(g, OP_XOR, "eor", Ext::Zero);
    bin(g, OP_SHL, "lslv", Ext::Zero);
    bin(g, OP_LSHR, "lsrv", Ext::Zero);
    bin(g, OP_ASHR, "asrv", Ext::SignW);
    divrem(g, OP_UDIV, false, false);
    divrem(g, OP_SDIV, true, false);
    divrem(g, OP_UREM, false, true);
    divrem(g, OP_SREM, true, true);
    wide_pair(g, OP_ADD, "adds", "adc");
    wide_pair(g, OP_SUB, "subs", "sbc");
    wide_pair(g, OP_AND, "and", "and");
    wide_pair(g, OP_OR, "orr", "orr");
    wide_pair(g, OP_XOR, "eor", "eor");
    // 128-bit multiply (low 128 bits).
    let mut a = Asm::new();
    ldv(&mut a, TY_I128, Ext::Zero, 0, S_A);
    ldv(&mut a, TY_I128, Ext::Zero, 2, S_B);
    a.alu("mul", true, 4, 0, 2);
    a.mulx("umulh", 5, 0, 2);
    a.madd(true, 5, 0, 3, 5);
    a.madd(true, 5, 1, 2, 5);
    stv(&mut a, TY_I128, 4, S_D);
    g.def(OP_MUL, TY_I128, 0, a);
    imm_ops(g);
    unary_and_ext(g);
    overflow(g);
    compares(g);

    // Branchless conditional select (`OP_SELECT`):
    // - sub 0: `d = (cond_byte(a) != 0) ? *(ty*)(b) : *(ty*)(b + sizeof(ty))`
    // - sub 1: `d = (cond_byte(a) != 0) ? slot(b) : 0`
    // Load `cond` into `w0` (`cons = 1`) and `true_val` into `r1` (`cons_b = 1..=4` on sub 1) so preceding
    // `OP_ICMP_*` forwards `w0` directly without spilling `[sp, #cond]`.
    for &ty in &CMP_IMM_UTYS {
        let s = sz(ty);
        let sf = s == 3;
        let plus = [S_PLUS1, S_PLUS2, S_PLUS4, S_PLUS8][s as usize];
        let mut a = Asm::new();
        a.ld(0, Ext::Zero, 0, SP, S_A);
        ldv(&mut a, ty, Ext::Zero, 1, S_B);
        ldv(&mut a, ty, Ext::Zero, 2, S_B | plus);
        a.cmp_imm0(false, 0);
        a.csel(sf, 0, 1, 2, NE);
        stv(&mut a, ty, 0, S_D);
        g.def(OP_SELECT, ty, 0, a);

        let mut a = Asm::new();
        a.ld(0, Ext::Zero, 0, SP, S_A);
        ldv(&mut a, ty, Ext::Zero, 1, S_B);
        a.cmp_imm0(false, 0);
        a.csel(sf, 0, 1, ZR, NE);
        stv(&mut a, ty, 0, S_D);
        g.def(OP_SELECT, ty, 1, a);
    }

    // High-half integer multiply (`OP_MULHU` / `OP_MULHS`): `d = ((a * b) >> width) as ty` for `I32`, `I64`.
    for (code, signed) in [(OP_MULHU, false), (OP_MULHS, true)] {
        let mut a32 = Asm::new();
        ldv(&mut a32, TY_I32, Ext::Zero, 0, S_A);
        ldv(&mut a32, TY_I32, Ext::Zero, 1, S_B);
        a32.mulx(if signed { "smull" } else { "umull" }, 0, 0, 1);
        a32.lsr_imm64(0, 0, 32);
        stv(&mut a32, TY_I32, 0, S_D);
        g.def(code, TY_I32, 0, a32);

        let mut a64 = Asm::new();
        ldv(&mut a64, TY_I64, Ext::Zero, 0, S_A);
        ldv(&mut a64, TY_I64, Ext::Zero, 1, S_B);
        a64.mulx(if signed { "smulh" } else { "umulh" }, 0, 0, 1);
        stv(&mut a64, TY_I64, 0, S_D);
        g.def(code, TY_I64, 0, a64);
    }

    // Fused integer multiply-add / multiply-sub (`OP_MADD` / `OP_MSUB`):
    // `d = acc(b) +/- lhs(a) * rhs(a + sizeof(ty))` for `I32`, `I64`.
    for (code, is_sub) in [(OP_MADD, false), (OP_MSUB, true)] {
        for &ty in &[TY_I32, TY_I64] {
            let sf = ty == TY_I64;
            let plus = if sf { S_PLUS8 } else { S_PLUS4 };
            let mut a = Asm::new();
            ldv(&mut a, ty, Ext::Zero, 0, S_A);
            ldv(&mut a, ty, Ext::Zero, 1, S_A | plus);
            ldv(&mut a, ty, Ext::Zero, 2, S_B);
            if is_sub {
                a.msub(sf, 0, 0, 1, 2);
            } else {
                a.madd(sf, 0, 0, 1, 2);
            }
            stv(&mut a, ty, 0, S_D);
            g.def(code, ty, 0, a);
        }
    }

    // 1-instruction hardware bit ops (`OP_BITOP`):
    // sub 0 = clz (I32|I64), sub 1 = rbit (I32|I64), sub 2 = rev (I16|I32|I64), sub 3 = ror (I32|I64).
    for &ty in &[TY_I32, TY_I64] {
        let sf = ty == TY_I64;
        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 0, S_A);
        a.clz(sf, 0, 0);
        stv(&mut a, ty, 0, S_D);
        g.def(OP_BITOP, ty, 0, a);

        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 0, S_A);
        a.rbit(sf, 0, 0);
        stv(&mut a, ty, 0, S_D);
        g.def(OP_BITOP, ty, 1, a);

        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 0, S_A);
        a.rev(sf, 0, 0);
        stv(&mut a, ty, 0, S_D);
        g.def(OP_BITOP, ty, 2, a);

        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 0, S_A);
        ldv(&mut a, ty, Ext::Zero, 1, S_B);
        a.alu("rorv", sf, 0, 0, 1);
        stv(&mut a, ty, 0, S_D);
        g.def(OP_BITOP, ty, 3, a);
    }
    {
        let mut a = Asm::new();
        ldv(&mut a, TY_I16, Ext::Zero, 0, S_A);
        a.rev16(0, 0);
        stv(&mut a, TY_I16, 0, S_D);
        g.def(OP_BITOP, TY_I16, 2, a);
    }

    // 64-bit packed 8x8-bit NEON SIMD lane ops (`OP_SIMD64`, `ty = TY_I64`):
    // sub 0 = splat_u8x8(a: I8), sub 1 = cmpeq_u8x8(a, b), sub 2 = cmplt_s8x8(a, b), sub 3 = cmpge_s8x8(a, b).
    {
        let mut a = Asm::new();
        ldv(&mut a, TY_I8, Ext::Zero, 0, S_A);
        a.raw(0x0E01_0C00, "dup v0.8b, w0");
        a.stf(3, 0, 31, S_D);
        g.def(OP_SIMD64, TY_I64, 0, a);

        let mut a = Asm::new();
        a.ldf(3, 0, 31, S_A);
        a.ldf(3, 1, 31, S_B);
        a.raw(0x2E21_8C00, "cmeq v0.8b, v0.8b, v1.8b");
        a.stf(3, 0, 31, S_D);
        g.def(OP_SIMD64, TY_I64, 1, a);

        let mut a = Asm::new();
        a.ldf(3, 0, 31, S_A);
        a.ldf(3, 1, 31, S_B);
        a.raw(0x0E20_3420, "cmgt v0.8b, v1.8b, v0.8b");
        a.stf(3, 0, 31, S_D);
        g.def(OP_SIMD64, TY_I64, 2, a);

        let mut a = Asm::new();
        a.ldf(3, 0, 31, S_A);
        a.ldf(3, 1, 31, S_B);
        a.raw(0x0E21_3C00, "cmge v0.8b, v0.8b, v1.8b");
        a.stf(3, 0, 31, S_D);
        g.def(OP_SIMD64, TY_I64, 3, a);
    }
}
