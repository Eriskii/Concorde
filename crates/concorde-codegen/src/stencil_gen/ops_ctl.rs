//! Control flow and call stencils.
//!
//! Frame layout: `x29` points at the frame record `(x29, x30)` at the top; slots are addressed `[sp, #off]` with
//! `sp` fixed for the whole body. Conditional branches are always long: `b.<inverse> .+8; b target` (reach +-128 MiB).

use super::asm::*;
use super::ops_int::{CMP_IMM_UTYS, emit_cmp, emit_cmp_imm, ldv, stv};
use super::{ALL_TYS, Gen, INT_TYS, INT_TYS128};
use crate::opcodes::*;

fn epilogue(a: &mut Asm) {
    a.mov_sp_from(SP, FP);
    a.pop_frame();
    a.ret();
}

pub fn define(g: &mut Gen) {
    let mut a = Asm::new();
    a.b_hole(S_BLOCK_A);
    g.def(OP_BR, TY_I8, 0, a);
    for (code, nz) in [(OP_JMPNZ, false), (OP_JMPZ, true)] {
        let mut a = Asm::new();
        a.ld(0, Ext::Zero, 0, SP, S_A);
        a.cbz_skip(nz, 0, 2);
        a.b_hole(S_BLOCK_B);
        g.def(code, TY_I8, 0, a);
        // Short 19-bit variant (`sub = 4`, +-1 MiB): single `cbnz`/`cbz w0, target`.
        let mut a = Asm::new();
        a.ld(0, Ext::Zero, 0, SP, S_A);
        a.cbz_hole(!nz, 0, S_BLOCK_B);
        g.def(code, TY_I8, 4, a);
    }
    // Hardware-`NZCV` overflow branch paired immediately after `OP_ADDOVF_*`/`OP_SUBOVF_*` (`sub = 2|3`):
    // `sub = 0` unsigned add (`HS` -> skip `LO`), `sub = 1` unsigned sub (`LO` -> skip `HS`),
    // `sub = 2` signed add/sub (`VS` -> skip `VC`); `sub = 4|5|6` are their 1-word `K_B19` twins.
    for (sub, skip_cond, take_cond) in [(0u8, LO, HS), (1u8, HS, LO), (2u8, VC, VS)] {
        let mut a = Asm::new();
        a.b_cond_skip(skip_cond, 2);
        a.b_hole(S_BLOCK_B);
        g.def(OP_BR_OVF, TY_I8, sub, a);
        let mut a = Asm::new();
        a.b_cond_hole(take_cond, S_BLOCK_B);
        g.def(OP_BR_OVF, TY_I8, sub | 4, a);
    }
    for (i, code) in [OP_JMP_EQ, OP_JMP_NE, OP_JMP_ULT, OP_JMP_ULE, OP_JMP_SLT, OP_JMP_SLE].into_iter().enumerate() {
        g.each_ty(code, &INT_TYS128, |ty, a| {
            let c = emit_cmp(a, ty, i as u8);
            a.b_cond_skip(c ^ 1, 2);
            a.b_hole(S_BLOCK_D);
        });
        for &ty in &INT_TYS128 {
            let mut a = Asm::new();
            let c = emit_cmp(&mut a, ty, i as u8);
            a.b_cond_hole(c, S_BLOCK_D);
            g.def(code, ty, 4, a);
        }
        let imm_tys: &[u8] = if i < 4 { &CMP_IMM_UTYS } else { &INT_TYS };
        for &ty in imm_tys {
            let mut a = Asm::new();
            let c = emit_cmp_imm(&mut a, ty, i as u8);
            a.b_cond_skip(c ^ 1, 2);
            a.b_hole(S_BLOCK_D);
            g.def(code, ty, 1, a);
            let mut a = Asm::new();
            let c = emit_cmp_imm(&mut a, ty, i as u8);
            a.b_cond_hole(c, S_BLOCK_D);
            g.def(code, ty, 5, a);
        }
    }
    let mut a = Asm::new();
    epilogue(&mut a);
    g.def(OP_RET, TY_I8, 0, a);
    // Variant 1: frameless leaf return (`ret` only; paired with `OP_PROLOGUE` variant 4).
    let mut a = Asm::new();
    a.ret();
    g.def(OP_RET, TY_I8, 1, a);
    // Variant 2: restore 1 callee-saved pair (`x19, x20`; paired with `OP_PROLOGUE` variant 5).
    let mut a = Asm::new();
    a.raw(0xA97F_4FB4, "ldp x20, x19, [x29, #-16]");
    epilogue(&mut a);
    g.def(OP_RET, TY_I8, 2, a);
    // Variant 3: restore 2 callee-saved pairs (`x19..x22`; paired with `OP_PROLOGUE` variant 6/7).
    let mut a = Asm::new();
    a.raw(0xA97E_57B6, "ldp x22, x21, [x29, #-32]");
    a.raw(0xA97F_4FB4, "ldp x20, x19, [x29, #-16]");
    epilogue(&mut a);
    g.def(OP_RET, TY_I8, 3, a);
    // Variant 4: restore 3 callee-saved pairs (`x19..x24`; paired with `OP_PROLOGUE TY_PTR` variant 4/5).
    let mut a = Asm::new();
    a.raw(0xA97D_5FB8, "ldp x24, x23, [x29, #-48]");
    a.raw(0xA97E_57B6, "ldp x22, x21, [x29, #-32]");
    a.raw(0xA97F_4FB4, "ldp x20, x19, [x29, #-16]");
    epilogue(&mut a);
    g.def(OP_RET, TY_I8, 4, a);
    // Variant 5: restore 4 callee-saved pairs (`x19..x26`; paired with `OP_PROLOGUE TY_PTR` variant 6/7).
    let mut a = Asm::new();
    a.raw(0xA97C_67BA, "ldp x26, x25, [x29, #-64]");
    a.raw(0xA97D_5FB8, "ldp x24, x23, [x29, #-48]");
    a.raw(0xA97E_57B6, "ldp x22, x21, [x29, #-32]");
    a.raw(0xA97F_4FB4, "ldp x20, x19, [x29, #-16]");
    epilogue(&mut a);
    g.def(OP_RET, TY_I8, 5, a);
    g.each_ty(OP_RETI, &INT_TYS128, |ty, a| {
        ldv(a, ty, Ext::Zero, 0, S_A);
        epilogue(a);
    });
    for &ty in &INT_TYS128 {
        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 0, S_A);
        a.ret();
        g.def(OP_RETI, ty, 1, a);
        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 0, S_A);
        a.raw(0xA97F_4FB4, "ldp x20, x19, [x29, #-16]");
        epilogue(&mut a);
        g.def(OP_RETI, ty, 2, a);
        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 0, S_A);
        a.raw(0xA97E_57B6, "ldp x22, x21, [x29, #-32]");
        a.raw(0xA97F_4FB4, "ldp x20, x19, [x29, #-16]");
        epilogue(&mut a);
        g.def(OP_RETI, ty, 3, a);
        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 0, S_A);
        a.raw(0xA97D_5FB8, "ldp x24, x23, [x29, #-48]");
        a.raw(0xA97E_57B6, "ldp x22, x21, [x29, #-32]");
        a.raw(0xA97F_4FB4, "ldp x20, x19, [x29, #-16]");
        epilogue(&mut a);
        g.def(OP_RETI, ty, 4, a);
        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 0, S_A);
        a.raw(0xA97C_67BA, "ldp x26, x25, [x29, #-64]");
        a.raw(0xA97D_5FB8, "ldp x24, x23, [x29, #-48]");
        a.raw(0xA97E_57B6, "ldp x22, x21, [x29, #-32]");
        a.raw(0xA97F_4FB4, "ldp x20, x19, [x29, #-16]");
        epilogue(&mut a);
        g.def(OP_RETI, ty, 5, a);
    }
    let mut a = Asm::new();
    a.brk(1);
    g.def(OP_TRAP, TY_I8, 0, a);

    // Parameters arriving in x0..x7 (internal convention: every value is a 64-bit word) or d0..d7 (extern "C").
    for &ty in &ALL_TYS {
        for k in 0..8u32 {
            let wide = ty == TY_I128;
            if wide && k > 6 {
                continue;
            }
            let mut a = Asm::new();
            stv(&mut a, ty, k, S_D);
            g.def(OP_PARAM, ty, k as u8, a);
            let mut a = Asm::new();
            ldv(&mut a, ty, Ext::Zero, k, S_A);
            g.def(OP_ARG, ty, k as u8, a);
            if matches!(ty, TY_I8 | TY_I16) {
                let mut a = Asm::new();
                ldv(&mut a, ty, Ext::SignW, k, S_A);
                g.def(OP_ARGS, ty, k as u8, a);
            }
        }
    }
    for &ty in &[TY_F32, TY_F64] {
        let s = if ty == TY_F64 { 3 } else { 2 };
        for k in 0..8u32 {
            let mut a = Asm::new();
            a.stf(s, k, SP, S_D);
            g.def(OP_PARAMF, ty, k as u8, a);
            let mut a = Asm::new();
            a.ldf(s, k, SP, S_A);
            g.def(OP_ARGF, ty, k as u8, a);
        }
    }
    // Indirect C return pointer (`x8` / `sret`): `OP_ARGS` with `TY_PTR`, `flags = 0`.
    let mut a = Asm::new();
    ldv(&mut a, TY_PTR, Ext::Zero, 8, S_A);
    g.def(OP_ARGS, TY_PTR, 0, a);

    // Stack words (sub 0): value of `ty` (zero-extended to 8 bytes; I128 = two words) <-> [sp, #b] / [x29, #a].
    // Packed Apple ARM64 C stack args (sub 1): natural-width store/load <-> [sp, #b] / [x29, #a].
    for &ty in &ALL_TYS {
        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 16, S_A);
        a.st(3, 16, SP, S_B);
        if ty == TY_I128 {
            a.st(3, 17, SP, S_B | S_PLUS8);
        }
        g.def(OP_ARGSTK, ty, 0, a);
        let mut a = Asm::new();
        ldv(&mut a, ty, Ext::Zero, 16, S_A);
        stv(&mut a, ty, 16, S_B);
        g.def(OP_ARGSTK, ty, 1, a);
        let mut a = Asm::new();
        a.ld(3, Ext::Zero, 16, FP, S_A);
        if ty == TY_I128 {
            a.ld(3, Ext::Zero, 17, FP, S_A | S_PLUS8);
        }
        stv(&mut a, ty, 16, S_D);
        g.def(OP_PARAMSTK, ty, 0, a);
        let mut a = Asm::new();
        let s = TY_LOG2[ty as usize] as u32;
        if s == 4 {
            a.ld(3, Ext::Zero, 16, FP, S_A);
            a.ld(3, Ext::Zero, 17, FP, S_A | S_PLUS8);
        } else {
            a.ld(s, Ext::Zero, 16, FP, S_A);
        }
        stv(&mut a, ty, 16, S_D);
        g.def(OP_PARAMSTK, ty, 1, a);
    }
    let mut a = Asm::new();
    a.bl_hole(S_FUNC_A);
    g.def(OP_CALL, TY_I64, 0, a);
    // Far direct call (sub 1, reach +-4 GiB): used when `.text` >= 128 MiB (`FAR_CALL_WORDS`).
    let mut a = Asm::new();
    a.adrp_hole(16, S_FUNC_A);
    a.add_hole(true, 16, 16, false, K_PAGEOFF0, S_FUNC_A);
    a.blr(16);
    g.def(OP_CALL, TY_I64, 1, a);
    let mut a = Asm::new();
    a.ld(3, Ext::Zero, 16, SP, S_A);
    a.blr(16);
    g.def(OP_CALLIND, TY_I64, 0, a);
    let mut a = Asm::new();
    a.adrp_hole(16, S_GOT_A);
    a.ld(3, Ext::Zero, 16, 16, S_NONE);
    a.hole(K_PAGEOFF3, S_GOT_A);
    a.blr(16);
    g.def(OP_CALLEXT, TY_I64, 0, a);
    // Tail calls: the epilogue (`Ret`'s), then a jump; the callee returns to this function's caller.
    let mut a = Asm::new();
    a.mov_sp_from(SP, FP);
    a.pop_frame();
    a.b_hole(S_FUNC_A);
    g.def(OP_TAILCALL, TY_I64, 0, a);
    // Far direct tail call (sub 1, reach +-4 GiB).
    let mut a = Asm::new();
    a.mov_sp_from(SP, FP);
    a.pop_frame();
    a.adrp_hole(16, S_FUNC_A);
    a.add_hole(true, 16, 16, false, K_PAGEOFF0, S_FUNC_A);
    a.br(16);
    g.def(OP_TAILCALL, TY_I64, 1, a);
    // Frameless leaf tail call (sub 2 near, sub 3 far; paired with `OP_PROLOGUE` variant 4).
    let mut a = Asm::new();
    a.b_hole(S_FUNC_A);
    g.def(OP_TAILCALL, TY_I64, 2, a);
    let mut a = Asm::new();
    a.adrp_hole(16, S_FUNC_A);
    a.add_hole(true, 16, 16, false, K_PAGEOFF0, S_FUNC_A);
    a.br(16);
    g.def(OP_TAILCALL, TY_I64, 3, a);
    // Callee-saved restore tail calls (`sub 4..=7` restore 1..4 pairs `x19..x26`; `TY_I64` near, `TY_PTR` far).
    let cs_restores: [(u32, &str); 4] = [
        (0xA97F_4FB4, "ldp x20, x19, [x29, #-16]"),
        (0xA97E_57B6, "ldp x22, x21, [x29, #-32]"),
        (0xA97D_5FB8, "ldp x24, x23, [x29, #-48]"),
        (0xA97C_67BA, "ldp x26, x25, [x29, #-64]"),
    ];
    for pairs in 1..=4usize {
        let sub = (3 + pairs) as u8;
        let mut a = Asm::new();
        for &(w, t) in cs_restores[..pairs].iter().rev() {
            a.raw(w, t);
        }
        a.mov_sp_from(SP, FP);
        a.pop_frame();
        a.b_hole(S_FUNC_A);
        g.def(OP_TAILCALL, TY_I64, sub, a);

        let mut af = Asm::new();
        for &(w, t) in cs_restores[..pairs].iter().rev() {
            af.raw(w, t);
        }
        af.mov_sp_from(SP, FP);
        af.pop_frame();
        af.adrp_hole(16, S_FUNC_A);
        af.add_hole(true, 16, 16, false, K_PAGEOFF0, S_FUNC_A);
        af.br(16);
        g.def(OP_TAILCALL, TY_PTR, sub, af);
    }
    let mut a = Asm::new();
    a.ld(3, Ext::Zero, 16, SP, S_A);
    a.mov_sp_from(SP, FP);
    a.pop_frame();
    a.br(16);
    g.def(OP_TAILCALLIND, TY_I64, 0, a);
    g.each_ty(OP_RETVAL, &ALL_TYS, |ty, a| stv(a, ty, 0, S_D));
    // High 64-bit return words (`x1..=x7`): `(OP_RETVAL, TY_I64, sub = 1..=7)` (covers 17..=64B `W24..W64` returns).
    for k in 1..=7u8 {
        let mut a = Asm::new();
        stv(&mut a, TY_I64, k as u32, S_D);
        g.def(OP_RETVAL, TY_I64, k, a);
    }
    for &ty in &[TY_F32, TY_F64] {
        let mut a = Asm::new();
        a.stf(if ty == TY_F64 { 3 } else { 2 }, 0, SP, S_D);
        g.def(OP_RETVALF, ty, 0, a);
    }
}
