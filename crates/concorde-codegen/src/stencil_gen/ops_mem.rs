//! Data movement stencils: copies, loads/stores through pointers, address computation, prologue.

use super::asm::*;
use super::ops_int::{ldv, stv};
use super::{Gen, MOVE_TYS};
use crate::opcodes::*;

pub fn define(g: &mut Gen) {
    g.def(OP_NOP, TY_I8, 0, Asm::new());
    g.each_ty(OP_COPY, &MOVE_TYS, |ty, a| {
        ldv(a, ty, Ext::Zero, 0, S_A);
        stv(a, ty, 0, S_D);
    });
    // Load: d = *(ty*)(ptr_slot(a) + b)
    g.each_ty(OP_LOAD, &MOVE_TYS, |ty, a| {
        let s = TY_LOG2[ty as usize] as u32;
        a.ld(3, Ext::Zero, 9, SP, S_A);
        if s == 4 {
            a.ld(3, Ext::Zero, 0, 9, S_B).ld(3, Ext::Zero, 1, 9, S_B | S_PLUS8);
        } else {
            a.ld(s, Ext::Zero, 0, 9, S_B);
        }
        stv(a, ty, 0, S_D);
    });
    // LoadIdx: d = *(ty*)(ptr_slot(a) + (idx_slot(b) << sub)) for `sub in 0..=4` (non-128 types).
    // Uses a single ARM64 register-offset `ldr` (4 words total) when `sub == 0` or `sub == TY_LOG2[ty]`,
    // and `add x9, x9, x1, lsl #sub; ldr [x9]` (5 words) for mismatched scales.
    for &ty in &[TY_I8, TY_I16, TY_I32, TY_I64, TY_F32, TY_F64, TY_PTR] {
        let s = TY_LOG2[ty as usize] as u32;
        for sh in 0..5u8 {
            let mut a = Asm::new();
            a.ld(3, Ext::Zero, 9, SP, S_A);
            a.ld(3, Ext::Zero, 1, SP, S_B);
            if sh == 0 {
                a.ld_idx(s, 0, 9, 1, false);
            } else if sh as u32 == s {
                a.ld_idx(s, 0, 9, 1, true);
            } else {
                a.add_lsl(9, 9, 1, sh as u32);
                a.ld(s, Ext::Zero, 0, 9, S_NONE);
            }
            stv(&mut a, ty, 0, S_D);
            g.def(OP_LOAD_IDX, ty, sh, a);
        }
    }
    // Store: *(ty*)(ptr_slot(d) + b) = a
    g.each_ty(OP_STORE, &MOVE_TYS, |ty, a| {
        let s = TY_LOG2[ty as usize] as u32;
        a.ld(3, Ext::Zero, 9, SP, S_D);
        ldv(a, ty, Ext::Zero, 0, S_A);
        if s == 4 {
            a.st(3, 0, 9, S_B).st(3, 1, 9, S_B | S_PLUS8);
        } else {
            a.st(s, 0, 9, S_B);
        }
    });
    // StoreIdx: *(ty*)(ptr_slot(d) + (idx_slot(b) << sub)) = val_slot(a) for `sub in 0..=4` (non-128 types).
    // Uses a single ARM64 register-offset `str` (4 words total) when `sub == 0` or `sub == TY_LOG2[ty]`,
    // and `add x9, x9, x16, lsl #sub; str [x9]` (5 words) for mismatched scales.
    for &ty in &[TY_I8, TY_I16, TY_I32, TY_I64, TY_F32, TY_F64, TY_PTR] {
        let s = TY_LOG2[ty as usize] as u32;
        for sh in 0..5u8 {
            let mut a = Asm::new();
            a.ld(3, Ext::Zero, 9, SP, S_D);
            ldv(&mut a, ty, Ext::Zero, 0, S_A);
            a.ld(3, Ext::Zero, 16, SP, S_B);
            if sh == 0 {
                a.st_idx(s, 0, 9, 16, false);
            } else if sh as u32 == s {
                a.st_idx(s, 0, 9, 16, true);
            } else {
                a.add_lsl(9, 9, 16, sh as u32);
                a.st(s, 0, 9, S_NONE);
            }
            g.def(OP_STORE_IDX, ty, sh, a);
        }
    }
    // PtrIdx: d = a + (b << sub)
    for sh in 0..5u8 {
        let mut a = Asm::new();
        a.ld(3, Ext::Zero, 0, SP, S_A).ld(3, Ext::Zero, 1, SP, S_B);
        a.add_lsl(0, 0, 1, sh as u32);
        a.st(3, 0, SP, S_D);
        g.def(OP_PTRIDX, TY_I64, sh, a);
    }
    // FrameAddr: d = sp + a (a < 16 MiB); variant 1: any `a` (a frame past 16 MiB);
    // variant 2: auto-selected when `sub == 0 && a < 4096` (single `add x0, sp, #a`).
    let mut a = Asm::new();
    a.add_hole(true, 0, SP, false, K_ADD12_LO, S_A);
    a.add_hole(true, 0, 0, true, K_ADD12_HI, S_A);
    a.st(3, 0, SP, S_D);
    g.def(OP_FRAMEADDR, TY_PTR, 0, a);
    let mut a = Asm::new();
    a.movz_hole(true, 0, 0, S_A).movk_hole(true, 0, 1, S_A);
    a.add_ext(0, SP, 0);
    a.st(3, 0, SP, S_D);
    g.def(OP_FRAMEADDR, TY_PTR, 1, a);
    let mut a = Asm::new();
    a.add_hole(true, 0, SP, false, K_ADD12, S_A);
    a.st(3, 0, SP, S_D);
    g.def(OP_FRAMEADDR, TY_PTR, 2, a);
    // ParamAddr: d = x29 + a (a < 4096)
    let mut a = Asm::new();
    a.add_hole(true, 0, FP, false, K_ADD12, S_A);
    a.st(3, 0, SP, S_D);
    g.def(OP_PARAMADDR, TY_PTR, 0, a);
    // GlobalAddr: sub 0 = data, sub 1 = rodata; FuncAddr: code address.
    for (code, sub, src) in [(OP_GLOBALADDR, 0, S_DATA_A), (OP_GLOBALADDR, 1, S_RODATA_A), (OP_FUNCADDR, 0, S_FUNC_A)] {
        let mut a = Asm::new();
        a.adrp_hole(0, src);
        a.add_hole(true, 0, 0, false, K_PAGEOFF0, src);
        a.st(3, 0, SP, S_D);
        g.def(code, TY_PTR, sub, a);
    }
    // GlobalAddr sub 2: the address import `a` is bound to (a data symbol of a library: an extern static), loaded
    // from its GOT entry.
    let mut a = Asm::new();
    a.adrp_hole(0, S_GOT_A);
    a.ld(3, Ext::Zero, 0, 0, S_NONE);
    a.hole(K_PAGEOFF3, S_GOT_A);
    a.st(3, 0, SP, S_D);
    g.def(OP_GLOBALADDR, TY_PTR, 2, a);
    // TlsAddr: d = &thread_local[a]:
    // - sub 0 (Darwin Mach-O): x0 = descriptor, call its thunk (`tlv_get_addr`, installed by dyld), result in x0.
    // - sub 1 (Linux ARM64 ELF Local-Exec, `a` = Variant-I TPREL offset < 16 MiB): `mrs x0, tpidr_el0; add lo; add hi`.
    // - sub 2 (Linux ARM64 ELF Local-Exec, any 32-bit TPREL offset): `mrs x0, tpidr_el0; movz/movk x16; add x0, x0, x16`.
    // - sub 3 (Linux ARM64 ELF `.so` TLSDESC, `a` = GOT slot index of 16-byte descriptor):
    //   `adrp x0, desc@page; ldr x1, [x0, #lo12]; add x0, x0, #lo12; blr x1; mrs x1, tpidr_el0; add x0, x1, x0`.
    let mut a = Asm::new();
    a.adrp_hole(0, S_TVAR_A);
    a.add_hole(true, 0, 0, false, K_PAGEOFF0, S_TVAR_A);
    a.ld(3, Ext::Zero, 16, 0, S_NONE);
    a.blr(16);
    a.st(3, 0, SP, S_D);
    g.def(OP_TLSADDR, TY_PTR, 0, a);
    let mut a = Asm::new();
    a.raw(0xD53B_D040, "mrs x0, tpidr_el0");
    a.add_hole(true, 0, 0, false, K_ADD12_LO, S_A);
    a.add_hole(true, 0, 0, true, K_ADD12_HI, S_A);
    a.st(3, 0, SP, S_D);
    g.def(OP_TLSADDR, TY_PTR, 1, a);
    let mut a = Asm::new();
    a.raw(0xD53B_D040, "mrs x0, tpidr_el0");
    a.movz_hole(true, 16, 0, S_A).movk_hole(true, 16, 1, S_A);
    a.add_ext(0, 0, 16);
    a.st(3, 0, SP, S_D);
    g.def(OP_TLSADDR, TY_PTR, 2, a);
    let mut a = Asm::new();
    a.adrp_hole(0, S_GOT_A);
    a.ld(3, Ext::Zero, 1, 0, S_NONE);
    a.hole(K_PAGEOFF3, S_GOT_A);
    a.add_hole(true, 0, 0, false, K_PAGEOFF0, S_GOT_A);
    a.blr(1);
    a.raw(0xD53B_D041, "mrs x1, tpidr_el0");
    a.add_lsl(0, 1, 0, 0);
    a.st(3, 0, SP, S_D);
    g.def(OP_TLSADDR, TY_PTR, 3, a);
    // Prologue: frame record, then reserve `a` bytes (multiple of 16, < 16 MiB) of slots below it; variant 1 (a frame
    // of 16 KiB or more): `a | b << 32` bytes (< 256 TiB), the stack probed every 4 KiB on the way down (as rustc's
    // inline stack probes: a frame larger than the guard page cannot jump over it), x16 the size, x17 the new `sp`.
    let mut a = Asm::new();
    a.push_frame();
    a.mov_sp_from(FP, SP);
    a.sub_hole(SP, SP, false, K_ADD12_LO, S_A);
    a.sub_hole(SP, SP, true, K_ADD12_HI, S_A);
    g.def(OP_PROLOGUE, TY_I64, 0, a);
    // Variant 2: a frame under 4 KiB, one `sub`.
    let mut a = Asm::new();
    a.push_frame();
    a.mov_sp_from(FP, SP);
    a.sub_hole(SP, SP, false, K_ADD12, S_A);
    g.def(OP_PROLOGUE, TY_I64, 2, a);
    // Variant 3: zero-sized frame (no `sub sp`).
    let mut a = Asm::new();
    a.push_frame();
    a.mov_sp_from(FP, SP);
    g.def(OP_PROLOGUE, TY_I64, 3, a);
    // Variant 4: frameless register-only leaf (0 words; LR stays in `x30`, `sp` unchanged).
    g.def(OP_PROLOGUE, TY_I64, 4, Asm::new());
    // Variant 5: frame < 4 KiB + 1 callee-saved pair (`x19` at `[x29, #-8]`, `x20` at `[x29, #-16]`, matching Apple
    // `UNWIND_ARM64_FRAME_X19_X20_PAIR`). Caller adds `+16` to `a` so `[x29, #-16]` sits above local slots.
    let mut a = Asm::new();
    a.push_frame();
    a.mov_sp_from(FP, SP);
    a.sub_hole(SP, SP, false, K_ADD12, S_A);
    a.raw(0xA93F_4FB4, "stp x20, x19, [x29, #-16]");
    g.def(OP_PROLOGUE, TY_I64, 5, a);
    // Variant 6: frame < 4 KiB + 2 callee-saved pairs (`x19..x22`, matching `X19_X20_PAIR | X21_X22_PAIR`).
    let mut a = Asm::new();
    a.push_frame();
    a.mov_sp_from(FP, SP);
    a.sub_hole(SP, SP, false, K_ADD12, S_A);
    a.raw(0xA93F_4FB4, "stp x20, x19, [x29, #-16]");
    a.raw(0xA93E_57B6, "stp x22, x21, [x29, #-32]");
    g.def(OP_PROLOGUE, TY_I64, 6, a);
    // Variant 7: frame < 16 MiB + 2 callee-saved pairs (`x19..x22`).
    let mut a = Asm::new();
    a.push_frame();
    a.mov_sp_from(FP, SP);
    a.sub_hole(SP, SP, false, K_ADD12_LO, S_A);
    a.sub_hole(SP, SP, true, K_ADD12_HI, S_A);
    a.raw(0xA93F_4FB4, "stp x20, x19, [x29, #-16]");
    a.raw(0xA93E_57B6, "stp x22, x21, [x29, #-32]");
    g.def(OP_PROLOGUE, TY_I64, 7, a);
    // Extended callee-saved prologues on `TY_PTR` (O(1) `stencil_id` lookup, `sub != 0`):
    // - `TY_PTR sub 3`: frame < 16 MiB + 1 pair (`x19..x20`, caller adds `+16` to `a`).
    // - `TY_PTR sub 4`: frame < 16 MiB + 3 pairs (`x19..x24`, caller adds `+48` to `a`).
    // - `TY_PTR sub 5`: frame < 4 KiB  + 3 pairs (`x19..x24`, caller adds `+48` to `a`).
    // - `TY_PTR sub 6`: frame < 4 KiB  + 4 pairs (`x19..x26`, caller adds `+64` to `a`).
    // - `TY_PTR sub 7`: frame < 16 MiB + 4 pairs (`x19..x26`, caller adds `+64` to `a`).
    for (sub, big, pairs) in [(3u8, true, 1u8), (4, true, 3), (5, false, 3), (6, false, 4), (7, true, 4)] {
        let mut a = Asm::new();
        a.push_frame();
        a.mov_sp_from(FP, SP);
        if big {
            a.sub_hole(SP, SP, false, K_ADD12_LO, S_A);
            a.sub_hole(SP, SP, true, K_ADD12_HI, S_A);
        } else {
            a.sub_hole(SP, SP, false, K_ADD12, S_A);
        }
        a.raw(0xA93F_4FB4, "stp x20, x19, [x29, #-16]");
        if pairs >= 2 {
            a.raw(0xA93E_57B6, "stp x22, x21, [x29, #-32]");
        }
        if pairs >= 3 {
            a.raw(0xA93D_5FB8, "stp x24, x23, [x29, #-48]");
        }
        if pairs >= 4 {
            a.raw(0xA93C_67BA, "stp x26, x25, [x29, #-64]");
        }
        g.def(OP_PROLOGUE, TY_PTR, sub, a);
    }
    let mut a = Asm::new();
    a.push_frame();
    a.mov_sp_from(FP, SP);
    a.movz_hole(true, 16, 0, S_IMM64).movk_hole(true, 16, 1, S_IMM64).movk_hole(true, 16, 2, S_IMM64);
    a.sub_ext(17, SP, 16);
    a.addsub_imm(true, false, true, SP, SP, 1, true);
    a.cmp_sp(17);
    a.b_cond_skip(9, 3);
    a.raw(0xF900_03FF, "str xzr, [sp]");
    a.raw(0x17FF_FFFC, "b #-16");
    a.mov_sp_from(SP, 17);
    a.raw(0xF900_03FF, "str xzr, [sp]");
    g.def(OP_PROLOGUE, TY_I64, 1, a);
}
