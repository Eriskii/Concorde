//! Atomic stencils (aarch64 with LSE, which every Apple silicon Mac has).
//!
//! `sub` is the memory ordering (`ORD_*`); AcqRel and SeqCst share `ORD_ACQREL` (`ldar`/`stlr`/`...al` forms are
//! sequentially consistent on arm64). Types I8..I64 and PTR map to the sized forms; I128 uses `casp`.
//! Registers: x9 = address, x0/x1 value temporaries, x2.. for compare-and-swap; nothing else is touched.

#![allow(clippy::type_complexity)]

use super::asm::*;
use super::ops_int::{ldv, stv};
use super::{Gen, INT_TYS};
use crate::opcodes::*;

const NARROW: [u8; 5] = [TY_I8, TY_I16, TY_I32, TY_I64, TY_PTR];
const ORDS: [u8; 4] = [ORD_RELAXED, ORD_ACQUIRE, ORD_RELEASE, ORD_ACQREL];

fn sz(ty: u8) -> u32 {
    TY_LOG2[ty as usize] as u32
}

/// Hole addend selecting `+ size(ty)` bytes (1, 2, 4, 8).
fn plus(bytes: u32) -> u8 {
    match bytes {
        1 => S_PLUS1,
        2 => S_PLUS2,
        4 => S_PLUS4,
        _ => S_PLUS8,
    }
}

fn def_ord(g: &mut Gen, code: u8, ty: u8, ords: &[u8], f: impl Fn(&mut Asm, u8)) {
    for &o in ords {
        let mut a = Asm::new();
        f(&mut a, o);
        g.def(code, ty, o, a);
    }
}

/// `a + 128-bit loop`: x2,x3 = old, x6,x7 = operand; `body` computes the new value into x4,x5.
fn loop128(a: &mut Asm, ord: u8, body: impl Fn(&mut Asm)) {
    a.ld(3, Ext::Zero, 9, SP, S_A);
    ldv(a, TY_I128, Ext::Zero, 6, S_B);
    a.ldp(2, 3, 9, 0);
    let start = a.words.len();
    body(a);
    a.mov(true, 10, 2).mov(true, 11, 3);
    a.casp(ord, 2, 4, 9);
    a.cmp(true, 2, 10).ccmp(3, 11, 0, EQ);
    let back = (a.words.len() - start) as u32;
    a.b_cond_back(NE, back);
    stv(a, TY_I128, 2, S_D);
}

fn define_128(g: &mut Gen) {
    let t = TY_I128;
    // load: casp(0, 0) returns the current value atomically (and rewrites the same zero... only if it was zero).
    def_ord(g, OP_ATOMIC_LOAD, t, &[ORD_RELAXED, ORD_ACQUIRE, ORD_ACQREL], |a, o| {
        a.ld(3, Ext::Zero, 9, SP, S_A);
        a.mov(true, 2, ZR).mov(true, 3, ZR);
        a.casp(o, 2, 2, 9);
        stv(a, t, 2, S_D);
    });
    // store: swap loop, discarding the old value.
    def_ord(g, OP_ATOMIC_STORE, t, &[ORD_RELAXED, ORD_RELEASE, ORD_ACQREL], |a, o| {
        a.ld(3, Ext::Zero, 9, SP, S_D);
        ldv(a, t, Ext::Zero, 4, S_A);
        a.ldp(2, 3, 9, 0);
        let start = a.words.len();
        a.mov(true, 10, 2).mov(true, 11, 3);
        a.casp(o, 2, 4, 9);
        a.cmp(true, 2, 10).ccmp(3, 11, 0, EQ);
        let back = (a.words.len() - start) as u32;
        a.b_cond_back(NE, back);
    });
    def_ord(g, OP_ATOMIC_XCHG, t, &ORDS, |a, o| {
        loop128(a, o, |a| {
            a.mov(true, 4, 6).mov(true, 5, 7);
        })
    });
    // compare-exchange: `b` names {expected, desired} (32 bytes, b < 4096), result (old, flag at d+16), d < 4096.
    def_ord(g, OP_ATOMIC_CAS, t, &ORDS, |a, o| {
        a.ld(3, Ext::Zero, 9, SP, S_A);
        a.add_hole(true, 10, SP, false, K_ADD12, S_B);
        a.ldp(2, 3, 10, 0).ldp(4, 5, 10, 16);
        a.mov(true, 6, 2).mov(true, 7, 3);
        a.casp(o, 2, 4, 9);
        a.cmp(true, 2, 6).ccmp(3, 7, 0, EQ).cset(8, EQ);
        a.add_hole(true, 10, SP, false, K_ADD12, S_D);
        a.stp(2, 3, 10, 0);
        a.addsub_imm(false, false, true, 10, 10, 16, false);
        a.st(0, 8, 10, S_NONE);
    });
    let ops: [(u8, fn(&mut Asm)); 5] = [
        (OP_FETCH_ADD, |a| {
            a.alu("adds", true, 4, 2, 6).alu("adc", true, 5, 3, 7);
        }),
        (OP_FETCH_SUB, |a| {
            a.alu("subs", true, 4, 2, 6).alu("sbc", true, 5, 3, 7);
        }),
        (OP_FETCH_AND, |a| {
            a.alu("and", true, 4, 2, 6).alu("and", true, 5, 3, 7);
        }),
        (OP_FETCH_OR, |a| {
            a.alu("orr", true, 4, 2, 6).alu("orr", true, 5, 3, 7);
        }),
        (OP_FETCH_XOR, |a| {
            a.alu("eor", true, 4, 2, 6).alu("eor", true, 5, 3, 7);
        }),
    ];
    for (code, f) in ops {
        def_ord(g, code, t, &ORDS, |a, o| loop128(a, o, f));
    }
    def_ord(g, OP_FETCH_NAND, t, &ORDS, |a, o| {
        loop128(a, o, |a| {
            a.alu("and", true, 4, 2, 6).alu("and", true, 5, 3, 7);
            a.alu("orn", true, 4, ZR, 4).alu("orn", true, 5, ZR, 5);
        })
    });
    // min/max: compare old with operand (128-bit), select. HS: unsigned old >= val, GE: signed old >= val.
    for (code, cond, keep_old) in
        [(OP_FETCH_UMAX, HS, true), (OP_FETCH_UMIN, HS, false), (OP_FETCH_SMAX, GE, true), (OP_FETCH_SMIN, GE, false)]
    {
        def_ord(g, code, t, &ORDS, |a, o| {
            loop128(a, o, |a| {
                a.cmp(true, 2, 6).alu("sbcs", true, ZR, 3, 7);
                if keep_old {
                    a.csel(true, 4, 2, 6, cond).csel(true, 5, 3, 7, cond);
                } else {
                    a.csel(true, 4, 6, 2, cond).csel(true, 5, 7, 3, cond);
                }
            })
        });
    }
}

pub fn define(g: &mut Gen) {
    for &ty in &NARROW {
        let s = sz(ty);
        let bytes = 1u32 << s;
        // load: relaxed is a plain aligned load, acquire/seq_cst `ldar`.
        def_ord(g, OP_ATOMIC_LOAD, ty, &[ORD_RELAXED, ORD_ACQUIRE, ORD_ACQREL], |a, o| {
            a.ld(3, Ext::Zero, 9, SP, S_A);
            if o == ORD_RELAXED {
                a.ld(s, Ext::Zero, 0, 9, S_NONE);
            } else {
                a.ldar(s, 0, 9);
            }
            stv(a, ty, 0, S_D);
        });
        // store: `d` = pointer slot, `a` = value slot. release/seq_cst `stlr`.
        def_ord(g, OP_ATOMIC_STORE, ty, &[ORD_RELAXED, ORD_RELEASE, ORD_ACQREL], |a, o| {
            a.ld(3, Ext::Zero, 9, SP, S_D);
            ldv(a, ty, Ext::Zero, 0, S_A);
            if o == ORD_RELAXED {
                a.st(s, 0, 9, S_NONE);
            } else {
                a.stlr(s, 0, 9);
            }
        });
        def_ord(g, OP_ATOMIC_XCHG, ty, &ORDS, |a, o| {
            a.ld(3, Ext::Zero, 9, SP, S_A);
            ldv(a, ty, Ext::Zero, 1, S_B);
            a.swp(s, o, 1, 0, 9);
            stv(a, ty, 0, S_D);
        });
        // compare-exchange: `b` names {expected, desired} adjacent; result (old value, success flag at d + size).
        def_ord(g, OP_ATOMIC_CAS, ty, &ORDS, |a, o| {
            a.ld(3, Ext::Zero, 9, SP, S_A);
            ldv(a, ty, Ext::Zero, 2, S_B);
            a.ld(s, Ext::Zero, 3, SP, S_B | plus(bytes));
            a.mov(s == 3, 4, 2);
            a.cas(s, o, 2, 3, 9);
            a.cmp(s == 3, 2, 4).cset(5, EQ);
            stv(a, ty, 2, S_D);
            a.st(0, 5, SP, S_D | plus(bytes));
        });
        // fetch ops: old value out. sub = negate then add; and = clear of the complement.
        for (code, opc, pre) in [
            (OP_FETCH_ADD, 0, None),
            (OP_FETCH_SUB, 0, Some("sub")),
            (OP_FETCH_AND, 1, Some("orn")),
            (OP_FETCH_XOR, 2, None),
            (OP_FETCH_OR, 3, None),
            (OP_FETCH_SMAX, 4, None),
            (OP_FETCH_SMIN, 5, None),
            (OP_FETCH_UMAX, 6, None),
            (OP_FETCH_UMIN, 7, None),
        ] {
            def_ord(g, code, ty, &ORDS, |a, o| {
                a.ld(3, Ext::Zero, 9, SP, S_A);
                ldv(a, ty, Ext::Zero, 1, S_B);
                if let Some(p) = pre {
                    a.alu(p, s == 3, 1, ZR, 1);
                }
                a.lse_rmw(opc, s, o, 1, 0, 9);
                stv(a, ty, 0, S_D);
            });
        }
        // nand: compare-and-swap loop (no LSE form).
        def_ord(g, OP_FETCH_NAND, ty, &ORDS, |a, o| {
            let w = s == 3;
            a.ld(3, Ext::Zero, 9, SP, S_A);
            ldv(a, ty, Ext::Zero, 1, S_B);
            a.ld(s, Ext::Zero, 2, 9, S_NONE);
            let start = a.words.len();
            a.alu("and", w, 3, 2, 1).alu("orn", w, 3, ZR, 3).mov(w, 4, 2);
            a.cas(s, o, 2, 3, 9);
            a.cmp(w, 2, 4);
            let back = (a.words.len() - start) as u32;
            a.b_cond_back(NE, back);
            stv(a, ty, 2, S_D);
        });
    }
    define_128(g);
    // fences: relaxed = compiler-only (no code), acquire = `dmb ishld`, release/acqrel/seqcst = `dmb ish`.
    for (o, ld_only) in [(ORD_ACQUIRE, true), (ORD_RELEASE, false), (ORD_ACQREL, false)] {
        let mut a = Asm::new();
        a.dmb(ld_only);
        g.def(OP_FENCE, TY_I8, o, a);
    }
    g.def(OP_FENCE, TY_I8, ORD_RELAXED, Asm::new());
    let _ = INT_TYS;
}
