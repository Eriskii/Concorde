//! Machine-instruction stencils: SIMD&FP and SVE registers loaded and stored through a pointer slot, and one raw
//! instruction word. A frontend places operands in registers with these (and `Arg`/`ArgF` for general registers),
//! emits the instruction words of an intrinsic with `Insn`, and stores the result (`VSt`, `ZSt`, `RetVal`). Only
//! v0-v7, z0-z7 and p0-p7 are addressed: v8-v15 are callee-saved in AAPCS64.

use super::Gen;
use super::asm::*;
use crate::opcodes::*;

/// `(ty, log2 size)` of the SIMD&FP register classes `VLd`/`VSt` move: b, h, s, d, q, and s/d for floats.
const VTYS: [(u8, u32); 7] =
    [(TY_I8, 0), (TY_I16, 1), (TY_I32, 2), (TY_I64, 3), (TY_I128, 4), (TY_F32, 2), (TY_F64, 3)];

fn vreg(sz: u32, n: u32) -> String {
    format!("{}{n}", ['b', 'h', 's', 'd', 'q'][sz as usize])
}

impl Asm {
    /// SIMD&FP load of 2^`sz` bytes (b, h, s, d, q) at `[rbase, #imm]`, the immediate patched by `K_LDST<sz>`.
    pub fn ldv(&mut self, sz: u32, rt: u32, rbase: u32, src: u8) -> &mut Self {
        let w = if sz == 4 { 0x3DC0_0000 } else { 0x3D40_0000 | (sz << 30) } | (rbase << 5) | rt;
        self.raw(w, format!("ldr {}, [x{rbase}, #0]", vreg(sz, rt)));
        self.hole(K_LDST0 + sz as u8, src)
    }

    pub fn stv(&mut self, sz: u32, rt: u32, rbase: u32, src: u8) -> &mut Self {
        let w = if sz == 4 { 0x3D80_0000 } else { 0x3D00_0000 | (sz << 30) } | (rbase << 5) | rt;
        self.raw(w, format!("str {}, [x{rbase}, #0]", vreg(sz, rt)));
        self.hole(K_LDST0 + sz as u8, src)
    }

    /// SVE `ldr`/`str` of a whole z (`pred` false) or p register at `[rbase]`.
    pub fn ldst_z(&mut self, store: bool, pred: bool, rt: u32, rbase: u32) -> &mut Self {
        let w = match (store, pred) {
            (false, false) => 0x8580_4000,
            (false, true) => 0x8580_0000,
            (true, false) => 0xE580_4000,
            (true, true) => 0xE580_0000,
        } | (rbase << 5)
            | rt;
        let r = format!("{}{rt}", if pred { 'p' } else { 'z' });
        self.raw(w, format!("{} {r}, [x{rbase}]", if store { "str" } else { "ldr" }))
    }
}

pub fn define(g: &mut Gen) {
    for (ty, sz) in VTYS {
        for k in 0..8u32 {
            let mut a = Asm::new();
            a.ld(3, Ext::Zero, 9, SP, S_A).ldv(sz, k, 9, S_B);
            g.def(OP_VLD, ty, k as u8, a);
            let mut a = Asm::new();
            a.ld(3, Ext::Zero, 9, SP, S_D).stv(sz, k, 9, S_B);
            g.def(OP_VST, ty, k as u8, a);
        }
    }
    // SVE: the byte offset is added to the pointer (the scalar-plus-immediate form counts in vector lengths).
    for (ty, pred) in [(TY_I128, false), (TY_I8, true)] {
        for k in 0..8u32 {
            let mut a = Asm::new();
            a.ld(3, Ext::Zero, 9, SP, S_A).add_hole(true, 9, 9, false, K_ADD12, S_B).ldst_z(false, pred, k, 9);
            g.def(OP_ZLD, ty, k as u8, a);
            let mut a = Asm::new();
            a.ld(3, Ext::Zero, 9, SP, S_D).add_hole(true, 9, 9, false, K_ADD12, S_B).ldst_z(true, pred, k, 9);
            g.def(OP_ZST, ty, k as u8, a);
        }
    }
    let mut a = Asm::new();
    a.raw(0, ".inst 0x0").hole(K_WORD, S_A);
    g.def(OP_INSN, TY_I32, 0, a);
}
