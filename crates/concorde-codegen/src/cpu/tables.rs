//! Rust twin of `cg_prelude.metal`: stencil table access, per-op word counts, constant materialization plan.
//! Every function mirrors its Metal counterpart line for line; keep them in lockstep.

#![allow(clippy::chunks_exact_to_as_chunks)]

use crate::ir::{Op, copy_chunks};
use crate::opcodes::*;

pub const NO_STENCIL: u32 = 0xFFFF;
const STENCILS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/stencils.bin"));

/// The serialized stencil table (the same bytes the GPU uploads), as words.
pub struct Tables {
    pub blob: Vec<u32>,
}

impl Default for Tables {
    fn default() -> Self {
        Self::new()
    }
}

impl Tables {
    pub fn new() -> Self {
        Tables { blob: STENCILS.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
    }

    fn lut(&self, idx: usize) -> u32 {
        let v = self.blob[self.blob[2] as usize + (idx >> 1)];
        if idx & 1 != 0 { v >> 16 } else { v & 0xFFFF }
    }

    pub fn stencil_id(&self, op: &Op) -> u32 {
        let code = op.code as u32;
        if code as usize >= N_OPCODES || op.ty as usize >= N_TY {
            return NO_STENCIL;
        }
        let mut sub = (op.flags & 7) as u32;
        let rule = (self.blob[self.blob[6] as usize + (code >> 2) as usize] >> ((code & 3) * 8)) & 0xFF;
        if rule == RULE_B12 as u32 {
            sub = (op.b >= 4096) as u32;
        }
        self.lut((((code * 8) + op.ty as u32) * 8 + sub) as usize)
    }

    /// (info0, info1) of a stencil: `info0 = word_off | n_words << 16 | n_holes << 24`.
    pub fn info(&self, id: u32) -> (u32, u32) {
        let i = self.blob[3] as usize + 2 * id as usize;
        (self.blob[i], self.blob[i + 1])
    }

    pub fn stencil_words(&self, id: u32) -> u32 {
        (self.info(id).0 >> 16) & 0xFF
    }

    pub fn op_words(&self, op: &Op) -> u32 {
        self.op_id_words(op).1
    }

    /// The op's stencil id (`NO_STENCIL` for `Const`, `CopyN` and `Memcpy`, emitted without one, and for an op that has
    /// none) and its words (`op_words`).
    #[inline]
    pub fn op_id_words(&self, op: &Op) -> (u32, u32) {
        if op.code == OP_CONST {
            return (NO_STENCIL, const_plan(op).0 + 1);
        }
        if op.code == OP_COPYN || op.code == OP_MEMCPY {
            return (NO_STENCIL, 2 + 2 * copy_chunks(op.b));
        }
        let id = self.stencil_id(op);
        (id, if id == NO_STENCIL { 0 } else { self.stencil_words(id) })
    }

    /// Store-to-load forwarding producer kind (twin of `op_prod_kind` in `cg_prelude.metal`):
    /// 0 none, 1 `str w0, [sp, #d]` (zero-extended `x0`), 2 `str x0, [sp, #d]`.
    #[inline]
    pub fn op_prod_kind(&self, op: &Op) -> u32 {
        if op.code == OP_CONST {
            return match op.ty {
                TY_I32 | TY_F32 => 1,
                TY_I64 | TY_F64 | TY_PTR => 2,
                _ => 0,
            };
        }
        if op.code == OP_COPYN || op.code == OP_MEMCPY {
            return 0;
        }
        let id = self.stencil_id(op);
        if id == NO_STENCIL { 0 } else { (self.info(id).1 >> 16) & 3 }
    }

    /// Whether `curr` (stencil `curr_id`) can skip its leading `ldr x0/w0, [sp, #a]` because `prev` just stored that
    /// exact register and width into slot `prev.d == curr.a` (twin of `can_forward` in `cg_prelude.metal`).
    #[inline]
    pub fn can_forward(&self, prev: &Op, curr: &Op, curr_id: u32) -> bool {
        if curr_id == NO_STENCIL {
            return false;
        }
        let cons = (self.info(curr_id).1 >> 18) & 3;
        if cons == 0 {
            return false;
        }
        let prod = self.op_prod_kind(prev);
        if prod != cons || prev.d != curr.a {
            return false;
        }
        let s = cons + 1;
        (curr.a & ((1u32 << s) - 1)) == 0 && (curr.a >> s) < 4096
    }
}

pub fn const_value(op: &Op) -> u64 {
    let v = op.a as u64 | (op.b as u64) << 32;
    match op.ty {
        0 => v & 0xFF,
        1 => v & 0xFFFF,
        2 | 5 => v & 0xFFFF_FFFF,
        _ => v,
    }
}

/// `(count, neg, wide)`: number of move-wide instructions, whether the first is `movn`, 64-bit destination.
pub fn const_plan(op: &Op) -> (u32, bool, bool) {
    let v = const_value(op);
    let wide = matches!(op.ty, TY_I64 | TY_F64 | TY_PTR);
    let nch = if wide { 4 } else { 2 };
    let (mut nz, mut nf) = (0u32, 0u32);
    for k in 0..nch {
        let c = ((v >> (16 * k)) & 0xFFFF) as u32;
        nz += (c != 0) as u32;
        nf += (c != 0xFFFF) as u32;
    }
    let neg = nf < nz;
    ((if neg { nf } else { nz }).max(1), neg, wide)
}
