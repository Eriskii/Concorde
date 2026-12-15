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
        } else if code == OP_PROLOGUE as u32 && sub == 0 && op.a < 4096 {
            sub = if op.a == 0 { 3 } else { 2 };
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
    /// 0 none, 1 byte-clean `strb w0`, 2 half-clean `strh w0`, 3 zero-ext `str w0`, 4 `str x0`, 5 `str s0`, 6 `str d0`.
    #[inline]
    pub fn op_prod_kind(&self, op: &Op) -> u32 {
        if op.code == OP_CONST {
            return match op.ty {
                TY_I8 => 1,
                TY_I16 => 2,
                TY_I32 | TY_F32 => 3,
                TY_I64 | TY_F64 | TY_PTR => 4,
                _ => 0,
            };
        }
        if op.code == OP_COPYN || op.code == OP_MEMCPY {
            return 0;
        }
        let id = self.stencil_id(op);
        if id == NO_STENCIL { 0 } else { (self.info(id).1 >> 16) & 7 }
    }

    /// Whether `curr` (stencil `curr_id`) can skip its leading `ldr{b,h,w,x,s,d} r0, [sp, #a]` because `prev` just
    /// stored that exact register and width into slot `prev.d == curr.a` (twin of `can_forward` in `cg_prelude.metal`).
    #[inline]
    pub fn can_forward(&self, prev: &Op, curr: &Op, curr_id: u32) -> bool {
        if curr_id == NO_STENCIL {
            return false;
        }
        let cons = (self.info(curr_id).1 >> 19) & 7;
        if cons == 0 {
            return false;
        }
        let prod = self.op_prod_kind(prev);
        if prod != cons || prev.d != curr.a {
            return false;
        }
        let s = fwd_scale(cons);
        (curr.a & ((1u32 << s) - 1)) == 0 && (curr.a >> s) < 4096
    }

    /// Zero-word-delta `S_B` forwarding: returns the `mov r1, r0` / `fmov r1, r0` word to emit at `out[0]` (moving
    /// `sw[0]` to `out[1]` and dropping `sw[1]`) when `prev` just stored `curr.b` into `r0`, else `0` (twin of
    /// `forward_b_mov` in `cg_prelude.metal`).
    #[inline]
    pub fn forward_b_mov(&self, prev: &Op, curr: &Op, curr_id: u32) -> u32 {
        if curr_id == NO_STENCIL {
            return 0;
        }
        let cons_b = (self.info(curr_id).1 >> 22) & 7;
        if cons_b == 0 {
            return 0;
        }
        let prod = self.op_prod_kind(prev);
        if prod != cons_b || prev.d != curr.b || curr.a == curr.b {
            return 0;
        }
        let s = fwd_scale(cons_b);
        if (curr.b & ((1u32 << s) - 1)) != 0 || (curr.b >> s) >= 4096 {
            return 0;
        }
        if cons_b <= 3 {
            0x2A00_03E1
        } else if cons_b == 4 {
            0xAA00_03E1
        } else if cons_b == 5 {
            0x1E20_4001
        } else {
            0x1E60_4001
        }
    }

    /// Zero-word-delta pointer forwarding into `x9`: replaces leading `ldr x9, [sp, #slot]` with `mov x9, x0`
    /// (`0xAA00_03E9`) when `prev` just stored 64-bit `x0` into `#slot` (twin of `can_forward_x9` in
    /// `cg_prelude.metal`).
    #[inline]
    pub fn can_forward_x9(&self, prev: &Op, curr: &Op, curr_id: u32) -> bool {
        if curr_id == NO_STENCIL {
            return false;
        }
        let cx9 = (self.info(curr_id).1 >> 25) & 3;
        if cx9 == 0 {
            return false;
        }
        if self.op_prod_kind(prev) != 4 {
            return false;
        }
        let slot = if cx9 == 2 { curr.d } else { curr.a };
        prev.d == slot && (slot & 7) == 0 && (slot >> 3) < 4096
    }

    /// Trailing dead-store elision: whether `curr` can omit its final `str r0, [sp, #d]` because `next` immediately
    /// consumes `r0` via `can_forward` (and either tears down the frame `ow == 3`, overwrites `[sp, #d]` with >= width,
    /// or `curr` carries `FLAG_DEAD_D`), OR `curr` carries `FLAG_DEAD_D` and `next` consumes `r0` via `forward_b_mov`
    /// or `can_forward_x9` without reading `[sp, #d]` elsewhere (twin of `can_skip_store` in `cg_prelude.metal`).
    #[inline]
    pub fn can_skip_store(&self, curr: &Op, next: &Op) -> bool {
        if matches!(next.code, OP_CONST | OP_COPYN | OP_MEMCPY) {
            return false;
        }
        let next_id = self.stencil_id(next);
        if next_id == NO_STENCIL {
            return false;
        }
        let info1 = self.info(next_id).1;
        let dead_d = (curr.flags & FLAG_DEAD_D) != 0;
        if self.can_forward(curr, next, next_id) {
            if dead_d {
                let cons_b = (info1 >> 22) & 7;
                if cons_b == 0 {
                    return true;
                }
                let sz = 1u64 << fwd_scale(cons_b);
                let (nb, cd) = (next.b as u64, curr.d as u64);
                return nb + sz <= cd || nb >= cd + sz;
            }
            let ow = (info1 >> 27) & 3;
            if ow == 0 {
                return false;
            }
            if ow == 3 {
                return true;
            }
            if next.d != curr.d {
                return false;
            }
            if ow == 1 {
                return true;
            }
            let cons = (info1 >> 19) & 7;
            let sz = 1u64 << fwd_scale(cons);
            let (nb, cd) = (next.b as u64, curr.d as u64);
            return nb + sz <= cd || nb >= cd + sz;
        }
        if !dead_d {
            return false;
        }
        if self.forward_b_mov(curr, next, next_id) != 0 {
            let cons_b = (info1 >> 22) & 7;
            let sz = 1u64 << fwd_scale(cons_b);
            let na_sz = if ((info1 >> 25) & 3) == 3 { 8 } else { sz };
            let (na, cd) = (next.a as u64, curr.d as u64);
            return na + na_sz <= cd || na >= cd + sz;
        }
        if self.can_forward_x9(curr, next, next_id) {
            let cx9 = (info1 >> 25) & 3;
            if cx9 == 1 {
                return true;
            }
            let cd = curr.d as u64;
            if cx9 == 2 {
                let na = next.a as u64;
                if na + 16 > cd && na < cd + 8 {
                    return false;
                }
                if next.code == OP_STORE_IDX {
                    let nb = next.b as u64;
                    if nb + 8 > cd && nb < cd + 8 {
                        return false;
                    }
                }
                return true;
            }
            let nb = next.b as u64;
            return nb + 32 <= cd || nb >= cd + 8;
        }
        false
    }

    /// Register-cache mirror word `mov/uxtb/uxth r{rd}, r{src}` when `op` has `FLAG_FD_SHIFT` in `1..=7` and either is
    /// a GPR `OP_PARAM` (`sub = 0..=7`) or produces a clean GPR scalar (`op_prod_kind` in `1..=4`), else `0` (twin of
    /// `fill_d_mov` in `cg_prelude.metal`).
    #[inline]
    pub fn fill_d_mov(&self, op: &Op) -> u32 {
        let fd = ((op.flags >> FLAG_FD_SHIFT) & 7) as u32;
        if fd == 0 {
            return 0;
        }
        let rd = cache_reg(fd);
        if op.code == OP_PARAM {
            let src = (op.flags & 7) as u32;
            return match op.ty {
                TY_I8 => 0x5300_1C00 | (src << 5) | rd,
                TY_I16 => 0x5300_3C00 | (src << 5) | rd,
                TY_I32 => 0x2A00_03E0 | (src << 16) | rd,
                TY_I64 | TY_PTR => 0xAA00_03E0 | (src << 16) | rd,
                _ => 0,
            };
        }
        let prod = self.op_prod_kind(op);
        if !(1..=4).contains(&prod) {
            return 0;
        }
        (if prod == 4 { 0xAA00_03E0 } else { 0x2A00_03E0 }) | rd
    }

    /// Zero-word-delta `x12..x14` / `x19..x22` register-cache operand replacements for a stencil op: returns
    /// `(rep_w0, rep_w1)` replacing word 0 / word 1 `ldr` with `mov` when `FLAG_CA_SHIFT` / `FLAG_CB_SHIFT` is in
    /// `1..=7` and the replaced slot is aligned and in direct reach (twin of `cache_replacements` in
    /// `cg_prelude.metal`).
    #[inline]
    pub fn cache_replacements(&self, op: &Op, info1: u32) -> (u32, u32) {
        let ca = ((op.flags >> FLAG_CA_SHIFT) & 7) as u32;
        let cb = ((op.flags >> FLAG_CB_SHIFT) & 7) as u32;
        let cons = (info1 >> 19) & 7;
        let cons_b = (info1 >> 22) & 7;
        let cons_x9 = (info1 >> 25) & 3;
        let mut rep_w0 = 0u32;
        if ca != 0 {
            let ra = cache_reg(ca);
            if (1..=4).contains(&cons) {
                let s = fwd_scale(cons);
                if (op.a & ((1u32 << s) - 1)) == 0 && (op.a >> s) < 4096 {
                    rep_w0 = (if cons == 4 { 0xAA00_03E0 } else { 0x2A00_03E0 }) | (ra << 16);
                }
            } else if cons_x9 == 1 || cons_x9 == 3 {
                if (op.a & 7) == 0 && (op.a >> 3) < 4096 {
                    rep_w0 = 0xAA00_03E9 | (ra << 16);
                }
            } else if op.code == OP_ARG && (op.ty <= 3 || op.ty == 7) {
                let s = if op.ty == 3 || op.ty == 7 { 3 } else { op.ty as u32 };
                if (op.a & ((1u32 << s) - 1)) == 0 && (op.a >> s) < 4096 {
                    rep_w0 = (if s == 3 { 0xAA00_03E0 } else { 0x2A00_03E0 }) | (ra << 16) | (op.flags as u32 & 7);
                }
            }
        }
        if rep_w0 == 0 && cb != 0 && cons_x9 == 2 && (op.d & 7) == 0 && (op.d >> 3) < 4096 {
            let rb = cache_reg(cb);
            rep_w0 = 0xAA00_03E9 | (rb << 16);
        }
        let mut rep_w1 = 0u32;
        if cb != 0 && (1..=4).contains(&cons_b) {
            let s = fwd_scale(cons_b);
            if (op.b & ((1u32 << s) - 1)) == 0 && (op.b >> s) < 4096 {
                let rb = cache_reg(cb);
                rep_w1 = (if cons_b == 4 { 0xAA00_03E1 } else { 0x2A00_03E1 }) | (rb << 16);
            }
        } else if ca != 0
            && (op.code == OP_STORE || op.code == OP_ATOMIC_STORE || op.code == OP_STORE_IDX)
            && (op.ty <= 3 || op.ty == 7)
        {
            let s = if op.ty == 3 || op.ty == 7 { 3 } else { op.ty as u32 };
            if (op.a & ((1u32 << s) - 1)) == 0 && (op.a >> s) < 4096 {
                let ra = cache_reg(ca);
                rep_w1 = (if s == 3 { 0xAA00_03E0 } else { 0x2A00_03E0 }) | (ra << 16);
            }
        }
        (rep_w0, rep_w1)
    }
}

#[inline]
fn cache_reg(k: u32) -> u32 {
    if k <= 3 { 11 + k } else { 15 + k }
}

#[inline]
fn fwd_scale(kind: u32) -> u32 {
    if kind <= 4 { kind - 1 } else { kind - 3 }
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
