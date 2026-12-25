//! Rust twin of `cg_prelude.metal`: stencil table access, per-op word counts, constant materialization plan.
//! Every function mirrors its Metal counterpart line for line; keep them in lockstep.

#![allow(clippy::chunks_exact_to_as_chunks)]

use crate::ir::{Op, copy_words_op};
use crate::opcodes::*;

pub const NO_STENCIL: u32 = 0xFFFF;
pub const NO_DIRECT: u32 = 0xFF;
const STENCILS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/stencils.bin"));

/// The serialized stencil table (the same bytes the GPU uploads), backed by a process-wide immutable word slice.
#[derive(Clone, Copy)]
pub struct Tables {
    pub blob: &'static [u32],
}

impl Default for Tables {
    fn default() -> Self {
        Self::new()
    }
}

impl Tables {
    pub fn new() -> Self {
        static BLOB: std::sync::OnceLock<Box<[u32]>> = std::sync::OnceLock::new();
        let blob = BLOB.get_or_init(|| {
            STENCILS.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        });
        Tables { blob }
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
        } else if code == OP_FRAMEADDR as u32 && sub == 0 && op.a < 4096 {
            sub = 2;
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
            return (NO_STENCIL, copy_words_op(op));
        }
        if op.code == OP_RAW_A64 {
            return (NO_STENCIL, op.b);
        }
        let id = self.stencil_id(op);
        (id, if id == NO_STENCIL { 0 } else { self.stencil_words(id) })
    }

    #[inline]
    pub fn op_prod_kind_raw(&self, op: &Op) -> u32 {
        if op.code == OP_CONST {
            if const_direct_reg(op) != 0 {
                return 0;
            }
            return match op.ty {
                TY_I8 => 1,
                TY_I16 => 2,
                TY_I32 | TY_F32 => 3,
                TY_I64 | TY_F64 | TY_PTR => 4,
                _ => 0,
            };
        }
        if op.code == OP_COPYN
            || op.code == OP_MEMCPY
            || op.code == OP_RAW_A64
            || (op.code == OP_RETVAL && (op.flags & 7) != 0)
        {
            return 0;
        }
        let id = self.stencil_id(op);
        if id == NO_STENCIL || direct_reg_words(op, id) != NO_DIRECT {
            return 0;
        }
        (self.info(id).1 >> 16) & 7
    }

    /// Store-to-load forwarding producer kind (twin of `op_prod_kind` in `cg_prelude.metal`):
    /// 0 none, 1 byte-clean `strb w0`, 2 half-clean `strh w0`, 3 zero-ext `str w0`, 4 `str x0`, 5 `str s0`, 6 `str d0`.
    #[inline]
    pub fn op_prod_kind(&self, op: &Op) -> u32 {
        if const_zero_store(op) {
            return 0;
        }
        let raw = self.op_prod_kind_raw(op);
        if raw == 0 || op.code == OP_CONST {
            return raw;
        }
        if cache_reg(unpack_fd(op.flags)) != 0 {
            let id = self.stencil_id(op);
            if id != NO_STENCIL && ((self.info(id).1 >> 29) & 1) != 0 {
                return 0;
            }
        }
        raw
    }

    /// Whether `curr` (stencil `curr_id`) can skip its leading `ldr{b,h,w,x,s,d} r0, [sp, #a]` because `prev` just
    /// stored that exact register and width into slot `prev.d == curr.a` (twin of `can_forward` in `cg_prelude.metal`).
    #[inline]
    pub fn can_forward(&self, prev: &Op, curr: &Op, curr_id: u32) -> bool {
        if curr_id == NO_STENCIL {
            return false;
        }
        let info1 = self.info(curr_id).1;
        if patch_ra_reg(curr, info1) != 0 {
            return false;
        }
        let cons = (info1 >> 19) & 7;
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

    /// Zero-word-delta `S_B` forwarding (or `OP_ARG 1..7` / `OP_ARGS TY_PTR 0` `r0` forwarding): returns the
    /// `mov r1, r0` / `fmov r1, r0` / `mov r{k}, r0` word to emit at `out[0]` when `prev` just stored the operand
    /// into `r0`, else `0` (twin of `forward_b_mov_p` in `cg_prelude.metal`).
    #[inline]
    pub fn forward_b_mov(&self, prev: &Op, curr: &Op, curr_id: u32) -> u32 {
        if curr_id == NO_STENCIL || skip_x9_base_reg(curr) != 0 {
            return 0;
        }
        let info1 = self.info(curr_id).1;
        if patch_ra_reg(curr, info1) != 0 || patch_rb_reg(curr, info1) != 0 {
            return 0;
        }
        let cons_b = (info1 >> 22) & 7;
        let prod = self.op_prod_kind(prev);
        if cons_b == 0 {
            return arg_fwd_mov_p(prod, prev, curr);
        }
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
        if curr_id == NO_STENCIL || skip_x9_base_reg(curr) != 0 {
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

    /// Whether `curr` (`OP_STORE` with `skip_x9_base_reg(curr) != 0` and non-128 type) can skip both word 0
    /// (`ldr x9, [sp, #d]`) and word 1 (`ldr r0, [sp, #a]`) because `prev` just stored `curr.a` in `r0` (twin of
    /// `can_forward_store_val` in `cg_prelude.metal`).
    #[inline]
    pub fn can_forward_store_val(&self, prev: &Op, curr: &Op) -> bool {
        can_forward_store_val_p(self.op_prod_kind(prev), prev, curr)
    }

    /// Trailing dead-store elision: whether `curr` can omit its final `str r0, [sp, #d]` because `next` immediately
    /// consumes `r0` via `can_forward` (and either tears down the frame `ow == 3`, overwrites `[sp, #d]` with >= width,
    /// or `curr` carries `FLAG_DEAD_D`), OR `curr` carries `FLAG_DEAD_D` and `next` consumes `r0` via
    /// `forward_b_mov`, `can_forward_x9`, or `can_forward_store_val` without reading `[sp, #d]` elsewhere (twin of
    /// `can_skip_store` in `cg_prelude.metal`).
    #[inline]
    pub fn can_skip_store(&self, curr: &Op, next: &Op) -> bool {
        if next.code == OP_MEMCPY {
            return has_dead_d(curr.flags)
                && can_forward_memcpy_mask(self.op_prod_kind(curr), curr, next) != 0;
        }
        if matches!(next.code, OP_CONST | OP_COPYN) {
            return false;
        }
        let next_id = self.stencil_id(next);
        if next_id == NO_STENCIL || direct_reg_words(next, next_id) != NO_DIRECT {
            return false;
        }
        let info1 = self.info(next_id).1;
        let dead_d = has_dead_d(curr.flags);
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
        if can_forward_store_val_p(self.op_prod_kind(curr), curr, next) {
            return true;
        }
        if self.forward_b_mov(curr, next, next_id) != 0 {
            let cons_b = (info1 >> 22) & 7;
            if cons_b == 0 {
                return true;
            }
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

    /// Register-cache mirror word `mov/uxtb/uxth r{rd}, r{src}` when `op` has a valid `unpack_fd` (`x12..x15` /
    /// `x19..x26`) and is a GPR `OP_PARAM` (`sub = 0..=7`), GPR `OP_RETVAL` (`sub = 0` for `TY_I8..=TY_I64|TY_PTR`,
    /// `sub = 1..=3` for `TY_I64` `x1..=x3`), or produces a clean GPR scalar (`op_prod_kind` in `1..=4`), else `0`
    /// (twin of `fill_d_mov` in `cg_prelude.metal`).
    #[inline]
    pub fn fill_d_mov(&self, op: &Op) -> u32 {
        let rd = cache_reg(unpack_fd(op.flags));
        if rd == 0 || op.code == OP_STORE_IDX {
            return 0;
        }
        if op.code == OP_PARAM || op.code == OP_RETVAL {
            let src = (op.flags & 7) as u32;
            if op.code == OP_RETVAL {
                if (1..=3).contains(&src) {
                    return if op.ty == TY_I64 { 0xAA00_03E0 | (src << 16) | rd } else { 0 };
                }
                if src != 0 {
                    return 0;
                }
            }
            return match op.ty {
                TY_I8 => 0x5300_1C00 | (src << 5) | rd,
                TY_I16 => 0x5300_3C00 | (src << 5) | rd,
                TY_I32 => 0x2A00_03E0 | (src << 16) | rd,
                TY_I64 | TY_PTR => 0xAA00_03E0 | (src << 16) | rd,
                _ => 0,
            };
        }
        let prod = self.op_prod_kind_raw(op);
        if !(1..=4).contains(&prod) {
            return 0;
        }
        (if prod == 4 { 0xAA00_03E0 } else { 0x2A00_03E0 }) | rd
    }

    /// Zero-word-delta `x12..x15` / `x19..x26` register-cache operand replacements for a stencil op: returns
    /// `(rep_w0, rep_w1, rep_w2)` replacing word 0 / word 1 / word 2 `ldr` with `mov` when `unpack_ca` / `unpack_cb`
    /// / `unpack_fd` (`OP_STORE_IDX` index `op.b`) maps to a valid cache register and the replaced slot is aligned and
    /// in direct reach (twin of `cache_replacements` in `cg_prelude.metal`).
    #[inline]
    pub fn cache_replacements(&self, op: &Op, info1: u32) -> (u32, u32, u32) {
        let ra = cache_reg(unpack_ca(op.flags));
        let rb = cache_reg(unpack_cb(op.flags));
        let cons = (info1 >> 19) & 7;
        let cons_b = (info1 >> 22) & 7;
        let cons_x9 = (info1 >> 25) & 3;
        let mut rep_w0 = 0u32;
        if ra != 0 {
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
            } else if op.code == OP_ARGS {
                if op.ty == TY_PTR && (op.flags & 7) == 0 && (op.a & 7) == 0 && (op.a >> 3) < 4096 {
                    rep_w0 = 0xAA00_03E8 | (ra << 16);
                } else if op.ty == TY_I8 && op.a < 4096 {
                    rep_w0 = 0x1300_1C00 | (ra << 5) | (op.flags as u32 & 7);
                } else if op.ty == TY_I16 && (op.a & 1) == 0 && (op.a >> 1) < 4096 {
                    rep_w0 = 0x1300_3C00 | (ra << 5) | (op.flags as u32 & 7);
                }
            }
        }
        if rep_w0 == 0 && rb != 0 && cons_x9 == 2 && (op.d & 7) == 0 && (op.d >> 3) < 4096 {
            rep_w0 = 0xAA00_03E9 | (rb << 16);
        }
        let mut rep_w1 = 0u32;
        if rb != 0 && (1..=4).contains(&cons_b) {
            let s = fwd_scale(cons_b);
            if (op.b & ((1u32 << s) - 1)) == 0 && (op.b >> s) < 4096 {
                rep_w1 = (if cons_b == 4 { 0xAA00_03E1 } else { 0x2A00_03E1 }) | (rb << 16);
            }
        } else if ra != 0
            && (op.code == OP_STORE || op.code == OP_ATOMIC_STORE || op.code == OP_STORE_IDX)
            && (op.ty <= 3 || op.ty == 7)
        {
            let s = if op.ty == 3 || op.ty == 7 { 3 } else { op.ty as u32 };
            if (op.a & ((1u32 << s) - 1)) == 0 && (op.a >> s) < 4096 {
                rep_w1 = (if s == 3 { 0xAA00_03E0 } else { 0x2A00_03E0 }) | (ra << 16);
            }
        }
        let mut rep_w2 = 0u32;
        if op.code == OP_STORE_IDX {
            let ri = cache_reg(unpack_fd(op.flags));
            if ri != 0 && (op.b & 7) == 0 && (op.b >> 3) < 4096 {
                rep_w2 = 0xAA00_03F0 | (ri << 16);
            }
        }
        (rep_w0, rep_w1, rep_w2)
    }
}

/// Zero-word-delta `r0` forwarding for `OP_ARG 1..7` and `OP_ARGS TY_PTR 0` (`x8` sret): replaces `ldr r{k}, [sp, #a]`
/// with `mov r{k}, r0` when `prev` just wrote `curr.a` into `r0` with matching scalar kind and `curr` has uncached `a`.
/// Twin of `arg_fwd_mov_p` in `cg_prelude.metal`.
#[inline]
pub fn arg_fwd_mov_p(prod: u32, prev: &Op, curr: &Op) -> u32 {
    if prod == 0 || prev.d != curr.a || cache_reg(unpack_ca(curr.flags)) != 0 {
        return 0;
    }
    if curr.code == OP_ARG && (curr.ty <= TY_I64 || curr.ty == TY_PTR) {
        let k = (curr.flags & 7) as u32;
        if k == 0 {
            return 0;
        }
        let want = if curr.ty == TY_PTR { 4 } else { curr.ty as u32 + 1 };
        if prod != want {
            return 0;
        }
        let s = want - 1;
        if (curr.a & ((1u32 << s) - 1)) == 0 && (curr.a >> s) < 4096 {
            return (if want == 4 { 0xAA00_03E0 } else { 0x2A00_03E0 }) | k;
        }
    } else if curr.code == OP_ARGS
        && curr.ty == TY_PTR
        && (curr.flags & 7) == 0
        && prod == 4
        && (curr.a & 7) == 0
        && (curr.a >> 3) < 4096
    {
        return 0xAA00_03E8;
    }
    0
}

#[inline]
pub fn cache_reg(k: u32) -> u32 {
    match k {
        1..=3 => 11 + k,
        4..=7 => 15 + k,
        9..=12 => 14 + k,
        13 => 15,
        _ => 0,
    }
}

/// Cached pointer register `r` (`12..=15` / `19..=26`) when word 0 (`ldr x9, [sp, #ptr]`) of `OP_LOAD` /
/// `OP_LOAD_IDX` / `OP_STORE` / `OP_STORE_IDX` can be skipped and `rn = 9` patched directly to `r` in the stencil's
/// memory/address word(s). Twin of `skip_x9_base_reg` in `cg_prelude.metal`.
#[inline]
pub fn skip_x9_base_reg(op: &Op) -> u32 {
    match op.code {
        OP_LOAD | OP_LOAD_IDX => {
            let ra = cache_reg(unpack_ca(op.flags));
            if ra != 0 && (op.a & 7) == 0 && (op.a >> 3) < 4096 { ra } else { 0 }
        }
        OP_STORE | OP_STORE_IDX => {
            let rb = cache_reg(unpack_cb(op.flags));
            if rb != 0 && (op.d & 7) == 0 && (op.d >> 3) < 4096 { rb } else { 0 }
        }
        _ => 0,
    }
}

/// Whether `OP_CONST 0` emits a single `str{b,h,} wzr/xzr, [sp, #d]` (twin of `const_zero_store` in `cg_prelude.metal`).
#[inline]
pub fn const_zero_store(op: &Op) -> bool {
    op.code == OP_CONST
        && const_value(op) == 0
        && const_direct_reg(op) == 0
        && cache_reg(unpack_fd(op.flags)) == 0
        && !has_dead_d(op.flags)
}

/// Cached register `ra` (`12..=15` / `19..=26`) when word 0 (`ldr r0, [sp, #a]`) of a `CAN_PATCH_RA` (`info1[30]`)
/// stencil can be skipped and `Rn = 0` patched directly to `ra` in `sw[op_wi]`. Twin of `patch_ra_reg` in `cg_prelude.metal`.
#[inline]
pub fn patch_ra_reg(op: &Op, info1: u32) -> u32 {
    if ((info1 >> 30) & 1) == 0 {
        return 0;
    }
    let ra = cache_reg(unpack_ca(op.flags));
    if ra == 0 {
        return 0;
    }
    let cons = (info1 >> 19) & 7;
    if !(1..=4).contains(&cons) {
        return 0;
    }
    let s = fwd_scale(cons);
    if (op.a & ((1u32 << s) - 1)) == 0 && (op.a >> s) < 4096 { ra } else { 0 }
}

/// Cached register `rb` (`12..=15` / `19..=26`) when word 1 (`ldr r1, [sp, #b]`) of a `CAN_PATCH_RB` (`info1[31]`)
/// stencil can be skipped and `Rm = 1` patched directly to `rb` in `sw[2]`. Twin of `patch_rb_reg` in `cg_prelude.metal`.
#[inline]
pub fn patch_rb_reg(op: &Op, info1: u32) -> u32 {
    if ((info1 >> 31) & 1) == 0 {
        return 0;
    }
    let rb = cache_reg(unpack_cb(op.flags));
    if rb == 0 {
        return 0;
    }
    let cons_b = (info1 >> 22) & 7;
    if !(1..=4).contains(&cons_b) {
        return 0;
    }
    let s = fwd_scale(cons_b);
    if (op.b & ((1u32 << s) - 1)) == 0 && (op.b >> s) < 4096 { rb } else { 0 }
}

/// Whether `curr` (`OP_JMPNZ`/`OP_JMPZ` on `TY_I8` with uncached `a`) can skip `ldrb w0, [sp, #a]` and branch
/// directly on `w3` because `prev` (`OP_ADDOVF_*`/`OP_SUBOVF_*`/`OP_MULOVF_*`, `sub == 0`) just stored its overflow
/// flag from `w3` into `prev.d + (1 << prev.ty) == curr.a`. Twin of `can_forward_ovf_w3` in `cg_prelude.metal`.
#[inline]
pub fn can_forward_ovf_w3(prev: &Op, curr: &Op) -> bool {
    (OP_ADDOVF_U..=OP_MULOVF_S).contains(&prev.code)
        && (prev.flags & 7) == 0
        && prev.ty <= TY_I64
        && matches!(curr.code, OP_JMPNZ | OP_JMPZ)
        && curr.ty == TY_I8
        && cache_reg(unpack_ca(curr.flags)) == 0
        && curr.a < 4096
        && curr.a == prev.d.wrapping_add(1u32 << prev.ty)
}

/// Bitmask (`1` = `x9 <- x0` for `curr.d`, `2` = `x10 <- x0` for `curr.a`) for `OP_MEMCPY` pointer forwarding from
/// `prev`'s 64-bit `x0` result. Twin of `can_forward_memcpy_mask` in `cg_prelude.metal`.
#[inline]
pub fn can_forward_memcpy_mask(prod: u32, prev: &Op, curr: &Op) -> u32 {
    if curr.code != OP_MEMCPY
        || prod != 4
        || (curr.d & 7) != 0
        || (curr.a & 7) != 0
        || curr.d >= 32768
        || curr.a >= 32768
    {
        return 0;
    }
    u32::from(prev.d == curr.d) | (u32::from(prev.d == curr.a) << 1)
}

/// Producer kind expected in `r0` by `OP_STORE` for scalar types (`OP_STORE` loads/stores `F32`/`F64` through
/// integer `w0`/`x0`, never `s0`/`d0`; twin of `store_val_kind` in `cg_prelude.metal`).
#[inline]
pub fn store_val_kind(ty: u8) -> u32 {
    match ty {
        TY_I8 => 1,
        TY_I16 => 2,
        TY_I32 | TY_F32 => 3,
        TY_I64 | TY_F64 | TY_PTR => 4,
        _ => 0,
    }
}

#[inline]
pub fn can_forward_store_val_p(prod: u32, prev: &Op, curr: &Op) -> bool {
    if curr.code != OP_STORE || skip_x9_base_reg(curr) == 0 || store_val_cache_reg(curr) != 0 {
        return false;
    }
    let vk = store_val_kind(curr.ty);
    if vk == 0 || prod != vk || prev.d != curr.a {
        return false;
    }
    let s = fwd_scale(vk);
    (curr.a & ((1u32 << s) - 1)) == 0 && (curr.a >> s) < 4096
}

/// Cached value register `ra` (`12..=15` / `19..=26`) when word 1 (`ldr r0, [sp, #a]`) of `OP_STORE` /
/// `OP_STORE_IDX` can be skipped and `rt = 0` patched directly to `ra` in the store word. Twin: `store_val_cache_reg`.
#[inline]
pub fn store_val_cache_reg(op: &Op) -> u32 {
    if matches!(op.code, OP_STORE | OP_STORE_IDX) && (op.ty <= TY_I64 || op.ty == TY_PTR) {
        let ra = cache_reg(unpack_ca(op.flags));
        let s = if op.ty == TY_PTR { 3u32 } else { op.ty as u32 };
        if ra != 0 && (op.a & ((1u32 << s) - 1)) == 0 && (op.a >> s) < 4096 { ra } else { 0 }
    } else {
        0
    }
}

/// Cached index register `rb` (`12..=15` / `19..=26`) when word 1 (`ldr x1, [sp, #b]`) of `OP_LOAD_IDX` can be
/// skipped and `rm = 1` patched directly to `rb`. Twin: `load_idx_cache_reg`.
#[inline]
pub fn load_idx_cache_reg(op: &Op) -> u32 {
    if op.code == OP_LOAD_IDX && op.ty != TY_I128 {
        let rb = cache_reg(unpack_cb(op.flags));
        if rb != 0 && (op.b & 7) == 0 && (op.b >> 3) < 4096 { rb } else { 0 }
    } else {
        0
    }
}

/// Cached index register `ri` (`12..=15` / `19..=26`) when word 2 (`ldr x16, [sp, #b]`) of `OP_STORE_IDX` can be
/// skipped and `rm = 16` patched directly to `ri`. Twin: `store_idx_cache_reg`.
#[inline]
pub fn store_idx_cache_reg(op: &Op) -> u32 {
    if op.code == OP_STORE_IDX && op.ty != TY_I128 {
        let ri = cache_reg(unpack_fd(op.flags));
        if ri != 0 && (op.b & 7) == 0 && (op.b >> 3) < 4096 { ri } else { 0 }
    } else {
        0
    }
}

/// Whether `can_forward_x9` on `op` can skip `mov x9, x0` completely and address `[x0, ...]` directly (all scalar
/// non-128 `OP_LOAD` / `OP_LOAD_IDX` / `OP_STORE` / `OP_STORE_IDX`). Twin: `can_fwd_x9_direct`.
#[inline]
pub fn can_fwd_x9_direct(op: &Op) -> bool {
    matches!(op.code, OP_LOAD | OP_LOAD_IDX | OP_STORE | OP_STORE_IDX) && op.ty != TY_I128
}

/// Cache register `rd` (`12..=15` / `19..=26`) when `OP_CONST` writes directly into `w/x{rd}` via `movz`/`movn`/`movk`
/// (with zero `mov rd, r0`, and zero stack store when `FLAG_REG_ONLY_D` is set), else `0`. Twin of `const_direct_reg`
/// in `cg_prelude.metal`.
#[inline]
pub fn const_direct_reg(op: &Op) -> u32 {
    if op.code == OP_CONST && (op.ty <= TY_I64 || op.ty == TY_PTR) {
        cache_reg(unpack_fd(op.flags))
    } else {
        0
    }
}

/// Whether `[sp, #op.d]` is aligned and in unsigned-offset reach for a trailing `str{b,h,} rd, [sp, #op.d]` of a
/// direct-reg op without `FLAG_REG_ONLY_D`. Twin of `direct_store_ok` in `cg_prelude.metal`.
#[inline]
fn direct_store_ok(op: &Op) -> bool {
    let s = if (OP_ICMP_EQ..=OP_ICMP_SLE).contains(&op.code) {
        0u32
    } else if op.ty == TY_PTR {
        3u32
    } else {
        op.ty as u32
    };
    s <= 3 && (op.d & ((1u32 << s) - 1)) == 0 && (op.d >> s) < 4096
}

/// Encodes trailing `str{b,h,} r{rd}, [sp, #op.d]` for a direct-reg op without `FLAG_REG_ONLY_D`. Twin of
/// `direct_reg_store` in `cg_prelude.metal`.
#[inline]
pub fn direct_reg_store(op: &Op) -> u32 {
    let rd = cache_reg(unpack_fd(op.flags));
    let s = if (OP_ICMP_EQ..=OP_ICMP_SLE).contains(&op.code) {
        0u32
    } else if op.ty == TY_PTR {
        3u32
    } else {
        op.ty as u32
    };
    0x3900_03E0 | (s << 30) | ((op.d >> s) << 10) | rd
}

/// Direct register-patched ARM64 instruction count (`0`, `1`, `2`, `3`, or `4` words, else `NO_DIRECT`) when all
/// operands of `op` (with valid `id != NO_STENCIL`) already live in cached registers (`x12..x15` / `x19..x26`) and any
/// scalar output either is register-only (`FLAG_REG_ONLY_D`) or mirrors cleanly to `[sp, #op.d]` (`direct_store_ok`).
/// Twin of `direct_reg_words` in `cg_prelude.metal`.
#[inline]
pub fn direct_reg_words(op: &Op, id: u32) -> u32 {
    if id == NO_STENCIL {
        return NO_DIRECT;
    }
    let flags = op.flags as u32;
    let rd = cache_reg(unpack_fd(op.flags));
    let reg_only = (flags & FLAG_REG_ONLY_D as u32) != 0;
    let d_ok = rd != 0 && (reg_only || direct_store_ok(op));
    let st_w = u32::from(!reg_only);
    let ty = op.ty;
    if op.code == OP_FRAMEADDR {
        return if (flags & 7) == 0 && op.a < 4096 && ty == TY_PTR && d_ok { 1 + st_w } else { NO_DIRECT };
    }
    if op.code == OP_PARAMADDR {
        return if (flags & 7) == 0 && op.a < 4096 && ty == TY_PTR && d_ok { 1 + st_w } else { NO_DIRECT };
    }
    let ra = cache_reg(unpack_ca(op.flags));
    if ra == 0 {
        return NO_DIRECT;
    }
    let rb = cache_reg(unpack_cb(op.flags));
    match op.code {
        OP_COPY => {
            if ty <= TY_I64 || ty == TY_PTR {
                if d_ok {
                    u32::from(ra != rd) + st_w
                } else if rd == 0 && !has_dead_d(op.flags) {
                    let s = if ty == TY_PTR { 3u32 } else { ty as u32 };
                    if (op.d & ((1u32 << s) - 1)) == 0 && (op.d >> s) < 4096 { 1 } else { NO_DIRECT }
                } else {
                    NO_DIRECT
                }
            } else {
                NO_DIRECT
            }
        }
        OP_ADD | OP_SUB | OP_MUL | OP_SHL | OP_LSHR | OP_ASHR => {
            if rb != 0 && d_ok && (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR) {
                1 + st_w
            } else {
                NO_DIRECT
            }
        }
        OP_AND | OP_OR | OP_XOR => {
            if rb != 0 && d_ok && (ty <= TY_I64 || ty == TY_PTR) { 1 + st_w } else { NO_DIRECT }
        }
        OP_ADDI | OP_SUBI => {
            if d_ok && (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR) && op.b < 4096 {
                if op.b == 0 && ra == rd && (ty == TY_I64 || ty == TY_PTR) { st_w } else { 1 + st_w }
            } else {
                NO_DIRECT
            }
        }
        OP_ANDI | OP_ORI | OP_XORI => {
            let b = op.b;
            let max_b = if ty == TY_I8 { 256u32 } else { 65536u32 };
            let imm_ok = b < max_b && (b == 0 || (b & (b + 1)) == 0 || (b & (b - 1)) == 0);
            let d_imm = d_ok || (rd == 0 && !reg_only && !has_dead_d(op.flags) && direct_store_ok(op));
            if d_imm && (ty <= TY_I64 || ty == TY_PTR) && imm_ok {
                if (op.code == OP_ORI || op.code == OP_XORI) && b == 0 && ra == rd { st_w } else { 1 + st_w }
            } else {
                NO_DIRECT
            }
        }
        OP_SHLI | OP_ASHRI => {
            let width = if ty == TY_I64 || ty == TY_PTR { 64u32 } else { 32u32 };
            let d_imm = d_ok || (rd == 0 && !reg_only && !has_dead_d(op.flags) && direct_store_ok(op));
            if d_imm && (ty == TY_I32 || ty == TY_I64 || ty == TY_PTR) && op.b < width {
                if op.b == 0 && ra == rd && (ty == TY_I64 || ty == TY_PTR) { st_w } else { 1 + st_w }
            } else {
                NO_DIRECT
            }
        }
        OP_LSHRI => {
            let max_sh = match ty {
                TY_I8 => 8u32,
                TY_I16 => 16u32,
                TY_I32 => 32u32,
                TY_I64 | TY_PTR => 64u32,
                _ => 0u32,
            };
            let d_imm = d_ok || (rd == 0 && !reg_only && !has_dead_d(op.flags) && direct_store_ok(op));
            if d_imm && max_sh != 0 && op.b < max_sh {
                if op.b == 0 && ra == rd && (ty == TY_I64 || ty == TY_PTR) { st_w } else { 1 + st_w }
            } else {
                NO_DIRECT
            }
        }
        OP_NEG | OP_NOT => {
            if d_ok && (ty == TY_I32 || ty == TY_I64) { 1 + st_w } else { NO_DIRECT }
        }
        OP_ZEXT => {
            if d_ok && (TY_I16..=TY_I64).contains(&ty) { 1 + st_w } else { NO_DIRECT }
        }
        OP_SEXT => {
            if d_ok && (ty == TY_I32 || ty == TY_I64) { 1 + st_w } else { NO_DIRECT }
        }
        OP_TRUNC => {
            if d_ok && ty <= TY_I64 {
                if ty == TY_I64 && ra == rd { st_w } else { 1 + st_w }
            } else {
                NO_DIRECT
            }
        }
        OP_LOAD => {
            if d_ok && (ty <= TY_I64 || ty == TY_PTR) {
                let s = if ty == TY_PTR { 3u32 } else { ty as u32 };
                if (op.b & ((1u32 << s) - 1)) == 0 && (op.b >> s) < 4096 { 1 + st_w } else { NO_DIRECT }
            } else {
                NO_DIRECT
            }
        }
        OP_STORE => {
            if rb != 0 && (ty <= TY_I64 || ty == TY_PTR) {
                let s = if ty == TY_PTR { 3u32 } else { ty as u32 };
                if (op.b & ((1u32 << s) - 1)) == 0 && (op.b >> s) < 4096 { 1 } else { NO_DIRECT }
            } else {
                NO_DIRECT
            }
        }
        OP_LOAD_IDX => {
            if rb != 0 && d_ok && (ty <= TY_I64 || ty == TY_PTR) {
                let s = if ty == TY_PTR { 3u32 } else { ty as u32 };
                let sub = flags & 7;
                if sub == 0 || sub == s { 1 + st_w } else { NO_DIRECT }
            } else {
                NO_DIRECT
            }
        }
        OP_STORE_IDX => {
            if rb != 0 && rd != 0 && (ty <= TY_I64 || ty == TY_PTR) {
                let s = if ty == TY_PTR { 3u32 } else { ty as u32 };
                let sub = flags & 7;
                if sub == 0 || sub == s { 1 } else { NO_DIRECT }
            } else {
                NO_DIRECT
            }
        }
        OP_PTRIDX => {
            if rb != 0 && d_ok && ty == TY_I64 && (flags & 7) <= 4 { 1 + st_w } else { NO_DIRECT }
        }
        OP_ICMP_EQ | OP_ICMP_NE | OP_ICMP_ULT | OP_ICMP_ULE | OP_ICMP_SLT | OP_ICMP_SLE => {
            let is_signed = op.code >= OP_ICMP_SLT;
            let ty_ok = if is_signed { ty == TY_I32 || ty == TY_I64 } else { ty <= TY_I64 || ty == TY_PTR };
            let sub = flags & 7;
            if d_ok && ty_ok && ((sub == 0 && rb != 0) || (sub == 1 && op.b < 4096)) {
                2 + st_w
            } else {
                NO_DIRECT
            }
        }
        OP_JMPNZ | OP_JMPZ => {
            let sub = flags & 7;
            if ty == TY_I8 && (sub == 0 || sub == 4) { if sub == 4 { 1 } else { 2 } } else { NO_DIRECT }
        }
        OP_JMP_EQ | OP_JMP_NE | OP_JMP_ULT | OP_JMP_ULE | OP_JMP_SLT | OP_JMP_SLE => {
            let is_signed = op.code >= OP_JMP_SLT;
            let ty_ok = if is_signed { ty == TY_I32 || ty == TY_I64 } else { ty <= TY_I64 || ty == TY_PTR };
            let sub = flags & 7;
            let base_sub = sub & 3;
            let is_short = (sub & 4) != 0;
            if ty_ok && ((base_sub == 0 && rb != 0) || (base_sub == 1 && op.b < 4096)) {
                if is_short { 2 } else { 3 }
            } else {
                NO_DIRECT
            }
        }
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S => {
            if ty == TY_I32 || ty == TY_I64 {
                let sub = flags & 7;
                if sub == 0 {
                    let s = ty as u32;
                    if rb != 0 && (op.d & ((1u32 << s) - 1)) == 0 && op.d < 4096 - (1u32 << s) { 4 } else { NO_DIRECT }
                } else if sub == 2 {
                    if rb != 0 && d_ok { 1 + st_w } else { NO_DIRECT }
                } else if sub == 3 {
                    if d_ok && op.b < 4096 { 1 + st_w } else { NO_DIRECT }
                } else {
                    NO_DIRECT
                }
            } else {
                NO_DIRECT
            }
        }
        OP_SELECT => {
            if (flags & 7) == 1 && rb != 0 && d_ok && (ty <= TY_I64 || ty == TY_PTR) {
                2 + st_w
            } else {
                NO_DIRECT
            }
        }
        OP_CALLIND => {
            if (flags & 7) == 0 && (op.a & 7) == 0 && (op.a >> 3) < 4096 { 1 } else { NO_DIRECT }
        }
        _ => NO_DIRECT,
    }
}

/// Encodes word 0 of a direct-reg op (sole word for `drw == 1`, leading `cmp` for `drw == 2`/`3`, or `adds`/`subs` for `drw == 4`).
/// Twin of `direct_reg_word0` in `cg_prelude.metal`.
#[inline]
pub fn direct_reg_word0(op: &Op) -> u32 {
    let flags = op.flags as u32;
    let ra = cache_reg(unpack_ca(op.flags));
    let rb = cache_reg(unpack_cb(op.flags));
    let rd = cache_reg(unpack_fd(op.flags));
    let wide = op.ty == TY_I64 || op.ty == TY_PTR;
    let sf = u32::from(wide) << 31;
    match op.code {
        OP_COPY => {
            if rd != 0 {
                (if wide { 0xAA00_03E0 } else { 0x2A00_03E0 }) | (ra << 16) | rd
            } else {
                let s = if op.ty == TY_PTR { 3u32 } else { op.ty as u32 };
                0x3900_03E0 | (s << 30) | ((op.d >> s) << 10) | ra
            }
        }
        OP_ADD => 0x0B00_0000 | sf | (rb << 16) | (ra << 5) | rd,
        OP_SUB => 0x4B00_0000 | sf | (rb << 16) | (ra << 5) | rd,
        OP_MUL => 0x1B00_7C00 | sf | (rb << 16) | (ra << 5) | rd,
        OP_AND => 0x0A00_0000 | sf | (rb << 16) | (ra << 5) | rd,
        OP_OR => 0x2A00_0000 | sf | (rb << 16) | (ra << 5) | rd,
        OP_XOR => 0x4A00_0000 | sf | (rb << 16) | (ra << 5) | rd,
        OP_SHL => 0x1AC0_2000 | sf | (rb << 16) | (ra << 5) | rd,
        OP_LSHR => 0x1AC0_2400 | sf | (rb << 16) | (ra << 5) | rd,
        OP_ASHR => 0x1AC0_2800 | sf | (rb << 16) | (ra << 5) | rd,
        OP_ADDI => 0x1100_0000 | sf | (op.b << 10) | (ra << 5) | rd,
        OP_SUBI => 0x5100_0000 | sf | (op.b << 10) | (ra << 5) | rd,
        OP_ANDI | OP_ORI | OP_XORI => {
            if op.b == 0 {
                return if op.code == OP_ANDI {
                    0x2A1F_03E0 | sf | rd
                } else {
                    (if wide { 0xAA00_03E0 } else { 0x2A00_03E0 }) | (ra << 16) | rd
                };
            }
            let base = if op.code == OP_ANDI {
                if wide { 0x9240_0000 } else { 0x1200_0000 }
            } else if op.code == OP_ORI {
                if wide { 0xB240_0000 } else { 0x3200_0000 }
            } else if wide {
                0xD240_0000
            } else {
                0x5200_0000
            };
            if (op.b & (op.b + 1)) == 0 {
                let imms = op.b.count_ones() - 1;
                return base | (imms << 10) | (ra << 5) | rd;
            }
            let width = if wide { 64u32 } else { 32u32 };
            let immr = (width - op.b.trailing_zeros()) & (width - 1);
            base | (immr << 16) | (ra << 5) | rd
        }
        OP_SHLI => {
            let width = if wide { 64u32 } else { 32u32 };
            let immr = (width - op.b) & (width - 1);
            let imms = width - 1 - op.b;
            (if wide { 0xD340_0000 } else { 0x5300_0000 }) | (immr << 16) | (imms << 10) | (ra << 5) | rd
        }
        OP_LSHRI => {
            let imms = if wide { 63u32 } else { 31u32 };
            (if wide { 0xD340_0000 } else { 0x5300_0000 }) | (op.b << 16) | (imms << 10) | (ra << 5) | rd
        }
        OP_ASHRI => {
            let imms = if wide { 63u32 } else { 31u32 };
            (if wide { 0x9340_0000 } else { 0x1300_0000 }) | (op.b << 16) | (imms << 10) | (ra << 5) | rd
        }
        OP_NEG => 0x4B00_03E0 | sf | (ra << 16) | rd,
        OP_NOT => 0x2A20_03E0 | sf | (ra << 16) | rd,
        OP_ZEXT => {
            let sub = flags & 7;
            if sub == 0 {
                0x5300_1C00 | (ra << 5) | rd
            } else if sub == 1 {
                0x5300_3C00 | (ra << 5) | rd
            } else {
                0x2A00_03E0 | (ra << 16) | rd
            }
        }
        OP_SEXT => {
            let sub = flags & 7;
            if wide {
                let imms = if sub == 0 { 7u32 } else if sub == 1 { 15u32 } else { 31u32 };
                0x9340_0000 | (imms << 10) | (ra << 5) | rd
            } else {
                let imms = if sub == 0 { 7u32 } else { 15u32 };
                0x1300_0000 | (imms << 10) | (ra << 5) | rd
            }
        }
        OP_TRUNC => {
            if op.ty == TY_I8 {
                0x5300_1C00 | (ra << 5) | rd
            } else if op.ty == TY_I16 {
                0x5300_3C00 | (ra << 5) | rd
            } else if op.ty == TY_I32 {
                0x2A00_03E0 | (ra << 16) | rd
            } else {
                0xAA00_03E0 | (ra << 16) | rd
            }
        }
        OP_LOAD => {
            let s = if op.ty == TY_PTR { 3u32 } else { op.ty as u32 };
            0x3940_0000 | (s << 30) | ((op.b >> s) << 10) | (ra << 5) | rd
        }
        OP_STORE => {
            let s = if op.ty == TY_PTR { 3u32 } else { op.ty as u32 };
            0x3900_0000 | (s << 30) | ((op.b >> s) << 10) | (rb << 5) | ra
        }
        OP_LOAD_IDX => {
            let s = if op.ty == TY_PTR { 3u32 } else { op.ty as u32 };
            let scaled = u32::from((flags & 7) != 0);
            0x3860_6800 | (s << 30) | (rb << 16) | (scaled << 12) | (ra << 5) | rd
        }
        OP_STORE_IDX => {
            let s = if op.ty == TY_PTR { 3u32 } else { op.ty as u32 };
            let scaled = u32::from((flags & 7) != 0);
            0x3820_6800 | (s << 30) | (rd << 16) | (scaled << 12) | (rb << 5) | ra
        }
        OP_FRAMEADDR => 0x9100_03E0 | (op.a << 10) | rd,
        OP_PARAMADDR => 0x9100_03A0 | (op.a << 10) | rd,
        OP_PTRIDX => 0x8B00_0000 | (rb << 16) | ((flags & 7) << 10) | (ra << 5) | rd,
        OP_SELECT => 0x7100_001F | (ra << 5),
        OP_CALLIND => 0xD63F_0000 | (ra << 5),
        OP_JMPNZ => if (flags & 7) == 4 { 0x3500_0000 | ra } else { 0x3400_0040 | ra },
        OP_JMPZ => if (flags & 7) == 4 { 0x3400_0000 | ra } else { 0x3500_0040 | ra },
        OP_ICMP_EQ | OP_ICMP_NE | OP_ICMP_ULT | OP_ICMP_ULE | OP_ICMP_SLT | OP_ICMP_SLE | OP_JMP_EQ | OP_JMP_NE
        | OP_JMP_ULT | OP_JMP_ULE | OP_JMP_SLT | OP_JMP_SLE => {
            if (flags & 3) == 0 {
                0x6B00_001F | sf | (rb << 16) | (ra << 5)
            } else {
                0x7100_001F | sf | (op.b << 10) | (ra << 5)
            }
        }
        OP_ADDOVF_U | OP_ADDOVF_S => {
            let sub = flags & 7;
            if sub == 0 {
                0x2B00_0000 | sf | (rb << 16) | (ra << 5)
            } else if sub == 2 {
                0x2B00_0000 | sf | (rb << 16) | (ra << 5) | rd
            } else {
                0x3100_0000 | sf | (op.b << 10) | (ra << 5) | rd
            }
        }
        OP_SUBOVF_U | OP_SUBOVF_S => {
            let sub = flags & 7;
            if sub == 0 {
                0x6B00_0000 | sf | (rb << 16) | (ra << 5)
            } else if sub == 2 {
                0x6B00_0000 | sf | (rb << 16) | (ra << 5) | rd
            } else {
                0x7100_0000 | sf | (op.b << 10) | (ra << 5) | rd
            }
        }
        _ => 0,
    }
}

/// Inverted condition code for `OP_ICMP_EQ..=OP_ICMP_SLE` and `OP_JMP_EQ..=OP_JMP_SLE` (twin: `direct_reg_inv_cond`).
#[inline]
fn direct_reg_inv_cond(code: u8) -> u32 {
    let k = if code >= OP_JMP_EQ { code - OP_JMP_EQ } else { code - OP_ICMP_EQ };
    match k {
        0 => 1,
        1 => 0,
        2 => 2,
        3 => 8,
        4 => 10,
        _ => 12,
    }
}

/// `cset w{rd}, <cond>` word for 2-word direct-reg `OP_ICMP_EQ..=OP_ICMP_SLE` (twin: `direct_reg_icmp_cset`).
#[inline]
pub fn direct_reg_icmp_cset(op: &Op) -> u32 {
    let rd = cache_reg(unpack_fd(op.flags));
    0x1A9F_07E0 | (direct_reg_inv_cond(op.code) << 12) | rd
}

/// `csel r{rd}, r{rb}, zr, ne` word for 2/3-word direct-reg `OP_SELECT sub=1` (twin: `direct_reg_select_csel`).
#[inline]
pub fn direct_reg_select_csel(op: &Op) -> u32 {
    let rb = cache_reg(unpack_cb(op.flags));
    let rd = cache_reg(unpack_fd(op.flags));
    let sf = u32::from(op.ty == TY_I64 || op.ty == TY_PTR) << 31;
    0x1A9F_1000 | sf | (rb << 5) | rd
}

/// Inverted `b.<cond> .+8` word for 3-word direct-reg `OP_JMP_EQ..=OP_JMP_SLE` (twin: `direct_reg_jmp_bcond`).
#[inline]
pub fn direct_reg_jmp_bcond(code: u8) -> u32 {
    0x5400_0040 | direct_reg_inv_cond(code)
}

/// Direct `b.<cond> #0` template for 2-word short `K_B19` direct-reg `OP_JMP_EQ..=OP_JMP_SLE` (twin:
/// `direct_reg_jmp_bcond_short`).
#[inline]
pub fn direct_reg_jmp_bcond_short(code: u8) -> u32 {
    0x5400_0000 | (direct_reg_inv_cond(code) ^ 1)
}

/// `cset w3, <ovf>` word for 4-word direct-reg `OP_ADDOVF_*`/`OP_SUBOVF_*` (twin: `direct_reg_ovf_cset`).
#[inline]
pub fn direct_reg_ovf_cset(code: u8) -> u32 {
    match code {
        OP_ADDOVF_U => 0x1A9F_37E3,
        OP_SUBOVF_U => 0x1A9F_27E3,
        _ => 0x1A9F_77E3,
    }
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

#[cfg(test)]
mod tests {
    use super::Tables;

    #[test]
    fn tables_new_shares_single_process_wide_static_blob() {
        let a = Tables::new();
        let b = Tables::new();
        assert!(!a.blob.is_empty());
        assert_eq!(a.blob.as_ptr(), b.blob.as_ptr());
        assert_eq!(a.blob.len(), b.blob.len());
    }

    #[test]
    fn wave100_retval_x2_x3_stencils_and_fill_d_mov() {
        use super::NO_STENCIL;
        use crate::ir::Op;
        use crate::opcodes::{OP_RETVAL, TY_I32, TY_I64, pack_fd};

        let t = Tables::new();
        for sub in 0..=3u16 {
            let op = Op { code: OP_RETVAL, ty: TY_I64, flags: sub, d: 16, a: 0, b: 0 };
            assert_ne!(t.stencil_id(&op), NO_STENCIL, "OP_RETVAL sub={sub} must have a stencil");
            assert_eq!(t.op_prod_kind(&op), if sub == 0 { 4 } else { 0 }, "only sub=0 leaves value in x0");
            let cached = Op { code: OP_RETVAL, ty: TY_I64, flags: sub | pack_fd(5), d: 16, a: 0, b: 0 };
            // `pack_fd(5)` -> `x20` (`rd = 20`), `mov x20, x{sub}` = `0xAA00_03E0 | (sub << 16) | 20`.
            assert_eq!(t.fill_d_mov(&cached), 0xAA00_03E0 | ((sub as u32) << 16) | 20);
            if sub >= 1 {
                let bad_ty = Op { code: OP_RETVAL, ty: TY_I32, flags: sub | pack_fd(5), d: 16, a: 0, b: 0 };
                assert_eq!(t.fill_d_mov(&bad_ty), 0, "sub={sub} only accepts TY_I64");
            }
        }
        let bad_sub = Op { code: OP_RETVAL, ty: TY_I64, flags: 4 | pack_fd(5), d: 16, a: 0, b: 0 };
        assert_eq!(t.fill_d_mov(&bad_sub), 0);
    }
}
