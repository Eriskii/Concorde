//! Instruction def/use analysis, dead-code liveness, memory/BCE state, and select-diamond matcher (1:1 mirror of `analysis.metal`).

use super::OPT_TRACK_REGS;
use super::inline_pass::{clr_bit, is_bit};
use crate::bytecode::*;

pub(super) fn insn_reads(word: u64, r: u8) -> bool {
    let (op, a, b, c, imm) = decode_insn(word);
    match op {
        OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => false,
        OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET => a == r,
        OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM | OP_FNEG
        | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64
        | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ
        | OP_CTZ | OP_BSWAP | OP_POPCNT => b == r,
        OP_STORE64 | OP_STORE8 => a == r || b == r,
        OP_BOUNDS_CHK => a == r || (c == 0 && b == r),
        OP_CMP_JZ => a == r || ((c & CMP_FLAG_IMM8) == 0 && b == r),
        OP_STORE_IDX64 => a == r || b == r || c == r,
        OP_STORE_IDX8 => a == r || b == r || (imm == 0 && c == r),
        OP_CALL | OP_EXTERN_CALL => c > 0 && (r as u32) >= (b as u32) && (r as u32) < (b as u32) + (c as u32),
        OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => b == r || c == r || ((imm as u32 & 0xFF) as u8) == r,
        OP_CMP_SELECT => {
            let u = imm as u32;
            let fl = ((u >> 16) & 0xFF) as u8;
            b == r || c == r || ((u & 0xFF) as u8) == r || ((fl & CMP_FLAG_IMM8) == 0 && (((u >> 8) & 0xFF) as u8) == r)
        }
        _ => b == r || c == r,
    }
}

#[inline]
pub(super) fn replace_reg_reads(word: u64, old_r: u8, new_r: u8) -> u64 {
    let (op, mut a, mut b, mut c, mut imm) = decode_insn(word);
    match op {
        OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP | OP_CALL
        | OP_EXTERN_CALL => return word,
        OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_RET => {
            if a == old_r {
                a = new_r;
            }
        }
        OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM | OP_FNEG
        | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64
        | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ
        | OP_CTZ | OP_BSWAP | OP_POPCNT => {
            if b == old_r {
                b = new_r;
            }
        }
        OP_STORE64 | OP_STORE8 => {
            if a == old_r {
                a = new_r;
            }
            if b == old_r {
                b = new_r;
            }
        }
        OP_BOUNDS_CHK => {
            if a == old_r {
                a = new_r;
            }
            if c == 0 && b == old_r {
                b = new_r;
            }
        }
        OP_CMP_JZ => {
            if a == old_r {
                a = new_r;
            }
            if (c & CMP_FLAG_IMM8) == 0 && b == old_r {
                b = new_r;
            }
        }
        OP_STORE_IDX64 => {
            if a == old_r {
                a = new_r;
            }
            if b == old_r {
                b = new_r;
            }
            if c == old_r {
                c = new_r;
            }
        }
        OP_STORE_IDX8 => {
            if a == old_r {
                a = new_r;
            }
            if b == old_r {
                b = new_r;
            }
            if imm == 0 && c == old_r {
                c = new_r;
            }
        }
        OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
            if b == old_r {
                b = new_r;
            }
            if c == old_r {
                c = new_r;
            }
            if ((imm as u32 & 0xFF) as u8) == old_r {
                imm = new_r as i32;
            }
        }
        OP_CMP_SELECT => {
            let u = imm as u32;
            let mut ql = (u & 0xFF) as u8;
            let mut qr = ((u >> 8) & 0xFF) as u8;
            let qfl = ((u >> 16) & 0xFF) as u8;
            if b == old_r {
                b = new_r;
            }
            if c == old_r {
                c = new_r;
            }
            if ql == old_r {
                ql = new_r;
            }
            if (qfl & CMP_FLAG_IMM8) == 0 && qr == old_r {
                qr = new_r;
            }
            imm = (ql as i32) | ((qr as i32) << 8) | ((qfl as i32) << 16);
        }
        _ => {
            if b == old_r {
                b = new_r;
            }
            if c == old_r {
                c = new_r;
            }
        }
    }
    encode_insn(op, a, b, c, imm)
}

#[inline]
pub(super) fn insn_def(word: u64) -> Option<u8> {
    let (op, a, _b, _c, _imm) = decode_insn(word);
    match op {
        OP_LOAD_IMM | OP_MOV | OP_ADD | OP_SUB | OP_MUL | OP_DIV | OP_MOD | OP_BIT_AND | OP_BIT_OR | OP_BIT_XOR
        | OP_SHL | OP_SHR | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_EQ | OP_NE | OP_LT | OP_LE | OP_GT
        | OP_GE | OP_CALL | OP_ALLOCA | OP_LOAD64 | OP_LOAD_IDX64 | OP_ADD_IMM | OP_EXTERN_CALL | OP_LOAD8
        | OP_RODATA_ADDR | OP_UDIV | OP_UMOD | OP_LSHR | OP_ULT | OP_ULE | OP_UGT | OP_UGE | OP_FADD | OP_FSUB
        | OP_FMUL | OP_FDIV | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_FEQ
        | OP_FNE | OP_FLT | OP_FLE | OP_FGT | OP_FGE | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64
        | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ
        | OP_BSWAP | OP_POPCNT | OP_LOAD_IDX8 | OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT | OP_CMP_SELECT => Some(a),
        _ => None,
    }
}

#[inline]
pub(super) fn is_pure_def(op: u8) -> bool {
    matches!(
        op,
        OP_LOAD_IMM
            | OP_LOAD_HI32
            | OP_MOV
            | OP_ADD
            | OP_SUB
            | OP_MUL
            | OP_BIT_AND
            | OP_BIT_OR
            | OP_BIT_XOR
            | OP_SHL
            | OP_SHR
            | OP_NEG
            | OP_NOT
            | OP_BIT_NOT
            | OP_BOOL_NORM
            | OP_EQ
            | OP_NE
            | OP_LT
            | OP_LE
            | OP_GT
            | OP_GE
            | OP_ADD_IMM
            | OP_RODATA_ADDR
            | OP_LSHR
            | OP_ULT
            | OP_ULE
            | OP_UGT
            | OP_UGE
            | OP_FADD
            | OP_FSUB
            | OP_FMUL
            | OP_FDIV
            | OP_FNEG
            | OP_FSQRT
            | OP_FABS
            | OP_FFLOOR
            | OP_FCEIL
            | OP_FROUND
            | OP_FTRUNC
            | OP_FEQ
            | OP_FNE
            | OP_FLT
            | OP_FLE
            | OP_FGT
            | OP_FGE
            | OP_I64_TO_F64
            | OP_U64_TO_F64
            | OP_F64_TO_I64
            | OP_F64_TO_U64
            | OP_SHL_IMM
            | OP_SHR_IMM
            | OP_LSHR_IMM
            | OP_AND_MASK
            | OP_ROR_IMM
            | OP_CLZ
            | OP_CTZ
            | OP_BSWAP
            | OP_POPCNT
            | OP_MADD
            | OP_MSUB
            | OP_FMADD
            | OP_SELECT
            | OP_CMP_SELECT
    )
}

pub(super) fn is_dead_from(
    code: &[u64],
    base: usize,
    n: usize,
    _leader_bits: &[u32; 64],
    start_pc: usize,
    reg: u8,
) -> bool {
    if start_pc >= n {
        return true;
    }
    let mut stack = [0u16; 24];
    let mut seen = [0u16; 24];
    let mut sp = 1usize;
    let mut seen_cnt = 1usize;
    stack[0] = start_pc as u16;
    seen[0] = start_pc as u16;
    let mut steps = 0usize;
    while sp > 0 {
        sp -= 1;
        let mut q = stack[sp] as usize;
        while q < n {
            steps += 1;
            if steps > 384 {
                return false;
            }
            let w = code[base + q];
            let op = (w & 0xFF) as u8;
            if op == OP_NOP {
                q += 1;
                continue;
            }
            if insn_reads(w, reg) {
                return false;
            }
            if matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
                break;
            }
            if op == OP_JMP {
                let imm = (w >> 32) as u32 as i32;
                let t = (q as i32) + imm;
                if t >= 0 && (t as usize) < n {
                    let tu = t as u16;
                    let mut dup = false;
                    for i in 0..seen_cnt {
                        if seen[i] == tu {
                            dup = true;
                            break;
                        }
                    }
                    if dup {
                        break;
                    }
                    if seen_cnt >= 24 {
                        return false;
                    }
                    seen[seen_cnt] = tu;
                    seen_cnt += 1;
                    q = tu as usize;
                    continue;
                }
                return false;
            }
            if matches!(op, OP_JZ | OP_JNZ | OP_CMP_JZ) {
                let imm = (w >> 32) as u32 as i32;
                let t = (q as i32) + imm;
                if t >= 0 && (t as usize) < n && q + 1 < n {
                    let tu = t as u16;
                    let mut dup = false;
                    for i in 0..seen_cnt {
                        if seen[i] == tu {
                            dup = true;
                            break;
                        }
                    }
                    if !dup {
                        if seen_cnt >= 24 || sp >= 24 {
                            return false;
                        }
                        seen[seen_cnt] = tu;
                        seen_cnt += 1;
                        stack[sp] = tu;
                        sp += 1;
                    }
                    q += 1;
                    continue;
                }
                return false;
            }
            if insn_def(w) == Some(reg) {
                break;
            }
            q += 1;
        }
    }
    true
}

#[inline]
pub(super) fn cmp_op_to_cond(op: u8) -> u8 {
    match op {
        OP_EQ => CMP_COND_EQ,
        OP_NE => CMP_COND_NE,
        OP_LT => CMP_COND_LT,
        OP_GE => CMP_COND_GE,
        OP_LE => CMP_COND_LE,
        OP_GT => CMP_COND_GT,
        OP_ULT => CMP_COND_LT | CMP_FLAG_UNSIGNED,
        OP_UGE => CMP_COND_GE | CMP_FLAG_UNSIGNED,
        OP_ULE => CMP_COND_LE | CMP_FLAG_UNSIGNED,
        _ => CMP_COND_GT | CMP_FLAG_UNSIGNED,
    }
}

#[inline]
pub(super) fn swap_cmp_cond(cond: u8) -> u8 {
    let uns = cond & CMP_FLAG_UNSIGNED;
    match cond & 7 {
        CMP_COND_LT => CMP_COND_GT | uns,
        CMP_COND_GT => CMP_COND_LT | uns,
        CMP_COND_LE => CMP_COND_GE | uns,
        CMP_COND_GE => CMP_COND_LE | uns,
        _ => cond,
    }
}

#[inline]
pub(super) fn try_cmp_jz_imm(cond: u8, cv: i64) -> Option<(u8, u8)> {
    if (0..=255).contains(&cv) {
        return Some((cv as u8, cond | CMP_FLAG_IMM8));
    }
    if cv == 256 {
        let cc = cond & 7;
        let flags = cond & !7;
        if cc == CMP_COND_LT {
            return Some((255, flags | CMP_COND_LE | CMP_FLAG_IMM8));
        }
        if cc == CMP_COND_GE {
            return Some((255, flags | CMP_COND_GT | CMP_FLAG_IMM8));
        }
    }
    if (cv & 0xFFF) == 0 && cv >= 4096 && (cv >> 12) <= 255 {
        return Some(((cv >> 12) as u8, cond | CMP_FLAG_IMM8 | CMP_FLAG_IMM_SH12));
    }
    None
}

#[inline]
pub(super) fn fcmp_op_to_cond(op: u8) -> u8 {
    match op {
        OP_FEQ => CMP_COND_EQ,
        OP_FNE => CMP_COND_NE,
        OP_FLT => CMP_COND_LT,
        OP_FGE => CMP_COND_GE,
        OP_FLE => CMP_COND_LE,
        _ => CMP_COND_GT,
    }
}

const OPT_LD_SLOTS: usize = 8;
const OPT_CHK_SLOTS: usize = 8;

#[derive(Clone, Copy)]
pub(super) struct OptMemState {
    pub(super) add_imm_bits: [u32; 2],
    pub(super) add_imm_src: [u8; OPT_TRACK_REGS],
    pub(super) add_imm_off: [i32; OPT_TRACK_REGS],
    pub(super) add_imm_src_mod: [u16; OPT_TRACK_REGS],
    ld_valid: u32,
    ld_next: u32,
    ld_base: [u8; OPT_LD_SLOTS],
    ld_idx: [u8; OPT_LD_SLOTS],
    ld_off: [i32; OPT_LD_SLOTS],
    ld_reg: [u8; OPT_LD_SLOTS],
    ld_is8: [u8; OPT_LD_SLOTS],
    chk_valid: u32,
    chk_next: u32,
    chk_idx: [u8; OPT_CHK_SLOTS],
    chk_idx_off: [i32; OPT_CHK_SLOTS],
    chk_len_reg: [u8; OPT_CHK_SLOTS],
    chk_len_imm: [i32; OPT_CHK_SLOTS],
    chk_is_const: [u8; OPT_CHK_SLOTS],
}

impl OptMemState {
    pub(super) fn new() -> Self {
        Self {
            add_imm_bits: [0; 2],
            add_imm_src: [0; OPT_TRACK_REGS],
            add_imm_off: [0; OPT_TRACK_REGS],
            add_imm_src_mod: [0; OPT_TRACK_REGS],
            ld_valid: 0,
            ld_next: 0,
            ld_base: [0; OPT_LD_SLOTS],
            ld_idx: [0xFF; OPT_LD_SLOTS],
            ld_off: [0; OPT_LD_SLOTS],
            ld_reg: [0; OPT_LD_SLOTS],
            ld_is8: [0; OPT_LD_SLOTS],
            chk_valid: 0,
            chk_next: 0,
            chk_idx: [0; OPT_CHK_SLOTS],
            chk_idx_off: [0; OPT_CHK_SLOTS],
            chk_len_reg: [0; OPT_CHK_SLOTS],
            chk_len_imm: [0; OPT_CHK_SLOTS],
            chk_is_const: [0; OPT_CHK_SLOTS],
        }
    }

    #[inline]
    pub(super) fn clear_on_target(&mut self) {
        self.ld_valid = 0;
        self.chk_valid = 0;
    }

    #[inline]
    pub(super) fn clear_on_leader(&mut self) {
        self.add_imm_bits = [0; 2];
    }

    #[inline]
    pub(super) fn clear_all(&mut self) {
        self.add_imm_bits = [0; 2];
        self.ld_valid = 0;
        self.ld_next = 0;
        self.chk_valid = 0;
        self.chk_next = 0;
    }

    #[inline]
    pub(super) fn clear_loads(&mut self) {
        self.ld_valid = 0;
    }

    #[inline]
    pub(super) fn resolve_sym_idx(&self, last_mod_pc: &[u16; OPT_TRACK_REGS], r: u8) -> (u8, i32) {
        let ru = r as usize;
        if ru < OPT_TRACK_REGS
            && is_bit(&self.add_imm_bits, ru)
            && (self.add_imm_src[ru] as usize) < OPT_TRACK_REGS
            && last_mod_pc[self.add_imm_src[ru] as usize] == self.add_imm_src_mod[ru]
        {
            (self.add_imm_src[ru], self.add_imm_off[ru])
        } else {
            (r, 0)
        }
    }

    #[inline]
    pub(super) fn invalidate_reg(&mut self, reg: u8) {
        let ru = reg as usize;
        if ru < OPT_TRACK_REGS {
            clr_bit(&mut self.add_imm_bits, ru);
        }
        for s in 0..OPT_LD_SLOTS {
            if (self.ld_valid & (1u32 << s)) != 0
                && (self.ld_base[s] == reg || self.ld_reg[s] == reg || (self.ld_is8[s] >= 2 && self.ld_idx[s] == reg))
            {
                self.ld_valid &= !(1u32 << s);
            }
        }
        for s in 0..OPT_CHK_SLOTS {
            if (self.chk_valid & (1u32 << s)) != 0
                && (self.chk_idx[s] == reg || (self.chk_is_const[s] == 0 && self.chk_len_reg[s] == reg))
            {
                self.chk_valid &= !(1u32 << s);
            }
        }
    }

    #[inline]
    pub(super) fn lookup_load(&self, base: u8, idx: u8, off: i32, is8: u8) -> Option<u8> {
        for s in 0..OPT_LD_SLOTS {
            if (self.ld_valid & (1u32 << s)) != 0
                && self.ld_base[s] == base
                && self.ld_idx[s] == idx
                && self.ld_off[s] == off
                && self.ld_is8[s] == is8
            {
                return Some(self.ld_reg[s]);
            }
        }
        None
    }

    #[inline]
    pub(super) fn record_load(&mut self, base: u8, idx: u8, off: i32, reg: u8, is8: u8) {
        let mut slot = (self.ld_next & 7) as usize;
        for s in 0..OPT_LD_SLOTS {
            if (self.ld_valid & (1u32 << s)) == 0 {
                slot = s;
                break;
            }
        }
        self.ld_base[slot] = base;
        self.ld_idx[slot] = idx;
        self.ld_off[slot] = off;
        self.ld_reg[slot] = reg;
        self.ld_is8[slot] = is8;
        self.ld_valid |= 1u32 << slot;
        self.ld_next = ((slot as u32) + 1) & 7;
    }

    #[inline]
    pub(super) fn has_chk(&self, idx: u8, idx_off: i32, len_reg: u8, len_imm: i32, is_const: u8) -> bool {
        for s in 0..OPT_CHK_SLOTS {
            if (self.chk_valid & (1u32 << s)) != 0 && self.chk_idx[s] == idx && self.chk_idx_off[s] == idx_off {
                if is_const != 0 {
                    if self.chk_is_const[s] != 0 && self.chk_len_imm[s] >= 0 && self.chk_len_imm[s] <= len_imm {
                        return true;
                    }
                } else if self.chk_is_const[s] == 0 && self.chk_len_reg[s] == len_reg {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub(super) fn record_chk(&mut self, idx: u8, idx_off: i32, len_reg: u8, len_imm: i32, is_const: u8) {
        if self.has_chk(idx, idx_off, len_reg, len_imm, is_const) {
            return;
        }
        let mut slot = (self.chk_next & 7) as usize;
        for s in 0..OPT_CHK_SLOTS {
            if (self.chk_valid & (1u32 << s)) == 0 {
                slot = s;
                break;
            }
        }
        self.chk_idx[slot] = idx;
        self.chk_idx_off[slot] = idx_off;
        self.chk_len_reg[slot] = len_reg;
        self.chk_len_imm[slot] = len_imm;
        self.chk_is_const[slot] = is_const;
        self.chk_valid |= 1u32 << slot;
        self.chk_next = ((slot as u32) + 1) & 7;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn invalidate_reg(
    const_bits: &mut [u32; 2],
    copy_bits: &mut [u32; 2],
    copy_src: &[u8; OPT_TRACK_REGS],
    ub_bits: &mut [u32; 2],
    zero_hi: &mut [u8; OPT_TRACK_REGS],
    shift_kind: &mut [u8; OPT_TRACK_REGS],
    add_bits: &mut [u32; 2],
    last_mod_pc: &mut [u16; OPT_TRACK_REGS],
    mem: &mut OptMemState,
    reg: u8,
    mod_stamp: u16,
) {
    let ru = reg as usize;
    if ru < OPT_TRACK_REGS {
        clr_bit(const_bits, ru);
        clr_bit(copy_bits, ru);
        clr_bit(ub_bits, ru);
        clr_bit(add_bits, ru);
        zero_hi[ru] = 0;
        shift_kind[ru] = 0;
        last_mod_pc[ru] = mod_stamp;
    }
    mem.invalidate_reg(reg);
    for k in 0..OPT_TRACK_REGS {
        if is_bit(copy_bits, k) && copy_src[k] == reg {
            clr_bit(copy_bits, k);
        }
    }
}

#[inline]
pub(super) fn resolve_copy(copy_bits: &[u32; 2], copy_src: &[u8; OPT_TRACK_REGS], r: u8) -> u8 {
    let ru = r as usize;
    if ru < OPT_TRACK_REGS && is_bit(copy_bits, ru) { copy_src[ru] } else { r }
}

pub(super) fn count_uses(code: &[u64], base: usize, n: usize, leader_bits: &[u32; 64], use_cnt: &mut [u16; 256]) {
    use_cnt.fill(0);
    for pc in 0..n {
        let (op, a, b, c, imm) = decode_insn(code[base + pc]);
        let mut inc = |r: u8| {
            let slot = &mut use_cnt[r as usize];
            if *slot < 65000 {
                *slot += 1;
            }
        };
        match op {
            OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => {}
            OP_LOAD_HI32 => {
                let paired = pc > 0 && !is_bit(leader_bits, pc) && {
                    let (pop, pa, _, _, _) = decode_insn(code[base + pc - 1]);
                    pop == OP_LOAD_IMM && pa == a
                };
                if !paired {
                    inc(a);
                }
            }
            OP_JZ | OP_JNZ | OP_RET => inc(a),
            OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LOAD8 | OP_ADD_IMM | OP_FNEG
            | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64
            | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM
            | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => inc(b),
            OP_STORE64 | OP_STORE8 => {
                inc(a);
                inc(b);
            }
            OP_BOUNDS_CHK => {
                inc(a);
                if c == 0 {
                    inc(b);
                }
            }
            OP_CMP_JZ => {
                inc(a);
                if (c & CMP_FLAG_IMM8) == 0 {
                    inc(b);
                }
            }
            OP_STORE_IDX64 => {
                inc(a);
                inc(b);
                inc(c);
            }
            OP_STORE_IDX8 => {
                inc(a);
                inc(b);
                if imm == 0 {
                    inc(c);
                }
            }
            OP_CALL | OP_EXTERN_CALL => {
                for k in 0..(c as usize) {
                    if (b as usize) + k < 256 {
                        inc((b as usize + k) as u8);
                    }
                }
            }
            OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                inc(b);
                inc(c);
                inc((imm as u32 & 0xFF) as u8);
            }
            OP_CMP_SELECT => {
                let u = imm as u32;
                let fl = ((u >> 16) & 0xFF) as u8;
                inc(b);
                inc(c);
                inc((u & 0xFF) as u8);
                if (fl & CMP_FLAG_IMM8) == 0 {
                    inc(((u >> 8) & 0xFF) as u8);
                }
            }
            _ => {
                inc(b);
                inc(c);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct SelectMatch {
    pub(super) dst: u8,
    pub(super) true_v: u8,
    pub(super) false_v: u8,
    pub(super) t_pc: usize,
    pub(super) jmp_pc: usize, // usize::MAX for 1-arm guarded MOV
    pub(super) fv_pc: usize,  // usize::MAX for 1-arm guarded MOV
    pub(super) m_pc: usize,
}

#[inline]
pub(super) fn match_select_diamond(
    code: &[u64],
    base: usize,
    n: usize,
    target_bits: &[u32; 64],
    jpc: usize,
) -> Option<SelectMatch> {
    let (jop, _ja, _, _, jimm) = decode_insn(code[base + jpc]);
    if jop != OP_JZ && jop != OP_JNZ {
        return None;
    }
    let tgt = (jpc as i32) + jimm;
    if tgt <= (jpc as i32) || (tgt as usize) > n {
        return None;
    }
    let tgt_u = tgt as usize;
    let mut t_pc = jpc + 1;
    while t_pc < tgt_u && ((code[base + t_pc] & 0xFF) as u8) == OP_NOP && !is_bit(target_bits, t_pc) {
        t_pc += 1;
    }
    if t_pc >= tgt_u || is_bit(target_bits, t_pc) {
        return None;
    }
    let (top, ta, tb, _, _) = decode_insn(code[base + t_pc]);
    if top == OP_RET {
        // Tail-return select diamond: `JZ/JNZ cond -> tgt_u; RET ta; [dead JMP]; tgt_u: RET fa`
        for q in (t_pc + 1)..tgt_u {
            let qop = (code[base + q] & 0xFF) as u8;
            if (qop != OP_NOP && qop != OP_JMP) || is_bit(target_bits, q) {
                return None;
            }
        }
        if tgt_u >= n {
            return None;
        }
        let mut fv_pc = tgt_u;
        while fv_pc < n
            && ((code[base + fv_pc] & 0xFF) as u8) == OP_NOP
            && (fv_pc == tgt_u || !is_bit(target_bits, fv_pc))
        {
            fv_pc += 1;
        }
        if fv_pc >= n || (fv_pc != tgt_u && is_bit(target_bits, fv_pc)) {
            return None;
        }
        let (fop, fa, _, _, _) = decode_insn(code[base + fv_pc]);
        if fop != OP_RET {
            return None;
        }
        let mut sole_pred = true;
        for q in 0..n {
            if q == jpc {
                continue;
            }
            let (qop, _, _, _, qimm) = decode_insn(code[base + q]);
            if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) && (q as i32) + qimm == tgt {
                sole_pred = false;
                break;
            }
        }
        let (true_v, false_v) = if jop == OP_JZ { (ta, fa) } else { (fa, ta) };
        return Some(SelectMatch {
            dst: true_v,
            true_v,
            false_v,
            t_pc,
            jmp_pc: usize::MAX - 1, // sentinel: tail-return select
            fv_pc: if sole_pred { fv_pc } else { usize::MAX },
            m_pc: if sole_pred { fv_pc + 1 } else { tgt_u },
        });
    }
    if top != OP_MOV {
        return None;
    }
    let mut p2 = t_pc + 1;
    while p2 < tgt_u && ((code[base + p2] & 0xFF) as u8) == OP_NOP && !is_bit(target_bits, p2) {
        p2 += 1;
    }
    if p2 == tgt_u {
        // 1-arm guarded MOV: `JZ/JNZ cond -> tgt_u; MOV dst, v_t`
        let (true_v, false_v) = if jop == OP_JZ { (tb, ta) } else { (ta, tb) };
        return Some(SelectMatch {
            dst: ta,
            true_v,
            false_v,
            t_pc,
            jmp_pc: usize::MAX,
            fv_pc: usize::MAX,
            m_pc: tgt_u,
        });
    }
    if is_bit(target_bits, p2) || tgt_u >= n {
        return None;
    }
    let (j2op, _, _, _, j2imm) = decode_insn(code[base + p2]);
    if j2op != OP_JMP {
        return None;
    }
    let m_i = (p2 as i32) + j2imm;
    if m_i <= tgt || (m_i as usize) > n {
        return None;
    }
    let m_u = m_i as usize;
    for q in (p2 + 1)..tgt_u {
        if ((code[base + q] & 0xFF) as u8) != OP_NOP || is_bit(target_bits, q) {
            return None;
        }
    }
    // Ensure no other branch in the function jumps directly into the `else` arm `tgt_u`.
    for q in 0..n {
        if q == jpc {
            continue;
        }
        let (qop, _, _, _, qimm) = decode_insn(code[base + q]);
        if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ) && (q as i32) + qimm == tgt {
            return None;
        }
    }
    let mut fv_pc = tgt_u;
    while fv_pc < m_u
        && ((code[base + fv_pc] & 0xFF) as u8) == OP_NOP
        && (fv_pc == tgt_u || !is_bit(target_bits, fv_pc))
    {
        fv_pc += 1;
    }
    if fv_pc >= m_u || (fv_pc != tgt_u && is_bit(target_bits, fv_pc)) {
        return None;
    }
    let (fop, fa, fb, _, _) = decode_insn(code[base + fv_pc]);
    if fop != OP_MOV || fa != ta {
        return None;
    }
    for q in (fv_pc + 1)..m_u {
        if ((code[base + q] & 0xFF) as u8) != OP_NOP || is_bit(target_bits, q) {
            return None;
        }
    }
    let (true_v, false_v) = if jop == OP_JZ { (tb, fb) } else { (fb, tb) };
    Some(SelectMatch { dst: ta, true_v, false_v, t_pc, jmp_pc: p2, fv_pc, m_pc: m_u })
}

pub(super) struct OptIterState {
    pub leader_bits: [u32; 64],
    pub target_bits: [u32; 64],
    pub single_const_bits: [u32; 2],
    pub single_const_val: [u64; OPT_TRACK_REGS],
    pub const_bits: [u32; 2],
    pub const_val: [i64; OPT_TRACK_REGS],
    pub copy_bits: [u32; 2],
    pub copy_src: [u8; OPT_TRACK_REGS],
    pub ub_bits: [u32; 2],
    pub ub_excl: [u64; OPT_TRACK_REGS],
    pub zero_hi: [u8; OPT_TRACK_REGS],
    pub shift_kind: [u8; OPT_TRACK_REGS],
    pub shift_src: [u8; OPT_TRACK_REGS],
    pub shift_amt: [u8; OPT_TRACK_REGS],
    pub shift_src_mod: [u16; OPT_TRACK_REGS],
    pub add_bits: [u32; 2],
    pub add_lhs: [u8; OPT_TRACK_REGS],
    pub add_rhs: [u8; OPT_TRACK_REGS],
    pub add_lhs_mod: [u16; OPT_TRACK_REGS],
    pub add_rhs_mod: [u16; OPT_TRACK_REGS],
    pub last_mod_pc: [u16; OPT_TRACK_REGS],
    pub use_cnt: [u16; 256],
    pub mem: OptMemState,
    pub last_mul_pc: u32,
    pub last_mul_dst: u8,
    pub last_mul_b: u8,
    pub last_mul_c: u8,
    pub prev_mul_pc: u32,
    pub prev_mul_dst: u8,
    pub prev_mul_b: u8,
    pub prev_mul_c: u8,
}

impl OptIterState {
    pub(super) fn new() -> Self {
        Self {
            leader_bits: [0; 64],
            target_bits: [0; 64],
            single_const_bits: [0; 2],
            single_const_val: [0; OPT_TRACK_REGS],
            const_bits: [0; 2],
            const_val: [0; OPT_TRACK_REGS],
            copy_bits: [0; 2],
            copy_src: [0; OPT_TRACK_REGS],
            ub_bits: [0; 2],
            ub_excl: [0; OPT_TRACK_REGS],
            zero_hi: [0; OPT_TRACK_REGS],
            shift_kind: [0; OPT_TRACK_REGS],
            shift_src: [0; OPT_TRACK_REGS],
            shift_amt: [0; OPT_TRACK_REGS],
            shift_src_mod: [0; OPT_TRACK_REGS],
            add_bits: [0; 2],
            add_lhs: [0; OPT_TRACK_REGS],
            add_rhs: [0; OPT_TRACK_REGS],
            add_lhs_mod: [0; OPT_TRACK_REGS],
            add_rhs_mod: [0; OPT_TRACK_REGS],
            last_mod_pc: [0; OPT_TRACK_REGS],
            use_cnt: [0; 256],
            mem: OptMemState::new(),
            last_mul_pc: u32::MAX,
            last_mul_dst: 0,
            last_mul_b: 0,
            last_mul_c: 0,
            prev_mul_pc: u32::MAX,
            prev_mul_dst: 0,
            prev_mul_b: 0,
            prev_mul_c: 0,
        }
    }
}
