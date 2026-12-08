//! Per-iteration optimizer state and select-diamond matcher (1:1 mirror of `state.metal`).

use crate::bytecode::*;

use super::OPT_TRACK_REGS;
use super::analysis::{OptMemState, insn_def, insn_reads, invalidate_reg, is_dead_from};
use super::inline_pass::{clr_bit, is_bit};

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
            if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) && (q as i32) + qimm == tgt {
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
        if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) && (q as i32) + qimm == tgt {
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
    pub iter_idx: u32,
    pub entry_end_pc: usize,
    pub backedge_to_0: bool,
    pub last_def_pc: [u16; OPT_TRACK_REGS],
    pub entry_chk_cnt: u8,
    pub entry_chk_a: [u8; 4],
    pub entry_chk_b: [u8; 4],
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
            iter_idx: 0,
            entry_end_pc: 0,
            backedge_to_0: false,
            last_def_pc: [0; OPT_TRACK_REGS],
            entry_chk_cnt: 0,
            entry_chk_a: [0; 4],
            entry_chk_b: [0; 4],
        }
    }

    #[inline]
    pub(super) fn clear_forward_state(&mut self) {
        self.const_bits = [0; 2];
        self.copy_bits = [0; 2];
        self.ub_bits = [0; 2];
        self.add_bits = [0; 2];
        self.zero_hi.fill(0);
        self.shift_kind.fill(0);
        self.last_mod_pc.fill(0);
        self.mem.clear_all();
        self.last_mul_pc = u32::MAX;
    }

    #[inline]
    pub(super) fn has_entry_chk(&self, a: u8, b: u8) -> bool {
        (0..self.entry_chk_cnt as usize).any(|i| self.entry_chk_a[i] == a && self.entry_chk_b[i] == b)
    }

    #[inline]
    pub(super) fn has_transitive_entry_chk(&self, x: u8, b: u8) -> bool {
        (0..self.entry_chk_cnt as usize)
            .any(|i| self.entry_chk_b[i] == b && self.mem.has_chk(x, 0, self.entry_chk_a[i], 0, 0))
    }

    #[inline]
    pub(super) fn record_entry_chk(&mut self, a: u8, b: u8) {
        if self.entry_chk_cnt < 4 && !self.has_entry_chk(a, b) {
            let idx = self.entry_chk_cnt as usize;
            self.entry_chk_a[idx] = a;
            self.entry_chk_b[idx] = b;
            self.entry_chk_cnt += 1;
        }
    }
}

/// Fuse `(src & (1 << bit)) ==/!= 0` + branch (`OP_JZ`/`OP_JNZ`/`OP_CMP_JZ(a, #0, EQ|NE)`)
/// into a single `OP_TBZ` on `iter_idx >= 2` (after iter 0..1 if-conversion / select-diamond fusion).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_fuse_tbz(
    scratch_code: &mut [u64],
    base: usize,
    n: usize,
    pc: usize,
    a: u8,
    src: u8,
    bit: u8,
    st: &OptIterState,
) -> Option<usize> {
    if st.iter_idx < 2 {
        return None;
    }
    let mut next_pc = pc + 1;
    while next_pc < n && (scratch_code[base + next_pc] & 0xFF) as u8 == OP_NOP && !is_bit(&st.leader_bits, next_pc) {
        next_pc += 1;
    }
    if next_pc >= n || is_bit(&st.leader_bits, next_pc) {
        return None;
    }
    let (nop, na, nb, nc, jrel) = decode_insn(scratch_code[base + next_pc]);
    let is_nz = if (nop == OP_JZ || nop == OP_JNZ)
        && na == a
        && match_select_diamond(scratch_code, base, n, &st.target_bits, next_pc).is_none()
    {
        nop == OP_JNZ
    } else if nop == OP_CMP_JZ
        && na == a
        && (nc & (CMP_FLAG_FLOAT | CMP_FLAG_IMM_SH12)) == 0
        && (nc & CMP_FLAG_IMM8) != 0
        && nb == 0
        && ((nc & 7) == CMP_COND_EQ || (nc & 7) == CMP_COND_NE)
    {
        !(((nc & 7) == CMP_COND_NE) ^ ((nc & CMP_FLAG_JNZ) != 0))
    } else {
        return None;
    };
    let jtgt = (next_pc as i32) + jrel;
    let dead_after = st.use_cnt[a as usize] == 1
        || (jtgt >= 0
            && (jtgt as usize) < n
            && is_dead_from(scratch_code, base, n, &st.leader_bits, next_pc + 1, a)
            && is_dead_from(scratch_code, base, n, &st.leader_bits, jtgt as usize, a));
    if !dead_after {
        return None;
    }
    scratch_code[base + next_pc] = encode_insn(OP_TBZ, src, bit & 63, u8::from(is_nz), jrel);
    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
    Some(next_pc)
}

/// Opt v7-B: Returns `true` when `OP_AND_MASK a, b, #k` at `pc` is redundant because `a`'s sole
/// consumer chain (up to 4 low-bits-preserving hops in the same basic block) only observes low `k` bits.
pub(super) fn is_and_mask_redundant(
    scratch_code: &[u64],
    base: usize,
    n: usize,
    pc: usize,
    a: u8,
    k: u32,
    st: &OptIterState,
) -> bool {
    let mut cur_pc = pc;
    let mut cur_r = a;
    for hop in 0..4usize {
        let mut u_pc = cur_pc + 1;
        let mut steps = 0usize;
        let mut first_non_nop = usize::MAX;
        let mut found_u = usize::MAX;
        while u_pc < n && steps < 20 && !is_bit(&st.leader_bits, u_pc) {
            let uw = scratch_code[base + u_pc];
            let uop = (uw & 0xFF) as u8;
            if uop == OP_NOP {
                u_pc += 1;
                continue;
            }
            steps += 1;
            if first_non_nop == usize::MAX {
                first_non_nop = u_pc;
            }
            if insn_reads(uw, cur_r) {
                found_u = u_pc;
                break;
            }
            if insn_def(uw) == Some(cur_r)
                || matches!(uop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ | OP_RET | OP_RET_VOID | OP_TRAP)
            {
                break;
            }
            u_pc += 1;
        }
        if found_u == usize::MAX {
            return false;
        }
        let uw = scratch_code[base + found_u];
        let (uop, ua, ub, uc, uimm) = decode_insn(uw);
        if insn_def(uw) != Some(cur_r) && !is_dead_from(scratch_code, base, n, &st.leader_bits, found_u + 1, cur_r) {
            return false;
        }
        if uop == OP_AND_MASK && ub == cur_r && (uimm as u32).clamp(1, 63) <= k {
            return true;
        }
        if k >= 8
            && ((uop == OP_STORE8 && uc == 0 && ub == cur_r && ua != cur_r)
                || (uop == OP_STORE_IDX8 && uimm == 0 && uc == cur_r && ua != cur_r && ub != cur_r))
        {
            return true;
        }
        if k >= 32 && uop == OP_ROR_IMM && uc != 0 && ub == cur_r {
            return true;
        }
        if k >= 32 && ((is_alu32_op(uop) && uimm == 1) || (uop == OP_XOR_SHIFT && ((uimm as u32) & 0x100) != 0)) {
            return true;
        }
        if hop == 0 && uop == OP_BIT_AND && found_u == first_non_nop {
            let other = if ub == cur_r && uc != cur_r {
                Some(uc)
            } else if uc == cur_r && ub != cur_r {
                Some(ub)
            } else {
                None
            };
            if let Some(o) = other
                && (o as usize) < OPT_TRACK_REGS
                && st.zero_hi[o as usize] != 0
                && (st.zero_hi[o as usize] as u32) <= k
            {
                return true;
            }
        }
        if matches!(
            uop,
            OP_ADD
                | OP_SUB
                | OP_MUL
                | OP_BIT_AND
                | OP_BIT_OR
                | OP_BIT_XOR
                | OP_BIT_BIC
                | OP_ADD_SHL
                | OP_MOV
                | OP_NEG
                | OP_BIT_NOT
                | OP_ADD_IMM
                | OP_SHL_IMM
        ) {
            cur_r = ua;
            cur_pc = found_u;
            continue;
        }
        return false;
    }
    false
}

#[inline]
pub(super) fn is_alu32_op(op: u8) -> bool {
    matches!(op, OP_ADD | OP_SUB | OP_MUL | OP_BIT_AND | OP_BIT_OR | OP_BIT_XOR | OP_BIT_BIC)
}

/// Opt v9-A: Fuse `OP_ADD/SUB/MUL/BIT_AND/OR/XOR/BIC` + `OP_AND_MASK #32` into 1-insn 32-bit `W`-reg ALU (`imm = 1`).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_fuse_alu32(
    scratch_code: &mut [u64],
    base: usize,
    n: usize,
    pc: usize,
    op: u8,
    a: u8,
    b: u8,
    c: u8,
    mod_stamp: u16,
    st: &mut OptIterState,
) -> Option<usize> {
    if !is_alu32_op(op) {
        return None;
    }
    let mut npc = pc + 1;
    while npc < n && (scratch_code[base + npc] & 0xFF) as u8 == OP_NOP && !is_bit(&st.leader_bits, npc) {
        npc += 1;
    }
    if npc >= n || is_bit(&st.leader_bits, npc) {
        return None;
    }
    let (nop, na, nb, _, nimm) = decode_insn(scratch_code[base + npc]);
    if nop != OP_AND_MASK || nb != a || nimm != 32 {
        return None;
    }
    if na != a && st.use_cnt[a as usize] != 1 && !is_dead_from(scratch_code, base, n, &st.leader_bits, npc + 1, a) {
        return None;
    }
    scratch_code[base + pc] = encode_insn(op, na, b, c, 1);
    scratch_code[base + npc] = encode_insn(OP_NOP, 0, 0, 0, 0);
    if (a as usize) < OPT_TRACK_REGS {
        clr_bit(&mut st.add_bits, a as usize);
        st.zero_hi[a as usize] = 0;
    }
    st.last_mul_pc = u32::MAX;
    invalidate_reg(
        &mut st.const_bits,
        &mut st.copy_bits,
        &st.copy_src,
        &mut st.ub_bits,
        &mut st.zero_hi,
        &mut st.shift_kind,
        &mut st.add_bits,
        &mut st.last_mod_pc,
        &mut st.mem,
        na,
        mod_stamp,
    );
    if (na as usize) < OPT_TRACK_REGS {
        st.zero_hi[na as usize] = 32;
    }
    Some(npc)
}

/// Opt v10-A: Fuse `OP_SHL/LSHR/SHR/ROR_IMM` + `OP_BIT_XOR` into 1-insn `OP_XOR_SHIFT` (`EOR <st> #sh`).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_fuse_xor_shift(
    scratch_code: &mut [u64],
    base: usize,
    n: usize,
    pc: usize,
    a: u8,
    src: u8,
    st_code: u32,
    sh: u32,
    is32_ror: bool,
    src_zh: u8,
    st: &OptIterState,
) -> bool {
    let mut np = pc + 1;
    while np < n && (scratch_code[base + np] & 0xFF) as u8 == OP_NOP && !is_bit(&st.leader_bits, np) {
        np += 1;
    }
    if np >= n || is_bit(&st.leader_bits, np) {
        return false;
    }
    let (nop, na, nb, nc, nimm) = decode_insn(scratch_code[base + np]);
    if nop != OP_BIT_XOR || !((nb == a && nc != a) || (nc == a && nb != a)) {
        return false;
    }
    if na != a && !is_dead_from(scratch_code, base, n, &st.leader_bits, np + 1, a) {
        return false;
    }
    let other = if nb == a { nc } else { nb };
    let out_is32 = if is32_ror {
        if nimm == 1
            || ((other as usize) < OPT_TRACK_REGS
                && st.zero_hi[other as usize] != 0
                && st.zero_hi[other as usize] <= 32)
        {
            1u32
        } else {
            return false;
        }
    } else if nimm == 0 {
        0u32
    } else if nimm == 1 && sh < 32 && (st_code == 0 || (st_code == 1 && src_zh != 0 && src_zh <= 32)) {
        1u32
    } else {
        return false;
    };
    let fimm = ((sh & 63) | ((st_code & 3) << 6) | (out_is32 << 8)) as i32;
    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
    scratch_code[base + np] = encode_insn(OP_XOR_SHIFT, na, other, src, fimm);
    true
}

/// Opt v10-B: Fuse `OP_BOOL_NORM`/`OP_NOT` + `OP_ADD(imm==0)` into 1-MIR (`CMP+CSINC`) `OP_CINC`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_fuse_cinc(
    scratch_code: &mut [u64],
    base: usize,
    n: usize,
    pc: usize,
    op: u8,
    a: u8,
    b: u8,
    st: &OptIterState,
) -> bool {
    let mut np = pc + 1;
    while np < n && (scratch_code[base + np] & 0xFF) as u8 == OP_NOP && !is_bit(&st.leader_bits, np) {
        np += 1;
    }
    if np >= n || is_bit(&st.leader_bits, np) {
        return false;
    }
    let (nop, na, nb, nc, nimm) = decode_insn(scratch_code[base + np]);
    if nop != OP_ADD || nimm != 0 || !((nb == a && nc != a) || (nc == a && nb != a)) {
        return false;
    }
    if na != a && !is_dead_from(scratch_code, base, n, &st.leader_bits, np + 1, a) {
        return false;
    }
    let other = if nb == a { nc } else { nb };
    scratch_code[base + pc] = encode_insn(OP_NOP, 0, 0, 0, 0);
    scratch_code[base + np] = encode_insn(OP_CINC, na, other, b, if op == OP_NOT { 1 } else { 0 });
    true
}
