//! Per-iteration optimizer state and select-diamond matcher (1:1 mirror of `state.metal`).

use crate::bytecode::*;

use super::analysis::{OptMemState, insn_def, insn_reads, invalidate_reg, is_dead_from, replace_reg_reads};
use super::inline_pass::{clr_bit, is_bit, set_bit};
use super::{OPT_MAX_FN_INSNS, OPT_TRACK_REGS};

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
            && ((uop == OP_STORE8 && ub == cur_r && ua != cur_r)
                || (uop == OP_STORE_IDX8 && uimm == 0 && uc == cur_r && ua != cur_r && ub != cur_r))
        {
            return true;
        }
        if k >= 32 && uop == OP_ROR_IMM && uc != 0 && ub == cur_r {
            return true;
        }
        if k >= 32 && is_alu32_op(uop) && uimm == 1 {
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

/// Rotate `cnt` (`1` or `2`) non-branch instructions at `src_pc..src_pc+cnt` right before
/// natural loop header `dst_pc` (`dst_pc < src_pc`, `src_pc + cnt <= back_pc`), remapping all
/// relative branches in `0..live` so external entries run the hoisted preheader while loop
/// backedges / `continue` jumps targeting `dst_pc` land on `dst_pc + cnt`.
#[inline]
fn hoist_range_before(
    code: &mut [u64],
    base: usize,
    live: usize,
    dst_pc: usize,
    src_pc: usize,
    back_pc: usize,
    cnt: usize,
) {
    let w0 = code[base + src_pc];
    let w1 = if cnt == 2 { code[base + src_pc + 1] } else { 0 };
    let mut carry = w0;
    for i in dst_pc..=src_pc {
        let tmp = code[base + i];
        code[base + i] = carry;
        carry = tmp;
    }
    if cnt == 2 {
        let mut carry2 = w1;
        for i in (dst_pc + 1)..=(src_pc + 1) {
            let tmp = code[base + i];
            code[base + i] = carry2;
            carry2 = tmp;
        }
    }
    for new_pc in 0..live {
        if new_pc >= dst_pc && new_pc < dst_pc + cnt {
            continue;
        }
        let w = code[base + new_pc];
        let (op, a, b, c, imm) = decode_insn(w);
        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
            let old_pc = if new_pc >= dst_pc + cnt && new_pc < src_pc + cnt { new_pc - cnt } else { new_pc };
            let old_t = (old_pc as i32) + imm;
            let new_t = if old_t < (dst_pc as i32) {
                old_t
            } else if old_t == (dst_pc as i32) {
                if old_pc >= dst_pc && old_pc <= back_pc { (dst_pc + cnt) as i32 } else { dst_pc as i32 }
            } else if old_t < (src_pc as i32) {
                old_t + (cnt as i32)
            } else {
                old_t
            };
            code[base + new_pc] = encode_insn(op, a, b, c, new_t - (new_pc as i32));
        }
    }
}

/// Inner-loop multi-word `OP_LOAD_IMM` / `OP_LOAD_HI32` LICM (1:1 mirror of `opt_hoist_loop_consts`).
/// Runs right before Pass 3e (backedge inversion) while natural loops have canonical
/// `hdr: OP_CMP_JZ/OP_TBZ -> back_pc+1; ...; back_pc: OP_JMP -> hdr` form.
pub(super) fn hoist_loop_consts(code: &mut [u64], base: usize, live: usize, param_count: u32, max_reg_plus1: &mut u32) {
    if live < 5 {
        return;
    }
    let mut fn_has_call = false;
    for pc in 0..live {
        let op = (code[base + pc] & 0xFF) as u8;
        if op == OP_CALL || op == OP_EXTERN_CALL {
            fn_has_call = true;
            break;
        }
    }
    let reg_cap: u32 = if fn_has_call { 12 } else { 15 };
    let mut tgt_bits = [0u32; 64];
    let mut hoisted = 0usize;

    for back_pc in 2..live {
        if hoisted >= 4 {
            break;
        }
        let (bop, _, _, _, bimm) = decode_insn(code[base + back_pc]);
        if bop != OP_JMP || back_pc + 1 >= live {
            continue;
        }
        let hdr_i = (back_pc as i32) + bimm;
        if hdr_i < 0 {
            continue;
        }
        let mut hdr = hdr_i as usize;
        if hdr + 2 > back_pc {
            continue;
        }
        let (hop, _, _, _, himm) = decode_insn(code[base + hdr]);
        if !((hop == OP_CMP_JZ || hop == OP_TBZ) && (hdr as i32) + himm == (back_pc as i32) + 1) {
            continue;
        }
        // Require call-free loop body + single-entry natural loop (no external jumps into `(hdr+1)..=back_pc`).
        let mut loop_ok = true;
        for q in hdr..=back_pc {
            let qop = (code[base + q] & 0xFF) as u8;
            if qop == OP_CALL || qop == OP_EXTERN_CALL {
                loop_ok = false;
                break;
            }
        }
        if !loop_ok {
            continue;
        }
        tgt_bits.fill(0);
        for j in 0..live {
            let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
            if matches!(jop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                let t = (j as i32) + jimm;
                if t >= 0 && (t as usize) < live {
                    let tu = t as usize;
                    set_bit(&mut tgt_bits, tu);
                    if (j < hdr || j > back_pc) && tu > hdr && tu <= back_pc {
                        loop_ok = false;
                    }
                }
            }
        }
        if !loop_ok {
            continue;
        }

        // Scan straight-line prefix of loop header block `(hdr + 1)..back_pc` for multi-word immediates.
        let mut pc = hdr + 1;
        while pc < back_pc && hoisted < 4 {
            if is_bit(&tgt_bits, pc) {
                break;
            }
            let w = code[base + pc];
            let (op, dst, _, _, imm) = decode_insn(w);
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ | OP_RET | OP_RET_VOID | OP_TRAP) {
                break;
            }
            let has_hi32 = op == OP_LOAD_IMM && pc + 1 < back_pc && !is_bit(&tgt_bits, pc + 1) && {
                let (nop, na, _, _, _) = decode_insn(code[base + pc + 1]);
                nop == OP_LOAD_HI32 && na == dst
            };
            let cnt = if has_hi32 { 2usize } else { 1usize };
            if op != OP_LOAD_IMM || (!has_hi32 && (-65536..=65535).contains(&imm)) {
                pc += 1;
                continue;
            }

            // Case 1 (0 extra regs): reuse `dst` if never read in `hdr..pc`, never redefined in `hdr..=back_pc`,
            // no branch exits outside `hdr..=(back_pc + 1)`, and dead at loop exit `back_pc + 1`.
            let mut did_hoist = false;
            if (dst as u32) >= param_count {
                let mut c1_ok = true;
                for q in hdr..pc {
                    if insn_reads(code[base + q], dst) {
                        c1_ok = false;
                        break;
                    }
                }
                if c1_ok {
                    for q in hdr..=back_pc {
                        let qw = code[base + q];
                        let (qop, qa, _, _, qimm) = decode_insn(qw);
                        if !(q >= pc && q < pc + cnt)
                            && (insn_def(qw) == Some(dst) || (qop == OP_LOAD_HI32 && qa == dst))
                        {
                            c1_ok = false;
                            break;
                        }
                        if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                            let qt = (q as i32) + qimm;
                            if qt < (hdr as i32) || qt > ((back_pc + 1) as i32) {
                                c1_ok = false;
                                break;
                            }
                        }
                    }
                }
                if c1_ok && is_dead_from(code, base, live, &tgt_bits, back_pc + 1, dst) {
                    hoist_range_before(code, base, live, hdr, pc, back_pc, cnt);
                    hdr += cnt;
                    hoisted += 1;
                    did_hoist = true;
                }
            }

            // Case 2 (fresh HW reg `hreg` < `reg_cap`): single-entry single-exit live range `(pc+cnt)..=redef_pc`.
            if !did_hoist && *max_reg_plus1 < reg_cap {
                let mut redef_pc = usize::MAX;
                let mut c2_ok = true;
                let mut any_read = false;
                for q in (pc + cnt)..back_pc {
                    let qw = code[base + q];
                    let (qop, qa, _, _, qimm) = decode_insn(qw);
                    if qop == OP_LOAD_HI32 && qa == dst {
                        c2_ok = false;
                        break;
                    }
                    if insn_reads(qw, dst) {
                        any_read = true;
                    }
                    if insn_def(qw) == Some(dst) {
                        redef_pc = q;
                        break;
                    }
                    if matches!(qop, OP_RET | OP_RET_VOID | OP_TRAP) {
                        c2_ok = false;
                        break;
                    }
                    if matches!(qop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                        let qt = (q as i32) + qimm;
                        if qt < ((pc + cnt) as i32) {
                            c2_ok = false;
                            break;
                        }
                    }
                }
                if c2_ok && redef_pc != usize::MAX && any_read {
                    // Verify all branches inside `(pc+cnt)..redef_pc` stay in `(pc+cnt)..=redef_pc`,
                    // and no branch from outside enters `(pc+cnt)..redef_pc` (or `redef_pc` if it reads `dst`).
                    let redef_reads = insn_reads(code[base + redef_pc], dst);
                    for j in 0..live {
                        let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
                        if matches!(jop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                            let jt = (j as i32) + jimm;
                            let in_reg = j >= pc + cnt && j < redef_pc;
                            if in_reg {
                                if jt < ((pc + cnt) as i32) || jt > (redef_pc as i32) {
                                    c2_ok = false;
                                    break;
                                }
                            } else if jt >= ((pc + cnt) as i32)
                                && (jt < (redef_pc as i32) || (redef_reads && jt == (redef_pc as i32)))
                            {
                                c2_ok = false;
                                break;
                            }
                        }
                    }
                    if c2_ok {
                        let hreg = *max_reg_plus1 as u8;
                        *max_reg_plus1 += 1;
                        code[base + pc] = encode_insn(OP_LOAD_IMM, hreg, 0, 0, imm);
                        if has_hi32 {
                            let (_, _, _, _, him) = decode_insn(code[base + pc + 1]);
                            code[base + pc + 1] = encode_insn(OP_LOAD_HI32, hreg, 0, 0, him);
                        }
                        for q in (pc + cnt)..=redef_pc {
                            code[base + q] = replace_reg_reads(code[base + q], dst, hreg);
                        }
                        hoist_range_before(code, base, live, hdr, pc, back_pc, cnt);
                        hdr += cnt;
                        hoisted += 1;
                        did_hoist = true;
                    }
                }
            }

            if did_hoist {
                tgt_bits.fill(0);
                for j in 0..live {
                    let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
                    if matches!(jop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                        let t = (j as i32) + jimm;
                        if t >= 0 && (t as usize) < live {
                            set_bit(&mut tgt_bits, t as usize);
                        }
                    }
                }
                pc += cnt;
            } else {
                pc += cnt;
            }
        }
    }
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

/// Opt v9-C: Fuse adjacent `OP_LOAD64`/`OP_STORE64` pairs at offsets `(off, off+8)` into 1-insn `OP_LDP64`/`OP_STP64`.
pub(super) fn fuse_ldp_stp(
    code: &mut [u64],
    base: usize,
    live: usize,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 2 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut tgt_bits = [0u32; 64];
    for pc in 0..live {
        let (op, _, _, _, imm) = decode_insn(code[base + pc]);
        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
            let t = (pc as i32) + imm;
            if t >= 0 && (t as usize) < live {
                set_bit(&mut tgt_bits, t as usize);
            }
        }
    }
    let mut fused = false;
    let mut pc = 0usize;
    while pc + 1 < live {
        if is_bit(&tgt_bits, pc + 1) {
            pc += 1;
            continue;
        }
        let (op0, a0, b0, _, imm0) = decode_insn(code[base + pc]);
        let (op1, a1, b1, _, imm1) = decode_insn(code[base + pc + 1]);
        if op0 == OP_LOAD64 && op1 == OP_LOAD64 && b0 == b1 && a0 != a1 && a0 != b0 && a1 != b0 {
            if imm0 >= 0 && imm0 <= 504 && (imm0 & 7) == 0 && imm1 == imm0 + 8 {
                code[base + pc] = encode_insn(OP_LDP64, a0, b0, a1, imm0);
                code[base + pc + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                fused = true;
                pc += 2;
                continue;
            }
            if imm1 >= 0 && imm1 <= 504 && (imm1 & 7) == 0 && imm0 == imm1 + 8 {
                code[base + pc] = encode_insn(OP_LDP64, a1, b0, a0, imm1);
                code[base + pc + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                fused = true;
                pc += 2;
                continue;
            }
        } else if op0 == OP_STORE64 && op1 == OP_STORE64 && a0 == a1 {
            if imm0 >= 0 && imm0 <= 504 && (imm0 & 7) == 0 && imm1 == imm0 + 8 {
                code[base + pc] = encode_insn(OP_STP64, a0, b0, b1, imm0);
                code[base + pc + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                fused = true;
                pc += 2;
                continue;
            }
            if imm1 >= 0 && imm1 <= 504 && (imm1 & 7) == 0 && imm0 == imm1 + 8 {
                code[base + pc] = encode_insn(OP_STP64, a0, b1, b0, imm1);
                code[base + pc + 1] = encode_insn(OP_NOP, 0, 0, 0, 0);
                fused = true;
                pc += 2;
                continue;
            }
        }
        pc += 1;
    }
    if !fused {
        return live;
    }
    let mut live2 = 0usize;
    for q in 0..live {
        old_to_new[q] = live2 as u16;
        if (code[base + q] & 0xFF) as u8 != OP_NOP {
            live2 += 1;
        }
    }
    let mut out_q = 0usize;
    for q in 0..live {
        let mut w = code[base + q];
        let (op, a, b, c, imm) = decode_insn(w);
        if op == OP_NOP {
            continue;
        }
        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
            let old_t = (q as i32) + imm;
            let new_t = if old_t >= 0 && (old_t as usize) < live { old_to_new[old_t as usize] as usize } else { live2 };
            w = encode_insn(op, a, b, c, (new_t as i32) - (out_q as i32));
        }
        code[base + out_q] = w;
        out_q += 1;
    }
    live2
}
