//! Per-iteration optimizer state and select-diamond matcher (1:1 mirror of `state.metal`).

use crate::bytecode::*;

use super::OPT_TRACK_REGS;
use super::analysis::OptMemState;
use super::inline_pass::is_bit;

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
