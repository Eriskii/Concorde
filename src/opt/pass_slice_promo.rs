//! Pass 2a-pre: Read-only fat-pointer slice-header parameter promotion (1:1 mirror of `pass_slice_promo.metal`).

use super::analysis::{insn_def, insn_reads, replace_reg_reads};
use super::inline_pass::scan_max_reg_plus1;
use super::{OPT_MAX_FN_INSNS, OPT_TRACK_REGS, OptFnMeta};
use crate::bytecode::*;

pub(super) fn pass_slice_header_promo(
    scratch_code: &mut [u64],
    base: usize,
    mut n: usize,
    scratch_cap: usize,
    fn_meta: OptFnMeta,
) -> usize {
    let mut block0_end = n;
    let mut has_call_24a = false;
    let mut backedge_to_0 = false;
    for pc in 0..n {
        let (op, _, _, _, imm) = decode_insn(scratch_code[base + pc]);
        if op == OP_CALL || op == OP_EXTERN_CALL {
            has_call_24a = true;
            break;
        }
        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
            if pc + 1 < block0_end {
                block0_end = pc + 1;
            }
            let t = (pc as i32) + imm;
            if t <= 0 {
                backedge_to_0 = true;
            } else if (t as usize) < block0_end {
                block0_end = t as usize;
            }
        } else if matches!(op, OP_RET | OP_RET_VOID | OP_TRAP) {
            if pc + 1 < block0_end {
                block0_end = pc + 1;
            }
        }
    }
    if !has_call_24a && !backedge_to_0 && block0_end >= 2 {
        let mut max_reg_24a = scan_max_reg_plus1(scratch_code, base, n, fn_meta.param_count) as usize;
        let p_lim = (fn_meta.param_count as usize).min(8);
        for p_u in 0..p_lim {
            let p = p_u as u8;
            let mut p_ok = true;
            let mut n_ld0 = 0u32;
            let mut n_ld8 = 0u32;
            let mut first_pc0 = usize::MAX;
            let mut first_pc8 = usize::MAX;
            let mut used_as_slice = false;
            let mut last_ptr_reg = 255u8;
            let mut last_len_reg = 255u8;
            for pc in 0..n {
                let w = scratch_code[base + pc];
                let (op, a, b, c, imm) = decode_insn(w);
                if op == OP_NOP {
                    continue;
                }
                if insn_def(w) == Some(p) || (op == OP_LOAD_HI32 && a == p) {
                    p_ok = false;
                    break;
                }
                if insn_reads(w, p) {
                    if op == OP_LOAD64 && b == p && a != p && (imm == 0 || imm == 8) {
                        if imm == 0 {
                            n_ld0 += 1;
                            if pc < block0_end && first_pc0 == usize::MAX {
                                first_pc0 = pc;
                            }
                            last_ptr_reg = a;
                        } else {
                            n_ld8 += 1;
                            if pc < block0_end && first_pc8 == usize::MAX {
                                first_pc8 = pc;
                            }
                            last_len_reg = a;
                        }
                    } else {
                        p_ok = false;
                        break;
                    }
                } else {
                    if last_ptr_reg != 255 {
                        if (matches!(op, OP_LOAD_IDX64 | OP_LOAD_IDX8) && b == last_ptr_reg)
                            || (matches!(op, OP_STORE_IDX64 | OP_STORE_IDX8) && a == last_ptr_reg)
                            || (op == OP_MADD && ((imm as u32 & 0xFF) as u8) == last_ptr_reg)
                            || (op == OP_ADD_SHL && b == last_ptr_reg)
                            || (op == OP_ADD && (b == last_ptr_reg || c == last_ptr_reg))
                        {
                            used_as_slice = true;
                        }
                        if insn_def(w) == Some(last_ptr_reg) {
                            last_ptr_reg = 255;
                        }
                    }
                    if last_len_reg != 255 {
                        if op == OP_BOUNDS_CHK && c == 0 && b == last_len_reg {
                            used_as_slice = true;
                        }
                        if insn_def(w) == Some(last_len_reg) {
                            last_len_reg = 255;
                        }
                    }
                }
            }
            if !p_ok || !used_as_slice || n_ld0 == 0 || n_ld8 == 0 || (n_ld0 + n_ld8) < 3 {
                continue;
            }
            // Opt v14-A: If one half of the slice header (`ptr` or `len`) is loaded in entry block 0
            // and the other half is only reloaded >= 2 times inside loops, hoist-insert the missing
            // half right next to the entry load (zero branch-offset changes; fuses into `OP_LDP64`!).
            if first_pc0 == usize::MAX
                && n_ld0 >= 2
                && first_pc8 < block0_end
                && n + 1 <= scratch_cap
                && n + 1 <= OPT_MAX_FN_INSNS
                && max_reg_24a < OPT_TRACK_REGS
            {
                let r_hold = max_reg_24a as u8;
                max_reg_24a += 1;
                let ins_pc = first_pc8;
                let mut carry = encode_insn(OP_LOAD64, r_hold, p, 0, 0);
                for i in ins_pc..=n {
                    let tmp = if i < n { scratch_code[base + i] } else { 0 };
                    scratch_code[base + i] = carry;
                    carry = tmp;
                }
                n += 1;
                block0_end += 1;
                first_pc8 += 1;
                for pc in (ins_pc + 1)..n {
                    let (op, a, b, _, imm) = decode_insn(scratch_code[base + pc]);
                    if op == OP_LOAD64 && b == p && imm == 0 {
                        scratch_code[base + pc] = encode_insn(OP_MOV, a, r_hold, 0, 0);
                    }
                }
            } else if first_pc8 == usize::MAX
                && n_ld8 >= 2
                && first_pc0 < block0_end
                && n + 1 <= scratch_cap
                && n + 1 <= OPT_MAX_FN_INSNS
                && max_reg_24a < OPT_TRACK_REGS
            {
                let r_hold = max_reg_24a as u8;
                max_reg_24a += 1;
                let ins_pc = first_pc0;
                let mut carry = encode_insn(OP_LOAD64, r_hold, p, 0, 8);
                for i in ins_pc..=n {
                    let tmp = if i < n { scratch_code[base + i] } else { 0 };
                    scratch_code[base + i] = carry;
                    carry = tmp;
                }
                n += 1;
                block0_end += 1;
                first_pc0 += 1;
                for pc in (ins_pc + 1)..n {
                    let (op, a, b, _, imm) = decode_insn(scratch_code[base + pc]);
                    if op == OP_LOAD64 && b == p && imm == 8 {
                        scratch_code[base + pc] = encode_insn(OP_MOV, a, r_hold, 0, 0);
                    }
                }
            }
            let mut slots = [(usize::MAX, 0i32); 2];
            let mut slot_cnt = 0usize;
            if first_pc0 < block0_end && n_ld0 >= 2 {
                slots[slot_cnt] = (first_pc0, 0);
                slot_cnt += 1;
            }
            if first_pc8 < block0_end && n_ld8 >= 2 {
                slots[slot_cnt] = (first_pc8, 8);
                slot_cnt += 1;
            }
            if slot_cnt == 2 && slots[1].0 < slots[0].0 {
                slots.swap(0, 1);
            }
            for si in 0..slot_cnt {
                let (pc_first, off) = slots[si];
                let (fop, d_first, fb, _, fimm) = decode_insn(scratch_code[base + pc_first]);
                if fop != OP_LOAD64 || fb != p || fimm != off {
                    continue;
                }
                let mut r_hold = 255u8;
                // Case 1: `d_first` is already single-def in `0..n` and never read before `pc_first`.
                if (d_first as u32) >= fn_meta.param_count && (d_first as usize) < OPT_TRACK_REGS {
                    let mut single_ok = true;
                    for q in 0..n {
                        if q == pc_first {
                            continue;
                        }
                        let qw = scratch_code[base + q];
                        let (qop, qa, _, _, _) = decode_insn(qw);
                        if insn_def(qw) == Some(d_first) || (qop == OP_LOAD_HI32 && qa == d_first) {
                            single_ok = false;
                            break;
                        }
                        if q < pc_first && insn_reads(qw, d_first) {
                            single_ok = false;
                            break;
                        }
                    }
                    if single_ok {
                        r_hold = d_first;
                    }
                }
                // Case 2: `d_first` is redefined inside block 0 -> allocate a fresh tracked reg.
                if r_hold == 255 && max_reg_24a < OPT_TRACK_REGS {
                    let mut redef_pc = usize::MAX;
                    for q in (pc_first + 1)..block0_end {
                        let qw = scratch_code[base + q];
                        let (qop, qa, _, _, _) = decode_insn(qw);
                        if qop == OP_LOAD_HI32 && qa == d_first {
                            redef_pc = usize::MAX;
                            break;
                        }
                        if insn_def(qw) == Some(d_first) {
                            redef_pc = q;
                            break;
                        }
                    }
                    if redef_pc != usize::MAX {
                        r_hold = max_reg_24a as u8;
                        max_reg_24a += 1;
                        scratch_code[base + pc_first] = encode_insn(OP_LOAD64, r_hold, p, 0, off);
                        for q in (pc_first + 1)..=redef_pc {
                            scratch_code[base + q] = replace_reg_reads(scratch_code[base + q], d_first, r_hold);
                        }
                    }
                }
                if r_hold != 255 {
                    for pc in (pc_first + 1)..n {
                        let (op, a, b, _, imm) = decode_insn(scratch_code[base + pc]);
                        if op == OP_LOAD64 && b == p && imm == off {
                            scratch_code[base + pc] = encode_insn(OP_MOV, a, r_hold, 0, 0);
                        }
                    }
                }
            }
        }
    }
    n
}
