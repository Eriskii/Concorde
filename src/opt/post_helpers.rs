//! Post-CFG helper passes: loop-invariant constant hoisting, `LDP64`/`STP64` fusion, and NOP compaction
//! (1:1 mirror of `post_helpers.metal`).

use super::OPT_MAX_FN_INSNS;
use super::analysis::{insn_def, insn_reads, is_dead_from, replace_reg_reads, try_cmp_jz_imm};
use super::inline_pass::{is_bit, set_bit};
use crate::bytecode::*;

#[inline]
pub(super) fn is_ret_x0_coalesce_op(op: u8) -> bool {
    matches!(
        op,
        OP_LOAD_IMM
            | OP_ADD
            | OP_SUB
            | OP_MUL
            | OP_DIV
            | OP_MOD
            | OP_UDIV
            | OP_UMOD
            | OP_BIT_AND
            | OP_BIT_OR
            | OP_BIT_XOR
            | OP_BIT_BIC
            | OP_ADD_SHL
            | OP_SHL
            | OP_SHR
            | OP_LSHR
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
            | OP_ULT
            | OP_ULE
            | OP_UGT
            | OP_UGE
            | OP_ADD_IMM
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
            | OP_UDIV_IMM
            | OP_UMOD_IMM
            | OP_LOAD64
            | OP_LOAD8
            | OP_LOAD_IDX64
            | OP_LOAD_IDX8
            | OP_XOR_SHIFT
            | OP_CINC
    )
}

/// Compact `OP_NOP` slots out of `code[base..base+live]` and remap all relative branch offsets.
#[inline]
pub(super) fn compact_nops(
    code: &mut [u64],
    base: usize,
    live: usize,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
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
    let reg_cap: u32 = if fn_has_call {
        15
    } else if *max_reg_plus1 > 15 {
        25
    } else {
        15
    };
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

        // Scan `(hdr + 1)..back_pc` for multi-word immediates: Case 1 (reuse dst) stays in straight-line
        // prefix; Case 2 (fresh HW reg) also hoists across internal branches (e.g. Mandelbrot escape check).
        let mut pc = hdr + 1;
        let mut in_prefix = true;
        while pc < back_pc && hoisted < 4 {
            if is_bit(&tgt_bits, pc) {
                in_prefix = false;
                pc += 1;
                continue;
            }
            let w = code[base + pc];
            let (op, dst, _, _, imm) = decode_insn(w);
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ | OP_RET | OP_RET_VOID | OP_TRAP) {
                in_prefix = false;
                pc += 1;
                continue;
            }
            let has_hi32 = op == OP_LOAD_IMM && pc + 1 < back_pc && !is_bit(&tgt_bits, pc + 1) && {
                let (nop, na, _, _, _) = decode_insn(code[base + pc + 1]);
                nop == OP_LOAD_HI32 && na == dst
            };
            let cnt = if has_hi32 { 2usize } else { 1usize };
            if op != OP_LOAD_IMM || (!has_hi32 && (0..=255).contains(&imm)) {
                pc += 1;
                continue;
            }

            // Case 1 (0 extra regs): reuse `dst` if in straight-line prefix, never read in `hdr..pc`,
            // never redefined in `hdr..=back_pc`, no branch exits outside `hdr..=(back_pc+1)`, dead at exit.
            let mut did_hoist = false;
            if in_prefix && (dst as u32) >= param_count {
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
                        let (qop, qa, _, qc, qimm) = decode_insn(qw);
                        if !(q >= pc && q < pc + cnt)
                            && (insn_def(qw) == Some(dst)
                                || (qop == OP_LOAD_HI32 && qa == dst)
                                || (qop == OP_LDP64 && (qa == dst || qc == dst)))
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
            }
            pc += cnt;
        }
    }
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
    compact_nops(code, base, live, old_to_new)
}

/// Opt v10-C: Coalesce contiguous `MOV b+i, s+i` (`i=0..c`) runs immediately preceding
/// `OP_CALL`/`OP_EXTERN_CALL(a, base=b, argc=c)` directly into `base=s` when disjoint and dead after call.
pub(super) fn coalesce_call_arg_runs(
    code: &mut [u64],
    base: usize,
    live: usize,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 3 || live > OPT_MAX_FN_INSNS {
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
    let mut changed = false;
    for pc in 2..live {
        let w_call = code[base + pc];
        let (op, a, b, c, imm) = decode_insn(w_call);
        let cu = c as usize;
        if !matches!(op, OP_CALL | OP_EXTERN_CALL) || cu < 2 || pc < cu {
            continue;
        }
        let run_start = pc - cu;
        let mut ok = true;
        for q in (run_start + 1)..=pc {
            if is_bit(&tgt_bits, q) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let (m0_op, m0_a, m0_b, _, _) = decode_insn(code[base + run_start]);
        if m0_op != OP_MOV || m0_a != b || m0_b == b || (m0_b as usize) + cu > 255 {
            continue;
        }
        let s = m0_b;
        let disjoint = (b as usize) + cu <= (s as usize) || (s as usize) + cu <= (b as usize);
        if !disjoint {
            continue;
        }
        for i in 1..cu {
            let (mop, ma, mb, _, _) = decode_insn(code[base + run_start + i]);
            if mop != OP_MOV || ma != b + (i as u8) || mb != s + (i as u8) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        // Tentatively apply rewrite before checking `is_dead_from` so deleted MOVs cannot self-justify liveness!
        code[base + pc] = encode_insn(op, a, s, c, imm);
        for i in 0..cu {
            code[base + run_start + i] = encode_insn(OP_NOP, 0, 0, 0, 0);
        }
        for i in 0..cu {
            let r = b + (i as u8);
            if a != r && !is_dead_from(code, base, live, &tgt_bits, pc + 1, r) {
                ok = false;
                break;
            }
        }
        if ok {
            changed = true;
        } else {
            code[base + pc] = w_call;
            for i in 0..cu {
                code[base + run_start + i] = encode_insn(OP_MOV, b + (i as u8), s + (i as u8), 0, 0);
            }
        }
    }
    if !changed {
        return live;
    }
    compact_nops(code, base, live, old_to_new)
}

/// Opt v10-D: Fold loop-preheader `LOAD_IMM r_lim, C` directly into both header & inverted backedge `OP_CMP_JZ`.
pub(super) fn fold_loop_header_cmp_imm(
    code: &mut [u64],
    base: usize,
    live: usize,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 4 || live > OPT_MAX_FN_INSNS {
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
    let mut did_nop = false;
    for jpc in 2..live {
        let (jop, ja, jb, jc, jimm) = decode_insn(code[base + jpc]);
        if jop != OP_CMP_JZ || jimm >= 0 || (jc & (CMP_FLAG_IMM8 | CMP_FLAG_FLOAT)) != 0 {
            continue;
        }
        let body_i = (jpc as i32) + jimm;
        if body_i < 1 {
            continue;
        }
        let hdr = (body_i as usize) - 1;
        if hdr == 0 || is_bit(&tgt_bits, hdr) {
            continue;
        }
        let (hop, ha, hb, hc, himm) = decode_insn(code[base + hdr]);
        if hop != OP_CMP_JZ
            || ha != ja
            || hb != jb
            || hc != (jc ^ CMP_FLAG_JNZ)
            || (hdr as i32) + himm != (jpc as i32) + 1
        {
            continue;
        }
        let mut inv_ok = true;
        for q in hdr..=jpc {
            let qw = code[base + q];
            let (qop, qa, _, qc, _) = decode_insn(qw);
            if insn_def(qw) == Some(jb)
                || (qop == OP_LOAD_HI32 && qa == jb)
                || (qop == OP_LDP64 && (qa == jb || qc == jb))
            {
                inv_ok = false;
                break;
            }
        }
        if !inv_ok {
            continue;
        }
        for step in 1..=4usize {
            if hdr < step {
                break;
            }
            let lpc = hdr - step;
            if step > 1 && is_bit(&tgt_bits, lpc + 1) {
                break;
            }
            let lw = code[base + lpc];
            let (lop, la, _, lc, limm) = decode_insn(lw);
            if matches!(lop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ | OP_RET | OP_RET_VOID | OP_TRAP) {
                break;
            }
            if lop == OP_LOAD_HI32 && la == jb {
                break;
            }
            if lop == OP_LOAD_IMM && la == jb {
                if let Some((imm_b, imm_c)) = try_cmp_jz_imm(hc & (7 | CMP_FLAG_UNSIGNED), limm as i64) {
                    code[base + hdr] = encode_insn(OP_CMP_JZ, ha, imm_b, imm_c | (hc & CMP_FLAG_JNZ), himm);
                    code[base + jpc] = encode_insn(OP_CMP_JZ, ja, imm_b, imm_c | (jc & CMP_FLAG_JNZ), jimm);
                    if is_dead_from(code, base, live, &tgt_bits, lpc + 1, jb) {
                        code[base + lpc] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        did_nop = true;
                    }
                }
                break;
            }
            if insn_def(lw) == Some(jb) || (lop == OP_LDP64 && (la == jb || lc == jb)) {
                break;
            }
        }
    }
    if !did_nop {
        return live;
    }
    compact_nops(code, base, live, old_to_new)
}

/// Opt v12-A: Normalize non-leaf void functions whose entry `0: CMP_JZ(param, param/#imm) -> tgt`
/// jumps directly to `tgt: RET_VOID` into `0: CMP_JZ(inv) -> +2; 1: RET_VOID; 2..: body` so the
/// ARM64 backend shrink-wraps the early return with zero stack/prologue traffic (`quicksort`!).
pub(super) fn normalize_void_shrink_wrap(
    code: &mut [u64],
    base: usize,
    live: usize,
    param_count: u32,
    scratch_cap: usize,
) -> usize {
    if live < 4 || live + 1 > scratch_cap || live + 1 > OPT_MAX_FN_INSNS || param_count == 0 || param_count > 8 {
        return live;
    }
    let (op0, a0, b0, c0, imm0) = decode_insn(code[base]);
    let (op1, _, _, _, _) = decode_insn(code[base + 1]);
    let p_lim = param_count as u8;
    if op0 != OP_CMP_JZ
        || (c0 & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) != 0
        || a0 >= p_lim
        || ((c0 & CMP_FLAG_IMM8) == 0 && b0 >= p_lim)
        || (imm0 == 2 && op1 == OP_RET_VOID)
        || imm0 < 2
        || (imm0 as usize) >= live
    {
        return live;
    }
    let (top, _, _, _, _) = decode_insn(code[base + (imm0 as usize)]);
    if top != OP_RET_VOID {
        return live;
    }
    let mut has_call = false;
    for pc in 1..live {
        let (op, _, _, _, imm) = decode_insn(code[base + pc]);
        if op == OP_CALL || op == OP_EXTERN_CALL {
            has_call = true;
        }
        if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) && (pc as i32) + imm == 0 {
            return live;
        }
    }
    if !has_call {
        return live;
    }
    // Shift 1..live right by 1 (forward loop, AGX-safe); relative offsets inside 1..live stay unchanged!
    for k in 0..(live - 1) {
        let dst = live - k;
        code[base + dst] = code[base + dst - 1];
    }
    code[base + 1] = encode_insn(OP_RET_VOID, 0, 0, 0, 0);
    code[base] = encode_insn(OP_CMP_JZ, a0, b0, c0 ^ 1, 2);
    live + 1
}
