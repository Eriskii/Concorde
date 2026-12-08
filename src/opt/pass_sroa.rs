//! Opt v13-C / v15-F: Non-escaping single-block small-`ALLOCA` SROA (<= 64 bytes) with
//! `OP_STORE64`/`OP_STP64`/`OP_LOAD64`/`OP_LDP64` support, zero-reg constant/live-reg forwarding,
//! and per-slot scalar register promotion for clobbered slots (1:1 mirror of `pass_sroa.metal`).

use super::OPT_MAX_FN_INSNS;
use super::analysis::{insn_def, insn_reads, is_dead_from};
use super::inline_pass::is_bit;
use super::pass_loop_sr::{build_tgt_and_leader_bits, is_branch_op, modifies_reg};
use super::post_helpers::compact_nops;
use crate::bytecode::*;

#[inline]
fn sroa_update_defs(
    code: &[u64],
    base: usize,
    q_idx: usize,
    end_idx: usize,
    qw: u64,
    def_kind: &mut [u8; 64],
    def_imm: &mut [i32; 64],
    reg_ver: &mut [u16; 64],
    ver_stamp: u16,
) {
    let (qop, qa, _, qc, qimm) = decode_insn(qw);
    if qop == OP_LOAD_IMM && (qa as usize) < 64 {
        let has_hi = q_idx + 1 < end_idx
            && (code[base + q_idx + 1] & 0xFF) as u8 == OP_LOAD_HI32
            && (((code[base + q_idx + 1] >> 8) & 0xFF) as u8) == qa;
        def_kind[qa as usize] = if has_hi { 0 } else { 1 };
        def_imm[qa as usize] = qimm;
        reg_ver[qa as usize] = ver_stamp;
        return;
    }
    if qop == OP_RODATA_ADDR && (qa as usize) < 64 {
        def_kind[qa as usize] = 2;
        def_imm[qa as usize] = qimm;
        reg_ver[qa as usize] = ver_stamp;
        return;
    }
    if let Some(d) = insn_def(qw) {
        if (d as usize) < 64 {
            def_kind[d as usize] = 0;
            reg_ver[d as usize] = ver_stamp;
        }
    }
    if qop == OP_LOAD_HI32 && (qa as usize) < 64 {
        def_kind[qa as usize] = 0;
        reg_ver[qa as usize] = ver_stamp;
    } else if qop == OP_LDP64 {
        if (qa as usize) < 64 {
            def_kind[qa as usize] = 0;
            reg_ver[qa as usize] = ver_stamp;
        }
        if (qc as usize) < 64 {
            def_kind[qc as usize] = 0;
            reg_ver[qc as usize] = ver_stamp;
        }
    }
}

#[inline]
fn sroa_store_ins(dst_sreg: u8, src_r: u8, def_kind: &[u8; 64], def_imm: &[i32; 64]) -> u64 {
    let su = src_r as usize;
    match def_kind[su] {
        1 => encode_insn(OP_LOAD_IMM, dst_sreg, 0, 0, def_imm[su]),
        2 => encode_insn(OP_RODATA_ADDR, dst_sreg, 0, 0, def_imm[su]),
        _ => encode_insn(OP_MOV, dst_sreg, src_r, 0, 0),
    }
}

#[inline]
fn sroa_load_ins(
    dst_r: u8,
    slot: usize,
    slot_needs_reg: &[bool; 8],
    sreg: &[u8; 8],
    slot_kind: &[u8; 8],
    slot_imm: &[i32; 8],
    slot_reg: &[u8; 8],
) -> (bool, u64, u8) {
    // Returns `(emit, insn_word, mov_src_or_255)`.
    if slot_needs_reg[slot] {
        let sr = sreg[slot];
        return (true, encode_insn(OP_MOV, dst_r, sr, 0, 0), sr);
    }
    match slot_kind[slot] {
        1 => (true, encode_insn(OP_LOAD_IMM, dst_r, 0, 0, slot_imm[slot]), 255),
        2 => (true, encode_insn(OP_RODATA_ADDR, dst_r, 0, 0, slot_imm[slot]), 255),
        _ => {
            let sr = slot_reg[slot];
            if dst_r == sr { (false, 0, 255) } else { (true, encode_insn(OP_MOV, dst_r, sr, 0, 0), sr) }
        }
    }
}

/// Opt v13-C / v15-F: Non-escaping single-block small-`ALLOCA` SROA (<= 64 bytes) with `OP_STP64` /
/// `OP_LDP64` and per-slot scalar register promotion (`Vec3`, `Option`/`Result`, `&str` literals).
pub(super) fn opt_sroa_local_alloca(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    param_count: u32,
    scratch_cap: usize,
    max_reg_plus1: &mut u32,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 3 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    let mut def_kind = [0u8; 64];
    let mut def_imm = [0i32; 64];
    let mut reg_ver = [0u16; 64];
    let mut slot_kind = [0u8; 8];
    let mut slot_imm = [0i32; 8];
    let mut slot_reg = [0u8; 8];
    let mut slot_ver = [0u16; 8];
    let mut slot_written = [false; 8];
    let mut slot_rbw = [false; 8];
    let mut slot_needs_reg = [false; 8];
    let mut sreg = [0u8; 8];

    for _round in 0..16 {
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        let mut did_one = false;

        for ap in 0..live {
            let (op, ra, _, _, sz) = decode_insn(code[base + ap]);
            if op != OP_ALLOCA || sz <= 0 || sz > 64 || (ra as u32) < param_count || ra >= 64 {
                continue;
            }
            let num_slots = ((sz as usize) + 7) >> 3;
            let mut blk_end = live;
            let mut redefined = false;
            let mut ok = true;

            // Step 1: Escape & alignment scan over the single basic block `(ap+1)..blk_end`.
            for q in (ap + 1)..live {
                if is_bit(&tgt_bits, q) {
                    blk_end = q;
                    break;
                }
                let qw = code[base + q];
                let (qop, qa, qb, qc, qimm) = decode_insn(qw);
                if is_branch_op(qop) || matches!(qop, OP_RET | OP_RET_VOID | OP_TRAP) {
                    if insn_reads(qw, ra) {
                        ok = false;
                    }
                    blk_end = q;
                    break;
                }
                if qop == OP_STORE64 && qa == ra {
                    if qb == ra || qb >= 64 || qimm < 0 || qimm > 56 || qimm + 8 > sz || (qimm & 7) != 0 {
                        ok = false;
                        break;
                    }
                } else if qop == OP_STP64 && qa == ra {
                    if qb == ra
                        || qc == ra
                        || qb >= 64
                        || qc >= 64
                        || qimm < 0
                        || qimm > 48
                        || qimm + 16 > sz
                        || (qimm & 7) != 0
                    {
                        ok = false;
                        break;
                    }
                } else if qop == OP_LOAD64 && qb == ra {
                    if qimm < 0 || qimm > 56 || qimm + 8 > sz || (qimm & 7) != 0 {
                        ok = false;
                        break;
                    }
                    if qa == ra {
                        redefined = true;
                        blk_end = q + 1;
                        break;
                    }
                } else if qop == OP_LDP64 && qb == ra {
                    if qa == qc || qimm < 0 || qimm > 48 || qimm + 16 > sz || (qimm & 7) != 0 {
                        ok = false;
                        break;
                    }
                    if qa == ra || qc == ra {
                        redefined = true;
                        blk_end = q + 1;
                        break;
                    }
                } else if insn_reads(qw, ra) {
                    ok = false;
                    break;
                } else if modifies_reg(qw, ra) {
                    redefined = true;
                    blk_end = q;
                    break;
                }
            }
            if !ok {
                continue;
            }
            if !redefined && blk_end < live && !is_dead_from(code, base, live, &leader_bits, blk_end, ra) {
                continue;
            }

            // Step 2: Dry-run analysis to classify each slot as zero-reg vs scalar-slot-reg.
            def_kind.fill(0);
            reg_ver.fill(0);
            slot_kind.fill(1);
            slot_imm.fill(0);
            slot_written.fill(false);
            slot_rbw.fill(false);
            slot_needs_reg.fill(false);
            for q in (ap + 1)..blk_end {
                let qw = code[base + q];
                let (qop, qa, qb, qc, qimm) = decode_insn(qw);
                let vs = (q + 1) as u16;
                if qop == OP_STORE64 && qa == ra {
                    let s = (qimm as usize) >> 3;
                    let qbu = qb as usize;
                    slot_written[s] = true;
                    if def_kind[qbu] != 0 {
                        slot_kind[s] = def_kind[qbu];
                        slot_imm[s] = def_imm[qbu];
                    } else {
                        slot_kind[s] = 3;
                        slot_reg[s] = qb;
                        slot_ver[s] = reg_ver[qbu];
                    }
                } else if qop == OP_STP64 && qa == ra {
                    let s0 = (qimm as usize) >> 3;
                    let qbu = qb as usize;
                    let qcu = qc as usize;
                    slot_written[s0] = true;
                    slot_written[s0 + 1] = true;
                    if def_kind[qbu] != 0 {
                        slot_kind[s0] = def_kind[qbu];
                        slot_imm[s0] = def_imm[qbu];
                    } else {
                        slot_kind[s0] = 3;
                        slot_reg[s0] = qb;
                        slot_ver[s0] = reg_ver[qbu];
                    }
                    if def_kind[qcu] != 0 {
                        slot_kind[s0 + 1] = def_kind[qcu];
                        slot_imm[s0 + 1] = def_imm[qcu];
                    } else {
                        slot_kind[s0 + 1] = 3;
                        slot_reg[s0 + 1] = qc;
                        slot_ver[s0 + 1] = reg_ver[qcu];
                    }
                } else if qop == OP_LOAD64 && qb == ra {
                    let s = (qimm as usize) >> 3;
                    if !slot_written[s] {
                        slot_rbw[s] = true;
                    }
                    if slot_kind[s] == 3 && reg_ver[slot_reg[s] as usize] != slot_ver[s] {
                        slot_needs_reg[s] = true;
                    }
                    if (qa as usize) < 64 {
                        def_kind[qa as usize] = 0;
                        reg_ver[qa as usize] = vs;
                    }
                } else if qop == OP_LDP64 && qb == ra {
                    let s0 = (qimm as usize) >> 3;
                    let s1 = s0 + 1;
                    if !slot_written[s0] {
                        slot_rbw[s0] = true;
                    }
                    if !slot_written[s1] {
                        slot_rbw[s1] = true;
                    }
                    if slot_kind[s0] == 3 && reg_ver[slot_reg[s0] as usize] != slot_ver[s0] {
                        slot_needs_reg[s0] = true;
                    }
                    if slot_kind[s1] == 3 && reg_ver[slot_reg[s1] as usize] != slot_ver[s1] {
                        slot_needs_reg[s1] = true;
                    }
                    // Break true register swap `LDP64 qa, qc` where `slot_reg[s0] == qc && slot_reg[s1] == qa`.
                    if !slot_needs_reg[s0]
                        && !slot_needs_reg[s1]
                        && slot_kind[s0] == 3
                        && slot_kind[s1] == 3
                        && slot_reg[s0] == qc
                        && slot_reg[s1] == qa
                    {
                        slot_needs_reg[s0] = true;
                    }
                    if (qa as usize) < 64 {
                        def_kind[qa as usize] = 0;
                        reg_ver[qa as usize] = vs;
                    }
                    if (qc as usize) < 64 {
                        def_kind[qc as usize] = 0;
                        reg_ver[qc as usize] = vs;
                    }
                } else {
                    sroa_update_defs(code, base, q, blk_end, qw, &mut def_kind, &mut def_imm, &mut reg_ver, vs);
                }
            }

            // Step 3: Allocate scalar slot registers & compute upper-bound expansion padding.
            let mut needed_regs = 0u32;
            let mut init_cnt = 0usize;
            for s in 0..num_slots {
                if slot_needs_reg[s] {
                    sreg[s] = (*max_reg_plus1 + needed_regs) as u8;
                    needed_regs += 1;
                    if slot_rbw[s] {
                        init_cnt += 1;
                    }
                }
            }
            if *max_reg_plus1 + needed_regs > 60 {
                continue;
            }
            let mut expand_cnt = 0usize;
            for q in (ap + 1)..blk_end {
                let (qop, qa, qb, _, qimm) = decode_insn(code[base + q]);
                if qop == OP_STP64 && qa == ra {
                    let s0 = (qimm as usize) >> 3;
                    if slot_needs_reg[s0] && slot_needs_reg[s0 + 1] {
                        expand_cnt += 1;
                    }
                } else if qop == OP_LDP64 && qb == ra {
                    expand_cnt += 1;
                }
            }
            let pad = init_cnt + expand_cnt;
            if live + pad > scratch_cap || live + pad > OPT_MAX_FN_INSNS {
                continue;
            }

            // Step 4: Shift `(ap+1)..live` right by `pad`, retarget branches, and rewrite in-place.
            *max_reg_plus1 += needed_regs;
            if pad > 0 {
                let move_cnt = live - (ap + 1);
                for k in 0..move_cnt {
                    let src = live - 1 - k;
                    code[base + src + pad] = code[base + src];
                }
                live += pad;
                for np in 0..live {
                    if np >= ap && np < blk_end + pad {
                        continue;
                    }
                    let nw = code[base + np];
                    let (nop, na, nb, nc, nimm) = decode_insn(nw);
                    if is_branch_op(nop) {
                        let old_pc = if np < blk_end { np } else { np - pad };
                        let old_t = (old_pc as i32) + nimm;
                        let new_t = if old_t >= (blk_end as i32) { old_t + (pad as i32) } else { old_t };
                        code[base + np] = encode_insn(nop, na, nb, nc, new_t - (np as i32));
                    }
                }
            }

            def_kind.fill(0);
            reg_ver.fill(0);
            slot_kind.fill(1);
            slot_imm.fill(0);
            let mut wpos = ap;
            for s in 0..num_slots {
                if slot_needs_reg[s] && slot_rbw[s] {
                    code[base + wpos] = encode_insn(OP_LOAD_IMM, sreg[s], 0, 0, 0);
                    wpos += 1;
                }
            }
            for q in (ap + 1)..blk_end {
                let rpos = q + pad;
                let qw = code[base + rpos];
                let (qop, qa, qb, qc, qimm) = decode_insn(qw);
                let vs = (q + 1) as u16;
                if qop == OP_STORE64 && qa == ra {
                    let s = (qimm as usize) >> 3;
                    if slot_needs_reg[s] {
                        code[base + wpos] = sroa_store_ins(sreg[s], qb, &def_kind, &def_imm);
                        wpos += 1;
                    } else if def_kind[qb as usize] != 0 {
                        slot_kind[s] = def_kind[qb as usize];
                        slot_imm[s] = def_imm[qb as usize];
                    } else {
                        slot_kind[s] = 3;
                        slot_reg[s] = qb;
                        slot_ver[s] = reg_ver[qb as usize];
                    }
                } else if qop == OP_STP64 && qa == ra {
                    let s0 = (qimm as usize) >> 3;
                    if slot_needs_reg[s0] {
                        code[base + wpos] = sroa_store_ins(sreg[s0], qb, &def_kind, &def_imm);
                        wpos += 1;
                    } else if def_kind[qb as usize] != 0 {
                        slot_kind[s0] = def_kind[qb as usize];
                        slot_imm[s0] = def_imm[qb as usize];
                    } else {
                        slot_kind[s0] = 3;
                        slot_reg[s0] = qb;
                        slot_ver[s0] = reg_ver[qb as usize];
                    }
                    if slot_needs_reg[s0 + 1] {
                        code[base + wpos] = sroa_store_ins(sreg[s0 + 1], qc, &def_kind, &def_imm);
                        wpos += 1;
                    } else if def_kind[qc as usize] != 0 {
                        slot_kind[s0 + 1] = def_kind[qc as usize];
                        slot_imm[s0 + 1] = def_imm[qc as usize];
                    } else {
                        slot_kind[s0 + 1] = 3;
                        slot_reg[s0 + 1] = qc;
                        slot_ver[s0 + 1] = reg_ver[qc as usize];
                    }
                } else if qop == OP_LOAD64 && qb == ra {
                    let s = (qimm as usize) >> 3;
                    let (em, iw, _) = sroa_load_ins(qa, s, &slot_needs_reg, &sreg, &slot_kind, &slot_imm, &slot_reg);
                    if em {
                        code[base + wpos] = iw;
                        wpos += 1;
                    }
                    if (qa as usize) < 64 {
                        def_kind[qa as usize] = 0;
                        reg_ver[qa as usize] = vs;
                    }
                } else if qop == OP_LDP64 && qb == ra {
                    let s0 = (qimm as usize) >> 3;
                    let (em0, iw0, _) = sroa_load_ins(qa, s0, &slot_needs_reg, &sreg, &slot_kind, &slot_imm, &slot_reg);
                    let (em1, iw1, src1) =
                        sroa_load_ins(qc, s0 + 1, &slot_needs_reg, &sreg, &slot_kind, &slot_imm, &slot_reg);
                    if em1 && src1 == qa {
                        code[base + wpos] = iw1;
                        wpos += 1;
                        if em0 {
                            code[base + wpos] = iw0;
                            wpos += 1;
                        }
                    } else {
                        if em0 {
                            code[base + wpos] = iw0;
                            wpos += 1;
                        }
                        if em1 {
                            code[base + wpos] = iw1;
                            wpos += 1;
                        }
                    }
                    if (qa as usize) < 64 {
                        def_kind[qa as usize] = 0;
                        reg_ver[qa as usize] = vs;
                    }
                    if (qc as usize) < 64 {
                        def_kind[qc as usize] = 0;
                        reg_ver[qc as usize] = vs;
                    }
                } else {
                    sroa_update_defs(
                        code,
                        base,
                        rpos,
                        blk_end + pad,
                        qw,
                        &mut def_kind,
                        &mut def_imm,
                        &mut reg_ver,
                        vs,
                    );
                    code[base + wpos] = qw;
                    wpos += 1;
                }
            }
            for k in wpos..(blk_end + pad) {
                code[base + k] = encode_insn(OP_NOP, 0, 0, 0, 0);
            }

            live = compact_nops(code, base, live, old_to_new);
            build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
            // Clean up newly dead single-word `LOAD_IMM` / `RODATA_ADDR` producers exposed in `[ap..wpos)`.
            let mut cleaned = false;
            let clean_end = live.min(wpos);
            for q in ap..clean_end {
                let (qop, qa, _, _, _) = decode_insn(code[base + q]);
                if qop == OP_RODATA_ADDR || qop == OP_LOAD_IMM {
                    let has_hi = qop == OP_LOAD_IMM
                        && q + 1 < live
                        && !is_bit(&tgt_bits, q + 1)
                        && (code[base + q + 1] & 0xFF) as u8 == OP_LOAD_HI32
                        && (((code[base + q + 1] >> 8) & 0xFF) as u8) == qa;
                    if !has_hi && q + 1 < live && is_dead_from(code, base, live, &leader_bits, q + 1, qa) {
                        code[base + q] = encode_insn(OP_NOP, 0, 0, 0, 0);
                        cleaned = true;
                    }
                }
            }
            if cleaned {
                live = compact_nops(code, base, live, old_to_new);
            }
            did_one = true;
            break;
        }
        if !did_one {
            break;
        }
    }
    super::pass_sroa_multi::opt_sroa_multiblock_alloca(
        code,
        base,
        live,
        param_count,
        scratch_cap,
        max_reg_plus1,
        old_to_new,
    )
}
