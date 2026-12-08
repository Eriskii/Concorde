//! Opt v16-A: Multi-block non-escaping small-`ALLOCA` SROA (<= 32 bytes, 1..4 qword slots)
//! spanning diamonds, branches, and enclosing loops (1:1 mirror of `pass_sroa_multi.metal`).

use super::OPT_MAX_FN_INSNS;
use super::analysis::{insn_reads, is_dead_from};
use super::inline_pass::is_bit;
use super::pass_loop_sr::{build_tgt_and_leader_bits, is_branch_op, modifies_reg};
use super::post_helpers::compact_nops;
use crate::bytecode::*;

/// Promote multi-block non-escaping `ALLOCA <= 32B` (with optional single dominating
/// `MOV alias, ra` handoff/rejoin) into dedicated scalar registers, with enclosing-loop
/// closure and exact `old_to_new` branch retargeting.
pub(super) fn opt_sroa_multiblock_alloca(
    code: &mut [u64],
    base: usize,
    mut live: usize,
    param_count: u32,
    scratch_cap: usize,
    max_reg_plus1: &mut u32,
    old_to_new: &mut [u16; OPT_MAX_FN_INSNS],
) -> usize {
    if live < 4 || live > OPT_MAX_FN_INSNS {
        return live;
    }
    let mut tgt_bits = [0u32; 64];
    let mut leader_bits = [0u32; 64];
    let mut slot_loaded = [false; 4];
    let mut slot_written_eb = [false; 4];
    let mut slot_needs_init = [false; 4];
    let mut sreg = [0u8; 4];

    for _round in 0..8 {
        build_tgt_and_leader_bits(code, base, live, &mut tgt_bits, &mut leader_bits);
        let mut did_one = false;

        for ap in 0..live {
            let (op, ra, _, _, sz) = decode_insn(code[base + ap]);
            if op != OP_ALLOCA || sz <= 0 || sz > 32 || (sz & 7) != 0 || (ra as u32) < param_count || ra >= 64 {
                continue;
            }
            let num_slots = (sz as usize) >> 3;
            if *max_reg_plus1 + (num_slots as u32) > 60 {
                continue;
            }

            // Straight-line entry block `[ap+1 .. eb_end)` strictly dominates `(eb_end .. scope_end)`.
            let mut eb_end = live;
            for q in (ap + 1)..live {
                if is_bit(&tgt_bits, q) {
                    eb_end = q;
                    break;
                }
                let qop = (code[base + q] & 0xFF) as u8;
                if is_branch_op(qop) || matches!(qop, OP_RET | OP_RET_VOID | OP_TRAP) {
                    eb_end = q;
                    break;
                }
            }

            // Detect optional single dominating alias `MOV al, ra` in `(ap+1)..eb_end` and optional `ra` handoff.
            let mut al: u8 = 0xFF;
            let mut al_pc: usize = 0;
            let mut ra_handoff_pc: usize = 0;
            for q in (ap + 1)..eb_end {
                let (qop, qa, qb, _, _) = decode_insn(code[base + q]);
                if qop == OP_MOV && qb == ra && qa != ra && (qa as u32) >= param_count && qa < 64 {
                    al = qa;
                    al_pc = q;
                    break;
                }
            }
            if al != 0xFF {
                let mut ra_used_before_redef = false;
                for q in (al_pc + 1)..eb_end {
                    let qw = code[base + q];
                    if insn_reads(qw, ra) {
                        ra_used_before_redef = true;
                        break;
                    }
                    if modifies_reg(qw, ra) {
                        ra_handoff_pc = q;
                        break;
                    }
                }
                if ra_used_before_redef {
                    ra_handoff_pc = 0;
                }
            }

            // Scan `[ap+1 .. live)` to validate every access to active pointer regs and find `hard_end`.
            let mut ok = true;
            let mut active_ra = true;
            let mut active_al = false;
            let mut last_use = ap;
            let mut hard_end = live;
            let mut redef_ra_at_end = false;
            let mut redef_al_at_end = false;
            slot_loaded.fill(false);
            slot_written_eb.fill(false);
            slot_needs_init.fill(false);

            for q in (ap + 1)..live {
                if ra_handoff_pc > 0 && q == ra_handoff_pc {
                    active_ra = false;
                }
                if al != 0xFF && q == al_pc {
                    active_al = true;
                    last_use = q;
                    continue;
                }
                let qw = code[base + q];
                let (qop, qa, qb, qc, qimm) = decode_insn(qw);
                let qa_p = (active_ra && qa == ra) || (active_al && qa == al);
                let qb_p = (active_ra && qb == ra) || (active_al && qb == al);
                let qc_p = (active_ra && qc == ra) || (active_al && qc == al);

                if qop == OP_MOV && active_ra && active_al && qa == ra && qb == al {
                    last_use = q;
                    continue;
                }
                if qop == OP_STORE64 && qa_p {
                    if qb_p || qimm < 0 || qimm + 8 > sz || (qimm & 7) != 0 {
                        ok = false;
                        break;
                    }
                    let s = (qimm as usize) >> 3;
                    if q < eb_end {
                        slot_written_eb[s] = true;
                    }
                    last_use = q;
                    continue;
                }
                if qop == OP_STP64 && qa_p {
                    if qb_p || qc_p || qimm < 0 || qimm + 16 > sz || (qimm & 7) != 0 {
                        ok = false;
                        break;
                    }
                    let s0 = (qimm as usize) >> 3;
                    if q < eb_end {
                        slot_written_eb[s0] = true;
                        slot_written_eb[s0 + 1] = true;
                    }
                    last_use = q;
                    continue;
                }
                if qop == OP_LOAD64 && qb_p {
                    if qimm < 0 || qimm + 8 > sz || (qimm & 7) != 0 {
                        ok = false;
                        break;
                    }
                    let s = (qimm as usize) >> 3;
                    slot_loaded[s] = true;
                    if !slot_written_eb[s] {
                        slot_needs_init[s] = true;
                    }
                    last_use = q;
                    if qa_p {
                        hard_end = q + 1;
                        redef_ra_at_end = active_ra && qa == ra;
                        redef_al_at_end = active_al && qa == al;
                        break;
                    }
                    continue;
                }
                if qop == OP_LDP64 && qb_p {
                    if qa == qc || qimm < 0 || qimm + 16 > sz || (qimm & 7) != 0 {
                        ok = false;
                        break;
                    }
                    let s0 = (qimm as usize) >> 3;
                    slot_loaded[s0] = true;
                    slot_loaded[s0 + 1] = true;
                    if !slot_written_eb[s0] {
                        slot_needs_init[s0] = true;
                    }
                    if !slot_written_eb[s0 + 1] {
                        slot_needs_init[s0 + 1] = true;
                    }
                    last_use = q;
                    if qa_p || qc_p {
                        hard_end = q + 1;
                        redef_ra_at_end = active_ra && (qa == ra || qc == ra);
                        redef_al_at_end = active_al && (qa == al || qc == al);
                        break;
                    }
                    continue;
                }
                if (active_ra && insn_reads(qw, ra)) || (active_al && insn_reads(qw, al)) {
                    ok = false;
                    break;
                }
                if (active_ra && modifies_reg(qw, ra)) || (active_al && modifies_reg(qw, al)) {
                    hard_end = q;
                    break;
                }
            }
            if !ok || last_use <= ap {
                continue;
            }
            // Start with minimal `scope_end`, then expand up to `hard_end` to enclose any loop backedges
            // jumping back into `(ap..scope_end)` (e.g., `origin`/`light`/`dir` hoisted above nested loops).
            let mut scope_end = if hard_end < live { hard_end } else { last_use + 1 };
            while scope_end < hard_end {
                let mut grew = false;
                for j in scope_end..hard_end {
                    let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
                    if is_branch_op(jop) {
                        let t = (j as i32) + jimm;
                        if t > (ap as i32) && t < (scope_end as i32) {
                            scope_end = j + 1;
                            grew = true;
                            break;
                        }
                    }
                }
                if !grew {
                    break;
                }
            }
            if scope_end <= eb_end {
                continue;
            }

            // Closed-region CFG verification on `[ap .. scope_end)`.
            let dom_limit = if ra_handoff_pc > 0 { ra_handoff_pc } else { al_pc };
            for j in 0..live {
                let (jop, _, _, _, jimm) = decode_insn(code[base + j]);
                if !is_branch_op(jop) {
                    continue;
                }
                let t = (j as i32) + jimm;
                if j < ap || j >= scope_end {
                    if t > (ap as i32) && t < (scope_end as i32) {
                        ok = false;
                        break;
                    }
                } else {
                    if dom_limit > 0 && t > (ap as i32) && t <= (dom_limit as i32) {
                        ok = false;
                        break;
                    }
                    if t < (ap as i32) || t >= (scope_end as i32) {
                        if t < 0 || (t as usize) >= live {
                            ok = false;
                            break;
                        }
                        let tu = t as usize;
                        let ra_live_at_j = ra_handoff_pc == 0 || j < ra_handoff_pc;
                        let al_live_at_j = al != 0xFF && j > al_pc;
                        if (ra_live_at_j && !is_dead_from(code, base, live, &leader_bits, tu, ra))
                            || (al_live_at_j && !is_dead_from(code, base, live, &leader_bits, tu, al))
                        {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if !ok {
                continue;
            }
            if scope_end < live {
                let last_op = (code[base + scope_end - 1] & 0xFF) as u8;
                if !matches!(last_op, OP_JMP | OP_RET | OP_RET_VOID | OP_TRAP) {
                    let ra_live_end = (ra_handoff_pc == 0 || scope_end <= ra_handoff_pc) && !redef_ra_at_end;
                    let al_live_end = al != 0xFF && scope_end > al_pc && !redef_al_at_end;
                    if (ra_live_end && !is_dead_from(code, base, live, &leader_bits, scope_end, ra))
                        || (al_live_end && !is_dead_from(code, base, live, &leader_bits, scope_end, al))
                    {
                        continue;
                    }
                }
            }

            // Allocate dedicated scalar registers for loaded slots and compute exact `pad`.
            let mut needed_regs = 0u32;
            let mut init_cnt = 0usize;
            for s in 0..num_slots {
                if slot_loaded[s] {
                    sreg[s] = (*max_reg_plus1 + needed_regs) as u8;
                    needed_regs += 1;
                    if slot_needs_init[s] {
                        init_cnt += 1;
                    }
                }
            }
            if *max_reg_plus1 + needed_regs > 60 {
                continue;
            }
            let mut expand_cnt = 0usize;
            let mut act_ra = true;
            let mut act_al = false;
            for q in (ap + 1)..scope_end {
                if ra_handoff_pc > 0 && q == ra_handoff_pc {
                    act_ra = false;
                }
                if al != 0xFF && q == al_pc {
                    act_al = true;
                    continue;
                }
                let (qop, qa, qb, _, qimm) = decode_insn(code[base + q]);
                if qop == OP_STP64 && ((act_ra && qa == ra) || (act_al && qa == al)) {
                    let s0 = (qimm as usize) >> 3;
                    if slot_loaded[s0] && slot_loaded[s0 + 1] {
                        expand_cnt += 1;
                    }
                } else if qop == OP_LDP64 && ((act_ra && qb == ra) || (act_al && qb == al)) {
                    expand_cnt += 1;
                }
            }
            let pad = init_cnt + expand_cnt;
            if live + pad > scratch_cap || live + pad > OPT_MAX_FN_INSNS {
                continue;
            }

            // Commit rewrite: shift `[ap..orig_live)` right by `pad`, stream `[ap..scope_end)` in-place,
            // and retarget ALL branches via `old_to_new`.
            *max_reg_plus1 += needed_regs;
            let orig_live = live;
            if pad > 0 {
                let move_cnt = orig_live - ap;
                for k in 0..move_cnt {
                    let src = orig_live - 1 - k;
                    code[base + src + pad] = code[base + src];
                }
                live = orig_live + pad;
            }
            for k in 0..ap {
                old_to_new[k] = k as u16;
            }
            for k in scope_end..orig_live {
                old_to_new[k] = (k + pad) as u16;
            }

            let mut wpos = ap;
            old_to_new[ap] = wpos as u16;
            for s in 0..num_slots {
                if slot_loaded[s] && slot_needs_init[s] {
                    code[base + wpos] = encode_insn(OP_LOAD_IMM, sreg[s], 0, 0, 0);
                    wpos += 1;
                }
            }
            act_ra = true;
            act_al = false;
            for old_pc in (ap + 1)..scope_end {
                old_to_new[old_pc] = wpos as u16;
                if ra_handoff_pc > 0 && old_pc == ra_handoff_pc {
                    act_ra = false;
                }
                if al != 0xFF && old_pc == al_pc {
                    act_al = true;
                    continue;
                }
                let qw = code[base + old_pc + pad];
                let (qop, qa, qb, qc, qimm) = decode_insn(qw);
                if qop == OP_MOV && act_ra && act_al && qa == ra && qb == al {
                    continue;
                }
                if qop == OP_STORE64 && ((act_ra && qa == ra) || (act_al && qa == al)) {
                    let s = (qimm as usize) >> 3;
                    if slot_loaded[s] {
                        code[base + wpos] = encode_insn(OP_MOV, sreg[s], qb, 0, 0);
                        wpos += 1;
                    }
                    continue;
                }
                if qop == OP_STP64 && ((act_ra && qa == ra) || (act_al && qa == al)) {
                    let s0 = (qimm as usize) >> 3;
                    if slot_loaded[s0] {
                        code[base + wpos] = encode_insn(OP_MOV, sreg[s0], qb, 0, 0);
                        wpos += 1;
                    }
                    if slot_loaded[s0 + 1] {
                        code[base + wpos] = encode_insn(OP_MOV, sreg[s0 + 1], qc, 0, 0);
                        wpos += 1;
                    }
                    continue;
                }
                if qop == OP_LOAD64 && ((act_ra && qb == ra) || (act_al && qb == al)) {
                    let s = (qimm as usize) >> 3;
                    code[base + wpos] = encode_insn(OP_MOV, qa, sreg[s], 0, 0);
                    wpos += 1;
                    continue;
                }
                if qop == OP_LDP64 && ((act_ra && qb == ra) || (act_al && qb == al)) {
                    let s0 = (qimm as usize) >> 3;
                    code[base + wpos] = encode_insn(OP_MOV, qa, sreg[s0], 0, 0);
                    wpos += 1;
                    code[base + wpos] = encode_insn(OP_MOV, qc, sreg[s0 + 1], 0, 0);
                    wpos += 1;
                    continue;
                }
                if is_branch_op(qop) {
                    let abs_old_t = (old_pc as i32) + qimm;
                    code[base + wpos] = encode_insn(qop, qa, qb, qc, abs_old_t);
                    wpos += 1;
                } else {
                    code[base + wpos] = qw;
                    wpos += 1;
                }
            }
            for k in wpos..(scope_end + pad) {
                code[base + k] = encode_insn(OP_NOP, 0, 0, 0, 0);
            }

            // Retarget ALL branches in `[0..live)` using `old_to_new`.
            for np in 0..live {
                let nw = code[base + np];
                let (nop, na, nb, nc, nimm) = decode_insn(nw);
                if !is_branch_op(nop) {
                    continue;
                }
                let old_t = if np >= ap && np < wpos {
                    nimm
                } else {
                    let old_pc = if np < ap { np } else { np - pad };
                    (old_pc as i32) + nimm
                };
                let new_t = if old_t >= 0 && (old_t as usize) < orig_live {
                    old_to_new[old_t as usize] as i32
                } else {
                    live as i32
                };
                code[base + np] = encode_insn(nop, na, nb, nc, new_t - (np as i32));
            }

            live = compact_nops(code, base, live, old_to_new);
            did_one = true;
            break;
        }
        if !did_one {
            break;
        }
    }
    live
}
