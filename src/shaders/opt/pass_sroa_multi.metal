// Opt v16-A: Multi-block non-escaping small-`ALLOCA` SROA (<= 32 bytes, 1..4 qword slots)
// spanning diamonds, branches, and enclosing loops (1:1 mirror of `pass_sroa_multi.rs`).

__attribute__((noinline))
static uint opt_sroa_multiblock_alloca(
    device ulong*  code,
    uint           base,
    uint           live,
    uint           param_count,
    uint           scratch_cap,
    thread uint&   max_reg_plus1,
    thread ushort* old_to_new
) {
    if (live < 4u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];
    bool slot_loaded[4];
    bool slot_written_eb[4];
    bool slot_needs_init[4];
    uchar sreg[4];

    for (uint round = 0u; round < 8u; round++) {
        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
        bool did_one = false;

        for (uint ap = 0u; ap < live; ap++) {
            ulong aw = code[base + ap];
            uint op = opt_op(aw), ra = opt_a(aw);
            int sz = opt_imm(aw);
            if (op != OP_ALLOCA || sz <= 0 || sz > 32 || (sz & 7) != 0 || ra < param_count || ra >= 64u) continue;
            uint num_slots = uint(sz) >> 3;
            if (max_reg_plus1 + num_slots > 60u) continue;

            uint eb_end = live;
            for (uint q = ap + 1u; q < live; q++) {
                if (opt_is_bit(tgt_bits, q)) { eb_end = q; break; }
                uint qop = opt_op(code[base + q]);
                if (opt_sr_is_branch(qop) || qop == OP_RET || qop == OP_RET_VOID || qop == OP_TRAP) {
                    eb_end = q; break;
                }
            }

            uint al = 0xFFu;
            uint al_pc = 0u;
            uint ra_handoff_pc = 0u;
            for (uint q = ap + 1u; q < eb_end; q++) {
                ulong qw = code[base + q];
                uint qa = opt_a(qw);
                if (opt_op(qw) == OP_MOV && opt_b(qw) == ra && qa != ra && qa >= param_count && qa < 64u) {
                    al = qa; al_pc = q; break;
                }
            }
            if (al != 0xFFu) {
                bool ra_used = false;
                for (uint q = al_pc + 1u; q < eb_end; q++) {
                    ulong qw = code[base + q];
                    if (opt_insn_reads(qw, ra)) { ra_used = true; break; }
                    if (opt_sr_modifies_reg(qw, ra)) { ra_handoff_pc = q; break; }
                }
                if (ra_used) ra_handoff_pc = 0u;
            }

            bool ok = true;
            bool active_ra = true;
            bool active_al = false;
            uint last_use = ap;
            uint hard_end = live;
            bool redef_ra_at_end = false;
            bool redef_al_at_end = false;
            for (uint s = 0u; s < 4u; s++) {
                slot_loaded[s] = false; slot_written_eb[s] = false; slot_needs_init[s] = false;
            }

            for (uint q = ap + 1u; q < live; q++) {
                if (ra_handoff_pc > 0u && q == ra_handoff_pc) active_ra = false;
                if (al != 0xFFu && q == al_pc) { active_al = true; last_use = q; continue; }
                ulong qw = code[base + q];
                uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
                int qimm = opt_imm(qw);
                bool qa_p = (active_ra && qa == ra) || (active_al && qa == al);
                bool qb_p = (active_ra && qb == ra) || (active_al && qb == al);
                bool qc_p = (active_ra && qc == ra) || (active_al && qc == al);

                if (qop == OP_MOV && active_ra && active_al && qa == ra && qb == al) {
                    last_use = q; continue;
                }
                if (qop == OP_STORE64 && qa_p) {
                    if (qb_p || qimm < 0 || qimm + 8 > sz || (qimm & 7) != 0) { ok = false; break; }
                    uint s = uint(qimm) >> 3;
                    if (q < eb_end) slot_written_eb[s] = true;
                    last_use = q; continue;
                }
                if (qop == OP_STP64 && qa_p) {
                    if (qb_p || qc_p || qimm < 0 || qimm + 16 > sz || (qimm & 7) != 0) { ok = false; break; }
                    uint s0 = uint(qimm) >> 3;
                    if (q < eb_end) { slot_written_eb[s0] = true; slot_written_eb[s0 + 1u] = true; }
                    last_use = q; continue;
                }
                if (qop == OP_LOAD64 && qb_p) {
                    if (qimm < 0 || qimm + 8 > sz || (qimm & 7) != 0) { ok = false; break; }
                    uint s = uint(qimm) >> 3;
                    slot_loaded[s] = true;
                    if (!slot_written_eb[s]) slot_needs_init[s] = true;
                    last_use = q;
                    if (qa_p) {
                        hard_end = q + 1u;
                        redef_ra_at_end = active_ra && (qa == ra);
                        redef_al_at_end = active_al && (qa == al);
                        break;
                    }
                    continue;
                }
                if (qop == OP_LDP64 && qb_p) {
                    if (qa == qc || qimm < 0 || qimm + 16 > sz || (qimm & 7) != 0) { ok = false; break; }
                    uint s0 = uint(qimm) >> 3;
                    slot_loaded[s0] = true; slot_loaded[s0 + 1u] = true;
                    if (!slot_written_eb[s0]) slot_needs_init[s0] = true;
                    if (!slot_written_eb[s0 + 1u]) slot_needs_init[s0 + 1u] = true;
                    last_use = q;
                    if (qa_p || qc_p) {
                        hard_end = q + 1u;
                        redef_ra_at_end = active_ra && (qa == ra || qc == ra);
                        redef_al_at_end = active_al && (qa == al || qc == al);
                        break;
                    }
                    continue;
                }
                if ((active_ra && opt_insn_reads(qw, ra)) || (active_al && opt_insn_reads(qw, al))) {
                    ok = false; break;
                }
                if ((active_ra && opt_sr_modifies_reg(qw, ra)) || (active_al && opt_sr_modifies_reg(qw, al))) {
                    hard_end = q; break;
                }
            }
            if (!ok || last_use <= ap) continue;
            uint scope_end = (hard_end < live) ? hard_end : (last_use + 1u);
            while (scope_end < hard_end) {
                bool grew = false;
                for (uint j = scope_end; j < hard_end; j++) {
                    ulong jw = code[base + j];
                    if (opt_sr_is_branch(opt_op(jw))) {
                        int t = int(j) + opt_imm(jw);
                        if (t > int(ap) && t < int(scope_end)) {
                            scope_end = j + 1u;
                            grew = true;
                            break;
                        }
                    }
                }
                if (!grew) break;
            }
            if (scope_end <= eb_end) continue;

            uint dom_limit = (ra_handoff_pc > 0u) ? ra_handoff_pc : al_pc;
            for (uint j = 0u; j < live; j++) {
                ulong jw = code[base + j];
                if (!opt_sr_is_branch(opt_op(jw))) continue;
                int t = int(j) + opt_imm(jw);
                if (j < ap || j >= scope_end) {
                    if (t > int(ap) && t < int(scope_end)) { ok = false; break; }
                } else {
                    if (dom_limit > 0u && t > int(ap) && t <= int(dom_limit)) { ok = false; break; }
                    if (t < int(ap) || t >= int(scope_end)) {
                        if (t < 0 || uint(t) >= live) { ok = false; break; }
                        uint tu = uint(t);
                        bool ra_live_j = (ra_handoff_pc == 0u) || (j < ra_handoff_pc);
                        bool al_live_j = (al != 0xFFu) && (j > al_pc);
                        if ((ra_live_j && !opt_is_dead_from(code, base, live, leader_bits, tu, ra)) ||
                            (al_live_j && !opt_is_dead_from(code, base, live, leader_bits, tu, al))) {
                            ok = false; break;
                        }
                    }
                }
            }
            if (!ok) continue;
            if (scope_end < live) {
                uint last_op = opt_op(code[base + scope_end - 1u]);
                if (last_op != OP_JMP && last_op != OP_RET && last_op != OP_RET_VOID && last_op != OP_TRAP) {
                    bool ra_live_end = ((ra_handoff_pc == 0u) || (scope_end <= ra_handoff_pc)) && !redef_ra_at_end;
                    bool al_live_end = (al != 0xFFu) && (scope_end > al_pc) && !redef_al_at_end;
                    if ((ra_live_end && !opt_is_dead_from(code, base, live, leader_bits, scope_end, ra)) ||
                        (al_live_end && !opt_is_dead_from(code, base, live, leader_bits, scope_end, al))) {
                        continue;
                    }
                }
            }

            uint needed_regs = 0u;
            uint init_cnt = 0u;
            for (uint s = 0u; s < num_slots; s++) {
                if (slot_loaded[s]) {
                    sreg[s] = uchar(max_reg_plus1 + needed_regs);
                    needed_regs++;
                    if (slot_needs_init[s]) init_cnt++;
                }
            }
            if (max_reg_plus1 + needed_regs > 60u) continue;
            uint expand_cnt = 0u;
            bool act_ra = true;
            bool act_al = false;
            for (uint q = ap + 1u; q < scope_end; q++) {
                if (ra_handoff_pc > 0u && q == ra_handoff_pc) act_ra = false;
                if (al != 0xFFu && q == al_pc) { act_al = true; continue; }
                ulong qw = code[base + q];
                uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw);
                if (qop == OP_STP64 && ((act_ra && qa == ra) || (act_al && qa == al))) {
                    uint s0 = uint(opt_imm(qw)) >> 3;
                    if (slot_loaded[s0] && slot_loaded[s0 + 1u]) expand_cnt++;
                } else if (qop == OP_LDP64 && ((act_ra && qb == ra) || (act_al && qb == al))) {
                    expand_cnt++;
                }
            }
            uint pad = init_cnt + expand_cnt;
            if (live + pad > scratch_cap || live + pad > OPT_MAX_FN_INSNS) continue;

            max_reg_plus1 += needed_regs;
            uint orig_live = live;
            if (pad > 0u) {
                uint move_cnt = orig_live - ap;
                for (uint k = 0u; k < move_cnt; k++) {
                    uint src = orig_live - 1u - k;
                    code[base + src + pad] = code[base + src];
                }
                live = orig_live + pad;
            }
            for (uint k = 0u; k < ap; k++) old_to_new[k] = ushort(k);
            for (uint k = scope_end; k < orig_live; k++) old_to_new[k] = ushort(k + pad);

            uint wpos = ap;
            old_to_new[ap] = ushort(wpos);
            for (uint s = 0u; s < num_slots; s++) {
                if (slot_loaded[s] && slot_needs_init[s]) {
                    code[base + wpos++] = encode_insn(OP_LOAD_IMM, uint(sreg[s]), 0u, 0u, 0);
                }
            }
            act_ra = true;
            act_al = false;
            for (uint old_pc = ap + 1u; old_pc < scope_end; old_pc++) {
                old_to_new[old_pc] = ushort(wpos);
                if (ra_handoff_pc > 0u && old_pc == ra_handoff_pc) act_ra = false;
                if (al != 0xFFu && old_pc == al_pc) { act_al = true; continue; }
                ulong qw = code[base + old_pc + pad];
                uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
                int qimm = opt_imm(qw);
                if (qop == OP_MOV && act_ra && act_al && qa == ra && qb == al) continue;
                if (qop == OP_STORE64 && ((act_ra && qa == ra) || (act_al && qa == al))) {
                    uint s = uint(qimm) >> 3;
                    if (slot_loaded[s]) code[base + wpos++] = encode_insn(OP_MOV, uint(sreg[s]), qb, 0u, 0);
                    continue;
                }
                if (qop == OP_STP64 && ((act_ra && qa == ra) || (act_al && qa == al))) {
                    uint s0 = uint(qimm) >> 3;
                    if (slot_loaded[s0]) code[base + wpos++] = encode_insn(OP_MOV, uint(sreg[s0]), qb, 0u, 0);
                    if (slot_loaded[s0 + 1u]) code[base + wpos++] = encode_insn(OP_MOV, uint(sreg[s0 + 1u]), qc, 0u, 0);
                    continue;
                }
                if (qop == OP_LOAD64 && ((act_ra && qb == ra) || (act_al && qb == al))) {
                    uint s = uint(qimm) >> 3;
                    code[base + wpos++] = encode_insn(OP_MOV, qa, uint(sreg[s]), 0u, 0);
                    continue;
                }
                if (qop == OP_LDP64 && ((act_ra && qb == ra) || (act_al && qb == al))) {
                    uint s0 = uint(qimm) >> 3;
                    code[base + wpos++] = encode_insn(OP_MOV, qa, uint(sreg[s0]), 0u, 0);
                    code[base + wpos++] = encode_insn(OP_MOV, qc, uint(sreg[s0 + 1u]), 0u, 0);
                    continue;
                }
                if (opt_sr_is_branch(qop)) {
                    int abs_old_t = int(old_pc) + qimm;
                    code[base + wpos++] = encode_insn(qop, qa, qb, qc, abs_old_t);
                } else {
                    code[base + wpos++] = qw;
                }
            }
            for (uint k = wpos; k < scope_end + pad; k++) {
                code[base + k] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            }

            for (uint np = 0u; np < live; np++) {
                ulong nw = code[base + np];
                uint nop = opt_op(nw);
                if (!opt_sr_is_branch(nop)) continue;
                int nimm = opt_imm(nw);
                int old_t = (np >= ap && np < wpos)
                    ? nimm
                    : (int((np < ap) ? np : (np - pad)) + nimm);
                int new_t = (old_t >= 0 && uint(old_t) < orig_live) ? int(old_to_new[uint(old_t)]) : int(live);
                code[base + np] = encode_insn(nop, opt_a(nw), opt_b(nw), opt_c(nw), new_t - int(np));
            }

            live = opt_compact_nops(code, base, live, old_to_new);
            did_one = true;
            break;
        }
        if (!did_one) break;
    }
    return live;
}
