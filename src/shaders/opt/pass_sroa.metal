// Opt v13-C / v15-F: Non-escaping single-block small-`ALLOCA` SROA (<= 64 bytes) with
// `OP_STORE64`/`OP_STP64`/`OP_LOAD64`/`OP_LDP64` support, zero-reg constant/live-reg forwarding,
// and per-slot scalar register promotion for clobbered slots (1:1 mirror of `pass_sroa.rs`).

inline void opt_sroa_update_defs(
    device const ulong* code,
    uint                base,
    uint                q_idx,
    uint                end_idx,
    ulong               qw,
    thread uchar*       def_kind,
    thread int*         def_imm,
    thread ushort*      reg_ver,
    ushort              ver_stamp
) {
    uint qop = opt_op(qw), qa = opt_a(qw), qc = opt_c(qw);
    int qimm = opt_imm(qw);
    if (qop == OP_LOAD_IMM && qa < 64u) {
        bool has_hi = (q_idx + 1u < end_idx)
            && (opt_op(code[base + q_idx + 1u]) == OP_LOAD_HI32)
            && (opt_a(code[base + q_idx + 1u]) == qa);
        def_kind[qa] = has_hi ? 0 : 1;
        def_imm[qa] = qimm;
        reg_ver[qa] = ver_stamp;
        return;
    }
    if (qop == OP_RODATA_ADDR && qa < 64u) {
        def_kind[qa] = 2;
        def_imm[qa] = qimm;
        reg_ver[qa] = ver_stamp;
        return;
    }
    uint d = opt_insn_def(qw);
    if (d < 64u) { def_kind[d] = 0; reg_ver[d] = ver_stamp; }
    if (qop == OP_LOAD_HI32 && qa < 64u) {
        def_kind[qa] = 0; reg_ver[qa] = ver_stamp;
    } else if (qop == OP_LDP64) {
        if (qa < 64u) { def_kind[qa] = 0; reg_ver[qa] = ver_stamp; }
        if (qc < 64u) { def_kind[qc] = 0; reg_ver[qc] = ver_stamp; }
    }
}

inline ulong opt_sroa_store_ins(
    uint                dst_sreg,
    uint                src_r,
    thread const uchar* def_kind,
    thread const int*   def_imm
) {
    if (def_kind[src_r] == 1) return encode_insn(OP_LOAD_IMM, dst_sreg, 0u, 0u, def_imm[src_r]);
    if (def_kind[src_r] == 2) return encode_insn(OP_RODATA_ADDR, dst_sreg, 0u, 0u, def_imm[src_r]);
    return encode_insn(OP_MOV, dst_sreg, src_r, 0u, 0);
}

inline bool opt_sroa_load_ins(
    uint                dst_r,
    uint                slot,
    thread const bool*  slot_needs_reg,
    thread const uchar* sreg,
    thread const uchar* slot_kind,
    thread const int*   slot_imm,
    thread const uchar* slot_reg,
    thread ulong&       out_w,
    thread uint&        out_src
) {
    out_src = 255u;
    if (slot_needs_reg[slot]) {
        uint sr = uint(sreg[slot]);
        out_w = encode_insn(OP_MOV, dst_r, sr, 0u, 0);
        out_src = sr;
        return true;
    }
    if (slot_kind[slot] == 1) {
        out_w = encode_insn(OP_LOAD_IMM, dst_r, 0u, 0u, slot_imm[slot]);
        return true;
    }
    if (slot_kind[slot] == 2) {
        out_w = encode_insn(OP_RODATA_ADDR, dst_r, 0u, 0u, slot_imm[slot]);
        return true;
    }
    uint sr = uint(slot_reg[slot]);
    if (dst_r == sr) return false;
    out_w = encode_insn(OP_MOV, dst_r, sr, 0u, 0);
    out_src = sr;
    return true;
}

__attribute__((noinline))
static uint opt_sroa_local_alloca(
    device ulong*  code,
    uint           base,
    uint           live,
    uint           param_count,
    uint           scratch_cap,
    thread uint&   max_reg_plus1,
    thread ushort* old_to_new
) {
    if (live < 3u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];
    uchar def_kind[64];
    int def_imm[64];
    ushort reg_ver[64];
    uchar slot_kind[8];
    int slot_imm[8];
    uchar slot_reg[8];
    ushort slot_ver[8];
    bool slot_written[8];
    bool slot_rbw[8];
    bool slot_needs_reg[8];
    uchar sreg[8];

    for (uint round = 0u; round < 16u; round++) {
        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
        bool did_one = false;

        for (uint ap = 0u; ap < live; ap++) {
            ulong aw = code[base + ap];
            uint op = opt_op(aw), ra = opt_a(aw);
            int sz = opt_imm(aw);
            if (op != OP_ALLOCA || sz <= 0 || sz > 64 || ra < param_count || ra >= 64u) continue;
            uint num_slots = (uint(sz) + 7u) >> 3;
            uint blk_end = live;
            bool redefined = false;
            bool ok = true;

            for (uint q = ap + 1u; q < live; q++) {
                if (opt_is_bit(tgt_bits, q)) { blk_end = q; break; }
                ulong qw = code[base + q];
                uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
                int qimm = opt_imm(qw);
                if (opt_sr_is_branch(qop) || qop == OP_RET || qop == OP_RET_VOID || qop == OP_TRAP) {
                    if (opt_insn_reads(qw, ra)) ok = false;
                    blk_end = q;
                    break;
                }
                if (qop == OP_STORE64 && qa == ra) {
                    if (qb == ra || qb >= 64u || qimm < 0 || qimm > 56 || qimm + 8 > sz || (qimm & 7) != 0) {
                        ok = false; break;
                    }
                } else if (qop == OP_STP64 && qa == ra) {
                    if (qb == ra || qc == ra || qb >= 64u || qc >= 64u || qimm < 0 || qimm > 48 || qimm + 16 > sz || (qimm & 7) != 0) {
                        ok = false; break;
                    }
                } else if (qop == OP_LOAD64 && qb == ra) {
                    if (qimm < 0 || qimm > 56 || qimm + 8 > sz || (qimm & 7) != 0) { ok = false; break; }
                    if (qa == ra) { redefined = true; blk_end = q + 1u; break; }
                } else if (qop == OP_LDP64 && qb == ra) {
                    if (qa == qc || qimm < 0 || qimm > 48 || qimm + 16 > sz || (qimm & 7) != 0) { ok = false; break; }
                    if (qa == ra || qc == ra) { redefined = true; blk_end = q + 1u; break; }
                } else if (opt_insn_reads(qw, ra)) {
                    ok = false; break;
                } else if (opt_sr_modifies_reg(qw, ra)) {
                    redefined = true; blk_end = q; break;
                }
            }
            if (!ok) continue;
            if (!redefined && blk_end < live && !opt_is_dead_from(code, base, live, leader_bits, blk_end, ra)) continue;

            for (uint r = 0u; r < 64u; r++) { def_kind[r] = 0; reg_ver[r] = 0; }
            for (uint s = 0u; s < 8u; s++) {
                slot_kind[s] = 1; slot_imm[s] = 0;
                slot_written[s] = false; slot_rbw[s] = false; slot_needs_reg[s] = false;
            }
            for (uint q = ap + 1u; q < blk_end; q++) {
                ulong qw = code[base + q];
                uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
                int qimm = opt_imm(qw);
                ushort vs = ushort(q + 1u);
                if (qop == OP_STORE64 && qa == ra) {
                    uint s = uint(qimm) >> 3;
                    slot_written[s] = true;
                    if (def_kind[qb] != 0) {
                        slot_kind[s] = def_kind[qb]; slot_imm[s] = def_imm[qb];
                    } else {
                        slot_kind[s] = 3; slot_reg[s] = uchar(qb); slot_ver[s] = reg_ver[qb];
                    }
                } else if (qop == OP_STP64 && qa == ra) {
                    uint s0 = uint(qimm) >> 3;
                    slot_written[s0] = true; slot_written[s0 + 1u] = true;
                    if (def_kind[qb] != 0) {
                        slot_kind[s0] = def_kind[qb]; slot_imm[s0] = def_imm[qb];
                    } else {
                        slot_kind[s0] = 3; slot_reg[s0] = uchar(qb); slot_ver[s0] = reg_ver[qb];
                    }
                    if (def_kind[qc] != 0) {
                        slot_kind[s0 + 1u] = def_kind[qc]; slot_imm[s0 + 1u] = def_imm[qc];
                    } else {
                        slot_kind[s0 + 1u] = 3; slot_reg[s0 + 1u] = uchar(qc); slot_ver[s0 + 1u] = reg_ver[qc];
                    }
                } else if (qop == OP_LOAD64 && qb == ra) {
                    uint s = uint(qimm) >> 3;
                    if (!slot_written[s]) slot_rbw[s] = true;
                    if (slot_kind[s] == 3 && reg_ver[uint(slot_reg[s])] != slot_ver[s]) slot_needs_reg[s] = true;
                    if (qa < 64u) { def_kind[qa] = 0; reg_ver[qa] = vs; }
                } else if (qop == OP_LDP64 && qb == ra) {
                    uint s0 = uint(qimm) >> 3;
                    uint s1 = s0 + 1u;
                    if (!slot_written[s0]) slot_rbw[s0] = true;
                    if (!slot_written[s1]) slot_rbw[s1] = true;
                    if (slot_kind[s0] == 3 && reg_ver[uint(slot_reg[s0])] != slot_ver[s0]) slot_needs_reg[s0] = true;
                    if (slot_kind[s1] == 3 && reg_ver[uint(slot_reg[s1])] != slot_ver[s1]) slot_needs_reg[s1] = true;
                    if (!slot_needs_reg[s0] && !slot_needs_reg[s1] &&
                        slot_kind[s0] == 3 && slot_kind[s1] == 3 &&
                        uint(slot_reg[s0]) == qc && uint(slot_reg[s1]) == qa) {
                        slot_needs_reg[s0] = true;
                    }
                    if (qa < 64u) { def_kind[qa] = 0; reg_ver[qa] = vs; }
                    if (qc < 64u) { def_kind[qc] = 0; reg_ver[qc] = vs; }
                } else {
                    opt_sroa_update_defs(code, base, q, blk_end, qw, def_kind, def_imm, reg_ver, vs);
                }
            }

            uint needed_regs = 0u;
            uint init_cnt = 0u;
            for (uint s = 0u; s < num_slots; s++) {
                if (slot_needs_reg[s]) {
                    sreg[s] = uchar(max_reg_plus1 + needed_regs);
                    needed_regs++;
                    if (slot_rbw[s]) init_cnt++;
                }
            }
            if (max_reg_plus1 + needed_regs > 60u) continue;
            uint expand_cnt = 0u;
            for (uint q = ap + 1u; q < blk_end; q++) {
                ulong qw = code[base + q];
                uint qop = opt_op(qw);
                if (qop == OP_STP64 && opt_a(qw) == ra) {
                    uint s0 = uint(opt_imm(qw)) >> 3;
                    if (slot_needs_reg[s0] && slot_needs_reg[s0 + 1u]) expand_cnt++;
                } else if (qop == OP_LDP64 && opt_b(qw) == ra) {
                    expand_cnt++;
                }
            }
            uint pad = init_cnt + expand_cnt;
            if (live + pad > scratch_cap || live + pad > OPT_MAX_FN_INSNS) continue;

            max_reg_plus1 += needed_regs;
            if (pad > 0u) {
                uint move_cnt = live - (ap + 1u);
                for (uint k = 0u; k < move_cnt; k++) {
                    uint src = live - 1u - k;
                    code[base + src + pad] = code[base + src];
                }
                live += pad;
                for (uint np = 0u; np < live; np++) {
                    if (np >= ap && np < blk_end + pad) continue;
                    ulong nw = code[base + np];
                    uint nop = opt_op(nw);
                    if (opt_sr_is_branch(nop)) {
                        uint old_pc = (np < blk_end) ? np : (np - pad);
                        int old_t = int(old_pc) + opt_imm(nw);
                        int new_t = (old_t >= int(blk_end)) ? (old_t + int(pad)) : old_t;
                        code[base + np] = encode_insn(nop, opt_a(nw), opt_b(nw), opt_c(nw), new_t - int(np));
                    }
                }
            }

            for (uint r = 0u; r < 64u; r++) { def_kind[r] = 0; reg_ver[r] = 0; }
            for (uint s = 0u; s < 8u; s++) { slot_kind[s] = 1; slot_imm[s] = 0; }
            uint wpos = ap;
            for (uint s = 0u; s < num_slots; s++) {
                if (slot_needs_reg[s] && slot_rbw[s]) {
                    code[base + wpos++] = encode_insn(OP_LOAD_IMM, uint(sreg[s]), 0u, 0u, 0);
                }
            }
            for (uint q = ap + 1u; q < blk_end; q++) {
                uint rpos = q + pad;
                ulong qw = code[base + rpos];
                uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
                int qimm = opt_imm(qw);
                ushort vs = ushort(q + 1u);
                if (qop == OP_STORE64 && qa == ra) {
                    uint s = uint(qimm) >> 3;
                    if (slot_needs_reg[s]) {
                        code[base + wpos++] = opt_sroa_store_ins(uint(sreg[s]), qb, def_kind, def_imm);
                    } else if (def_kind[qb] != 0) {
                        slot_kind[s] = def_kind[qb]; slot_imm[s] = def_imm[qb];
                    } else {
                        slot_kind[s] = 3; slot_reg[s] = uchar(qb); slot_ver[s] = reg_ver[qb];
                    }
                } else if (qop == OP_STP64 && qa == ra) {
                    uint s0 = uint(qimm) >> 3;
                    if (slot_needs_reg[s0]) {
                        code[base + wpos++] = opt_sroa_store_ins(uint(sreg[s0]), qb, def_kind, def_imm);
                    } else if (def_kind[qb] != 0) {
                        slot_kind[s0] = def_kind[qb]; slot_imm[s0] = def_imm[qb];
                    } else {
                        slot_kind[s0] = 3; slot_reg[s0] = uchar(qb); slot_ver[s0] = reg_ver[qb];
                    }
                    if (slot_needs_reg[s0 + 1u]) {
                        code[base + wpos++] = opt_sroa_store_ins(uint(sreg[s0 + 1u]), qc, def_kind, def_imm);
                    } else if (def_kind[qc] != 0) {
                        slot_kind[s0 + 1u] = def_kind[qc]; slot_imm[s0 + 1u] = def_imm[qc];
                    } else {
                        slot_kind[s0 + 1u] = 3; slot_reg[s0 + 1u] = uchar(qc); slot_ver[s0 + 1u] = reg_ver[qc];
                    }
                } else if (qop == OP_LOAD64 && qb == ra) {
                    uint s = uint(qimm) >> 3;
                    ulong iw = 0UL; uint src_r = 255u;
                    if (opt_sroa_load_ins(qa, s, slot_needs_reg, sreg, slot_kind, slot_imm, slot_reg, iw, src_r)) {
                        code[base + wpos++] = iw;
                    }
                    if (qa < 64u) { def_kind[qa] = 0; reg_ver[qa] = vs; }
                } else if (qop == OP_LDP64 && qb == ra) {
                    uint s0 = uint(qimm) >> 3;
                    ulong iw0 = 0UL, iw1 = 0UL; uint src0 = 255u, src1 = 255u;
                    bool em0 = opt_sroa_load_ins(qa, s0, slot_needs_reg, sreg, slot_kind, slot_imm, slot_reg, iw0, src0);
                    bool em1 = opt_sroa_load_ins(qc, s0 + 1u, slot_needs_reg, sreg, slot_kind, slot_imm, slot_reg, iw1, src1);
                    if (em1 && src1 == qa) {
                        code[base + wpos++] = iw1;
                        if (em0) code[base + wpos++] = iw0;
                    } else {
                        if (em0) code[base + wpos++] = iw0;
                        if (em1) code[base + wpos++] = iw1;
                    }
                    if (qa < 64u) { def_kind[qa] = 0; reg_ver[qa] = vs; }
                    if (qc < 64u) { def_kind[qc] = 0; reg_ver[qc] = vs; }
                } else {
                    opt_sroa_update_defs(code, base, rpos, blk_end + pad, qw, def_kind, def_imm, reg_ver, vs);
                    code[base + wpos++] = qw;
                }
            }
            for (uint k = wpos; k < blk_end + pad; k++) {
                code[base + k] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            }

            live = opt_compact_nops(code, base, live, old_to_new);
            opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
            bool cleaned = false;
            uint clean_end = (live < wpos) ? live : wpos;
            for (uint q = ap; q < clean_end; q++) {
                ulong qw = code[base + q];
                uint qop = opt_op(qw), qa = opt_a(qw);
                if (qop == OP_RODATA_ADDR || qop == OP_LOAD_IMM) {
                    bool has_hi = (qop == OP_LOAD_IMM) && (q + 1u < live) && !opt_is_bit(tgt_bits, q + 1u)
                        && (opt_op(code[base + q + 1u]) == OP_LOAD_HI32)
                        && (opt_a(code[base + q + 1u]) == qa);
                    if (!has_hi && q + 1u < live && opt_is_dead_from(code, base, live, leader_bits, q + 1u, qa)) {
                        code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        cleaned = true;
                    }
                }
            }
            if (cleaned) live = opt_compact_nops(code, base, live, old_to_new);
            did_one = true;
            break;
        }
        if (!did_one) break;
    }
    return opt_sroa_multiblock_alloca(code, base, live, param_count, scratch_cap, max_reg_plus1, old_to_new);
}
