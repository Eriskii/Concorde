// Opt v11-B: Induction-variable range-offset BCE (`iv + delta <u N`), monotonic sub-IV BCE
// (`i <= j < hi <u len` for Lomuto partition/retain/dedup), and indexed-offset base-pointer
// strength reduction (`ADD_SHL ptr = base + iv << 3` + 1-word `LDUR` `[ptr + delta*8]`).

inline bool opt_sr_modifies_reg(ulong w, uint r) {
    uint op = opt_op(w);
    return opt_insn_def(w) == r || (op == OP_LOAD_HI32 && opt_a(w) == r) || (op == OP_LDP64 && (opt_a(w) == r || opt_c(w) == r));
}

inline bool opt_sr_is_branch(uint op) {
    return op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ;
}

inline void opt_sr_build_bits(
    device ulong* code,
    uint          base,
    uint          live,
    thread uint*  tgt_bits,
    thread uint*  leader_bits
) {
    for (uint i = 0u; i < 64u; i++) {
        tgt_bits[i] = 0u;
        leader_bits[i] = 0u;
    }
    opt_set_bit(leader_bits, 0u);
    for (uint pc = 0u; pc < live; pc++) {
        ulong w = code[base + pc];
        uint op = opt_op(w);
        if (opt_sr_is_branch(op)) {
            int t = int(pc) + opt_imm(w);
            if (t >= 0 && uint(t) < live) {
                opt_set_bit(tgt_bits, uint(t));
                opt_set_bit(leader_bits, uint(t));
            }
            if (pc + 1u < live) opt_set_bit(leader_bits, pc + 1u);
        }
    }
}

inline long opt_sr_straight_load_imm_nonneg(
    device ulong*      code,
    uint               base,
    thread const uint* tgt_bits,
    uint               pos,
    uint               iv,
    bool               allow_pos_tgt
) {
    if (pos == 0u || (!allow_pos_tgt && opt_is_bit(tgt_bits, pos))) return -1L;
    for (uint k = 0u; k < pos; k++) {
        uint p = (pos - 1u) - k;
        ulong w = code[base + p];
        uint op = opt_op(w);
        if (opt_sr_is_branch(op) || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) break;
        if (op == OP_LOAD_IMM && opt_a(w) == iv) {
            bool has_hi = (p + 1u < pos)
                && (opt_op(code[base + p + 1u]) == OP_LOAD_HI32)
                && (opt_a(code[base + p + 1u]) == iv);
            int imm = opt_imm(w);
            if (!has_hi && imm >= 0) return long(imm);
            break;
        }
        if (opt_sr_modifies_reg(w, iv) || opt_is_bit(tgt_bits, p)) break;
    }
    return -1L;
}

inline long opt_sr_iv_lower_bound(
    device ulong*      code,
    uint               base,
    uint               live,
    thread const uint* tgt_bits,
    uint               hdr,
    uint               iv
) {
    if (hdr >= 3u) {
        uint pback = hdr - 1u;
        ulong pw = code[base + pback];
        uint pop = opt_op(pw), pa = opt_a(pw), pb = opt_b(pw), pc = opt_c(pw);
        int pimm = opt_imm(pw);
        uint pcc = pc & 7u;
        if (pop == OP_CMP_JZ && pa == iv && (pc & CMP_FLAG_FLOAT) == 0u && (pc & CMP_FLAG_JNZ) != 0u
            && (pc & CMP_FLAG_IMM8) != 0u && (pcc == CMP_COND_LT || pcc == CMP_COND_LE)) {
            int pbody_i = int(pback) + pimm;
            if (pbody_i >= 1 && uint(pbody_i) < pback) {
                uint pbody = uint(pbody_i);
                uint phdr = pbody - 1u;
                ulong hw = code[base + phdr];
                ulong iw = code[base + pback - 1u];
                if (opt_op(hw) == OP_CMP_JZ && opt_a(hw) == iv && opt_b(hw) == pb
                    && opt_c(hw) == (pc ^ CMP_FLAG_JNZ) && int(phdr) + opt_imm(hw) == int(hdr)
                    && opt_op(iw) == OP_ADD_IMM && opt_a(iw) == iv && opt_b(iw) == iv && opt_imm(iw) == 1) {
                    bool only_phdr = true;
                    for (uint j = 0u; j < live; j++) {
                        if (j == phdr) continue;
                        ulong jw = code[base + j];
                        if (opt_sr_is_branch(opt_op(jw)) && int(j) + opt_imm(jw) == int(hdr)) {
                            only_phdr = false;
                            break;
                        }
                    }
                    if (only_phdr && opt_sr_straight_load_imm_nonneg(code, base, tgt_bits, phdr, iv, false) >= 0L) {
                        long p_hi = ((pc & CMP_FLAG_IMM_SH12) != 0u) ? (long(pb) << 12) : long(pb);
                        return (pcc == CMP_COND_LT) ? p_hi : (p_hi + 1L);
                    }
                }
            }
        }
    }
    return opt_sr_straight_load_imm_nonneg(code, base, tgt_bits, hdr, iv, false);
}

inline bool opt_sr_match_loop(
    device ulong* code,
    uint          base,
    uint          live,
    uint          back,
    thread uint&  out_hdr,
    thread uint&  out_body,
    thread uint&  out_iv,
    thread uint&  out_bb,
    thread uint&  out_bc,
    thread bool&  out_inner_back
) {
    if (back < 2u) return false;
    ulong bw = code[base + back];
    uint bop = opt_op(bw), ba = opt_a(bw), bb = opt_b(bw), bc = opt_c(bw);
    int bimm = opt_imm(bw);
    uint cc = bc & 7u;
    if (bop != OP_CMP_JZ || (bc & CMP_FLAG_FLOAT) != 0u || (bc & CMP_FLAG_JNZ) == 0u
        || (cc != CMP_COND_LT && cc != CMP_COND_LE)) {
        return false;
    }
    int body_i = int(back) + bimm;
    if (body_i < 1 || uint(body_i) >= back) return false;
    uint body = uint(body_i);
    uint hdr = body - 1u;
    ulong hw = code[base + hdr];
    if (opt_op(hw) != OP_CMP_JZ || opt_a(hw) != ba || opt_b(hw) != bb
        || opt_c(hw) != (bc ^ CMP_FLAG_JNZ) || int(hdr) + opt_imm(hw) != int(back) + 1) {
        return false;
    }
    ulong iw = code[base + back - 1u];
    if (opt_op(iw) != OP_ADD_IMM || opt_a(iw) != ba || opt_b(iw) != ba || opt_imm(iw) != 1) return false;
    bool has_inner = false;
    for (uint q = body; q < back - 1u; q++) {
        ulong qw = code[base + q];
        if (opt_sr_modifies_reg(qw, ba)) return false;
        if (opt_sr_is_branch(opt_op(qw)) && opt_imm(qw) <= 0) has_inner = true;
    }
    for (uint j = 0u; j < live; j++) {
        if (j >= hdr && j <= back) continue;
        ulong jw = code[base + j];
        if (opt_sr_is_branch(opt_op(jw))) {
            int t = int(j) + opt_imm(jw);
            if (t >= int(body) && t <= int(back)) return false;
        }
    }
    out_hdr = hdr; out_body = body; out_iv = ba; out_bb = bb; out_bc = bc; out_inner_back = has_inner;
    return true;
}

__attribute__((noinline))
static uint opt_loop_bce_and_sr(
    device ulong*  code,
    uint           base,
    uint           live,
    uint           scratch_cap,
    thread uint&   max_reg_plus1,
    thread ushort* old_to_new
) {
    if (live < 5u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];
    opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);

    bool eliminated_bce = false;
    for (uint back = 2u; back < live; back++) {
        uint hdr = 0u, body = 0u, iv = 0u, bb = 0u, bc = 0u;
        bool has_inner_back = false;
        if (!opt_sr_match_loop(code, base, live, back, hdr, body, iv, bb, bc, has_inner_back)) continue;
        uint cc = bc & 7u;
        if ((bc & CMP_FLAG_IMM8) != 0u) {
            long hi_imm = ((bc & CMP_FLAG_IMM_SH12) != 0u) ? (long(bb) << 12) : long(bb);
            long hi_excl = (cc == CMP_COND_LT) ? hi_imm : (hi_imm + 1L);
            long lo = opt_sr_iv_lower_bound(code, base, live, tgt_bits, hdr, iv);
            if (lo >= 0L && hi_excl > lo) {
                for (uint q = body; q < back - 1u; q++) {
                    ulong qw = code[base + q];
                    uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
                    int qimm = opt_imm(qw);
                    if (qop == OP_BOUNDS_CHK && qc != 0u && qa == iv && qimm > 0 && hi_excl <= long(qimm)) {
                        code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        eliminated_bce = true;
                    } else if (qop == OP_ADD_IMM && qb == iv && q + 1u < back - 1u && !opt_is_bit(tgt_bits, q + 1u)) {
                        ulong nw = code[base + q + 1u];
                        if (opt_op(nw) == OP_BOUNDS_CHK && opt_c(nw) != 0u && opt_a(nw) == qa && opt_imm(nw) > 0) {
                            long d = long(qimm);
                            if (lo + d >= 0L && (hi_excl - 1L) + d < long(opt_imm(nw))) {
                                code[base + q + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                                eliminated_bce = true;
                            }
                        }
                    }
                }
            }
        } else if (cc == CMP_COND_LT) {
            uint hi_r = bb;
            bool hi_inv = true;
            for (uint q = body; q < back; q++) {
                if (opt_sr_modifies_reg(code[base + q], hi_r)) { hi_inv = false; break; }
            }
            if (!hi_inv) continue;
            // Opt v14-B: Canonical loop IV BCE (`iv < hi_r`), including outer loops with inner loops.
            if ((bc & CMP_FLAG_UNSIGNED) != 0u || opt_sr_iv_lower_bound(code, base, live, tgt_bits, hdr, iv) >= 0L) {
                for (uint q = body; q < back - 1u; q++) {
                    ulong qw = code[base + q];
                    if (opt_op(qw) == OP_BOUNDS_CHK && opt_c(qw) == 0u && opt_a(qw) == iv && opt_b(qw) == hi_r) {
                        code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        eliminated_bce = true;
                    }
                }
            }
            if (has_inner_back || opt_is_bit(tgt_bits, hdr)) continue;
            uint iv_init_reg = 0xFFu;
            long iv_init_imm = -1L;
            uint len_reg = 0xFFu;
            long len_imm = -1L;
            uint mod_after[8];
            for (uint mi = 0u; mi < 8u; mi++) mod_after[mi] = 0u;
            bool iv_seen = false;
            for (uint k = 0u; k < hdr; k++) {
                uint p = (hdr - 1u) - k;
                ulong w = code[base + p];
                uint op = opt_op(w), a = opt_a(w), b = opt_b(w), c = opt_c(w);
                int imm = opt_imm(w);
                if (opt_sr_is_branch(op) || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) break;
                if (!iv_seen) {
                    if (op == OP_MOV && a == iv && !opt_is_bit(mod_after, b)) { iv_init_reg = b; iv_seen = true; }
                    else if (op == OP_LOAD_IMM && a == iv && imm >= 0) { iv_init_imm = long(imm); iv_seen = true; }
                    else if (opt_sr_modifies_reg(w, iv)) { iv_seen = true; }
                }
                if (op == OP_BOUNDS_CHK && a == hi_r && !opt_is_bit(mod_after, hi_r)) {
                    if (c == 0u && len_reg == 0xFFu && !opt_is_bit(mod_after, b)) len_reg = b;
                    else if (c != 0u && imm > 0 && len_imm < 0L) len_imm = long(imm);
                }
                uint d = opt_insn_def(w);
                if (d < 256u) opt_set_bit(mod_after, d);
                if (op == OP_LOAD_HI32) opt_set_bit(mod_after, a);
                else if (op == OP_LDP64) opt_set_bit(mod_after, c);
                if (opt_is_bit(tgt_bits, p)) break;
            }
            if (len_reg != 0xFFu) {
                for (uint q = body; q < back; q++) {
                    if (opt_sr_modifies_reg(code[base + q], len_reg)) { len_reg = 0xFFu; break; }
                }
            }
            bool init_ok = ((bc & CMP_FLAG_UNSIGNED) != 0u) || (iv_init_imm >= 0L);
            if (!init_ok || (iv_init_reg == 0xFFu && iv_init_imm < 0L)) continue;
            for (uint q = body; q < back - 1u; q++) {
                ulong qw = code[base + q];
                uint qop = opt_op(qw), sub_r = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
                int qimm = opt_imm(qw);
                if (qop != OP_BOUNDS_CHK || sub_r == iv) continue;
                bool bound_ok = (qc == 0u)
                    ? (qb == hi_r || (len_reg != 0xFFu && qb == len_reg))
                    : (len_imm > 0L && long(qimm) >= len_imm);
                if (!bound_ok) continue;
                bool sub_matches = false;
                bool init_r_mod = false;
                for (uint k = 0u; k < hdr; k++) {
                    uint p = (hdr - 1u) - k;
                    ulong w = code[base + p];
                    uint op = opt_op(w), a = opt_a(w), b = opt_b(w);
                    int imm = opt_imm(w);
                    if (opt_sr_is_branch(op) || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) break;
                    if (op == OP_MOV && a == sub_r) {
                        if ((iv_init_reg != 0xFFu && b == iv_init_reg && !init_r_mod) || b == iv) sub_matches = true;
                        break;
                    } else if (op == OP_LOAD_IMM && a == sub_r && iv_init_imm >= 0L && long(imm) == iv_init_imm) {
                        sub_matches = true;
                        break;
                    } else if (opt_sr_modifies_reg(w, sub_r)) {
                        break;
                    }
                    if (iv_init_reg != 0xFFu && opt_sr_modifies_reg(w, iv_init_reg)) init_r_mod = true;
                    if (opt_is_bit(tgt_bits, p)) break;
                }
                if (!sub_matches) continue;
                uint def_cnt = 0u;
                bool defs_ok = true;
                for (uint m = body; m < back - 1u; m++) {
                    ulong mw = code[base + m];
                    if (opt_sr_modifies_reg(mw, sub_r)) {
                        def_cnt++;
                        if (def_cnt > 1u || m <= q || opt_op(mw) != OP_ADD_IMM
                            || opt_a(mw) != sub_r || opt_b(mw) != sub_r || opt_imm(mw) != 1) {
                            defs_ok = false;
                            break;
                        }
                    }
                }
                if (defs_ok) {
                    code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    eliminated_bce = true;
                }
            }
        }
    }
    if (eliminated_bce) {
        live = opt_compact_nops(code, base, live, old_to_new);
    }

    for (uint round = 0u; round < 4u; round++) {
        if (live < 5u || max_reg_plus1 >= 63u) break;
        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
        bool did_sr = false;
        for (uint back = 2u; back < live; back++) {
            uint hdr = 0u, body = 0u, iv = 0u, bb = 0u, bc = 0u;
            bool has_inner_back = false;
            if (!opt_sr_match_loop(code, base, live, back, hdr, body, iv, bb, bc, has_inner_back)) continue;
            if (has_inner_back || max_reg_plus1 >= 63u) continue;
            uint entry_end = back - 1u;
            for (uint q = body; q < back - 1u; q++) {
                if (q > body && opt_is_bit(tgt_bits, q)) { entry_end = q; break; }
                if (opt_sr_is_branch(opt_op(code[base + q]))) { entry_end = q; break; }
            }
            uint cand_base = 0xFFu;
            uint first_p = 0u;
            for (uint p = body; p < entry_end; p++) {
                if (p + 1u >= back - 1u || opt_is_bit(tgt_bits, p + 1u)) continue;
                ulong w0 = code[base + p], w1 = code[base + p + 1u];
                uint op0 = opt_op(w0), tmp = opt_a(w0), b0 = opt_b(w0);
                int delta = opt_imm(w0);
                uint op1 = opt_op(w1), dst1 = opt_a(w1), br = opt_b(w1), idx1 = opt_c(w1);
                if (op0 != OP_ADD_IMM || b0 != iv || delta < -32 || delta > 31
                    || op1 != OP_LOAD_IDX64 || idx1 != tmp || tmp == iv || tmp == br || br == iv) continue;
                if (dst1 != tmp && !opt_is_dead_from(code, base, live, leader_bits, p + 2u, tmp)) continue;
                bool base_inv = true;
                for (uint q = body; q < back; q++) {
                    if (opt_sr_modifies_reg(code[base + q], br)) { base_inv = false; break; }
                }
                if (!base_inv) continue;
                uint cnt = 1u;
                uint q = p + 2u;
                while (q + 1u < back - 1u) {
                    if (!opt_is_bit(tgt_bits, q + 1u)) {
                        ulong qw0 = code[base + q], qw1 = code[base + q + 1u];
                        uint qt = opt_a(qw0);
                        int qd = opt_imm(qw0);
                        if (opt_op(qw0) == OP_ADD_IMM && opt_b(qw0) == iv && qd >= -32 && qd <= 31
                            && opt_op(qw1) == OP_LOAD_IDX64 && opt_b(qw1) == br && opt_c(qw1) == qt
                            && qt != iv && qt != br
                            && (opt_a(qw1) == qt || opt_is_dead_from(code, base, live, leader_bits, q + 2u, qt))) {
                            cnt++;
                            q += 2u;
                            continue;
                        }
                    }
                    q++;
                }
                if (cnt >= 2u) { cand_base = br; first_p = p; break; }
            }
            if (cand_base == 0xFFu) continue;
            uint ptr = max_reg_plus1;
            max_reg_plus1++;
            int d0 = opt_imm(code[base + first_p]);
            uint dst0 = opt_a(code[base + first_p + 1u]);
            code[base + first_p] = encode_insn(OP_ADD_SHL, ptr, cand_base, iv, 3);
            code[base + first_p + 1u] = encode_insn(OP_LOAD64, dst0, ptr, 0u, d0 * 8);
            uint q = first_p + 2u;
            while (q < back - 1u) {
                if (q + 1u < back - 1u && !opt_is_bit(tgt_bits, q + 1u)) {
                    ulong qw0 = code[base + q], qw1 = code[base + q + 1u];
                    uint qt = opt_a(qw0);
                    int qd = opt_imm(qw0);
                    if (opt_op(qw0) == OP_ADD_IMM && opt_b(qw0) == iv && qd >= -32 && qd <= 31
                        && opt_op(qw1) == OP_LOAD_IDX64 && opt_b(qw1) == cand_base && opt_c(qw1) == qt
                        && qt != iv && qt != cand_base
                        && (opt_a(qw1) == qt || opt_is_dead_from(code, base, live, leader_bits, q + 2u, qt))) {
                        code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        code[base + q + 1u] = encode_insn(OP_LOAD64, opt_a(qw1), ptr, 0u, qd * 8);
                        q += 2u;
                        continue;
                    }
                }
                ulong qw = code[base + q];
                uint qop = opt_op(qw);
                if (qop == OP_STORE_IDX64 && opt_imm(qw) == 0 && opt_a(qw) == cand_base && opt_b(qw) == iv) {
                    code[base + q] = encode_insn(OP_STORE64, ptr, opt_c(qw), 0u, 0);
                } else if (qop == OP_LOAD_IDX64 && opt_b(qw) == cand_base && opt_c(qw) == iv) {
                    code[base + q] = encode_insn(OP_LOAD64, opt_a(qw), ptr, 0u, 0);
                }
                q++;
            }
            live = opt_compact_nops(code, base, live, old_to_new);
            did_sr = true;
            break;
        }
        if (!did_sr) break;
    }
    return live;
}
