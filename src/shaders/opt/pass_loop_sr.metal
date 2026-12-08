// Opt v11-B: Induction-variable range-offset BCE (`iv + delta <u N`), monotonic sub-IV BCE
// (`i <= j < hi <u len` for Lomuto partition/retain/dedup), and indexed-offset base-pointer
// strength reduction (`ADD_SHL ptr = base + iv << 3` + 1-word `LDUR` `[ptr + delta*8]`).

inline bool opt_sr_modifies_reg(ulong w, uint r) {
    uint op = opt_op(w);
    return opt_insn_def(w) == r || (op == OP_LOAD_HI32 && opt_a(w) == r) || (op == OP_LDP64 && opt_c(w) == r);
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
static uint opt_mul_loop_bce_and_invert(
    device ulong*  code,
    uint           base,
    uint           live,
    uint           scratch_cap,
    thread uint&   max_reg_plus1,
    thread ushort* old_to_new
) {
    if (live < 6u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];
    opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
    bool did_nop = false;
    for (uint back = 4u; back < live; back++) {
        ulong jw = code[base + back];
        if (opt_op(jw) != OP_JMP) continue;
        int hdr_i = int(back) + opt_imm(jw);
        if (hdr_i < 1 || uint(hdr_i) + 3u >= back) continue;
        uint hdr = uint(hdr_i);
        ulong mw = code[base + hdr], hw = code[base + hdr + 1u], iw = code[base + back - 1u];
        uint mop = opt_op(mw), r_sq = opt_a(mw), mb = opt_b(mw), mc = opt_c(mw);
        int mimm = opt_imm(mw);
        uint hop = opt_op(hw), ha = opt_a(hw), hb = opt_b(hw), hc = opt_c(hw);
        int himm = opt_imm(hw);
        uint hcc = hc & 7u;
        if (mop != OP_MUL || mimm != 0 || mb != mc || r_sq == mb
            || hop != OP_CMP_JZ || ha != r_sq || (hc & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) != 0u
            || (hc & CMP_FLAG_IMM8) == 0u || (hcc != CMP_COND_LE && hcc != CMP_COND_LT)
            || int(hdr + 1u) + himm != int(back) + 1 || opt_is_bit(tgt_bits, hdr + 1u)
            || opt_op(iw) != OP_ADD_IMM || opt_a(iw) != mb || opt_b(iw) != mb || opt_imm(iw) != 1) {
            continue;
        }
        uint iv = mb;
        bool shape_ok = true;
        for (uint q = hdr + 2u; q < back - 1u; q++) {
            if (opt_sr_modifies_reg(code[base + q], iv)) { shape_ok = false; break; }
        }
        for (uint j = 0u; j < live && shape_ok; j++) {
            if (j == back) continue;
            ulong bw = code[base + j];
            if (opt_sr_is_branch(opt_op(bw))) {
                int t = int(j) + opt_imm(bw);
                if (t == int(hdr) || ((j < hdr || j > back) && t > int(hdr) && t <= int(back))) {
                    shape_ok = false;
                }
            }
        }
        if (!shape_ok) continue;
        long lo = opt_sr_straight_load_imm_nonneg(code, base, tgt_bits, hdr, iv, true);
        if (lo < 0L || lo > 65535L) continue;
        long hi_imm = ((hc & CMP_FLAG_IMM_SH12) != 0u) ? (long(hb) << 12) : long(hb);
        long hi_max = (hcc == CMP_COND_LE) ? hi_imm : (hi_imm - 1L);
        if (hi_max < 0L) continue;
        bool r_sq_clobbered = false;
        for (uint q = hdr + 2u; q < back - 1u; q++) {
            ulong qw = code[base + q];
            uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
            int qimm = opt_imm(qw);
            if (qop == OP_BOUNDS_CHK && qc != 0u && qa == iv && qimm > 0) {
                ulong m = ulong(qimm);
                if (m >= 65536UL || m * m > ulong(hi_max)) {
                    code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    did_nop = true;
                    continue;
                }
            }
            if (qop == OP_MUL && qimm == 0 && qb == iv && qc == iv) {
                if (q + 1u < back - 1u && !opt_is_bit(tgt_bits, q + 1u)) {
                    ulong nw = code[base + q + 1u];
                    uint nop = opt_op(nw), na = opt_a(nw), nb = opt_b(nw), nc = opt_c(nw);
                    uint ncc = nc & 7u;
                    if (nop == OP_CMP_JZ && na == qa && (nc & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0u
                        && (nc & CMP_FLAG_IMM8) != 0u) {
                        long nhi = ((nc & CMP_FLAG_IMM_SH12) != 0u) ? (long(nb) << 12) : long(nb);
                        if ((ncc == CMP_COND_LE && nhi >= hi_max) || (ncc == CMP_COND_LT && nhi > hi_max)) {
                            code[base + q + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                            did_nop = true;
                        }
                    }
                }
                if (!r_sq_clobbered) {
                    if (qa == r_sq) {
                        code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        did_nop = true;
                    } else {
                        code[base + q] = encode_insn(OP_MOV, qa, r_sq, 0u, 0);
                    }
                } else if (max_reg_plus1 < 15u && opt_is_dead_from(code, base, live, leader_bits, hdr + 2u, r_sq)) {
                    uint r_keep = max_reg_plus1;
                    max_reg_plus1++;
                    code[base + hdr] = encode_insn(OP_MUL, r_keep, iv, iv, 0);
                    code[base + hdr + 1u] = encode_insn(OP_CMP_JZ, r_keep, hb, hc, himm);
                    code[base + q] = encode_insn(OP_MOV, qa, r_keep, 0u, 0);
                    r_sq = r_keep;
                    r_sq_clobbered = false;
                }
            }
            if (opt_sr_modifies_reg(code[base + q], r_sq)) r_sq_clobbered = true;
        }
    }
    if (did_nop) live = opt_compact_nops(code, base, live, old_to_new);

    for (uint round = 0u; round < 2u; round++) {
        if (live < 6u || live + 1u > scratch_cap || live + 1u > OPT_MAX_FN_INSNS) break;
        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
        bool inverted = false;
        for (uint back = 4u; back < live; back++) {
            ulong jw = code[base + back];
            if (opt_op(jw) != OP_JMP) continue;
            int hdr_i = int(back) + opt_imm(jw);
            if (hdr_i < 0 || uint(hdr_i) + 3u >= back) continue;
            uint hdr = uint(hdr_i);
            ulong mw = code[base + hdr], hw = code[base + hdr + 1u];
            uint mop = opt_op(mw), r_k = opt_a(mw), mb = opt_b(mw), mc = opt_c(mw);
            uint hop = opt_op(hw), ha = opt_a(hw), hb = opt_b(hw), hc = opt_c(hw);
            int himm = opt_imm(hw);
            if (mop != OP_MUL || opt_imm(mw) != 0 || mb != mc || r_k == mb
                || hop != OP_CMP_JZ || ha != r_k || (hc & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) != 0u
                || int(hdr + 1u) + himm != int(back) + 1 || opt_is_bit(tgt_bits, hdr + 1u)) {
                continue;
            }
            bool only_back = true;
            for (uint j = 0u; j < live; j++) {
                if (j == back) continue;
                ulong bw = code[base + j];
                if (opt_sr_is_branch(opt_op(bw)) && int(j) + opt_imm(bw) == int(hdr)) {
                    only_back = false;
                    break;
                }
            }
            if (!only_back) continue;
            uint tail_cnt = live - (back + 1u);
            for (uint k = 0u; k < tail_cnt; k++) {
                uint dst = live - k;
                code[base + dst] = code[base + dst - 1u];
            }
            code[base + back] = encode_insn(OP_MUL, r_k, mb, mb, 0);
            code[base + back + 1u] = encode_insn(OP_CMP_JZ, r_k, hb, hc ^ CMP_FLAG_JNZ, int(hdr + 2u) - int(back + 1u));
            live++;
            for (uint np = 0u; np < live; np++) {
                if (np == back || np == back + 1u) continue;
                ulong w = code[base + np];
                uint op = opt_op(w);
                if (opt_sr_is_branch(op)) {
                    uint old_pc = (np < back) ? np : (np - 1u);
                    int old_t = int(old_pc) + opt_imm(w);
                    int new_t = (old_t > int(back)) ? (old_t + 1) : old_t;
                    code[base + np] = encode_insn(op, opt_a(w), opt_b(w), opt_c(w), new_t - int(np));
                }
            }
            inverted = true;
            break;
        }
        if (!inverted) break;
    }
    return live;
}

inline uint opt_sr_straight_load_imm_zero_pc(
    device ulong*      code,
    uint               base,
    thread const uint* tgt_bits,
    uint               pos,
    uint               r
) {
    if (pos == 0u) return 0xFFFFFFFFu;
    for (uint k = 0u; k < pos; k++) {
        uint p = (pos - 1u) - k;
        ulong w = code[base + p];
        uint op = opt_op(w);
        if (opt_sr_is_branch(op) || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) break;
        if (op == OP_LOAD_IMM && opt_a(w) == r) {
            bool has_hi = (p + 1u < pos)
                && (opt_op(code[base + p + 1u]) == OP_LOAD_HI32)
                && (opt_a(code[base + p + 1u]) == r);
            if (!has_hi && opt_imm(w) == 0) return p;
            break;
        }
        if (opt_sr_modifies_reg(w, r) || opt_is_bit(tgt_bits, p)) break;
    }
    return 0xFFFFFFFFu;
}

__attribute__((noinline))
static uint opt_fold_const_branches(
    device ulong*  code,
    uint           base,
    uint           live,
    thread ushort* old_to_new
) {
    uint tgt_bits[64];
    uint leader_bits[64];
    for (uint pass = 0u; pass < 2u; pass++) {
        if (live < 3u || live > OPT_MAX_FN_INSNS) break;
        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
        ulong const_valid = 0UL;
        long const_val[64];
        bool did_change = false;
        for (uint pc = 0u; pc < live; pc++) {
            if (opt_is_bit(tgt_bits, pc)) const_valid = 0UL;
            ulong w = code[base + pc];
            uint op = opt_op(w), a = opt_a(w), b = opt_b(w), c = opt_c(w);
            int imm = opt_imm(w);
            if (op == OP_LOAD_IMM) {
                if (a < 64u) {
                    const_valid &= ~(1UL << a);
                    bool has_hi = (pc + 1u < live) && !opt_is_bit(tgt_bits, pc + 1u)
                        && (opt_op(code[base + pc + 1u]) == OP_LOAD_HI32)
                        && (opt_a(code[base + pc + 1u]) == a);
                    if (!has_hi) {
                        const_valid |= (1UL << a);
                        const_val[a] = long(imm);
                    }
                }
            } else if (op == OP_MOV) {
                if (a < 64u) {
                    if (b < 64u && ((const_valid >> b) & 1UL) != 0UL) {
                        const_val[a] = const_val[b];
                        const_valid |= (1UL << a);
                    } else {
                        const_valid &= ~(1UL << a);
                    }
                }
            } else if (op == OP_ADD_IMM) {
                if (a < 64u) {
                    if (b < 64u && ((const_valid >> b) & 1UL) != 0UL) {
                        const_val[a] = as_type<long>(as_type<ulong>(const_val[b]) + as_type<ulong>(long(imm)));
                        const_valid |= (1UL << a);
                    } else {
                        const_valid &= ~(1UL << a);
                    }
                }
            } else if (op == OP_MUL) {
                if (imm == 0 && b < 64u && c < 64u && ((const_valid >> b) & 1UL) != 0UL && ((const_valid >> c) & 1UL) != 0UL) {
                    long bv = const_val[b], cv = const_val[c];
                    if (bv >= -46340L && bv <= 46340L && cv >= -46340L && cv <= 46340L) {
                        long prod = bv * cv;
                        code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(prod));
                        if (a < 64u) { const_val[a] = prod; const_valid |= (1UL << a); }
                    } else if (a < 64u) {
                        const_valid &= ~(1UL << a);
                    }
                } else if (a < 64u) {
                    const_valid &= ~(1UL << a);
                }
            } else if (op == OP_CMP_JZ) {
                bool folded = false;
                if ((c & CMP_FLAG_FLOAT) == 0u && a < 64u && ((const_valid >> a) & 1UL) != 0UL) {
                    bool has_rhs = false;
                    long rhs = 0L;
                    if ((c & CMP_FLAG_IMM8) != 0u) {
                        has_rhs = true;
                        rhs = ((c & CMP_FLAG_IMM_SH12) != 0u) ? (long(b) << 12) : long(b);
                    } else if (b < 64u && ((const_valid >> b) & 1UL) != 0UL) {
                        has_rhs = true;
                        rhs = const_val[b];
                    }
                    uint cc = c & 7u;
                    if (has_rhs && cc <= CMP_COND_GT) {
                        long lhs = const_val[a];
                        bool uns = (c & CMP_FLAG_UNSIGNED) != 0u;
                        bool cond_true = false;
                        if (cc == CMP_COND_EQ)      cond_true = (lhs == rhs);
                        else if (cc == CMP_COND_NE) cond_true = (lhs != rhs);
                        else if (cc == CMP_COND_LT) cond_true = uns ? (as_type<ulong>(lhs) < as_type<ulong>(rhs)) : (lhs < rhs);
                        else if (cc == CMP_COND_GE) cond_true = uns ? (as_type<ulong>(lhs) >= as_type<ulong>(rhs)) : (lhs >= rhs);
                        else if (cc == CMP_COND_LE) cond_true = uns ? (as_type<ulong>(lhs) <= as_type<ulong>(rhs)) : (lhs <= rhs);
                        else                        cond_true = uns ? (as_type<ulong>(lhs) > as_type<ulong>(rhs)) : (lhs > rhs);
                        bool taken = ((c & CMP_FLAG_JNZ) != 0u) ? cond_true : !cond_true;
                        if (!taken) {
                            code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        } else {
                            code[base + pc] = encode_insn(OP_JMP, 0u, 0u, 0u, imm);
                            const_valid = 0UL;
                        }
                        did_change = true;
                        folded = true;
                    }
                }
                if (!folded && imm < 0) {
                    int body_i = int(pc) + imm;
                    if (body_i >= 1 && uint(body_i) < pc) {
                        uint body = uint(body_i);
                        bool single_entry = true;
                        for (uint j = 0u; j < live; j++) {
                            if (j == pc) continue;
                            ulong bw = code[base + j];
                            if (opt_sr_is_branch(opt_op(bw))) {
                                int t = int(j) + opt_imm(bw);
                                if (t == int(body) || ((j < body || j > pc) && t > int(body) && t <= int(pc))) {
                                    single_entry = false;
                                    break;
                                }
                            }
                        }
                        if (single_entry) {
                            for (uint q = body; q < pc; q++) {
                                ulong qw = code[base + q];
                                uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
                                if ((qop == OP_STORE_IDX64 || qop == OP_STORE_IDX8) && opt_imm(qw) == 0) {
                                    bool qc_inv = true;
                                    for (uint m = body; m <= pc; m++) {
                                        if (opt_sr_modifies_reg(code[base + m], qc)) { qc_inv = false; break; }
                                    }
                                    if (qc_inv) {
                                        uint lpc = opt_sr_straight_load_imm_zero_pc(code, base, tgt_bits, body, qc);
                                        if (lpc != 0xFFFFFFFFu) {
                                            code[base + q] = encode_insn(qop, qa, qb, 0u, 1);
                                            bool dead_in_loop = true;
                                            for (uint m = lpc + 1u; m <= pc; m++) {
                                                ulong mw = code[base + m];
                                                uint mop = opt_op(mw);
                                                if (opt_insn_reads(mw, qc) || mop == OP_RET || mop == OP_RET_VOID || mop == OP_TRAP) {
                                                    dead_in_loop = false;
                                                    break;
                                                }
                                                if (opt_sr_is_branch(mop)) {
                                                    int t = int(m) + opt_imm(mw);
                                                    if (t < int(body) || t > int(pc) + 1) { dead_in_loop = false; break; }
                                                }
                                            }
                                            if (dead_in_loop && (pc + 1u >= live || opt_is_dead_from(code, base, live, leader_bits, pc + 1u, qc))) {
                                                code[base + lpc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                                                did_change = true;
                                            }
                                        }
                                    }
                                }
                            }
                            if (pc + 1u < live && !opt_is_bit(tgt_bits, pc + 1u) && a < 64u
                                && (c & CMP_FLAG_FLOAT) == 0u && (c & CMP_FLAG_JNZ) != 0u && (c & CMP_FLAG_IMM8) != 0u
                                && ((c & 7u) == CMP_COND_LT || (c & 7u) == CMP_COND_LE)) {
                                ulong iw = code[base + pc - 1u];
                                if (opt_op(iw) == OP_ADD_IMM && opt_a(iw) == a && opt_b(iw) == a && opt_imm(iw) == 1) {
                                    bool iv_inv = true;
                                    for (uint q = body; q < pc - 1u; q++) {
                                        if (opt_sr_modifies_reg(code[base + q], a)) { iv_inv = false; break; }
                                    }
                                    if (iv_inv) {
                                        long hi_imm = ((c & CMP_FLAG_IMM_SH12) != 0u) ? (long(b) << 12) : long(b);
                                        long hi_excl = ((c & 7u) == CMP_COND_LT) ? hi_imm : (hi_imm + 1L);
                                        long lo = opt_sr_straight_load_imm_nonneg(code, base, tgt_bits, body, a, true);
                                        if (lo >= 0L && lo < hi_excl) {
                                            const_valid = (1UL << a);
                                            const_val[a] = hi_excl;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (op == OP_JMP || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) {
                const_valid = 0UL;
            } else {
                uint d = opt_insn_def(w);
                if (d < 64u) const_valid &= ~(1UL << d);
                if (op == OP_LOAD_HI32 && a < 64u) const_valid &= ~(1UL << a);
                else if (op == OP_LDP64 && c < 64u) const_valid &= ~(1UL << c);
            }
        }
        if (did_change) live = opt_compact_nops(code, base, live, old_to_new);
        else break;
    }
    return live;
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
        } else if (cc == CMP_COND_LT && !has_inner_back && !opt_is_bit(tgt_bits, hdr)) {
            uint hi_r = bb;
            bool hi_inv = true;
            for (uint q = body; q < back; q++) {
                if (opt_sr_modifies_reg(code[base + q], hi_r)) { hi_inv = false; break; }
            }
            if (!hi_inv) continue;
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
    live = opt_mul_loop_bce_and_invert(code, base, live, scratch_cap, max_reg_plus1, old_to_new);
    return opt_fold_const_branches(code, base, live, old_to_new);
}
