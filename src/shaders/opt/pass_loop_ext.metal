// Opt v12-C/D + v13-B/C: `MUL`-guarded loop BCE/CSE/2-insn inversion, post-inversion const-branch
// & sequential IV exit folding, non-escaping small-`ALLOCA` SROA, and self-recursive base-case guards
// (1:1 mirror of `src/opt/pass_loop_ext.rs`).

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

inline bool opt_is_same_or_straight_mov_src(
    device const ulong* code,
    uint                base,
    thread const uint*  tgt_bits,
    uint                before_pc,
    uint                dst_r,
    uint                cand_r
) {
    if (dst_r == cand_r) return true;
    for (uint k = 0u; k < before_pc; k++) {
        uint p = (before_pc - 1u) - k;
        ulong w = code[base + p];
        uint op = opt_op(w);
        if (opt_sr_is_branch(op) || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) return false;
        if (op == OP_MOV && opt_a(w) == dst_r && opt_b(w) == cand_r) return true;
        if (opt_sr_modifies_reg(w, dst_r) || opt_sr_modifies_reg(w, cand_r) || opt_is_bit(tgt_bits, p)) return false;
    }
    return false;
}

// Opt v13-B: Self-recursive early-exit base-case guard specialization (`fib`, `quicksort`, etc.).
// When a function begins with `0: CMP_JZ(params) -> +2; 1: RET_VOID | RET r_p`, insert the inverted
// 1-insn guard right before self-recursive `OP_CALL` sites whose destination already holds the
// base-case return value (or is dead for void calls), eliminating base-case `BL`+`RET` calls!
__attribute__((noinline))
static uint opt_guard_self_recursive_calls(
    device ulong* code,
    uint          base,
    uint          live,
    uint          old_pc,
    uint          param_count,
    uint          scratch_cap
) {
    if (live < 4u || param_count == 0u || param_count > 8u || live >= OPT_MAX_FN_INSNS) return live;
    ulong w0 = code[base];
    ulong w1 = code[base + 1u];
    uint op0 = opt_op(w0), a0 = opt_a(w0), b0 = opt_b(w0), c0 = opt_c(w0);
    int imm0 = opt_imm(w0);
    uint op1 = opt_op(w1), a1 = opt_a(w1);
    if (op0 != OP_CMP_JZ || imm0 != 2 || a0 >= param_count
        || ((c0 & CMP_FLAG_IMM8) == 0u && b0 >= param_count)) {
        return live;
    }
    bool is_void = (op1 == OP_RET_VOID);
    if (!is_void && !(op1 == OP_RET && a1 < param_count)) return live;

    // Require no backedge to PC 0 (matching shrink-wrap eligibility).
    for (uint q = 1u; q < live; q++) {
        ulong qw = code[base + q];
        if (opt_sr_is_branch(opt_op(qw)) && int(q) + opt_imm(qw) == 0) return live;
    }

    uint tgt_bits[64];
    uint leader_bits[64];
    uint inserted = 0u;
    for (uint round = 0u; round < 2u; round++) {
        if (live + 1u > scratch_cap || live + 1u > OPT_MAX_FN_INSNS) break;
        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
        bool did_one = false;
        for (uint pc = 2u; pc < live; pc++) {
            ulong cw = code[base + pc];
            if (opt_op(cw) != OP_CALL) continue;
            uint ca = opt_a(cw), cb = opt_b(cw), cc = opt_c(cw);
            if (as_type<uint>(opt_imm(cw)) != old_pc || cc != param_count || cb + cc > 255u) continue;
            if (is_void) {
                if (pc + 1u < live && !opt_is_dead_from(code, base, live, leader_bits, pc + 1u, ca)) continue;
            } else {
                if (ca != ((cb + a1) & 0xFFu)) continue;
            }
            uint ga = (cb + a0) & 0xFFu;
            uint gb = ((c0 & CMP_FLAG_IMM8) != 0u) ? b0 : ((cb + b0) & 0xFFu);
            uint gc = c0 ^ CMP_FLAG_JNZ;
            ulong guard_w = encode_insn(OP_CMP_JZ, ga, gb, gc, 2);
            if (code[base + pc - 1u] == guard_w) continue;
            ulong pw = code[base + pc - 1u];
            if (opt_op(pw) == OP_CMP_JZ && opt_c(pw) == gc && opt_imm(pw) == 2
                && opt_is_same_or_straight_mov_src(code, base, tgt_bits, pc - 1u, ga, opt_a(pw))
                && ((((c0 & CMP_FLAG_IMM8) != 0u) && opt_b(pw) == gb)
                    || (((c0 & CMP_FLAG_IMM8) == 0u) && opt_is_same_or_straight_mov_src(code, base, tgt_bits, pc - 1u, gb, opt_b(pw))))) {
                code[base + pc - 1u] = guard_w;
                continue;
            }
            uint tail_cnt = live - pc;
            for (uint k = 0u; k < tail_cnt; k++) {
                uint dst = live - k;
                code[base + dst] = code[base + dst - 1u];
            }
            code[base + pc] = guard_w;
            live++;
            for (uint np = 0u; np < live; np++) {
                if (np == pc) continue;
                ulong nw = code[base + np];
                uint nop = opt_op(nw);
                if (opt_sr_is_branch(nop)) {
                    uint old_q = (np < pc) ? np : (np - 1u);
                    int old_t = int(old_q) + opt_imm(nw);
                    int new_t = (old_t > int(pc)) ? (old_t + 1) : old_t;
                    code[base + np] = encode_insn(nop, opt_a(nw), opt_b(nw), opt_c(nw), new_t - int(np));
                }
            }
            inserted++;
            did_one = true;
            break;
        }
        if (!did_one || inserted >= 2u) break;
    }
    return live;
}

// Opt v13-C: Non-escaping single-block small-`ALLOCA` SROA (<= 64 bytes) with `OP_LOAD_IMM` /
// `OP_RODATA_ADDR` / live-register slot forwarding (`&str` literals, `Option`/`Result` temporaries, `Vec3`).
__attribute__((noinline))
static uint opt_sroa_local_alloca(
    device ulong*  code,
    uint           base,
    uint           live,
    uint           param_count,
    thread ushort* old_to_new
) {
    if (live < 3u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];
    opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
    bool did_any = false;
    uchar def_kind[64];
    int def_imm[64];
    ushort reg_ver[64];
    uchar slot_kind[8];
    int slot_imm[8];
    uchar slot_reg[8];
    ushort slot_ver[8];

    for (uint ap = 0u; ap < live; ap++) {
        ulong aw = code[base + ap];
        uint op = opt_op(aw), ra = opt_a(aw);
        int sz = opt_imm(aw);
        if (op != OP_ALLOCA || sz <= 0 || sz > 64 || ra < param_count || ra >= 64u) continue;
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
                if (qb == ra || qimm < 0 || qimm > 56 || qimm + 8 > sz || (qimm & 7) != 0) { ok = false; break; }
            } else if (qop == OP_STP64 && qa == ra) {
                if (qb == ra || qc == ra || qimm < 0 || qimm > 48 || qimm + 16 > sz || (qimm & 7) != 0) { ok = false; break; }
            } else if (qop == OP_LOAD64 && qb == ra) {
                if (qimm < 0 || qimm > 56 || qimm + 8 > sz || (qimm & 7) != 0) { ok = false; break; }
                if (qa == ra) { redefined = true; blk_end = q + 1u; break; }
            } else if (opt_insn_reads(qw, ra)) {
                ok = false; break;
            } else if (opt_sr_modifies_reg(qw, ra)) {
                redefined = true; blk_end = q; break;
            }
        }
        if (!ok) continue;
        if (!redefined && blk_end < live && !opt_is_dead_from(code, base, live, leader_bits, blk_end, ra)) continue;

        for (uint pass_idx = 0u; pass_idx < 2u; pass_idx++) {
            for (uint r = 0u; r < 64u; r++) { def_kind[r] = 0; reg_ver[r] = 0; }
            for (uint s = 0u; s < 8u; s++) { slot_kind[s] = 1; slot_imm[s] = 0; }
            for (uint q = ap + 1u; q < blk_end; q++) {
                ulong qw = code[base + q];
                uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
                int qimm = opt_imm(qw);
                if (qop == OP_STORE64 && qa == ra) {
                    uint s = uint(qimm) >> 3;
                    if (qb >= 64u) { ok = false; break; }
                    if (def_kind[qb] != 0) {
                        slot_kind[s] = def_kind[qb];
                        slot_imm[s] = def_imm[qb];
                    } else {
                        slot_kind[s] = 3;
                        slot_reg[s] = uchar(qb);
                        slot_ver[s] = reg_ver[qb];
                    }
                    if (pass_idx == 1u) code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else if (qop == OP_STP64 && qa == ra) {
                    uint s0 = uint(qimm) >> 3;
                    if (qb >= 64u || qc >= 64u) { ok = false; break; }
                    if (def_kind[qb] != 0) {
                        slot_kind[s0] = def_kind[qb];
                        slot_imm[s0] = def_imm[qb];
                    } else {
                        slot_kind[s0] = 3;
                        slot_reg[s0] = uchar(qb);
                        slot_ver[s0] = reg_ver[qb];
                    }
                    if (def_kind[qc] != 0) {
                        slot_kind[s0 + 1u] = def_kind[qc];
                        slot_imm[s0 + 1u] = def_imm[qc];
                    } else {
                        slot_kind[s0 + 1u] = 3;
                        slot_reg[s0 + 1u] = uchar(qc);
                        slot_ver[s0 + 1u] = reg_ver[qc];
                    }
                    if (pass_idx == 1u) code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else if (qop == OP_LOAD64 && qb == ra) {
                    uint s = uint(qimm) >> 3;
                    if (slot_kind[s] == 1) {
                        if (pass_idx == 1u) code[base + q] = encode_insn(OP_LOAD_IMM, qa, 0u, 0u, slot_imm[s]);
                    } else if (slot_kind[s] == 2) {
                        if (pass_idx == 1u) code[base + q] = encode_insn(OP_RODATA_ADDR, qa, 0u, 0u, slot_imm[s]);
                    } else if (slot_kind[s] == 3) {
                        uint sr = uint(slot_reg[s]);
                        if (reg_ver[sr] != slot_ver[s]) { ok = false; break; }
                        if (pass_idx == 1u) {
                            code[base + q] = (qa == sr)
                                ? encode_insn(OP_NOP, 0u, 0u, 0u, 0)
                                : encode_insn(OP_MOV, qa, sr, 0u, 0);
                        }
                    } else {
                        ok = false; break;
                    }
                    if (qa < 64u) { def_kind[qa] = 0; reg_ver[qa] = ushort(q + 1u); }
                } else {
                    if (qop == OP_LOAD_IMM && qa < 64u) {
                        bool has_hi = (q + 1u < blk_end)
                            && (opt_op(code[base + q + 1u]) == OP_LOAD_HI32)
                            && (opt_a(code[base + q + 1u]) == qa);
                        def_kind[qa] = has_hi ? 0 : 1;
                        def_imm[qa] = qimm;
                        reg_ver[qa] = ushort(q + 1u);
                    } else if (qop == OP_RODATA_ADDR && qa < 64u) {
                        def_kind[qa] = 2;
                        def_imm[qa] = qimm;
                        reg_ver[qa] = ushort(q + 1u);
                    } else {
                        uint d = opt_insn_def(qw);
                        if (d < 64u) { def_kind[d] = 0; reg_ver[d] = ushort(q + 1u); }
                        if (qop == OP_LOAD_HI32 && qa < 64u) {
                            def_kind[qa] = 0; reg_ver[qa] = ushort(q + 1u);
                        } else if (qop == OP_LDP64) {
                            if (qa < 64u) { def_kind[qa] = 0; reg_ver[qa] = ushort(q + 1u); }
                            if (qc < 64u) { def_kind[qc] = 0; reg_ver[qc] = ushort(q + 1u); }
                        }
                    }
                }
            }
            if (!ok) break;
            if (pass_idx == 1u) {
                code[base + ap] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                for (uint q = ap + 1u; q < blk_end; q++) {
                    ulong qw = code[base + q];
                    uint qop = opt_op(qw), qa = opt_a(qw);
                    if (qop == OP_RODATA_ADDR || qop == OP_LOAD_IMM) {
                        bool has_hi = (qop == OP_LOAD_IMM) && (q + 1u < live) && !opt_is_bit(tgt_bits, q + 1u)
                            && (opt_op(code[base + q + 1u]) == OP_LOAD_HI32)
                            && (opt_a(code[base + q + 1u]) == qa);
                        if (!has_hi && q + 1u < live && opt_is_dead_from(code, base, live, leader_bits, q + 1u, qa)) {
                            code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        }
                    }
                }
                did_any = true;
            }
        }
    }

    if (did_any) live = opt_compact_nops(code, base, live, old_to_new);
    return live;
}
