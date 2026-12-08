// Opt v16 post-SROA & post-CSE optimization passes (1:1 mirror of `pass_post_v16.rs`):
// - 16-B1 (`opt_elim_unreachable`): unreachable instruction deletion after unconditional terminators.
// - 16-B2 (`opt_thread_const_jumps`): constant jump threading through `OP_CMP_JZ`, straight-line fold, dead `LOAD_IMM` cleanup.
// - 16-C  (`opt_post_v16_load_fwd`): basic-block redundant `LOAD64` forwarding across `LOAD64`/`LDP64`/`STORE64`/`STP64`.
// - 16-D  (`opt_v16_load_disjoint_from_stores`): stride-disjoint `MADD` field-offset non-aliasing proof.

inline bool opt_v16_is_store_or_call(uint op) {
    return op == OP_STORE64 || op == OP_STORE8 || op == OP_STP64 ||
           op == OP_STORE_IDX64 || op == OP_STORE_IDX8 ||
           op == OP_CALL || op == OP_EXTERN_CALL;
}

inline bool opt_v16_eval_int_cmp(long va, long vb, uint cc, bool uns) {
    if (uns) {
        ulong ua = as_type<ulong>(va), ub = as_type<ulong>(vb);
        if (cc == CMP_COND_EQ) return ua == ub;
        if (cc == CMP_COND_NE) return ua != ub;
        if (cc == CMP_COND_LT) return ua < ub;
        if (cc == CMP_COND_GE) return ua >= ub;
        if (cc == CMP_COND_LE) return ua <= ub;
        return ua > ub;
    } else {
        if (cc == CMP_COND_EQ) return va == vb;
        if (cc == CMP_COND_NE) return va != vb;
        if (cc == CMP_COND_LT) return va < vb;
        if (cc == CMP_COND_GE) return va >= vb;
        if (cc == CMP_COND_LE) return va <= vb;
        return va > vb;
    }
}

__attribute__((noinline))
static uint opt_elim_unreachable(
    device ulong*  code,
    uint           base,
    uint           live,
    thread ushort* old_to_new
) {
    if (live < 3u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];
    opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);

    bool changed = false;
    uint p = 0u;
    while (p < live) {
        uint op = opt_op(code[base + p]);
        if (op == OP_JMP || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) {
            uint q = p + 1u;
            while (q < live && !opt_is_bit(tgt_bits, q)) {
                if (opt_op(code[base + q]) != OP_NOP) {
                    code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    changed = true;
                }
                q++;
            }
            p = q;
        } else {
            p++;
        }
    }
    if (changed) live = opt_compact_nops(code, base, live, old_to_new);
    return live;
}

inline bool opt_v16_find_block_const_i32(
    device ulong* code,
    uint          base,
    thread uint*  tgt_bits,
    uint          pc,
    uint          reg,
    thread int&   out_val
) {
    uint cur = reg;
    uint lim = min(pc, 8u);
    for (uint back = 1u; back <= lim; back++) {
        if (opt_is_bit(tgt_bits, pc + 1u - back)) break;
        uint q = pc - back;
        ulong qw = code[base + q];
        uint qop = opt_op(qw), qa = opt_a(qw);
        if (qop == OP_LOAD_IMM && qa == cur) {
            bool has_hi = (q + 1u < pc &&
                           opt_op(code[base + q + 1u]) == OP_LOAD_HI32 &&
                           opt_a(code[base + q + 1u]) == cur);
            if (!has_hi) { out_val = opt_imm(qw); return true; }
            return false;
        }
        if (qop == OP_MOV && qa == cur) {
            cur = opt_b(qw);
            continue;
        }
        if (opt_sr_modifies_reg(qw, cur) || opt_sr_is_branch(qop) ||
            qop == OP_RET || qop == OP_RET_VOID || qop == OP_TRAP ||
            qop == OP_CALL || qop == OP_EXTERN_CALL) {
            break;
        }
    }
    return false;
}

__attribute__((noinline))
static uint opt_thread_const_jumps(
    device ulong*  code,
    uint           base,
    uint           live,
    thread ushort* old_to_new
) {
    if (live < 4u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];

    for (uint round = 0u; round < 2u; round++) {
        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
        bool threaded = false;

        for (uint pc = 0u; pc < live; pc++) {
            ulong w = code[base + pc];
            if (opt_op(w) != OP_JMP) continue;
            int t = int(pc) + opt_imm(w);
            if (t < 0 || uint(t) >= live) continue;
            uint tu = uint(t);
            if (tu == pc) continue;
            ulong tw = code[base + tu];
            uint top = opt_op(tw), ta = opt_a(tw), tb = opt_b(tw), tfl = opt_c(tw);
            int timm = opt_imm(tw);
            if (top != OP_CMP_JZ || (tfl & CMP_FLAG_FLOAT) != 0u || (tfl & CMP_FLAG_IMM8) == 0u) continue;
            int val = 0;
            if (!opt_v16_find_block_const_i32(code, base, tgt_bits, pc, ta, val)) continue;
            long b_val = ((tfl & CMP_FLAG_IMM_SH12) != 0u) ? (long(tb) << 12) : long(tb);
            bool cond_t = opt_v16_eval_int_cmp(long(val), b_val, tfl & 7u, (tfl & CMP_FLAG_UNSIGNED) != 0u);
            bool taken = ((tfl & CMP_FLAG_JNZ) != 0u) ? cond_t : !cond_t;
            int new_t = taken ? (int(tu) + timm) : (int(tu) + 1);
            if (new_t >= 0 && uint(new_t) < live && uint(new_t) != pc) {
                code[base + pc] = encode_insn(OP_JMP, 0u, 0u, 0u, new_t - int(pc));
                threaded = true;
            }
        }

        if (threaded) opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);

        bool folded = false;
        for (uint pc = 1u; pc < live; pc++) {
            if (opt_is_bit(tgt_bits, pc)) continue;
            ulong w = code[base + pc];
            uint op = opt_op(w), a = opt_a(w), b = opt_b(w), fl = opt_c(w);
            int imm = opt_imm(w);
            if (op != OP_CMP_JZ || (fl & CMP_FLAG_FLOAT) != 0u || (fl & CMP_FLAG_IMM8) == 0u) continue;
            int val = 0;
            if (!opt_v16_find_block_const_i32(code, base, tgt_bits, pc, a, val)) continue;
            long b_val = ((fl & CMP_FLAG_IMM_SH12) != 0u) ? (long(b) << 12) : long(b);
            bool cond_t = opt_v16_eval_int_cmp(long(val), b_val, fl & 7u, (fl & CMP_FLAG_UNSIGNED) != 0u);
            bool taken = ((fl & CMP_FLAG_JNZ) != 0u) ? cond_t : !cond_t;
            code[base + pc] = taken ? encode_insn(OP_JMP, 0u, 0u, 0u, imm) : encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            folded = true;
        }

        if (!threaded && !folded) break;
        if (folded) live = opt_compact_nops(code, base, live, old_to_new);
        live = opt_elim_unreachable(code, base, live, old_to_new);

        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
        bool cleaned_mov = false;
        for (uint q = 0u; q < live; q++) {
            ulong qw = code[base + q];
            uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw);
            if (qop == OP_MOV && (qa == qb || (q + 1u < live && opt_is_dead_from(code, base, live, leader_bits, q + 1u, qa)))) {
                code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                cleaned_mov = true;
            }
        }
        if (cleaned_mov) {
            live = opt_compact_nops(code, base, live, old_to_new);
            opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
        }
        bool cleaned = false;
        for (uint q = 0u; q < live; q++) {
            ulong qw = code[base + q];
            uint qop = opt_op(qw), qa = opt_a(qw);
            if (qop == OP_LOAD_IMM && q + 1u < live) {
                bool has_hi = !opt_is_bit(tgt_bits, q + 1u) &&
                              opt_op(code[base + q + 1u]) == OP_LOAD_HI32 &&
                              opt_a(code[base + q + 1u]) == qa;
                if (!has_hi && opt_is_dead_from(code, base, live, leader_bits, q + 1u, qa)) {
                    code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    cleaned = true;
                }
            }
        }
        if (cleaned) live = opt_compact_nops(code, base, live, old_to_new);
        bool jmp_simp = false;
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = code[base + pc];
            uint op = opt_op(w), a = opt_a(w), b = opt_b(w), c = opt_c(w);
            int imm = opt_imm(w);
            if (op == OP_JMP && imm == 1) {
                code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                jmp_simp = true;
            } else if (opt_sr_is_branch(op)) {
                int t = int(pc) + imm;
                if (t >= 0 && uint(t) < live && uint(t) != pc) {
                    uint tu = uint(t);
                    ulong tw = code[base + tu];
                    if (opt_op(tw) == OP_JMP) {
                        int t2 = int(tu) + opt_imm(tw);
                        if (t2 >= 0 && uint(t2) < live && uint(t2) != tu && uint(t2) != pc) {
                            code[base + pc] = encode_insn(op, a, b, c, t2 - int(pc));
                            jmp_simp = true;
                        }
                    }
                }
            }
        }
        if (jmp_simp) {
            live = opt_compact_nops(code, base, live, old_to_new);
            live = opt_elim_unreachable(code, base, live, old_to_new);
        }
        live = opt_invert_branch_over_jmp(code, base, live, old_to_new);
        bool drop_fall_jmp = false;
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = code[base + pc];
            if (opt_op(w) == OP_JMP && opt_imm(w) == 1) {
                code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                drop_fall_jmp = true;
            }
        }
        if (drop_fall_jmp) live = opt_compact_nops(code, base, live, old_to_new);
    }
    return live;
}

__attribute__((noinline))
static uint opt_post_v16_load_fwd(
    device ulong*  code,
    uint           base,
    uint           live,
    thread ushort* old_to_new
) {
    if (live < 3u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];
    opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);

    bool c_valid[8];
    uchar c_base[8];
    int c_off[8];
    uchar c_val[8];
    for (uint k = 0u; k < 8u; k++) c_valid[k] = false;
    uint evict = 0u;
    bool changed = false;

    for (uint pc = 0u; pc < live; pc++) {
        if (opt_is_bit(tgt_bits, pc)) {
            for (uint k = 0u; k < 8u; k++) c_valid[k] = false;
        }
        ulong w = code[base + pc];
        uint op = opt_op(w), a = opt_a(w), b = opt_b(w), c = opt_c(w);
        int imm = opt_imm(w);
        if (op == OP_NOP) continue;

        if (op == OP_LOAD64) {
            uint hit = 8u;
            for (uint k = 0u; k < 8u; k++) {
                if (c_valid[k] && uint(c_base[k]) == b && c_off[k] == imm) { hit = k; break; }
            }
            if (hit < 8u) {
                uint v = uint(c_val[hit]);
                code[base + pc] = (a == v) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, v, 0u, 0);
                changed = true;
                if (a != v) {
                    for (uint k = 0u; k < 8u; k++) {
                        if (c_valid[k] && (uint(c_base[k]) == a || uint(c_val[k]) == a)) c_valid[k] = false;
                    }
                }
            } else {
                for (uint k = 0u; k < 8u; k++) {
                    if (c_valid[k] && (uint(c_base[k]) == a || uint(c_val[k]) == a)) c_valid[k] = false;
                }
                if (a != b) {
                    uint slot = 8u;
                    for (uint k = 0u; k < 8u; k++) { if (!c_valid[k]) { slot = k; break; } }
                    if (slot == 8u) { slot = evict; evict = (evict + 1u) & 7u; }
                    c_valid[slot] = true; c_base[slot] = uchar(b); c_off[slot] = imm; c_val[slot] = uchar(a);
                }
            }
        } else if (op == OP_LDP64) {
            for (uint k = 0u; k < 8u; k++) {
                if (c_valid[k] && (uint(c_base[k]) == a || uint(c_val[k]) == a ||
                                   uint(c_base[k]) == c || uint(c_val[k]) == c)) {
                    c_valid[k] = false;
                }
            }
            if (a != b && c != b && a != c) {
                uint s0 = 8u;
                for (uint k = 0u; k < 8u; k++) { if (!c_valid[k]) { s0 = k; break; } }
                if (s0 == 8u) { s0 = evict; evict = (evict + 1u) & 7u; }
                c_valid[s0] = true; c_base[s0] = uchar(b); c_off[s0] = imm; c_val[s0] = uchar(a);

                uint s1 = 8u;
                for (uint k = 0u; k < 8u; k++) { if (!c_valid[k]) { s1 = k; break; } }
                if (s1 == 8u) { s1 = evict; evict = (evict + 1u) & 7u; }
                c_valid[s1] = true; c_base[s1] = uchar(b); c_off[s1] = imm + 8; c_val[s1] = uchar(c);
            }
        } else if (op == OP_STORE64) {
            for (uint k = 0u; k < 8u; k++) c_valid[k] = false;
            c_valid[0] = true; c_base[0] = uchar(a); c_off[0] = imm; c_val[0] = uchar(b);
        } else if (op == OP_STP64) {
            for (uint k = 0u; k < 8u; k++) c_valid[k] = false;
            c_valid[0] = true; c_base[0] = uchar(a); c_off[0] = imm; c_val[0] = uchar(b);
            c_valid[1] = true; c_base[1] = uchar(a); c_off[1] = imm + 8; c_val[1] = uchar(c);
        } else if (opt_v16_is_store_or_call(op) || op == OP_ALLOCA || opt_sr_is_branch(op) ||
                   op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) {
            for (uint k = 0u; k < 8u; k++) c_valid[k] = false;
        } else {
            uint d = (op == OP_LOAD_HI32) ? a : opt_insn_def(w);
            if (d < 255u) {
                for (uint k = 0u; k < 8u; k++) {
                    if (c_valid[k] && (uint(c_base[k]) == d || uint(c_val[k]) == d)) c_valid[k] = false;
                }
            }
        }
    }

    if (changed) live = opt_compact_nops(code, base, live, old_to_new);
    return live;
}

inline int opt_v16_resolve_stride_const(
    device ulong* code,
    uint          base,
    thread uint*  tgt_bits,
    uint          at_pc,
    uint          reg,
    ulong         mod_mask,
    uint          pre_imm_cnt,
    thread uchar* pre_imm_reg,
    thread int*   pre_imm_lo,
    thread bool*  pre_imm_is64
) {
    uint lim = min(at_pc, 64u);
    for (uint back = 1u; back <= lim; back++) {
        if (opt_is_bit(tgt_bits, at_pc + 1u - back)) break;
        uint q = at_pc - back;
        ulong qw = code[base + q];
        uint qop = opt_op(qw), qa = opt_a(qw);
        if (qop == OP_LOAD_IMM && qa == reg) {
            bool has_hi = (q + 1u < at_pc &&
                           opt_op(code[base + q + 1u]) == OP_LOAD_HI32 &&
                           opt_a(code[base + q + 1u]) == reg);
            int qimm = opt_imm(qw);
            return (!has_hi && qimm >= 16 && (qimm & 7) == 0) ? qimm : 0;
        }
        if (opt_sr_modifies_reg(qw, reg) || opt_sr_is_branch(qop) ||
            qop == OP_RET || qop == OP_RET_VOID || qop == OP_TRAP) {
            break;
        }
    }
    if (reg < 64u && ((mod_mask >> reg) & 1UL) == 0UL) {
        for (uint ci = 0u; ci < pre_imm_cnt; ci++) {
            if (!pre_imm_is64[ci] && uint(pre_imm_reg[ci]) == reg) {
                int v = pre_imm_lo[ci];
                return (v >= 16 && (v & 7) == 0) ? v : 0;
            }
        }
    }
    return 0;
}

__attribute__((noinline))
static bool opt_v16_load_disjoint_from_stores(
    device ulong* code,
    uint          base,
    thread uint*  tgt_bits,
    uint          hdr,
    uint          back_pc,
    ulong         mod_mask,
    bool          has_ext_branch_to_hdr,
    uint          pre_imm_cnt,
    thread uchar* pre_imm_reg,
    thread int*   pre_imm_lo,
    thread bool*  pre_imm_is64,
    uint          load_base,
    int           load_off
) {
    if (load_off < 0 || load_off > 4096 || (load_off & 7) != 0) return false;
    bool need_madd = false;
    for (uint sq = hdr; sq <= back_pc; sq++) {
        ulong sw = code[base + sq];
        uint sop = opt_op(sw), sa = opt_a(sw);
        int soff = opt_imm(sw);
        if (sop == OP_CALL || sop == OP_EXTERN_CALL || sop == OP_ALLOCA ||
            sop == OP_STORE8 || sop == OP_STORE_IDX64 || sop == OP_STORE_IDX8) {
            return false;
        }
        if (sop == OP_STORE64 || sop == OP_STP64) {
            int ssz = (sop == OP_STP64) ? 16 : 8;
            if (soff < 0 || soff > 4096 || (soff & 7) != 0) return false;
            if (!(soff + ssz <= load_off || load_off + 8 <= soff)) return false;
            if (sa != load_base) need_madd = true;
        }
    }
    if (!need_madd) return true;
    if (has_ext_branch_to_hdr || hdr == 0u) return false;

    uint arr_base = 0xFFu;
    int stride_s = 0;
    uint madd_pc = 0u;
    uint scan_lim = min(hdr, 64u);
    for (uint back = 1u; back <= scan_lim; back++) {
        if (back > 1u && opt_is_bit(tgt_bits, hdr + 1u - back)) break;
        uint q = hdr - back;
        ulong qw = code[base + q];
        uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
        if (qop == OP_MADD && qa == load_base) {
            uint ab = as_type<uint>(opt_imm(qw)) & 0xFFu;
            if (ab >= 64u || ((mod_mask >> ab) & 1UL) != 0UL) return false;
            int s_b = opt_v16_resolve_stride_const(
                code, base, tgt_bits, q, qb, mod_mask, pre_imm_cnt, pre_imm_reg, pre_imm_lo, pre_imm_is64);
            int s_c = opt_v16_resolve_stride_const(
                code, base, tgt_bits, q, qc, mod_mask, pre_imm_cnt, pre_imm_reg, pre_imm_lo, pre_imm_is64);
            int s = (s_b != 0 && s_c == 0) ? s_b : ((s_c != 0 && s_b == 0) ? s_c : 0);
            if (s >= 16 && load_off + 8 <= s) { arr_base = ab; stride_s = s; madd_pc = q; }
            break;
        }
        if (opt_sr_modifies_reg(qw, load_base) ||
            qop == OP_JMP || qop == OP_RET || qop == OP_RET_VOID || qop == OP_TRAP) {
            break;
        }
    }
    if (arr_base == 0xFFu || stride_s < 16) return false;
    for (uint r = madd_pc + 1u; r < hdr; r++) {
        if (opt_sr_modifies_reg(code[base + r], arr_base)) return false;
    }

    for (uint sq = hdr; sq <= back_pc; sq++) {
        ulong sw = code[base + sq];
        uint sop = opt_op(sw), sa = opt_a(sw);
        int soff = opt_imm(sw);
        if (sop != OP_STORE64 && sop != OP_STP64) continue;
        int ssz = (sop == OP_STP64) ? 16 : 8;
        if (soff + ssz > stride_s) return false;
        if (sa == load_base) continue;
        bool store_ok = false;
        uint slen = min(sq - hdr, 96u);
        for (uint back = 1u; back <= slen; back++) {
            if (opt_is_bit(tgt_bits, sq + 1u - back)) break;
            uint q = sq - back;
            ulong qw = code[base + q];
            uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
            if (qop == OP_MADD && qa == sa) {
                uint ab = as_type<uint>(opt_imm(qw)) & 0xFFu;
                if (ab == arr_base) {
                    int s_b = opt_v16_resolve_stride_const(
                        code, base, tgt_bits, q, qb, mod_mask, pre_imm_cnt, pre_imm_reg, pre_imm_lo, pre_imm_is64);
                    int s_c = opt_v16_resolve_stride_const(
                        code, base, tgt_bits, q, qc, mod_mask, pre_imm_cnt, pre_imm_reg, pre_imm_lo, pre_imm_is64);
                    if ((s_b == stride_s && s_c == 0) || (s_c == stride_s && s_b == 0)) store_ok = true;
                }
                break;
            }
            if (opt_sr_modifies_reg(qw, sa) || opt_sr_is_branch(qop) ||
                qop == OP_RET || qop == OP_RET_VOID || qop == OP_TRAP) {
                break;
            }
        }
        if (!store_ok) return false;
    }
    return true;
}
