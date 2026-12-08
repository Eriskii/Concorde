// Opt v14 straight-line & memory passes (1:1 mirror of `pass_post_v14.rs`):
// - 14-C: Branch-over-`OP_JMP` inversion (`CMP_JZ/JZ/JNZ/TBZ -> +2; JMP T` -> inverted branch -> `T`).
// - 14-D: Read-only 1-qword box `OP_ALLOCA` SROA (`ALLOCA ra, 8; STORE64 [ra+0], val; MOV val, ra`).
// - 14-E: Straight-line basic-block `LOAD_IMM + MADD` base-pointer CSE (`bodies[i].*`, `bodies[j].*`).

__attribute__((noinline))
static uint opt_invert_branch_over_jmp(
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
    uint pc = 0u;
    while (pc + 1u < live) {
        if (opt_is_bit(tgt_bits, pc + 1u)) { pc++; continue; }
        ulong w0 = code[base + pc];
        ulong w1 = code[base + pc + 1u];
        uint op = opt_op(w0), a = opt_a(w0), b = opt_b(w0), c = opt_c(w0);
        int imm = opt_imm(w0);
        uint jop = opt_op(w1);
        int jimm = opt_imm(w1);
        if (imm == 2 && jop == OP_JMP && (op == OP_CMP_JZ || op == OP_JZ || op == OP_JNZ || op == OP_TBZ)) {
            if (jimm == 1) {
                code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                code[base + pc + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            } else {
                int new_rel = 1 + jimm;
                if (op == OP_CMP_JZ) code[base + pc] = encode_insn(OP_CMP_JZ, a, b, c ^ CMP_FLAG_JNZ, new_rel);
                else if (op == OP_JZ) code[base + pc] = encode_insn(OP_JNZ, a, 0u, 0u, new_rel);
                else if (op == OP_JNZ) code[base + pc] = encode_insn(OP_JZ, a, 0u, 0u, new_rel);
                else code[base + pc] = encode_insn(OP_TBZ, a, b, c ^ 1u, new_rel);
                code[base + pc + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            }
            changed = true;
            pc += 2u;
            continue;
        }
        pc++;
    }
    if (changed) live = opt_compact_nops(code, base, live, old_to_new);
    return live;
}

__attribute__((noinline))
static uint opt_sroa_readonly_box_alloca(
    device ulong*  code,
    uint           base,
    uint           live,
    uint           param_count,
    thread ushort* old_to_new
) {
    if (live < 4u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];
    opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
    bool changed = false;
    uint entry_end = live;
    for (uint pc = 0u; pc < live; pc++) {
        if (pc > 0u && opt_is_bit(tgt_bits, pc)) { entry_end = pc; break; }
        uint op = opt_op(code[base + pc]);
        if (opt_sr_is_branch(op) || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) {
            entry_end = pc; break;
        }
    }
    uint ap = 0u;
    while (ap + 2u < entry_end) {
        ulong w0 = code[base + ap];
        ulong w1 = code[base + ap + 1u];
        ulong w2 = code[base + ap + 2u];
        uint ra = opt_a(w0), val = opt_b(w1);
        if (opt_op(w0) == OP_ALLOCA && opt_imm(w0) == 8 && ra >= param_count &&
            opt_op(w1) == OP_STORE64 && opt_a(w1) == ra && val != ra && opt_imm(w1) == 0 &&
            opt_op(w2) == OP_MOV && opt_a(w2) == val && opt_b(w2) == ra) {
            bool ok = !opt_is_bit(tgt_bits, 0u);
            if (ok) {
                for (uint j = 0u; j < live; j++) {
                    ulong jw = code[base + j];
                    if (opt_sr_is_branch(opt_op(jw)) && int(j) + opt_imm(jw) <= int(ap) + 2) {
                        ok = false; break;
                    }
                }
            }
            if (ok && !opt_is_dead_from(code, base, live, leader_bits, ap + 3u, ra)) ok = false;
            if (ok) {
                for (uint q = ap + 3u; q < live; q++) {
                    ulong qw = code[base + q];
                    uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw);
                    if (opt_sr_modifies_reg(qw, val)) { ok = false; break; }
                    if (opt_insn_reads(qw, val) && !(qop == OP_LOAD64 && qb == val && opt_imm(qw) == 0 && qa != val)) {
                        ok = false; break;
                    }
                }
            }
            if (ok) {
                code[base + ap] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                code[base + ap + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                code[base + ap + 2u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                for (uint q = ap + 3u; q < live; q++) {
                    ulong qw = code[base + q];
                    if (opt_op(qw) == OP_LOAD64 && opt_b(qw) == val && opt_imm(qw) == 0) {
                        code[base + q] = encode_insn(OP_MOV, opt_a(qw), val, 0u, 0);
                    }
                }
                for (uint q = ap + 3u; q < live; q++) {
                    ulong qw = code[base + q];
                    uint qa = opt_a(qw);
                    if (opt_op(qw) == OP_MOV && opt_b(qw) == val && qa != val) {
                        uint end_m = live;
                        bool redef_qa = false;
                        bool can_fwd = true;
                        for (uint m = q + 1u; m < live; m++) {
                            if (opt_is_bit(tgt_bits, m)) { end_m = m; break; }
                            ulong mw = code[base + m];
                            uint mop = opt_op(mw), ma = opt_a(mw);
                            if (mop == OP_CALL || mop == OP_EXTERN_CALL) {
                                if (opt_insn_reads(mw, qa)) can_fwd = false;
                                end_m = m; break;
                            }
                            if (mop == OP_LOAD_HI32 && ma == qa) { can_fwd = false; break; }
                            if (opt_sr_modifies_reg(mw, qa)) { redef_qa = true; end_m = m + 1u; break; }
                            if (mop == OP_RET || mop == OP_RET_VOID || mop == OP_TRAP) {
                                redef_qa = true; end_m = m + 1u; break;
                            }
                            if (opt_sr_is_branch(mop)) {
                                if (opt_insn_reads(mw, qa)) can_fwd = false;
                                end_m = m; break;
                            }
                        }
                        if (can_fwd && (redef_qa || (end_m <= live && opt_is_dead_from(code, base, live, leader_bits, end_m, qa)))) {
                            for (uint m = q + 1u; m < end_m; m++) {
                                code[base + m] = opt_replace_reg_reads(code[base + m], qa, val);
                            }
                            code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        }
                    }
                }
                changed = true;
                ap += 3u;
                continue;
            }
        }
        ap++;
    }
    if (changed) live = opt_compact_nops(code, base, live, old_to_new);
    return live;
}

inline uint opt_v14_find_def_span(
    device ulong*      code,
    uint               base,
    uint               live,
    thread const uint* leader_bits,
    uint               def_pc,
    uint               blk_end,
    uint               dst
) {
    for (uint m = def_pc + 1u; m < blk_end; m++) {
        ulong mw = code[base + m];
        if (opt_op(mw) == OP_LOAD_HI32 && opt_a(mw) == dst) return 0xFFFFFFFFu;
        if (opt_sr_modifies_reg(mw, dst)) return m + 1u;
    }
    return opt_is_dead_from(code, base, live, leader_bits, blk_end, dst) ? blk_end : 0xFFFFFFFFu;
}

inline void opt_v14_step_consts(
    device ulong*  code,
    uint           base,
    uint           pc,
    uint           blk_end,
    thread ulong&  c_mask,
    thread int*    c_val
) {
    ulong w = code[base + pc];
    uint op = opt_op(w), a = opt_a(w), c = opt_c(w);
    if (op == OP_LOAD_IMM && a < 64u) {
        bool has_hi = (pc + 1u < blk_end) && (opt_op(code[base + pc + 1u]) == OP_LOAD_HI32) &&
                      (opt_a(code[base + pc + 1u]) == a);
        if (has_hi) c_mask &= ~(1UL << a);
        else { c_mask |= (1UL << a); c_val[a] = opt_imm(w); }
        return;
    }
    uint d = opt_insn_def(w);
    if (d < 64u) c_mask &= ~(1UL << d);
    if (op == OP_LOAD_HI32 && a < 64u) c_mask &= ~(1UL << a);
    else if (op == OP_LDP64) {
        if (a < 64u) c_mask &= ~(1UL << a);
        if (c < 64u) c_mask &= ~(1UL << c);
    }
}

inline bool opt_v14_madd_key(
    ulong             w,
    ulong             c_mask,
    thread const int* c_val,
    thread uint&      out_a,
    thread uint&      out_idx,
    thread int&       out_stride,
    thread uint&      out_br
) {
    if (opt_op(w) != OP_MADD) return false;
    uint a = opt_a(w), b = opt_b(w), c = opt_c(w);
    uint br = as_type<uint>(opt_imm(w)) & 0xFFu;
    bool b_c = (b < 64u) && (((c_mask >> b) & 1UL) != 0UL);
    bool c_c = (c < 64u) && (((c_mask >> c) & 1UL) != 0UL);
    uint idx = 0u;
    int stride = 0;
    if (b_c && !c_c) { idx = c; stride = c_val[b]; }
    else if (c_c && !b_c) { idx = b; stride = c_val[c]; }
    else return false;
    if (stride == 0 || idx == br || a == idx || a == br) return false;
    out_a = a; out_idx = idx; out_stride = stride; out_br = br;
    return true;
}

__attribute__((noinline))
static uint opt_cse_madd_base_ptrs(
    device ulong*  code,
    uint           base,
    uint           live,
    thread uint&   max_reg_plus1,
    thread ushort* old_to_new
) {
    if (live < 6u || live > OPT_MAX_FN_INSNS) return live;
    bool fn_has_call = false;
    for (uint pc = 0u; pc < live; pc++) {
        uint op = opt_op(code[base + pc]);
        if (op == OP_CALL || op == OP_EXTERN_CALL) { fn_has_call = true; break; }
    }
    uint reg_cap = fn_has_call ? 15u : 25u;
    uint tgt_bits[64];
    uint leader_bits[64];
    int c_val[64];
    int cv2[64];
    int cv3[64];

    for (uint round = 0u; round < 4u; round++) {
        if (max_reg_plus1 >= reg_cap || live < 6u) break;
        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
        bool did_cse = false;
        uint blk_start = 0u;
        while (blk_start < live && !did_cse) {
            uint blk_end = blk_start;
            while (blk_end < live) {
                if (blk_end > blk_start && opt_is_bit(tgt_bits, blk_end)) break;
                uint op = opt_op(code[base + blk_end]);
                if (opt_sr_is_branch(op) || op == OP_CALL || op == OP_EXTERN_CALL ||
                    op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) break;
                blk_end++;
            }
            if (blk_end >= blk_start + 5u) {
                ulong c_mask = 0UL;
                for (uint r = 0u; r < 64u; r++) c_val[r] = 0;
                for (uint p = blk_start; p < blk_end; p++) {
                    ulong pw = code[base + p];
                    uint a = 0u, idx = 0u, br = 0u;
                    int stride = 0;
                    if (opt_v14_madd_key(pw, c_mask, c_val, a, idx, stride, br)) {
                        uint end0 = opt_v14_find_def_span(code, base, live, leader_bits, p, blk_end, a);
                        if (end0 != 0xFFFFFFFFu) {
                            ulong cm2 = c_mask & ~((a < 64u) ? (1UL << a) : 0UL);
                            for (uint r = 0u; r < 64u; r++) cv2[r] = c_val[r];
                            uint match_cnt = 0u;
                            uint stop_pc = blk_end;
                            for (uint q = p + 1u; q < blk_end; q++) {
                                ulong qw = code[base + q];
                                if (opt_sr_modifies_reg(qw, idx) || opt_sr_modifies_reg(qw, br)) {
                                    stop_pc = q; break;
                                }
                                uint qa = 0u, qidx = 0u, qbr = 0u;
                                int qstr = 0;
                                if (opt_v14_madd_key(qw, cm2, cv2, qa, qidx, qstr, qbr) &&
                                    qidx == idx && qstr == stride && qbr == br &&
                                    opt_v14_find_def_span(code, base, live, leader_bits, q, blk_end, qa) != 0xFFFFFFFFu) {
                                    match_cnt++;
                                }
                                opt_v14_step_consts(code, base, q, blk_end, cm2, cv2);
                            }
                            if (match_cnt >= 1u) {
                                uint hreg = max_reg_plus1;
                                max_reg_plus1++;
                                ulong cm3 = c_mask & ~((a < 64u) ? (1UL << a) : 0UL);
                                for (uint r = 0u; r < 64u; r++) cv3[r] = c_val[r];
                                code[base + p] = encode_insn(OP_MADD, hreg, opt_b(pw), opt_c(pw), opt_imm(pw));
                                for (uint m = p + 1u; m < end0; m++) {
                                    code[base + m] = opt_replace_reg_reads(code[base + m], a, hreg);
                                }
                                for (uint q = p + 1u; q < stop_pc; q++) {
                                    ulong qw = code[base + q];
                                    uint qa = 0u, qidx = 0u, qbr = 0u;
                                    int qstr = 0;
                                    if (opt_v14_madd_key(qw, cm3, cv3, qa, qidx, qstr, qbr) &&
                                        qidx == idx && qstr == stride && qbr == br) {
                                        uint end_q = opt_v14_find_def_span(code, base, live, leader_bits, q, blk_end, qa);
                                        if (end_q != 0xFFFFFFFFu) {
                                            code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                                            for (uint m = q + 1u; m < end_q; m++) {
                                                code[base + m] = opt_replace_reg_reads(code[base + m], qa, hreg);
                                            }
                                        }
                                    }
                                    opt_v14_step_consts(code, base, q, blk_end, cm3, cv3);
                                }
                                for (uint q = blk_start; q < blk_end; q++) {
                                    ulong qw = code[base + q];
                                    uint qop = opt_op(qw), qa = opt_a(qw);
                                    if (qop == OP_LOAD_IMM) {
                                        bool has_hi = (q + 1u < live) && !opt_is_bit(tgt_bits, q + 1u) &&
                                                      (opt_op(code[base + q + 1u]) == OP_LOAD_HI32) &&
                                                      (opt_a(code[base + q + 1u]) == qa);
                                        if (!has_hi && q + 1u < live && opt_is_dead_from(code, base, live, leader_bits, q + 1u, qa)) {
                                            code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                                        }
                                    }
                                }
                                did_cse = true;
                                break;
                            }
                        }
                    }
                    opt_v14_step_consts(code, base, p, blk_end, c_mask, c_val);
                }
            }
            blk_start = (blk_end < live) ? (blk_end + 1u) : live;
        }
        if (!did_cse) break;
        live = opt_compact_nops(code, base, live, old_to_new);
    }
    return live;
}
