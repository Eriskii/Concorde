// Opt v14 CFG & loop passes (1:1 mirror of `pass_post_v14_cfg.rs`):
// - 14-F1: Post-LICM constant-branch folding (entry single-def `LOAD_IMM` vs straight-line `LOAD_IMM`).
// - 14-F2: Dominating incoming-edge redundant `OP_CMP_JZ` elimination (`quicksort`).
// - 14-F3: Post-loop monotonic sub-IV `OP_BOUNDS_CHK` elimination (`quicksort` Lomuto pivot swap).
// - 14-F4: Tail-recursion loop invariant `OP_LDP64` + `OP_BOUNDS_CHK` backedge retargeting.

inline bool opt_v14_all_incoming_prove_cmp(
    device ulong* code,
    uint          base,
    uint          live,
    uint          l_pc,
    uint          a,
    uint          b,
    uint          fl
) {
    if (l_pc == 0u) return false;
    uint edge_cnt = 0u;
    ulong pw = code[base + l_pc - 1u];
    uint pop = opt_op(pw), pa = opt_a(pw), pb = opt_b(pw), pfl = opt_c(pw);
    if (pop != OP_JMP && pop != OP_RET && pop != OP_RET_VOID && pop != OP_TRAP) {
        bool fall_ok = (pop == OP_CMP_JZ) && (pa == a) && (pb == b) &&
            (pfl == fl || (((pfl & CMP_FLAG_JNZ) != 0u) && ((pfl & ~CMP_FLAG_JNZ) == (fl ^ 1u))));
        if (!fall_ok) return false;
        edge_cnt++;
    }
    for (uint j = 0u; j < live; j++) {
        ulong jw = code[base + j];
        uint jop = opt_op(jw);
        if (opt_sr_is_branch(jop) && int(j) + opt_imm(jw) == int(l_pc)) {
            uint jfl = opt_c(jw);
            bool br_ok = (jop == OP_CMP_JZ) && (opt_a(jw) == a) && (opt_b(jw) == b) &&
                (jfl == (fl | CMP_FLAG_JNZ) || (((jfl & CMP_FLAG_JNZ) == 0u) && (jfl == (fl ^ 1u))));
            if (!br_ok) return false;
            edge_cnt++;
        }
    }
    return edge_cnt > 0u;
}

inline bool opt_v14_eval_int_cmp(long va, long vb, uint cc, bool uns) {
    if (uns) {
        ulong ua = as_type<ulong>(va), ub = as_type<ulong>(vb);
        if (cc == CMP_COND_EQ) return ua == ub;
        if (cc == CMP_COND_NE) return ua != ub;
        if (cc == CMP_COND_LT) return ua < ub;
        if (cc == CMP_COND_GE) return ua >= ub;
        if (cc == CMP_COND_LE) return ua <= ub;
        return ua > ub;
    }
    if (cc == CMP_COND_EQ) return va == vb;
    if (cc == CMP_COND_NE) return va != vb;
    if (cc == CMP_COND_LT) return va < vb;
    if (cc == CMP_COND_GE) return va >= vb;
    if (cc == CMP_COND_LE) return va <= vb;
    return va > vb;
}

__attribute__((noinline))
static uint opt_post_v14_quicksort_and_const_br(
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

    uchar def_cnt[64];
    ushort sdef_pc[64];
    int sdef_val[64];
    uint entry_end = live;
    for (uint pc = 0u; pc < live; pc++) {
        if (pc > 0u && opt_is_bit(tgt_bits, pc)) { entry_end = pc; break; }
        uint op = opt_op(code[base + pc]);
        if (opt_sr_is_branch(op) || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) {
            entry_end = pc; break;
        }
    }
    for (uint r = 0u; r < 64u; r++) {
        def_cnt[r] = (r < param_count) ? 2 : 0;
        sdef_pc[r] = 0;
        sdef_val[r] = 0;
    }
    for (uint pc = 0u; pc < live; pc++) {
        ulong w = code[base + pc];
        uint op = opt_op(w), a = opt_a(w), c = opt_c(w);
        int imm = opt_imm(w);
        if (op == OP_LOAD_HI32) {
            if (a < 64u) def_cnt[a] = 2;
        } else if (op == OP_LDP64) {
            if (a < 64u) def_cnt[a] = 2;
            if (c < 64u) def_cnt[c] = 2;
        } else {
            uint d = opt_insn_def(w);
            if (d < 64u) {
                if (def_cnt[d] == 0 && op == OP_LOAD_IMM && pc < entry_end) {
                    def_cnt[d] = 1;
                    sdef_pc[d] = ushort(pc);
                    sdef_val[d] = imm;
                } else {
                    def_cnt[d] = 2;
                }
            }
        }
    }

    bool changed = false;
    for (uint pc = 1u; pc < live; pc++) {
        ulong w = code[base + pc];
        uint op = opt_op(w), a = opt_a(w), b = opt_b(w), fl = opt_c(w);
        int imm = opt_imm(w);
        if (op != OP_CMP_JZ || (fl & CMP_FLAG_FLOAT) != 0u) continue;
        bool a_ok = (a < 64u) && (def_cnt[a] == 1) && (uint(sdef_pc[a]) < pc);
        long a_val = a_ok ? long(sdef_val[a]) : 0L;
        bool b_ok = ((fl & CMP_FLAG_IMM8) != 0u) || ((b < 64u) && (def_cnt[b] == 1) && (uint(sdef_pc[b]) < pc));
        long b_val = ((fl & CMP_FLAG_IMM8) != 0u)
            ? (((fl & CMP_FLAG_IMM_SH12) != 0u) ? (long(b) << 12) : long(b))
            : (b_ok ? long(sdef_val[b]) : 0L);
        if (!opt_is_bit(tgt_bits, pc)) {
            bool a_mod = false;
            bool b_mod = (fl & CMP_FLAG_IMM8) != 0u;
            for (uint k = 0u; k < pc; k++) {
                uint p = (pc - 1u) - k;
                ulong pw = code[base + p];
                uint pop = opt_op(pw), pa = opt_a(pw);
                if (opt_sr_is_branch(pop) || pop == OP_RET || pop == OP_RET_VOID || pop == OP_TRAP) break;
                if (!a_mod && !a_ok && pop == OP_LOAD_IMM && pa == a) {
                    bool has_hi = (p + 1u < pc) && (opt_op(code[base + p + 1u]) == OP_LOAD_HI32) &&
                                  (opt_a(code[base + p + 1u]) == a);
                    if (!has_hi) { a_ok = true; a_val = long(opt_imm(pw)); }
                    a_mod = true;
                } else if (opt_sr_modifies_reg(pw, a)) {
                    a_mod = true;
                }
                if (!b_mod && !b_ok && pop == OP_LOAD_IMM && pa == b) {
                    bool has_hi = (p + 1u < pc) && (opt_op(code[base + p + 1u]) == OP_LOAD_HI32) &&
                                  (opt_a(code[base + p + 1u]) == b);
                    if (!has_hi) { b_ok = true; b_val = long(opt_imm(pw)); }
                    b_mod = true;
                } else if ((fl & CMP_FLAG_IMM8) == 0u && opt_sr_modifies_reg(pw, b)) {
                    b_mod = true;
                }
                if (opt_is_bit(tgt_bits, p)) break;
            }
        }
        if (a_ok && b_ok) {
            bool cond_t = opt_v14_eval_int_cmp(a_val, b_val, fl & 7u, (fl & CMP_FLAG_UNSIGNED) != 0u);
            bool taken = ((fl & CMP_FLAG_JNZ) != 0u) ? cond_t : !cond_t;
            code[base + pc] = taken ? encode_insn(OP_JMP, 0u, 0u, 0u, imm) : encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            changed = true;
            continue;
        }
        if ((fl & (CMP_FLAG_IMM8 | CMP_FLAG_JNZ)) == 0u) {
            uint l_pc = pc;
            bool ab_clean = true;
            if (!opt_is_bit(tgt_bits, pc)) {
                for (uint k = 0u; k < pc; k++) {
                    uint p = (pc - 1u) - k;
                    ulong pw = code[base + p];
                    uint pop = opt_op(pw);
                    if (opt_sr_is_branch(pop) || pop == OP_RET || pop == OP_RET_VOID || pop == OP_TRAP) {
                        l_pc = p + 1u; break;
                    }
                    if (opt_sr_modifies_reg(pw, a) || opt_sr_modifies_reg(pw, b)) { ab_clean = false; break; }
                    if (opt_is_bit(tgt_bits, p)) { l_pc = p; break; }
                    if (p == 0u) { ab_clean = false; break; }
                }
            }
            if (ab_clean && l_pc > 0u && opt_v14_all_incoming_prove_cmp(code, base, live, l_pc, a, b, fl)) {
                code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                changed = true;
            }
        }
    }
    if (changed) {
        live = opt_compact_nops(code, base, live, old_to_new);
        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);
    }

    bool bce_changed = false;
    uint mod_after[8];
    for (uint back = 2u; back + 1u < live; back++) {
        ulong bw = code[base + back];
        uint bop = opt_op(bw), iv = opt_a(bw), hi_r = opt_b(bw), bfl = opt_c(bw);
        int bimm = opt_imm(bw);
        if (bop != OP_CMP_JZ || (bfl & (CMP_FLAG_FLOAT | CMP_FLAG_IMM8)) != 0u ||
            (bfl & CMP_FLAG_JNZ) == 0u || (bfl & CMP_FLAG_UNSIGNED) == 0u || (bfl & 7u) != CMP_COND_LT) continue;
        int body_i = int(back) + bimm;
        if (body_i < 1 || uint(body_i) >= back) continue;
        uint body = uint(body_i);
        ulong iw = code[base + back - 1u];
        if (opt_op(iw) != OP_ADD_IMM || opt_a(iw) != iv || opt_b(iw) != iv || opt_imm(iw) != 1) continue;
        bool loop_ok = true;
        for (uint q = body; q + 1u < back; q++) {
            ulong qw = code[base + q];
            if (opt_sr_modifies_reg(qw, iv) || opt_sr_modifies_reg(qw, hi_r)) { loop_ok = false; break; }
            if (opt_sr_is_branch(opt_op(qw)) && opt_imm(qw) <= 0) { loop_ok = false; break; }
        }
        if (!loop_ok) continue;
        uint pre_end = body;
        ulong hw = code[base + body - 1u];
        if (opt_op(hw) == OP_CMP_JZ && opt_a(hw) == iv && opt_b(hw) == hi_r &&
            opt_c(hw) == (bfl ^ CMP_FLAG_JNZ) && int(body - 1u) + opt_imm(hw) == int(back) + 1) {
            pre_end = body - 1u;
        }
        for (uint j = 0u; j < live; j++) {
            if (j == back || (j >= pre_end && j <= back)) continue;
            ulong jw = code[base + j];
            if (opt_sr_is_branch(opt_op(jw))) {
                int t = int(j) + opt_imm(jw);
                if (t >= int(body) && t <= int(back)) { loop_ok = false; break; }
            }
        }
        if (!loop_ok) continue;
        uint iv_init_reg = 0xFFu;
        long iv_init_imm = -1L;
        uint len_reg = 0xFFu;
        bool iv_seen = false;
        for (uint mi = 0u; mi < 8u; mi++) mod_after[mi] = 0u;
        uint pre_l = 0u;
        for (uint k = 0u; k < pre_end; k++) {
            uint p = (pre_end - 1u) - k;
            ulong pw = code[base + p];
            uint op = opt_op(pw), a = opt_a(pw), b = opt_b(pw), c = opt_c(pw);
            int imm = opt_imm(pw);
            if (opt_sr_is_branch(op) || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) { pre_l = p + 1u; break; }
            if (!iv_seen) {
                if (op == OP_MOV && a == iv && !opt_is_bit(mod_after, b)) { iv_init_reg = b; iv_seen = true; }
                else if (op == OP_LOAD_IMM && a == iv && imm >= 0) { iv_init_imm = long(imm); iv_seen = true; }
                else if (opt_sr_modifies_reg(pw, iv)) { iv_seen = true; }
            }
            if (op == OP_BOUNDS_CHK && c == 0u && a == hi_r && !opt_is_bit(mod_after, hi_r)) {
                if (len_reg == 0xFFu && !opt_is_bit(mod_after, b)) len_reg = b;
            }
            uint d = opt_insn_def(pw);
            if (d < 256u) opt_set_bit(mod_after, d);
            if (op == OP_LOAD_HI32) opt_set_bit(mod_after, a);
            else if (op == OP_LDP64) opt_set_bit(mod_after, c);
            if (opt_is_bit(tgt_bits, p)) { pre_l = p; break; }
        }
        if (len_reg == 0xFFu || (iv_init_reg == 0xFFu && iv_init_imm < 0L)) continue;
        bool len_inv = true;
        for (uint q = body; q < back; q++) {
            if (opt_sr_modifies_reg(code[base + q], len_reg)) { len_inv = false; break; }
        }
        if (!len_inv) continue;
        bool init_le_hi = (iv_init_imm == 0L) ||
            (iv_init_reg != 0xFFu && pre_l > 0u && !opt_is_bit(mod_after, iv_init_reg) && !opt_is_bit(mod_after, hi_r) &&
             opt_v14_all_incoming_prove_cmp(code, base, live, pre_l, iv_init_reg, hi_r, CMP_COND_LT | CMP_FLAG_UNSIGNED));
        if (!init_le_hi) continue;
        for (uint q = back + 1u; q < live; q++) {
            if (opt_is_bit(tgt_bits, q)) break;
            ulong qw = code[base + q];
            uint qop = opt_op(qw), sub_r = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
            if (qop == OP_BOUNDS_CHK && qc == 0u && qb == len_reg && sub_r != iv) {
                bool sub_ok = false;
                bool init_mod = false;
                for (uint k = 0u; k < pre_end; k++) {
                    uint p = (pre_end - 1u) - k;
                    ulong pw = code[base + p];
                    uint op = opt_op(pw), a = opt_a(pw), b = opt_b(pw);
                    int imm = opt_imm(pw);
                    if (opt_sr_is_branch(op) || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) break;
                    if (op == OP_MOV && a == sub_r) {
                        if ((iv_init_reg != 0xFFu && b == iv_init_reg && !init_mod) || b == iv) sub_ok = true;
                        break;
                    } else if (op == OP_LOAD_IMM && a == sub_r && iv_init_imm >= 0L && long(imm) == iv_init_imm) {
                        sub_ok = true; break;
                    } else if (opt_sr_modifies_reg(pw, sub_r)) {
                        break;
                    }
                    if (iv_init_reg != 0xFFu && opt_sr_modifies_reg(pw, iv_init_reg)) init_mod = true;
                    if (opt_is_bit(tgt_bits, p)) break;
                }
                if (sub_ok) {
                    bool defs_ok = true;
                    for (uint m = back + 1u; m < q; m++) {
                        if (opt_sr_modifies_reg(code[base + m], sub_r)) { defs_ok = false; break; }
                    }
                    uint def_c = 0u;
                    for (uint m = body; m + 1u < back; m++) {
                        ulong mw = code[base + m];
                        if (opt_sr_modifies_reg(mw, sub_r)) {
                            def_c++;
                            if (def_c > 1u || opt_op(mw) != OP_ADD_IMM || opt_a(mw) != sub_r ||
                                opt_b(mw) != sub_r || opt_imm(mw) != 1) {
                                defs_ok = false; break;
                            }
                        }
                    }
                    if (defs_ok) {
                        code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        bce_changed = true;
                    }
                }
            }
            if (opt_sr_is_branch(qop) || qop == OP_CALL || qop == OP_EXTERN_CALL ||
                qop == OP_RET || qop == OP_RET_VOID || qop == OP_TRAP) break;
            if (opt_sr_modifies_reg(qw, len_reg)) break;
        }
    }
    if (bce_changed) live = opt_compact_nops(code, base, live, old_to_new);
    return live;
}

__attribute__((noinline))
static void opt_hoist_tail_loop_ldp_bce(
    device ulong* code,
    uint          base,
    uint          live,
    uint          fn_old_pc,
    uint          param_count,
    thread uint&  max_reg_plus1
) {
    if (live < 5u || live > OPT_MAX_FN_INSNS || param_count == 0u) return;
    uint tgt_bits[64];
    uint leader_bits[64];
    opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);

    for (uint back = 3u; back < live; back++) {
        ulong bw = code[base + back];
        uint bop = opt_op(bw), ba = opt_a(bw), bb = opt_b(bw), bc = opt_c(bw);
        int bimm = opt_imm(bw);
        if ((bop != OP_JMP && bop != OP_CMP_JZ) || bimm >= -2) continue;
        int h_i = int(back) + bimm;
        if (h_i < 0 || uint(h_i) + 2u >= back) continue;
        uint h = uint(h_i);
        ulong hw = code[base + h];
        uint ptr = opt_a(hw), param = opt_b(hw), len_r = opt_c(hw);
        if (opt_op(hw) != OP_LDP64 || opt_imm(hw) != 0 || param >= param_count || ptr == param || len_r == param) continue;
        if (opt_is_bit(tgt_bits, h + 1u)) continue;
        uint skip = 1u;
        uint chk_hi = 0xFFu;
        ulong nw = code[base + h + 1u];
        if (opt_op(nw) == OP_BOUNDS_CHK && opt_c(nw) == 0u && opt_b(nw) == len_r && !opt_is_bit(tgt_bits, h + 2u)) {
            skip = 2u;
            chk_hi = opt_a(nw);
        }
        bool param_ro = true;
        for (uint q = 0u; q < live; q++) {
            ulong qw = code[base + q];
            uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
            int qimm = opt_imm(qw);
            if (opt_sr_modifies_reg(qw, param)) { param_ro = false; break; }
            if (opt_insn_reads(qw, param)) {
                bool ok_use = (qop == OP_LDP64 && qb == param && qimm == 0) ||
                              (qop == OP_LOAD64 && qb == param && (qimm == 0 || qimm == 8)) ||
                              (qop == OP_CALL && as_type<uint>(qimm) == fn_old_pc && qc > param && qa != param);
                if (!ok_use && qop == OP_MOV && qb == param && qa != param) {
                    bool mv_ok = false;
                    for (uint m = q + 1u; m < live; m++) {
                        if (opt_is_bit(tgt_bits, m)) break;
                        ulong mw = code[base + m];
                        uint mop = opt_op(mw), ma = opt_a(mw), mb = opt_b(mw), mc = opt_c(mw);
                        int mimm = opt_imm(mw);
                        if (opt_insn_reads(mw, qa)) {
                            if (!(mop == OP_CALL && as_type<uint>(mimm) == fn_old_pc && mc > param && mb + param == qa)) {
                                break;
                            }
                            if (ma == qa || opt_is_dead_from(code, base, live, leader_bits, m + 1u, qa)) {
                                mv_ok = true; break;
                            }
                        } else if (opt_sr_modifies_reg(mw, qa)) {
                            mv_ok = true; break;
                        } else if (mop == OP_CMP_JZ && mimm == 2 && m + 2u <= live &&
                                   opt_is_dead_from(code, base, live, leader_bits, m + 2u, qa)) {
                            continue;
                        } else if (opt_sr_is_branch(mop) || mop == OP_RET || mop == OP_RET_VOID || mop == OP_TRAP) {
                            break;
                        }
                    }
                    ok_use = mv_ok;
                }
                if (!ok_use) { param_ro = false; break; }
            }
        }
        if (!param_ro) continue;
        bool loop_ok = true;
        bool len_mod = false;
        uint first_ptr_mod = 0xFFFFFFFFu;
        uint last_ptr_read = 0u;
        for (uint q = h + skip; q <= back; q++) {
            ulong qw = code[base + q];
            uint qop = opt_op(qw);
            if (qop == OP_EXTERN_CALL || (qop == OP_CALL && as_type<uint>(opt_imm(qw)) != fn_old_pc)) {
                loop_ok = false; break;
            }
            if (first_ptr_mod == 0xFFFFFFFFu) {
                if (opt_insn_reads(qw, ptr)) {
                    if (qop == OP_CALL) { loop_ok = false; break; }
                    last_ptr_read = q;
                }
                if (opt_sr_modifies_reg(qw, ptr)) {
                    if (opt_insn_reads(qw, ptr)) { loop_ok = false; break; }
                    first_ptr_mod = q;
                }
            }
            if (chk_hi != 0xFFu && opt_sr_modifies_reg(qw, chk_hi)) { loop_ok = false; break; }
            if (opt_sr_modifies_reg(qw, len_r)) len_mod = true;
        }
        if (!loop_ok) continue;
        if (len_mod && !opt_is_dead_from(code, base, live, leader_bits, h + skip, len_r)) continue;
        for (uint j = h; j < live; j++) {
            if (j == back) continue;
            ulong jw = code[base + j];
            if (opt_sr_is_branch(opt_op(jw)) && int(j) + opt_imm(jw) == int(h)) {
                loop_ok = false; break;
            }
        }
        if (!loop_ok) continue;
        if (first_ptr_mod != 0xFFFFFFFFu) {
            if (max_reg_plus1 >= 15u || last_ptr_read < h + skip) continue;
            if (!opt_is_dead_from(code, base, live, leader_bits, last_ptr_read + 1u, ptr)) continue;
            bool back_into_span = false;
            for (uint j = last_ptr_read + 1u; j < live; j++) {
                if (j == back) continue;
                ulong jw = code[base + j];
                if (opt_sr_is_branch(opt_op(jw))) {
                    int t = int(j) + opt_imm(jw);
                    if (t >= int(h) && t <= int(last_ptr_read)) { back_into_span = true; break; }
                }
            }
            if (back_into_span) continue;
            uint h_ptr = max_reg_plus1;
            max_reg_plus1++;
            code[base + h] = encode_insn(OP_LDP64, h_ptr, param, len_r, 0);
            for (uint q = h + skip; q <= last_ptr_read; q++) {
                code[base + q] = opt_replace_reg_reads(code[base + q], ptr, h_ptr);
            }
        }
        code[base + back] = encode_insn(bop, ba, bb, bc, int(h + skip) - int(back));
    }
}
