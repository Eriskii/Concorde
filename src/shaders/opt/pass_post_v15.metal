// Opt v15 post-SROA straight-line, FP, LICM, and gap-LDP64 passes (1:1 mirror of `pass_post_v15.rs`):
// - 15-B: Post-SROA basic-block copy propagation (`MOV dst, src` -> `STORE64`/`STP64`/ALU) + dead/self-`MOV` elim.
// - 15-C: IEEE-754 bit-exact `FMUL x, 2.0` -> `FADD x, x` strength reduction + dead constant cleanup.
// - 15-D: Zero-growth in-place loop-invariant hoisting (innermost-first: 64-bit FP consts, non-zero `LOAD_IMM`
//         w/ constant-reg reuse, invariant `MADD`/`ADD_SHL`/`ADD`/`SUB`/`MUL`, & store-free loop `LOAD64`).
// - 15-E: Basic-block gap-aware `LOAD64` pair fusion -> 1-insn `OP_LDP64` across pure non-clobbering ALU.

constant int OPT_V15_F64_TWO_HI32 = 1073741824; // 0x40000000: IEEE-754 +2.0

inline bool opt_v15_is_store_or_call(uint op) {
    return op == OP_STORE64 || op == OP_STORE8 || op == OP_STP64 ||
           op == OP_STORE_IDX64 || op == OP_STORE_IDX8 || op == OP_CALL || op == OP_EXTERN_CALL;
}

inline void opt_v15_invalidate_alias(thread ulong& valid, thread const uchar* alias, uint r) {
    if (r < 64u) valid &= ~(1UL << r);
    for (uint k = 0u; k < 64u; k++) {
        if (((valid >> k) & 1UL) != 0UL && uint(alias[k]) == r) {
            valid &= ~(1UL << k);
        }
    }
}

__attribute__((noinline))
static uint opt_post_v15_copy_prop(
    device ulong*  code,
    uint           base,
    uint           live,
    thread ushort* old_to_new
) {
    if (live < 2u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];
    opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);

    ulong alias_valid = 0UL;
    uchar alias_src[64];
    for (uint k = 0u; k < 64u; k++) alias_src[k] = 0;
    bool changed = false;

    for (uint pc = 0u; pc < live; pc++) {
        if (opt_is_bit(leader_bits, pc)) alias_valid = 0UL;
        ulong w = code[base + pc];
        uint op = opt_op(w);
        if (op == OP_NOP) continue;
        if (op == OP_CALL || op == OP_EXTERN_CALL) {
            alias_valid = 0UL;
            continue;
        }
        if (op != OP_LOAD_HI32) {
            ulong nw = w;
            for (uint k = 0u; k < 64u; k++) {
                if (((alias_valid >> k) & 1UL) != 0UL && opt_insn_reads(nw, k)) {
                    nw = opt_replace_reg_reads(nw, k, uint(alias_src[k]));
                }
            }
            if (nw != w) {
                w = nw;
                code[base + pc] = w;
                changed = true;
            }
        }
        uint op2 = opt_op(w), a2 = opt_a(w), b2 = opt_b(w), c2 = opt_c(w);
        if (op2 == OP_MOV) {
            if (a2 == b2) {
                code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                changed = true;
                continue;
            }
            uint src = (b2 < 64u && ((alias_valid >> b2) & 1UL) != 0UL) ? uint(alias_src[b2]) : b2;
            opt_v15_invalidate_alias(alias_valid, alias_src, a2);
            if (a2 < 64u && src < 64u && a2 != src) {
                alias_valid |= (1UL << a2);
                alias_src[a2] = uchar(src);
            }
        } else if (opt_sr_is_branch(op2) || op2 == OP_RET || op2 == OP_RET_VOID || op2 == OP_TRAP) {
            alias_valid = 0UL;
        } else {
            uint dr = opt_insn_def(w);
            if (dr != 0xFFu) opt_v15_invalidate_alias(alias_valid, alias_src, dr);
            if (op2 == OP_LOAD_HI32) {
                opt_v15_invalidate_alias(alias_valid, alias_src, a2);
            } else if (op2 == OP_LDP64) {
                opt_v15_invalidate_alias(alias_valid, alias_src, a2);
                opt_v15_invalidate_alias(alias_valid, alias_src, c2);
            }
        }
    }

    for (uint pc = 0u; pc < live; pc++) {
        ulong w = code[base + pc];
        if (opt_op(w) == OP_MOV && (opt_a(w) == opt_b(w) || opt_is_dead_from(code, base, live, leader_bits, pc + 1u, opt_a(w)))) {
            code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            changed = true;
        }
    }
    if (changed) live = opt_compact_nops(code, base, live, old_to_new);
    return live;
}

__attribute__((noinline))
static uint opt_fmul_two_to_fadd(
    device ulong*  code,
    uint           base,
    uint           live,
    thread ushort* old_to_new
) {
    if (live < 3u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    uint leader_bits[64];
    opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);

    uchar def_cnt[64];
    for (uint k = 0u; k < 64u; k++) def_cnt[k] = 0;
    ulong global_two = 0UL;
    uint pc = 0u;
    while (pc < live) {
        ulong w = code[base + pc];
        uint op = opt_op(w), a = opt_a(w), c = opt_c(w);
        int imm = opt_imm(w);
        if (op == OP_LOAD_IMM && imm == 0 && a < 64u && pc + 1u < live && !opt_is_bit(tgt_bits, pc + 1u)) {
            ulong w1 = code[base + pc + 1u];
            if (opt_op(w1) == OP_LOAD_HI32 && opt_a(w1) == a && opt_imm(w1) == OPT_V15_F64_TWO_HI32) {
                if (def_cnt[a] == 0) {
                    def_cnt[a] = 1;
                    global_two |= (1UL << a);
                } else {
                    def_cnt[a] = 2;
                    global_two &= ~(1UL << a);
                }
                pc += 2u;
                continue;
            }
        }
        uint d = opt_insn_def(w);
        if (d < 64u) { def_cnt[d] = 2; global_two &= ~(1UL << d); }
        if (op == OP_LOAD_HI32 && a < 64u) {
            def_cnt[a] = 2; global_two &= ~(1UL << a);
        } else if (op == OP_LDP64) {
            if (a < 64u) { def_cnt[a] = 2; global_two &= ~(1UL << a); }
            if (c < 64u) { def_cnt[c] = 2; global_two &= ~(1UL << c); }
        }
        pc++;
    }

    bool changed = false;
    ulong blk_two = 0UL;
    pc = 0u;
    while (pc < live) {
        if (opt_is_bit(leader_bits, pc)) blk_two = 0UL;
        ulong w = code[base + pc];
        uint op = opt_op(w), a = opt_a(w), b = opt_b(w), c = opt_c(w);
        int imm = opt_imm(w);
        if (op == OP_LOAD_IMM && imm == 0 && a < 64u && pc + 1u < live && !opt_is_bit(tgt_bits, pc + 1u)) {
            ulong w1 = code[base + pc + 1u];
            if (opt_op(w1) == OP_LOAD_HI32 && opt_a(w1) == a && opt_imm(w1) == OPT_V15_F64_TWO_HI32) {
                blk_two |= (1UL << a);
                pc += 2u;
                continue;
            }
        }
        ulong two_mask = global_two | blk_two;
        if (op == OP_FMUL) {
            if (b < 64u && ((two_mask >> b) & 1UL) != 0UL) {
                code[base + pc] = encode_insn(OP_FADD, a, c, c, 0);
                changed = true;
            } else if (c < 64u && ((two_mask >> c) & 1UL) != 0UL) {
                code[base + pc] = encode_insn(OP_FADD, a, b, b, 0);
                changed = true;
            }
        }
        uint d = opt_insn_def(w);
        if (d < 64u) blk_two &= ~(1UL << d);
        if (op == OP_LOAD_HI32 && a < 64u) {
            blk_two &= ~(1UL << a);
        } else if (op == OP_LDP64) {
            if (a < 64u) blk_two &= ~(1UL << a);
            if (c < 64u) blk_two &= ~(1UL << c);
        }
        pc++;
    }

    if (changed) {
        pc = 0u;
        while (pc + 1u < live) {
            ulong w0 = code[base + pc];
            ulong w1 = code[base + pc + 1u];
            if (opt_op(w0) == OP_LOAD_IMM && opt_imm(w0) == 0 && !opt_is_bit(tgt_bits, pc + 1u) &&
                opt_op(w1) == OP_LOAD_HI32 && opt_a(w1) == opt_a(w0) && opt_imm(w1) == OPT_V15_F64_TWO_HI32 &&
                opt_is_dead_from(code, base, live, leader_bits, pc + 2u, opt_a(w0))) {
                code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                code[base + pc + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                pc += 2u;
                continue;
            }
            pc++;
        }
        live = opt_compact_nops(code, base, live, old_to_new);
    }
    return live;
}

inline uint opt_v15_find_hoist_span(
    device const ulong* code,
    uint                base,
    uint                live,
    thread const uint*  tgt_bits,
    thread const uint*  leader_bits,
    uint                hdr,
    uint                back_pc,
    uint                p,
    uint                ins_len,
    uint                a
) {
    // Returns `span_end` (> 0) if safe, else `0u`.
    for (uint m = p + ins_len; m <= back_pc; m++) {
        if (opt_is_bit(tgt_bits, m)) break;
        ulong mw = code[base + m];
        uint mop = opt_op(mw);
        if (mop == OP_CALL || mop == OP_EXTERN_CALL) {
            if (opt_insn_reads(mw, a)) return 0u;
            break;
        }
        if (mop == OP_LOAD_HI32 && opt_a(mw) == a) return 0u;
        if (opt_sr_modifies_reg(mw, a)) return m + 1u;
        if (opt_sr_is_branch(mop) || mop == OP_RET || mop == OP_RET_VOID || mop == OP_TRAP) {
            if (!opt_insn_reads(mw, a) && opt_is_dead_from(code, base, live, leader_bits, m, a)) {
                return m;
            }
            break;
        }
    }
    for (uint m = hdr; m <= back_pc; m++) {
        if (m >= p && m < p + ins_len) continue;
        ulong mw = code[base + m];
        uint mop = opt_op(mw);
        if ((m < p && opt_insn_reads(mw, a)) || opt_sr_modifies_reg(mw, a) || (mop == OP_LOAD_HI32 && opt_a(mw) == a)) return 0u;
        if ((mop == OP_CALL || mop == OP_EXTERN_CALL) && opt_insn_reads(mw, a)) return 0u;
        if (opt_sr_is_branch(mop)) {
            int t = int(m) + opt_imm(mw);
            if (t < int(hdr) || t > int(back_pc)) {
                if (t >= 0 && uint(t) < live && !opt_is_dead_from(code, base, live, leader_bits, uint(t), a)) {
                    return 0u;
                }
            }
        }
    }
    uint back_op = opt_op(code[base + back_pc]);
    if (back_op != OP_JMP && back_pc + 1u < live &&
        !opt_is_dead_from(code, base, live, leader_bits, back_pc + 1u, a)) {
        return 0u;
    }
    return back_pc + 1u;
}

inline void opt_v15_rotate_hoist(
    device ulong* code,
    uint          base,
    uint          hdr,
    uint          back_pc,
    uint          p,
    ulong         w0,
    ulong         w1,
    uint          ins_len
) {
    uint shift_cnt = p - hdr;
    for (uint k = 0u; k < shift_cnt; k++) {
        uint src = p - 1u - k;
        code[base + src + ins_len] = code[base + src];
    }
    code[base + hdr] = w0;
    if (ins_len == 2u) code[base + hdr + 1u] = w1;
    for (uint q = hdr + ins_len; q <= back_pc; q++) {
        ulong qw = code[base + q];
        uint qop = opt_op(qw);
        if (opt_sr_is_branch(qop) && int(q) + opt_imm(qw) == int(hdr)) {
            code[base + q] = encode_insn(qop, opt_a(qw), opt_b(qw), opt_c(qw), opt_imm(qw) + int(ins_len));
        }
    }
}

__attribute__((noinline))
static uint opt_hoist_loop_inv_v15(
    device ulong*  code,
    uint           base,
    uint           live,
    thread uint&   max_reg_plus1,
    thread ushort* old_to_new
) {
    if (live < 5u || live > OPT_MAX_FN_INSNS) return live;
    bool fn_has_call = false;
    for (uint pc = 0u; pc < live; pc++) {
        uint op = opt_op(code[base + pc]);
        if (op == OP_CALL || op == OP_EXTERN_CALL) { fn_has_call = true; break; }
    }
    uint reg_cap = fn_has_call ? 15u : 25u;
    uint tgt_bits[64];
    uint leader_bits[64];
    bool did_nop = false;

    for (uint round = 0u; round < 16u; round++) {
        opt_sr_build_bits(code, base, live, tgt_bits, leader_bits);

        ushort loop_hdrs[32];
        ushort loop_backs[32];
        uint num_loops = 0u;
        for (uint q = 1u; q < live; q++) {
            ulong qw = code[base + q];
            uint qop = opt_op(qw);
            int qimm = opt_imm(qw);
            if (!opt_sr_is_branch(qop) || qimm >= 0) continue;
            int h_i = int(q) + qimm;
            if (h_i < 0) continue;
            uint h = uint(h_i);
            if (h >= q) continue;
            bool found = false;
            for (uint li = 0u; li < num_loops; li++) {
                if (uint(loop_hdrs[li]) == h) {
                    if (q > uint(loop_backs[li])) loop_backs[li] = ushort(q);
                    found = true;
                    break;
                }
            }
            if (!found && num_loops < 32u) {
                loop_hdrs[num_loops] = ushort(h);
                loop_backs[num_loops] = ushort(q);
                num_loops++;
            }
        }
        if (num_loops == 0u) break;

        bool used_loop[32];
        for (uint li = 0u; li < num_loops; li++) used_loop[li] = false;
        bool hoisted_this_round = false;

        for (uint pick = 0u; pick < num_loops; pick++) {
            uint best = 32u;
            uint best_span = 0xFFFFFFFFu;
            for (uint li = 0u; li < num_loops; li++) {
                if (!used_loop[li]) {
                    uint sp = uint(loop_backs[li]) - uint(loop_hdrs[li]);
                    if (sp < best_span) { best_span = sp; best = li; }
                }
            }
            if (best == 32u) break;
            used_loop[best] = true;
            uint hdr = uint(loop_hdrs[best]);
            uint back_pc = uint(loop_backs[best]);

            if (hdr == 0u) {
                ulong w0 = code[base];
                uint op1 = opt_op(code[base + 1u]);
                if (opt_op(w0) == OP_CMP_JZ && opt_imm(w0) == 2 && (op1 == OP_RET || op1 == OP_RET_VOID)) {
                    continue;
                }
            }

            bool single_entry = true;
            for (uint q = 0u; q < live; q++) {
                if (q >= hdr && q <= back_pc) continue;
                ulong qw = code[base + q];
                if (opt_sr_is_branch(opt_op(qw))) {
                    int t = int(q) + opt_imm(qw);
                    if (t > int(hdr) && t <= int(back_pc)) { single_entry = false; break; }
                }
            }
            if (!single_entry) continue;

            ulong mod_mask = 0UL;
            bool loop_has_store_or_call = false;
            for (uint q = hdr; q <= back_pc; q++) {
                ulong qw = code[base + q];
                uint qop = opt_op(qw), qa = opt_a(qw), qc = opt_c(qw);
                if (opt_v15_is_store_or_call(qop) || qop == OP_ALLOCA) loop_has_store_or_call = true;
                uint d = opt_insn_def(qw);
                if (d < 64u) mod_mask |= (1UL << d);
                if (qop == OP_LOAD_HI32 && qa < 64u) {
                    mod_mask |= (1UL << qa);
                } else if (qop == OP_LDP64) {
                    if (qa < 64u) mod_mask |= (1UL << qa);
                    if (qc < 64u) mod_mask |= (1UL << qc);
                }
            }

            uint hdr_blk_end = back_pc;
            for (uint q = hdr; q < back_pc; q++) {
                if (q > hdr && opt_is_bit(tgt_bits, q)) { hdr_blk_end = q; break; }
                uint qop = opt_op(code[base + q]);
                if (opt_sr_is_branch(qop) || qop == OP_RET || qop == OP_RET_VOID || qop == OP_TRAP || qop == OP_BOUNDS_CHK) {
                    hdr_blk_end = q; break;
                }
            }
            if (hdr_blk_end <= hdr) continue;

            bool has_ext_branch_to_hdr = false;
            for (uint r = 0u; r < live; r++) {
                if (r >= hdr && r <= back_pc) continue;
                ulong rw = code[base + r];
                if (opt_sr_is_branch(opt_op(rw)) && int(r) + opt_imm(rw) == int(hdr)) {
                    has_ext_branch_to_hdr = true; break;
                }
            }
            uint pre_imm_cnt = 0u;
            uchar pre_imm_reg[8];
            int pre_imm_lo[8];
            int pre_imm_hi[8];
            bool pre_imm_is64[8];
            uint pre_lo = (hdr > 12u) ? (hdr - 12u) : 0u;
            uint q = has_ext_branch_to_hdr ? hdr : pre_lo;
            while (q < hdr && pre_imm_cnt < 8u) {
                ulong qw = code[base + q];
                uint qop = opt_op(qw), qa = opt_a(qw);
                int qimm = opt_imm(qw);
                if (qop == OP_LOAD_IMM && qa < 64u && ((mod_mask >> qa) & 1UL) == 0UL) {
                    bool is64 = (q + 1u < hdr && !opt_is_bit(tgt_bits, q + 1u) &&
                                 opt_op(code[base + q + 1u]) == OP_LOAD_HI32 &&
                                 opt_a(code[base + q + 1u]) == qa);
                    int qhi = is64 ? opt_imm(code[base + q + 1u]) : 0;
                    uint step = is64 ? 2u : 1u;
                    bool intact = true;
                    for (uint r = q + step; r < hdr; r++) {
                        ulong rw = code[base + r];
                        uint rop = opt_op(rw);
                        if (rop == OP_JMP || rop == OP_RET || rop == OP_RET_VOID || rop == OP_TRAP ||
                            opt_is_bit(tgt_bits, r) || opt_sr_modifies_reg(rw, qa)) {
                            intact = false; break;
                        }
                    }
                    if (intact) {
                        pre_imm_reg[pre_imm_cnt] = uchar(qa);
                        pre_imm_lo[pre_imm_cnt] = qimm;
                        pre_imm_hi[pre_imm_cnt] = qhi;
                        pre_imm_is64[pre_imm_cnt] = is64;
                        pre_imm_cnt++;
                    }
                    q += step;
                    continue;
                }
                q++;
            }

            uint p = hdr;
            while (p < hdr_blk_end) {
                ulong w = code[base + p];
                uint op = opt_op(w), a = opt_a(w), b = opt_b(w), c = opt_c(w);
                int imm = opt_imm(w);
                if (op == OP_NOP || a >= 64u) { p++; continue; }

                if (op == OP_LOAD_IMM && p + 1u < hdr_blk_end && !opt_is_bit(tgt_bits, p + 1u) &&
                    opt_op(code[base + p + 1u]) == OP_LOAD_HI32 && opt_a(code[base + p + 1u]) == a) {
                    int hi = opt_imm(code[base + p + 1u]);
                    uint reuse = 0xFFu;
                    for (uint ci = 0u; ci < pre_imm_cnt; ci++) {
                        if (pre_imm_is64[ci] && pre_imm_lo[ci] == imm && pre_imm_hi[ci] == hi) {
                            reuse = uint(pre_imm_reg[ci]); break;
                        }
                    }
                    if (reuse != 0xFFu || max_reg_plus1 < reg_cap) {
                        uint span_end = opt_v15_find_hoist_span(code, base, live, tgt_bits, leader_bits, hdr, back_pc, p, 2u, a);
                        if (span_end > 0u) {
                            uint h = (reuse != 0xFFu) ? reuse : max_reg_plus1++;
                            for (uint m = p + 2u; m < span_end; m++) {
                                code[base + m] = opt_replace_reg_reads(code[base + m], a, h);
                            }
                            if (reuse != 0xFFu) {
                                code[base + p] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                                code[base + p + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                                did_nop = true;
                            } else {
                                ulong nw0 = encode_insn(OP_LOAD_IMM, h, 0u, 0u, imm);
                                ulong nw1 = encode_insn(OP_LOAD_HI32, h, 0u, 0u, hi);
                                opt_v15_rotate_hoist(code, base, hdr, back_pc, p, nw0, nw1, 2u);
                            }
                            hoisted_this_round = true;
                            break;
                        }
                    }
                    p += 2u;
                    continue;
                }

                if (op == OP_LOAD_IMM && imm != 0) {
                    uint reuse = 0xFFu;
                    for (uint ci = 0u; ci < pre_imm_cnt; ci++) {
                        if (!pre_imm_is64[ci] && pre_imm_lo[ci] == imm) {
                            reuse = uint(pre_imm_reg[ci]); break;
                        }
                    }
                    if (reuse != 0xFFu || max_reg_plus1 < reg_cap) {
                        uint span_end = opt_v15_find_hoist_span(code, base, live, tgt_bits, leader_bits, hdr, back_pc, p, 1u, a);
                        if (span_end > 0u) {
                            uint h = (reuse != 0xFFu) ? reuse : max_reg_plus1++;
                            for (uint m = p + 1u; m < span_end; m++) {
                                code[base + m] = opt_replace_reg_reads(code[base + m], a, h);
                            }
                            if (reuse != 0xFFu) {
                                code[base + p] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                                did_nop = true;
                            } else {
                                ulong nw = encode_insn(OP_LOAD_IMM, h, 0u, 0u, imm);
                                opt_v15_rotate_hoist(code, base, hdr, back_pc, p, nw, 0UL, 1u);
                            }
                            hoisted_this_round = true;
                            break;
                        }
                    }
                    p++;
                    continue;
                }

                bool is_inv_alu = false;
                if (op == OP_MADD) {
                    uint d = as_type<uint>(imm) & 0xFFu;
                    is_inv_alu = (b < 64u && c < 64u && d < 64u &&
                                  ((mod_mask >> b) & 1UL) == 0UL &&
                                  ((mod_mask >> c) & 1UL) == 0UL &&
                                  ((mod_mask >> d) & 1UL) == 0UL);
                } else if (op == OP_ADD_SHL || op == OP_ADD || op == OP_SUB || op == OP_MUL) {
                    is_inv_alu = (b < 64u && c < 64u &&
                                  ((mod_mask >> b) & 1UL) == 0UL &&
                                  ((mod_mask >> c) & 1UL) == 0UL);
                }
                if (is_inv_alu && max_reg_plus1 < reg_cap) {
                    uint span_end = opt_v15_find_hoist_span(code, base, live, tgt_bits, leader_bits, hdr, back_pc, p, 1u, a);
                    if (span_end > 0u) {
                        uint h = max_reg_plus1++;
                        for (uint m = p + 1u; m < span_end; m++) {
                            code[base + m] = opt_replace_reg_reads(code[base + m], a, h);
                        }
                        ulong nw = encode_insn(op, h, b, c, imm);
                        opt_v15_rotate_hoist(code, base, hdr, back_pc, p, nw, 0UL, 1u);
                        hoisted_this_round = true;
                        break;
                    }
                }

                if (op == OP_LOAD64 && b < 64u && ((mod_mask >> b) & 1UL) == 0UL && max_reg_plus1 < reg_cap &&
                    (!loop_has_store_or_call ||
                     opt_v16_load_disjoint_from_stores(
                         code, base, tgt_bits, hdr, back_pc, mod_mask, has_ext_branch_to_hdr,
                         pre_imm_cnt, pre_imm_reg, pre_imm_lo, pre_imm_is64, b, imm))) {
                    uint span_end = opt_v15_find_hoist_span(code, base, live, tgt_bits, leader_bits, hdr, back_pc, p, 1u, a);
                    if (span_end > 0u) {
                        uint h = max_reg_plus1++;
                        for (uint m = p + 1u; m < span_end; m++) {
                            code[base + m] = opt_replace_reg_reads(code[base + m], a, h);
                        }
                        ulong nw = encode_insn(OP_LOAD64, h, b, 0u, imm);
                        opt_v15_rotate_hoist(code, base, hdr, back_pc, p, nw, 0UL, 1u);
                        hoisted_this_round = true;
                        break;
                    }
                }
                p++;
            }
            if (hoisted_this_round) break;
        }
        if (did_nop) {
            live = opt_compact_nops(code, base, live, old_to_new);
            did_nop = false;
        }
        if (!hoisted_this_round) break;
    }
    return live;
}

__attribute__((noinline))
static uint opt_fuse_gap_ldp64(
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
    while (p + 1u < live) {
        ulong w1 = code[base + p];
        uint op1 = opt_op(w1), d1 = opt_a(w1), b1 = opt_b(w1);
        int off1 = opt_imm(w1);
        if (op1 != OP_LOAD64 || d1 == b1 || off1 < 0 || off1 > 504 || (off1 & 7) != 0) {
            p++;
            continue;
        }
        uint lim = min(live, p + 8u);
        for (uint q = p + 1u; q < lim; q++) {
            if (opt_is_bit(tgt_bits, q)) break;
            ulong qw = code[base + q];
            uint op2 = opt_op(qw), d2 = opt_a(qw), b2 = opt_b(qw);
            int off2 = opt_imm(qw);
            if (op2 == OP_LOAD64 && b2 == b1 && d2 != d1 && d2 != b1 &&
                ((off2 == off1 + 8 && off1 <= 496) || (off1 == off2 + 8 && off2 >= 0 && off2 <= 496))) {
                bool safe = true;
                for (uint m = p + 1u; m < q; m++) {
                    ulong mw = code[base + m];
                    if (opt_insn_reads(mw, d2) || opt_sr_modifies_reg(mw, d2)) { safe = false; break; }
                }
                if (safe) {
                    code[base + p] = (off2 == off1 + 8)
                        ? encode_insn(OP_LDP64, d1, b1, d2, off1)
                        : encode_insn(OP_LDP64, d2, b1, d1, off2);
                    code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    changed = true;
                    break;
                }
            }
            if (opt_v15_is_store_or_call(op2) || op2 == OP_ALLOCA || opt_sr_is_branch(op2) ||
                op2 == OP_RET || op2 == OP_RET_VOID || op2 == OP_TRAP || opt_sr_modifies_reg(qw, b1)) {
                break;
            }
        }
        p++;
    }
    if (changed) live = opt_compact_nops(code, base, live, old_to_new);
    return live;
}

__attribute__((noinline))
static uint opt_post_v15_passes(
    device ulong*  code,
    uint           base,
    uint           live,
    thread uint&   max_reg_plus1,
    thread ushort* old_to_new
) {
    live = opt_elim_unreachable(code, base, live, old_to_new);
    live = opt_post_v15_copy_prop(code, base, live, old_to_new);
    live = opt_thread_const_jumps(code, base, live, old_to_new);
    live = opt_post_v16_load_fwd(code, base, live, old_to_new);
    live = opt_post_v15_copy_prop(code, base, live, old_to_new);
    live = opt_fmul_two_to_fadd(code, base, live, old_to_new);
    live = opt_hoist_loop_inv_v15(code, base, live, max_reg_plus1, old_to_new);
    live = opt_fuse_gap_ldp64(code, base, live, old_to_new);
    return live;
}
