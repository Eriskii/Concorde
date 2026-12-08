// --- Pass O1: Optimize each function independently in parallel ---
kernel void opt_optimize_functions(
    device const ulong*     in_code       [[buffer(0)]],
    device const OptFnMeta* fn_metas      [[buffer(1)]],
    device ulong*           scratch_code  [[buffer(2)]],
    device uint*            new_lens      [[buffer(3)]],
    device uint*            new_max_regs  [[buffer(4)]],
    constant uint&          num_fns       [[buffer(5)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;

    OptFnMeta fn = fn_metas[fid];
    uint base = fn.old_pc;
    uint n    = fn.old_len;

    for (uint i = 0u; i < n; i++) {
        scratch_code[base + i] = in_code[base + i];
    }

    if (n == 0u || n > OPT_MAX_FN_INSNS) {
        new_lens[fid] = n;
        new_max_regs[fid] = fn.old_max_regs;
        return;
    }
    uint scratch_cap = n + OPT_TRE_SLACK;

    OptIterState st;
    // 1. Mark basic-block leaders & actual branch targets.
    for (uint i = 0u; i < 64u; i++) {
        st.leader_bits[i] = 0u;
        st.target_bits[i] = 0u;
    }
    opt_set_bit(st.leader_bits, 0u);
    opt_set_bit(st.target_bits, 0u);
    st.backedge_to_0 = 0;

    for (uint pc = 0u; pc < n; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            int t = int(pc) + opt_imm(w);
            if (t >= 0 && uint(t) < n) {
                if (t == 0) st.backedge_to_0 = 1;
                opt_set_bit(st.leader_bits, uint(t));
                opt_set_bit(st.target_bits, uint(t));
            }
            if (pc + 1u < n) {
                opt_set_bit(st.leader_bits, pc + 1u);
            }
        } else if ((op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) && pc + 1u < n) {
            opt_set_bit(st.leader_bits, pc + 1u);
        }
    }
    st.entry_end_pc = n;
    for (uint pc = 1u; pc < n; pc++) {
        if (opt_is_bit(st.leader_bits, pc)) {
            st.entry_end_pc = pc;
            break;
        }
    }

    // 1b. Identify whole-function single-def non-negative constant registers (for dominating loop-guard BCE).
    uchar def_cnt[OPT_TRACK_REGS];
    st.single_const_bits[0] = 0u;
    st.single_const_bits[1] = 0u;
    for (uint r = 0u; r < OPT_TRACK_REGS; r++) {
        def_cnt[r] = (r < fn.param_count) ? 2 : 0;
        st.single_const_val[r] = 0UL;
    }
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_LOAD_HI32) {
            uint a = opt_a(w);
            if (a < OPT_TRACK_REGS) {
                def_cnt[a] = 2;
                opt_clr_bit(st.single_const_bits, a);
            }
            continue;
        }
        if (op == OP_LDP64) {
            uint a = opt_a(w), c = opt_c(w);
            if (a < OPT_TRACK_REGS) { def_cnt[a] = 2; opt_clr_bit(st.single_const_bits, a); }
            if (c < OPT_TRACK_REGS) { def_cnt[c] = 2; opt_clr_bit(st.single_const_bits, c); }
            continue;
        }
        uint dr = opt_insn_def(w);
        if (dr < OPT_TRACK_REGS) {
            if (def_cnt[dr] == 0 && op == OP_LOAD_IMM && opt_imm(w) >= 0) {
                def_cnt[dr] = 1;
                opt_set_bit(st.single_const_bits, dr);
                st.single_const_val[dr] = ulong(opt_imm(w));
            } else {
                def_cnt[dr] = 2;
                opt_clr_bit(st.single_const_bits, dr);
            }
        }
    }


    // 2. Run 3 optimization iterations.
    for (uint iter = 0u; iter < 3u; iter++) {
        st.iter_idx = iter;
        if (iter == 1u && fn.param_count > 0u) {
            uint new_n = opt_pass_slice_header_promo(scratch_code, base, n, scratch_cap, fn);
            if (new_n != n) {
                n = new_n;
                for (uint i = 0u; i < 64u; i++) {
                    st.leader_bits[i] = 0u;
                    st.target_bits[i] = 0u;
                }
                opt_set_bit(st.leader_bits, 0u);
                opt_set_bit(st.target_bits, 0u);
                st.backedge_to_0 = 0;
                for (uint pc = 0u; pc < n; pc++) {
                    ulong w = scratch_code[base + pc];
                    uint op = opt_op(w);
                    if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
                        int t = int(pc) + opt_imm(w);
                        if (t >= 0 && uint(t) < n) {
                            if (t == 0) st.backedge_to_0 = 1;
                            opt_set_bit(st.leader_bits, uint(t));
                            opt_set_bit(st.target_bits, uint(t));
                        }
                        if (pc + 1u < n) opt_set_bit(st.leader_bits, pc + 1u);
                    } else if ((op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) && pc + 1u < n) {
                        opt_set_bit(st.leader_bits, pc + 1u);
                    }
                }
                st.entry_end_pc = n;
                for (uint pc = 1u; pc < n; pc++) {
                    if (opt_is_bit(st.leader_bits, pc)) {
                        st.entry_end_pc = pc;
                        break;
                    }
                }
            }
        }
        opt_count_uses(scratch_code, base, n, st.leader_bits, st.use_cnt);
        for (uint r = 0u; r < OPT_TRACK_REGS; r++) {
            st.last_def_pc[r] = 0;
        }
        for (uint q = 0u; q < n; q++) {
            ulong qw = scratch_code[base + q];
            uint qop = opt_op(qw);
            if (qop == OP_LOAD_HI32) {
                uint qa = opt_a(qw);
                if (qa < OPT_TRACK_REGS) st.last_def_pc[qa] = ushort(q + 1u);
            } else if (qop == OP_LDP64) {
                uint qa = opt_a(qw), qc = opt_c(qw);
                if (qa < OPT_TRACK_REGS) st.last_def_pc[qa] = ushort(q + 1u);
                if (qc < OPT_TRACK_REGS) st.last_def_pc[qc] = ushort(q + 1u);
            } else {
                uint dr = opt_insn_def(qw);
                if (dr < OPT_TRACK_REGS) st.last_def_pc[dr] = ushort(q + 1u);
            }
        }
        st.entry_chk_cnt = 0;
        opt_clear_forward_state(st);
        st.last_mul_dst = 0u;
        st.last_mul_b = 0u;
        st.last_mul_c = 0u;

        for (uint pc = 0u; pc < n; pc++) {
            if (opt_is_bit(st.target_bits, pc)) {
                opt_clear_forward_state(st);
                if (pc > 0u) {
                    ulong pw = scratch_code[base + pc - 1u];
                    uint pop = opt_op(pw);
                    uint pa = opt_a(pw);
                    uint pb = opt_b(pw);
                    uint pc_fl = opt_c(pw);
                    if (pop == OP_CMP_JZ &&
                        (pc_fl & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ | CMP_FLAG_IMM8)) == 0u &&
                        (pc_fl & CMP_FLAG_UNSIGNED) != 0u &&
                        (pc_fl & 7u) == CMP_COND_LT) {
                        bool has_back = false;
                        bool all_match = true;
                        for (uint q = 0u; q < n; q++) {
                            ulong qw = scratch_code[base + q];
                            uint qop = opt_op(qw);
                            if ((qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ) &&
                                int(q) + opt_imm(qw) == int(pc)) {
                                if (qop == OP_CMP_JZ && opt_a(qw) == pa && opt_b(qw) == pb && opt_c(qw) == (pc_fl | CMP_FLAG_JNZ)) {
                                    has_back = true;
                                } else {
                                    all_match = false;
                                    break;
                                }
                            }
                        }
                        if (has_back && all_match) {
                            opt_mem_record_chk(st.mem, pa, 0, pb, 0, 0);
                        }
                    }
                }
            }

            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_NOP) continue;

            st.prev_mul_pc = st.last_mul_pc;
            st.prev_mul_dst = st.last_mul_dst;
            st.prev_mul_b = st.last_mul_b;
            st.prev_mul_c = st.last_mul_c;
            st.last_mul_pc = 0xFFFFFFFFu;

            uint a  = opt_a(w);
            uint b  = opt_b(w);
            uint c  = opt_c(w);
            int imm = opt_imm(w);
            uint mod_stamp = pc + 1u;


            if (!opt_step_alu(scratch_code, base, n, pc, op, a, b, c, imm, w, mod_stamp, st)) {
                opt_step_mem_cfg(scratch_code, base, n, pc, op, a, b, c, imm, w, mod_stamp, st);
            }
        }
        opt_pass_dce(scratch_code, base, n, st);
    }

    uint live = 0u;
    uint max_reg = 0u;
    if (opt_pass_post_cfg(scratch_code, base, n, fn, st, live, max_reg)) {
        new_lens[fid] = live;
        new_max_regs[fid] = max_reg;
        return;
    }
    new_lens[fid] = live;
    new_max_regs[fid] = opt_pass_regalloc(scratch_code, base, live, max_reg, fn);
}

// --- Pass O3: Pack compacted functions and remap OP_CALL target PCs ---
kernel void opt_pack_and_patch_calls(
    device const ulong*     scratch_code [[buffer(0)]],
    device const OptFnMeta* fn_metas     [[buffer(1)]],
    device const uint*      new_lens     [[buffer(2)]],
    device const uint*      new_pcs      [[buffer(3)]],
    device ulong*           out_code     [[buffer(4)]],
    constant uint&          num_fns      [[buffer(5)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;

    uint src_base = fn_metas[fid].old_pc;
    uint dst_base = new_pcs[fid];
    uint len      = new_lens[fid];

    for (uint i = 0u; i < len; i++) {
        ulong w = scratch_code[src_base + i];
        if (opt_op(w) == OP_CALL) {
            uint old_target = as_type<uint>(opt_imm(w));
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, old_target);
            if (cid != 0xFFFFFFFFu) {
                uint new_target = new_pcs[cid];
                w = (w & 0xFFFFFFFFUL) | (ulong(new_target) << 32);
            }
        }
        out_code[dst_base + i] = w;
    }
}
