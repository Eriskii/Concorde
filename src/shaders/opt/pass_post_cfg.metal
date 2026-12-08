// Pass 3: NOP compaction, loop-invariant alloca hoisting, TRE, post-TRE cleanup, call coalescing, backedge inversion.

inline bool opt_is_ret_x0_coalesce_op(uint op) {
    switch (op) {
        case OP_LOAD_IMM: case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_MOD:
        case OP_UDIV: case OP_UMOD: case OP_BIT_AND: case OP_BIT_OR: case OP_BIT_XOR:
        case OP_BIT_BIC: case OP_ADD_SHL: case OP_SHL: case OP_SHR: case OP_LSHR:
        case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
        case OP_EQ: case OP_NE: case OP_LT: case OP_LE: case OP_GT: case OP_GE:
        case OP_ULT: case OP_ULE: case OP_UGT: case OP_UGE:
        case OP_ADD_IMM: case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK:
        case OP_ROR_IMM: case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT:
        case OP_MADD: case OP_MSUB: case OP_UDIV_IMM: case OP_UMOD_IMM:
        case OP_LOAD64: case OP_LOAD8: case OP_LOAD_IDX64: case OP_LOAD_IDX8:
        case OP_XOR_SHIFT: case OP_CINC:
            return true;
        default:
            return false;
    }
}

inline bool opt_is_reg_escaped_by(ulong w, uint reg) {
    uint wop = opt_op(w), wa = opt_a(w), wb = opt_b(w), wc = opt_c(w);
    return (wop == OP_RET && wa == reg)
        || (wop == OP_STORE64 && wb == reg)
        || (wop == OP_STORE8 && wc == 0u && wb == reg)
        || ((wop == OP_STORE_IDX64 || wop == OP_STORE_IDX8) && opt_imm(w) == 0 && wc == reg);
}

inline bool opt_is_safe_ptr_read(ulong w, uint reg) {
    uint wop = opt_op(w), wa = opt_a(w), wb = opt_b(w), wc = opt_c(w);
    if (wop == OP_LOAD64 || wop == OP_LOAD8) return wb == reg;
    if (wop == OP_LOAD_IDX64 || wop == OP_LOAD_IDX8) return wb == reg && wc != reg;
    if (wop == OP_STORE64) return wa == reg && wb != reg;
    if (wop == OP_STORE8) return wa == reg && (wc != 0u || wb != reg);
    if (wop == OP_STORE_IDX64 || wop == OP_STORE_IDX8) return wa == reg && wb != reg && (opt_imm(w) != 0 || wc != reg);
    return wop == OP_CALL || wop == OP_EXTERN_CALL;
}

inline void opt_hoist_insn_to_entry(device ulong* scratch_code, uint base, uint live, uint apc, ulong word) {
    ulong carry = word;
    for (uint i = 0u; i <= apc; i++) {
        ulong tmp = scratch_code[base + i];
        scratch_code[base + i] = carry;
        carry = tmp;
    }
    for (uint new_pc = 1u; new_pc < live; new_pc++) {
        ulong w = scratch_code[base + new_pc];
        uint op = opt_op(w);
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            uint old_pc = (new_pc <= apc) ? (new_pc - 1u) : new_pc;
            int old_t = int(old_pc) + opt_imm(w);
            int new_t = (old_t < int(apc)) ? (old_t + 1)
                : ((old_t == int(apc)) ? (int(apc) + 1) : old_t);
            scratch_code[base + new_pc] = encode_insn(op, opt_a(w), opt_b(w), opt_c(w), new_t - int(new_pc));
        }
    }
}

__attribute__((noinline))
static bool opt_pass_post_cfg(
    device ulong*        scratch_code,
    uint                 base,
    uint                 n,
    OptFnMeta            fn,
    thread OptIterState& st,
    thread uint&         out_live,
    thread uint&         out_max_regs
) {
    thread uint*   leader_bits = st.leader_bits;
    thread uint*   copy_bits   = st.copy_bits;
    thread uchar*  copy_src    = st.copy_src;
    thread ushort* use_cnt     = st.use_cnt;
    // 3. Compact OP_NOPs, remap relative jump offsets, and compute exact tight `max_regs`.
    ushort old_to_new[OPT_MAX_FN_INSNS];
    uint live = 0u;
    for (uint pc = 0u; pc < n; pc++) {
        old_to_new[pc] = ushort(live);
        if (opt_op(scratch_code[base + pc]) != OP_NOP) {
            live++;
        }
    }
    if (live == 0u) {
        scratch_code[base] = encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0);
        out_live = 1u;
        out_max_regs = max(fn.param_count, 1u);
        return true;
    }

    uint max_reg_plus1 = max(fn.param_count, 1u);
    bool has_alloca = false;
    uint out_pc = 0u;
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_NOP) continue;
        if (op == OP_ALLOCA) has_alloca = true;

        uint a = opt_a(w);
        uint b = opt_b(w);
        uint c = opt_c(w);
        int imm = opt_imm(w);

        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            int old_t = int(pc) + imm;
            uint new_t = live;
            if (old_t >= 0 && uint(old_t) < n) {
                new_t = uint(old_to_new[uint(old_t)]);
            }
            int new_rel = int(new_t) - int(out_pc);
            w = encode_insn(op, a, b, c, new_rel);
        }

        scratch_code[base + out_pc] = w;
        out_pc++;
    }
    max_reg_plus1 = opt_scan_max_reg_plus1(scratch_code, base, live, fn.param_count);

    // 3a. Loop-invariant OP_ALLOCA hoisting when immediately overwritten by a full `[val; N]` loop
    //     OR straight-line `OP_STORE64` writes covering all qwords (enables `A64_FN_FIXED_SP`!).
    if (has_alloca && live >= 6u && live <= OPT_MAX_FN_INSNS) {
        uint hoisted = 0u;
        for (uint apc = 1u; apc < live; apc++) {
            if (hoisted >= 4u) break;
            ulong aw = scratch_code[base + apc];
            uint aop = opt_op(aw);
            uint aa  = opt_a(aw);
            int  asz = opt_imm(aw);
            if (aop != OP_ALLOCA || asz <= 0 || aa < fn.param_count) continue;
            bool in_loop = false;
            for (uint w = 0u; w < 64u; w++) leader_bits[w] = 0u;
            for (uint j = 0u; j < live; j++) {
                ulong jw = scratch_code[base + j];
                uint jop = opt_op(jw);
                if (jop == OP_JMP || jop == OP_JZ || jop == OP_JNZ || jop == OP_CMP_JZ || jop == OP_TBZ) {
                    int t = int(j) + opt_imm(jw);
                    if (t >= 0 && uint(t) < live) {
                        opt_set_bit(leader_bits, uint(t));
                        if (j > apc && uint(t) <= apc) in_loop = true;
                    }
                }
            }
            if (!in_loop) continue;
            bool reg_ok = true;
            bool escapes = false;
            for (uint pc = 0u; pc < live; pc++) {
                if (pc == apc) continue;
                ulong w = scratch_code[base + pc];
                uint wop = opt_op(w);
                if (opt_is_reg_escaped_by(w, aa)) escapes = true;
                if (opt_insn_def(w) == aa || (wop == OP_LOAD_HI32 && opt_a(w) == aa)) reg_ok = false;
                if (pc < apc && opt_insn_reads(w, aa)) reg_ok = false;
            }
            if (reg_ok && !escapes) {
                uchar c_reg[16];
                long  c_val[16];
                uint  c_valid = 0u;
                uint  c_cnt = 0u;
                bool  full_overwrite = false;
                uint  nq = (asz <= 64 && (asz & 7) == 0) ? uint(asz / 8) : 0u;
                uint  need_mask = (nq > 0u) ? ((1u << nq) - 1u) : 0u;
                uint  st_mask = 0u;
                uint  scan_end = min(live, apc + 12u);
                for (uint q = apc + 1u; q < scan_end; q++) {
                    ulong qw = scratch_code[base + q];
                    uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw), qc = opt_c(qw);
                    int qimm = opt_imm(qw);
                    if (qop != OP_CMP_JZ && opt_is_bit(leader_bits, q)) break;
                    if (qop == OP_STORE64 && qa == aa && qb != aa && nq > 0u && qimm >= 0 && (qimm & 7) == 0) {
                        uint slot = uint(qimm / 8);
                        if (slot < nq) {
                            st_mask |= (1u << slot);
                            if (st_mask == need_mask) { full_overwrite = true; break; }
                            continue;
                        }
                    }
                    if (qop == OP_CMP_JZ) {
                        if (q + 3u < live &&
                            (qc & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0u &&
                            qimm == 4 &&
                            ((qc & 7u) == CMP_COND_LT || (qc & 7u) == CMP_COND_LE)) {
                            ulong sw = scratch_code[base + q + 1u];
                            ulong iw = scratch_code[base + q + 2u];
                            ulong jw = scratch_code[base + q + 3u];
                            uint sop = opt_op(sw);
                            if ((sop == OP_STORE_IDX64 || sop == OP_STORE_IDX8) && opt_a(sw) == aa && opt_b(sw) == qa &&
                                opt_op(iw) == OP_ADD_IMM && opt_a(iw) == qa && opt_b(iw) == qa && opt_imm(iw) == 1 &&
                                opt_op(jw) == OP_JMP && opt_imm(jw) == -3) {
                                long elem_bytes = (sop == OP_STORE_IDX64) ? 8L : 1L;
                                bool idx_is_zero = false;
                                for (uint ci = 0u; ci < c_cnt; ci++) {
                                    if ((c_valid & (1u << ci)) != 0u && uint(c_reg[ci]) == qa && c_val[ci] == 0L) {
                                        idx_is_zero = true;
                                        break;
                                    }
                                }
                                bool bound_ok = false;
                                long k_val = 0L;
                                if ((qc & CMP_FLAG_IMM8) != 0u) {
                                    k_val = ((qc & CMP_FLAG_IMM_SH12) != 0u) ? (long(qb) << 12) : long(qb);
                                    bound_ok = true;
                                } else {
                                    for (uint ci = 0u; ci < c_cnt; ci++) {
                                        if ((c_valid & (1u << ci)) != 0u && uint(c_reg[ci]) == qb) {
                                            k_val = c_val[ci];
                                            bound_ok = true;
                                            break;
                                        }
                                    }
                                }
                                if (idx_is_zero && bound_ok) {
                                    long excl = ((qc & 7u) == CMP_COND_LT) ? k_val : (k_val + 1L);
                                    if (excl > 0L && excl * elem_bytes >= long(asz)) full_overwrite = true;
                                }
                            }
                        }
                        break;
                    }
                    if (opt_is_pure_def(qop) && !opt_insn_reads(qw, aa)) {
                        for (uint ci = 0u; ci < c_cnt; ci++) {
                            if ((c_valid & (1u << ci)) != 0u && uint(c_reg[ci]) == qa) c_valid &= ~(1u << ci);
                        }
                        bool next_hi32 = (q + 1u < live) &&
                            (opt_op(scratch_code[base + q + 1u]) == OP_LOAD_HI32) &&
                            (opt_a(scratch_code[base + q + 1u]) == qa);
                        if (qop == OP_LOAD_IMM && !next_hi32 && c_cnt < 16u) {
                            c_reg[c_cnt] = uchar(qa);
                            c_val[c_cnt] = long(qimm);
                            c_valid |= (1u << c_cnt);
                            c_cnt++;
                        }
                    } else {
                        break;
                    }
                }
                if (full_overwrite) {
                    opt_hoist_insn_to_entry(scratch_code, base, live, apc, scratch_code[base + apc]);
                    hoisted++;
                }
            } else if (!reg_ok && max_reg_plus1 < 60u && asz <= 64 && (asz & 7) == 0) {
                uint nq = uint(asz / 8);
                uint need_mask = (1u << nq) - 1u;
                uint st_mask = 0u;
                uint redef_pc = 0xFFFFFFFFu;
                bool ok = true;
                uchar copied_regs[4];
                uint copied_pcs[4];
                uint copied_cnt = 0u;
                uint lim = min(live, apc + 16u);
                for (uint q = apc + 1u; q < lim; q++) {
                    if (opt_is_bit(leader_bits, q)) { ok = false; break; }
                    ulong qw = scratch_code[base + q];
                    uint qop = opt_op(qw), qa = opt_a(qw), qb = opt_b(qw);
                    int qimm = opt_imm(qw);
                    if (opt_insn_def(qw) == aa && !opt_insn_reads(qw, aa)) { redef_pc = q; break; }
                    if (qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ ||
                        qop == OP_RET || qop == OP_RET_VOID || qop == OP_TRAP || qop == OP_CALL || qop == OP_EXTERN_CALL ||
                        opt_is_reg_escaped_by(qw, aa)) {
                        ok = false; break;
                    }
                    if (st_mask != need_mask) {
                        if (qop == OP_STORE64 && qa == aa && qb != aa && qimm >= 0 && (qimm & 7) == 0) {
                            uint slot = uint(qimm / 8);
                            if (slot < nq) { st_mask |= (1u << slot); continue; }
                        }
                        if (opt_insn_reads(qw, aa)) { ok = false; break; }
                    } else if (qop == OP_MOV && qb == aa) {
                        if (copied_cnt >= 4u) { ok = false; break; }
                        copied_regs[copied_cnt] = uchar(qa);
                        copied_pcs[copied_cnt] = q;
                        copied_cnt++;
                    } else if (opt_insn_reads(qw, aa) && !opt_is_safe_ptr_read(qw, aa)) {
                        ok = false; break;
                    }
                }
                if (ok && st_mask == need_mask && redef_pc != 0xFFFFFFFFu) {
                    for (uint ci = 0u; ci < copied_cnt && ok; ci++) {
                        uint cr = uint(copied_regs[ci]);
                        bool redef_cr = false;
                        for (uint q = copied_pcs[ci] + 1u; q < live; q++) {
                            if (opt_is_bit(leader_bits, q)) break;
                            ulong qw = scratch_code[base + q];
                            uint qop = opt_op(qw);
                            if (opt_insn_reads(qw, cr) && !opt_is_safe_ptr_read(qw, cr)) { ok = false; break; }
                            if (opt_insn_def(qw) == cr || qop == OP_RET_VOID || qop == OP_TRAP) { redef_cr = true; break; }
                            if (qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ || qop == OP_RET) break;
                        }
                        if (!ok || !redef_cr) { ok = false; break; }
                    }
                }
                if (ok && st_mask == need_mask && redef_pc != 0xFFFFFFFFu) {
                    uint hreg = max_reg_plus1;
                    max_reg_plus1++;
                    for (uint q = apc + 1u; q < redef_pc; q++) {
                        scratch_code[base + q] = opt_replace_reg_reads(scratch_code[base + q], aa, hreg);
                    }
                    opt_hoist_insn_to_entry(scratch_code, base, live, apc, encode_insn(OP_ALLOCA, hreg, 0u, 0u, asz));
                    hoisted++;
                }
            }
        }
    }

    // 3b. Tail-Recursion Elimination (only when no OP_ALLOCA so looping cannot grow the stack!).
    uint scratch_cap = fn.old_len + OPT_TRE_SLACK;
    bool did_tre = false;
    if (!has_alloca && fn.param_count <= 4u && live >= 3u) {
        // Case A: Direct self-tail-call at end of function (`CALL self; RET dst | RET_VOID` at live-2..live-1).
        uint tail_idx = 0xFFFFFFFFu;
        uint tail_lop = OP_NOP;
        if (live >= 2u && opt_op(scratch_code[base + live - 2u]) == OP_CALL &&
            as_type<uint>(opt_imm(scratch_code[base + live - 2u])) == base &&
            opt_c(scratch_code[base + live - 2u]) == fn.param_count) {
            ulong w_last = scratch_code[base + live - 1u];
            uint lop = opt_op(w_last);
            if (lop == OP_RET_VOID || (lop == OP_RET && opt_a(w_last) == opt_a(scratch_code[base + live - 2u]))) {
                tail_idx = live - 2u;
                tail_lop = lop;
            }
        }
        if (tail_idx != 0xFFFFFFFFu) {
            ulong wc = scratch_code[base + tail_idx];
            uint arg_base = opt_b(wc);
            uint argc = fn.param_count;
            if (arg_base >= argc || arg_base == 0u) {
                bool ret_targeted = false;
                for (uint pc = 0u; pc < live; pc++) {
                    ulong w = scratch_code[base + pc];
                    uint op = opt_op(w);
                    if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
                        if (int(pc) + opt_imm(w) == int(tail_idx + 1u)) {
                            ret_targeted = true;
                            break;
                        }
                    }
                }
                if (!ret_targeted && tail_idx + argc + 1u <= scratch_cap) {
                    uint wp = tail_idx;
                    for (uint k = 0u; k < argc; k++) {
                        if (arg_base + k != k) {
                            scratch_code[base + wp++] = encode_insn(OP_MOV, k, arg_base + k, 0u, 0);
                        }
                    }
                    scratch_code[base + wp] = encode_insn(OP_JMP, 0u, 0u, 0u, -int(wp));
                    live = wp + 1u;
                    did_tre = true;
                } else if (ret_targeted && tail_lop == OP_RET_VOID && tail_idx + argc + 2u <= scratch_cap) {
                    uint wp = tail_idx;
                    for (uint k = 0u; k < argc; k++) {
                        if (arg_base + k != k) {
                            scratch_code[base + wp++] = encode_insn(OP_MOV, k, arg_base + k, 0u, 0);
                        }
                    }
                    scratch_code[base + wp] = encode_insn(OP_JMP, 0u, 0u, 0u, -int(wp));
                    uint new_ret_pc = wp + 1u;
                    scratch_code[base + new_ret_pc] = encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0);
                    for (uint pc = 0u; pc < tail_idx; pc++) {
                        ulong w = scratch_code[base + pc];
                        uint op = opt_op(w);
                        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
                            if (int(pc) + opt_imm(w) == int(tail_idx + 1u)) {
                                scratch_code[base + pc] = encode_insn(op, opt_a(w), opt_b(w), opt_c(w), int(new_ret_pc) - int(pc));
                            }
                        }
                    }
                    live = new_ret_pc + 1u;
                    did_tre = true;
                }
            }
        } else if (live >= 6u && live <= 64u && fn.param_count >= 1u && live + fn.param_count + 3u <= scratch_cap && max_reg_plus1 < 254u) {
            // Case B: Associative-accumulator self-tail-recursion with shrink-wrap-preserving early exit!
            ulong w0 = scratch_code[base + 0u];
            ulong w1 = scratch_code[base + 1u];
            ulong wc = scratch_code[base + live - 3u];
            ulong wo = scratch_code[base + live - 2u];
            ulong wr = scratch_code[base + live - 1u];
            uint aop = opt_op(wo);
            bool assoc_ok = (opt_imm(wo) == 0) && (aop == OP_ADD || aop == OP_MUL || aop == OP_BIT_OR || aop == OP_BIT_XOR);
            bool head_ok = (opt_op(w0) == OP_CMP_JZ && opt_imm(w0) == 2 &&
                            opt_a(w0) < fn.param_count &&
                            (((opt_c(w0) & CMP_FLAG_IMM8) != 0u) || opt_b(w0) < fn.param_count) &&
                            opt_op(w1) == OP_RET && opt_a(w1) < fn.param_count);
            bool tail_ok = (opt_op(wc) == OP_CALL && as_type<uint>(opt_imm(wc)) == base &&
                            opt_c(wc) == fn.param_count &&
                            (opt_b(wc) >= fn.param_count || opt_b(wc) == 0u) &&
                            assoc_ok && opt_op(wr) == OP_RET && opt_a(wr) == opt_a(wo));
            uint r_call = opt_a(wc);
            uint r_other = 0xFFFFFFFFu;
            if (tail_ok) {
                if (opt_b(wo) == r_call && opt_c(wo) != r_call) r_other = opt_c(wo);
                else if (opt_c(wo) == r_call && opt_b(wo) != r_call) r_other = opt_b(wo);
            }
            if (head_ok && tail_ok && r_other != 0xFFFFFFFFu) {
                bool body_ok = true;
                for (uint pc = 2u; pc < live - 1u; pc++) {
                    ulong w = scratch_code[base + pc];
                    uint op = opt_op(w);
                    if (op == OP_RET || op == OP_RET_VOID) { body_ok = false; break; }
                    if ((op == OP_CALL || op == OP_EXTERN_CALL) && opt_c(w) > 0u && opt_b(w) < fn.param_count) {
                        body_ok = false;
                        break;
                    }
                    if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
                        int t = int(pc) + opt_imm(w);
                        if (t <= 2 || t >= int(live - 2u)) { body_ok = false; break; }
                    }
                }
                if (body_ok) {
                    uint p_lim = fn.param_count;
                    uint body_len = (live - 3u) - 2u;
                    ulong tmp_body[64];
                    for (uint k = 0u; k < body_len; k++) {
                        tmp_body[k] = opt_shift_regs_ge(scratch_code[base + 2u + k], p_lim);
                    }
                    uint r_acc = p_lim;
                    uint r_other_s = (r_other >= p_lim) ? (r_other + 1u) : r_other;
                    int id_val = (aop == OP_MUL) ? 1 : 0;
                    scratch_code[base + 2u] = encode_insn(OP_LOAD_IMM, r_acc, 0u, 0u, id_val);
                    for (uint k = 0u; k < body_len; k++) {
                        scratch_code[base + 3u + k] = tmp_body[k];
                    }
                    uint wp = 3u + body_len;
                    uint raw_ab = opt_b(wc);
                    uint arg_base = (raw_ab >= p_lim) ? (raw_ab + 1u) : raw_ab;
                    if (r_other_s >= p_lim) {
                        // Emit param moves BEFORE accumulator update so `def(arg); MOV k, arg` is adjacent!
                        for (uint k = 0u; k < p_lim; k++) {
                            if (arg_base + k != k) {
                                scratch_code[base + wp++] = encode_insn(OP_MOV, k, arg_base + k, 0u, 0);
                            }
                        }
                        scratch_code[base + wp++] = encode_insn(aop, r_acc, r_acc, r_other_s, 0);
                    } else {
                        scratch_code[base + wp++] = encode_insn(aop, r_acc, r_acc, r_other_s, 0);
                        for (uint k = 0u; k < p_lim; k++) {
                            if (arg_base + k != k) {
                                scratch_code[base + wp++] = encode_insn(OP_MOV, k, arg_base + k, 0u, 0);
                            }
                        }
                    }
                    // Duplicate guard jumping back to loop header PC 3 while recursive condition holds!
                    scratch_code[base + wp] = encode_insn(OP_CMP_JZ, opt_a(w0), opt_b(w0), opt_c(w0), 3 - int(wp));
                    wp++;
                    scratch_code[base + wp++] = encode_insn(aop, r_acc, opt_a(w1), r_acc, 0);
                    scratch_code[base + wp++] = encode_insn(OP_RET, r_acc, 0u, 0u, 0);
                    live = wp;
                    max_reg_plus1 = max_reg_plus1 + 1u;
                    did_tre = true;
                }
            }
        }
    }

    // 3c. Post-TRE local copy-prop + dead-MOV + adjacent temp-MOV folding & re-compaction.
    if (did_tre && live <= OPT_MAX_FN_INSNS) {
        for (uint i = 0u; i < 64u; i++) leader_bits[i] = 0u;
        opt_set_bit(leader_bits, 0u);
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
                int t = int(pc) + opt_imm(w);
                if (t >= 0 && uint(t) < live) opt_set_bit(leader_bits, uint(t));
                if (pc + 1u < live) opt_set_bit(leader_bits, pc + 1u);
            }
        }
        copy_bits[0] = 0u; copy_bits[1] = 0u;
        for (uint pc = 0u; pc < live; pc++) {
            if (opt_is_bit(leader_bits, pc)) { copy_bits[0] = 0u; copy_bits[1] = 0u; }
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_NOP) continue;
            if (op == OP_MOV) {
                uint a = opt_a(w);
                uint b = opt_resolve_copy(copy_bits, copy_src, opt_b(w));
                if (a == b) {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else {
                    scratch_code[base + pc] = encode_insn(OP_MOV, a, b, 0u, 0);
                    if (a < OPT_TRACK_REGS) opt_clr_bit(copy_bits, a);
                    for (uint k = 0u; k < OPT_TRACK_REGS; k++) {
                        if (opt_is_bit(copy_bits, k) && uint(copy_src[k]) == a) opt_clr_bit(copy_bits, k);
                    }
                    if (a < OPT_TRACK_REGS && b < OPT_TRACK_REGS) {
                        opt_set_bit(copy_bits, a);
                        copy_src[a] = uchar(b);
                    }
                }
            } else if (op == OP_CALL || op == OP_EXTERN_CALL) {
                copy_bits[0] = 0u; copy_bits[1] = 0u;
            } else {
                uint dr = opt_insn_def(w);
                if (dr != 0xFFFFFFFFu) {
                    if (dr < OPT_TRACK_REGS) opt_clr_bit(copy_bits, dr);
                    for (uint k = 0u; k < OPT_TRACK_REGS; k++) {
                        if (opt_is_bit(copy_bits, k) && uint(copy_src[k]) == dr) opt_clr_bit(copy_bits, k);
                    }
                }
            }
        }
        opt_count_uses(scratch_code, base, live, leader_bits, use_cnt);
        // Kill dead OP_MOVs (including non-param temps dead at JMP 0).
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            if (opt_op(w) != OP_MOV) continue;
            uint r = opt_a(w);
            bool dead = (use_cnt[r] == 0u) || opt_is_dead_from(scratch_code, base, live, leader_bits, pc + 1u, r);
            if (!dead && r >= fn.param_count) {
                // Check straight-line to `JMP 0` (function entry where only params are live).
                for (uint q = pc + 1u; q < live; q++) {
                    if (q > pc + 1u && opt_is_bit(leader_bits, q)) break;
                    ulong qw = scratch_code[base + q];
                    uint qop = opt_op(qw);
                    if (qop == OP_NOP) continue;
                    if (opt_insn_reads(qw, r)) break;
                    if (qop == OP_JMP && (int(q) + opt_imm(qw) == 0)) { dead = true; break; }
                    if (qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ || qop == OP_RET || qop == OP_RET_VOID) break;
                    if (opt_insn_def(qw) == r) { dead = true; break; }
                }
            }
            if (dead) scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
        }
        opt_count_uses(scratch_code, base, live, leader_bits, use_cnt);
        // Fold adjacent `def(tmp); OP_MOV dst, tmp` into `def(dst)`.
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_NOP) continue;
            uint def_r = opt_insn_def(w);
            if (def_r == 0xFFFFFFFFu) continue;
            uint next_pc = pc + 1u;
            while (next_pc < live && opt_op(scratch_code[base + next_pc]) == OP_NOP && !opt_is_bit(leader_bits, next_pc)) {
                next_pc++;
            }
            if (next_pc < live && !opt_is_bit(leader_bits, next_pc)) {
                ulong nw = scratch_code[base + next_pc];
                if (opt_op(nw) == OP_MOV && opt_b(nw) == def_r && opt_a(nw) != def_r) {
                    bool dead_t = (use_cnt[def_r] == 1u)
                        || opt_is_dead_from(scratch_code, base, live, leader_bits, next_pc + 1u, def_r);
                    if (!dead_t && def_r >= fn.param_count) {
                        for (uint q = next_pc + 1u; q < live; q++) {
                            if (q > next_pc + 1u && opt_is_bit(leader_bits, q)) break;
                            ulong qw = scratch_code[base + q];
                            uint qop = opt_op(qw);
                            if (qop == OP_NOP) continue;
                            if (opt_insn_reads(qw, def_r)) break;
                            if (qop == OP_JMP && (int(q) + opt_imm(qw) == 0)) { dead_t = true; break; }
                            if (qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ || qop == OP_RET || qop == OP_RET_VOID) break;
                            if (opt_insn_def(qw) == def_r) { dead_t = true; break; }
                        }
                    }
                    if (dead_t) {
                        uint new_dst = opt_a(nw);
                        scratch_code[base + pc] = (w & ~0xFF00UL) | (ulong(new_dst & 0xFFu) << 8);
                        scratch_code[base + next_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    }
                }
            }
        }
        // Compact OP_NOPs produced by post-TRE cleanup.
        uint live2 = 0u;
        for (uint pc = 0u; pc < live; pc++) {
            old_to_new[pc] = ushort(live2);
            if (opt_op(scratch_code[base + pc]) != OP_NOP) live2++;
        }
        uint out2 = 0u;
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_NOP) continue;
            if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
                int old_t = int(pc) + opt_imm(w);
                uint new_t = (old_t >= 0 && uint(old_t) < live) ? uint(old_to_new[uint(old_t)]) : live2;
                w = encode_insn(op, opt_a(w), opt_b(w), opt_c(w), int(new_t) - int(out2));
            }
            scratch_code[base + out2++] = w;
        }
        live = live2;
        max_reg_plus1 = opt_scan_max_reg_plus1(scratch_code, base, live, fn.param_count);
    }

    // 3d. Single-arg OP_CALL dst/arg coalescing (`CALL a = f(b)` -> `CALL b = f(b)` when `b > a`
    // and `a`'s entire live range is a straight-line post-call segment) so `A64_FN_SCRATCH_X0`
    // keeps both arg0 and return value directly in `x0` with ZERO MOVs around `BL`!
    if (live >= 2u && live <= OPT_MAX_FN_INSNS) {
        uint tgt_bits[64];
        bool has_multi_arg_call = false;
        for (uint i = 0u; i < 64u; i++) tgt_bits[i] = 0u;
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if ((op == OP_CALL || op == OP_EXTERN_CALL) && opt_c(w) > 1u) has_multi_arg_call = true;
            if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
                int t = int(pc) + opt_imm(w);
                if (t >= 0 && uint(t) < live) opt_set_bit(tgt_bits, uint(t));
            }
        }
        uint x0_ret_reg = 0xFFu;
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            uint a = opt_a(w);
            uint b = opt_b(w);
            uint c = opt_c(w);
            int imm = opt_imm(w);
            if (op == OP_CALL && c == 1u && a == b && b >= fn.param_count) {
                if (x0_ret_reg == 0xFFu || b < x0_ret_reg) x0_ret_reg = b;
                continue;
            }
            if (op != OP_CALL || c != 1u || a == b || b <= a || a < fn.param_count || b < fn.param_count) {
                continue;
            }
            uint seg_lim = min(live, pc + 9u);
            uint last_use_a = 0u;
            for (uint q = pc + 1u; q < seg_lim; q++) {
                if (opt_is_bit(tgt_bits, q)) break;
                ulong qw = scratch_code[base + q];
                uint qop = opt_op(qw);
                uint qa = opt_a(qw);
                if (qop == OP_CALL || qop == OP_EXTERN_CALL || qop == OP_JMP || qop == OP_JZ ||
                    qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ || qop == OP_RET_VOID || qop == OP_TRAP) {
                    break;
                }
                if (opt_insn_reads(qw, a)) last_use_a = q;
                if (opt_insn_def(qw) == b || (qop == OP_LOAD_HI32 && qa == b)) break;
                if (qop == OP_RET) break;
            }
            if (last_use_a == 0u) continue;
            bool ok = true;
            for (uint q = 0u; q < live; q++) {
                if (q == pc) continue;
                ulong qw = scratch_code[base + q];
                uint qop = opt_op(qw);
                uint qa = opt_a(qw);
                if (opt_insn_def(qw) == a || (qop == OP_LOAD_HI32 && qa == a)) { ok = false; break; }
                if (opt_insn_reads(qw, b)) { ok = false; break; }
                if ((q <= pc || q > last_use_a) && opt_insn_reads(qw, a)) { ok = false; break; }
                if (q > pc && q <= last_use_a && (opt_insn_def(qw) == b || (qop == OP_LOAD_HI32 && qa == b))) {
                    ok = false; break;
                }
            }
            if (ok) {
                scratch_code[base + pc] = encode_insn(OP_CALL, b, b, 1u, imm);
                for (uint q = pc + 1u; q <= last_use_a; q++) {
                    scratch_code[base + q] = opt_replace_reg_reads(scratch_code[base + q], a, b);
                }
                if (x0_ret_reg == 0xFFu || b < x0_ret_reg) x0_ret_reg = b;
            }
        }
        // Opt v9-B: Coalesce `q: ALU dst=d; q+1: RET d` -> `dst=x0_ret_reg; RET x0_ret_reg` for SCRATCH_X0 fns!
        if (!has_multi_arg_call && x0_ret_reg != 0xFFu && live >= 4u) {
            for (uint q = 2u; q + 1u < live; q++) {
                if (opt_is_bit(tgt_bits, q + 1u)) continue;
                ulong rw = scratch_code[base + q + 1u];
                uint rop = opt_op(rw);
                uint ra = opt_a(rw);
                if (rop != OP_RET || ra == x0_ret_reg) continue;
                ulong qw = scratch_code[base + q];
                if (opt_a(qw) == ra && opt_is_ret_x0_coalesce_op(opt_op(qw))) {
                    scratch_code[base + q] = (qw & ~0xFF00UL) | (ulong(x0_ret_reg) << 8);
                    scratch_code[base + q + 1u] = encode_insn(OP_RET, x0_ret_reg, 0u, 0u, 0);
                }
            }
        }
    }

    // 3d1. Opt v10-C: Contiguous call-arg copy-run coalescing (1:1 mirror of `coalesce_call_arg_runs`).
    live = opt_coalesce_call_arg_runs(scratch_code, base, live, old_to_new);

    // 3d1b. Opt v14-C: Invert `COND_BR -> +2; JMP T` -> `!COND_BR -> T` before LICM & backedge inversion.
    live = opt_invert_branch_over_jmp(scratch_code, base, live, old_to_new);

    // 3d2. Inner-loop multi-word `OP_LOAD_IMM` / `OP_LOAD_HI32` LICM (1:1 mirror of `hoist_loop_consts`).
    if (live >= 5u && live <= OPT_MAX_FN_INSNS) {
        opt_hoist_loop_consts(scratch_code, base, live, fn.param_count, max_reg_plus1);
    }

    // 3e. Zero-growth loop-backedge inversion (1:1 mirror of opt.rs):
    // Replace `jpc: OP_JMP -> hdr` with inverted `OP_CMP_JZ(ha, hb, hc ^ CMP_FLAG_JNZ) -> (hdr + 1)`
    // whenever `hdr` is `OP_CMP_JZ -> (jpc + 1)`, eliminating 1 unconditional branch per iteration.
    for (uint jpc = 2u; jpc < live; jpc++) {
        ulong jw = scratch_code[base + jpc];
        if (opt_op(jw) != OP_JMP || jpc + 1u >= live) continue;
        int hdr_i = int(jpc) + opt_imm(jw);
        if (hdr_i < 0) continue;
        uint hdr = uint(hdr_i);
        if (hdr + 1u >= jpc) continue;
        ulong hw = scratch_code[base + hdr];
        if (opt_op(hw) == OP_CMP_JZ && int(hdr) + opt_imm(hw) == int(jpc) + 1) {
            uint inv_hc = opt_c(hw) ^ CMP_FLAG_JNZ;
            int new_rel = int(hdr + 1u) - int(jpc);
            scratch_code[base + jpc] = encode_insn(OP_CMP_JZ, opt_a(hw), opt_b(hw), inv_hc, new_rel);
        } else if (opt_op(hw) == OP_TBZ && int(hdr) + opt_imm(hw) == int(jpc) + 1) {
            int new_rel = int(hdr + 1u) - int(jpc);
            scratch_code[base + jpc] = encode_insn(OP_TBZ, opt_a(hw), opt_b(hw), opt_c(hw) ^ 1u, new_rel);
        }
    }

    // 3e2. Opt v10-D: Preheader LOAD_IMM fold into header & inverted backedge OP_CMP_JZ.
    live = opt_fold_loop_header_cmp_imm(scratch_code, base, live, old_to_new);

    // 3e3. Opt v11-B + v12-C/D: IV/MUL-loop BCE, base-ptr SR, 2-insn backedge inversion, and const-branch folding.
    live = opt_loop_bce_and_sr(scratch_code, base, live, scratch_cap, max_reg_plus1, old_to_new);
    live = opt_mul_loop_bce_and_invert(scratch_code, base, live, scratch_cap, max_reg_plus1, old_to_new);
    live = opt_fold_const_branches(scratch_code, base, live, old_to_new);

    // 3e4. Opt v12-A: Normalize void early-exit entry guard to `0: CMP_JZ -> +2; 1: RET_VOID` for shrink-wrapping.
    live = opt_normalize_void_shrink_wrap(scratch_code, base, live, fn.param_count, scratch_cap);

    // 3e5. Opt v13-B: Self-recursive early-exit base-case guard specialization (`fib`, `quicksort`, etc.).
    live = opt_guard_self_recursive_calls(scratch_code, base, live, fn.old_pc, fn.param_count, scratch_cap);

    // 3e5b. Opt v14-F1..3 + 14-D: Post-LICM const-branch fold, redundant guard/post-loop BCE, and read-only box SROA.
    live = opt_post_v14_quicksort_and_const_br(scratch_code, base, live, fn.param_count, old_to_new);
    live = opt_sroa_readonly_box_alloca(scratch_code, base, live, fn.param_count, old_to_new);

    // 3e6. Opt v13-C / v15-F: Non-escaping small-`ALLOCA` SROA w/ `LDP64`/`STP64` & scalar-slot promotion.
    live = opt_sroa_local_alloca(scratch_code, base, live, fn.param_count, scratch_cap, max_reg_plus1, old_to_new);

    // 3e7. Opt v14-E: Basic-block CSE for repeated `LOAD_IMM + MADD` base pointers (unlocks `LDP64`/`STP64`).
    live = opt_cse_madd_base_ptrs(scratch_code, base, live, max_reg_plus1, old_to_new);

    // 3e8. Opt v15: Post-SROA copy-prop, `FMUL 2.0 -> FADD`, zero-growth loop-inv hoisting, & gap `LDP64` fusion.
    live = opt_post_v15_passes(scratch_code, base, live, max_reg_plus1, old_to_new);

    // 3f. Opt v9-C: Adjacent LOAD64/STORE64 -> OP_LDP64/OP_STP64 fusion (1:1 mirror of `fuse_ldp_stp`).
    live = opt_fuse_ldp_stp(scratch_code, base, live, old_to_new);

    // 3g. Opt v14-F4: Tail-recursion loop invariant `OP_LDP64` + `OP_BOUNDS_CHK` backedge retargeting.
    opt_hoist_tail_loop_ldp_bce(scratch_code, base, live, fn.old_pc, fn.param_count, max_reg_plus1);
    out_live = live;
    out_max_regs = max_reg_plus1;
    return false;
}
