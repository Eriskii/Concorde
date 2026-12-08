// Pass 2b (Part 2) + 2c: Load/store forwarding, BCE, CMP_JZ/CMP_SELECT/diamond if-conv, and DCE.

inline bool opt_is_const_fp_zero(thread const OptIterState& st, uint r) {
    return (r < OPT_TRACK_REGS) && (
        (opt_is_bit(st.const_bits, r) && (st.const_val[r] == 0L || as_type<ulong>(st.const_val[r]) == 0x8000000000000000UL)) ||
        (opt_is_bit(st.single_const_bits, r) && st.single_const_val[r] == 0UL)
    );
}

__attribute__((noinline))
static void opt_step_mem_cfg(
    device ulong*        scratch_code,
    uint                 base,
    uint                 n,
    thread uint&         pc,
    uint                 op,
    uint                 a,
    uint                 b,
    uint                 c,
    int                  imm,
    ulong                w,
    uint                 mod_stamp,
    thread OptIterState& st
) {
    if (op == OP_LOAD_IDX64 && c < OPT_TRACK_REGS && opt_is_bit(st.const_bits, c)) {
        long cv = st.const_val[c];
        if (cv >= 0L && cv < 4096L) {
            op = OP_LOAD64;
            imm = int(cv * 8L);
            scratch_code[base + pc] = encode_insn(OP_LOAD64, a, b, 0u, imm);
        }
    } else if (op == OP_STORE_IDX64 && imm == 0 && b < OPT_TRACK_REGS && opt_is_bit(st.const_bits, b)) {
        long bv = st.const_val[b];
        if (bv >= 0L && bv < 4096L) {
            op = OP_STORE64;
            b = c;
            imm = int(bv * 8L);
            scratch_code[base + pc] = encode_insn(OP_STORE64, a, b, 0u, imm);
        }
    } else if (op == OP_LOAD_IDX8 && c < OPT_TRACK_REGS && opt_is_bit(st.const_bits, c)) {
        long cv = st.const_val[c];
        if (cv >= 0L && cv < 4096L) {
            op = OP_LOAD8;
            imm = int(cv);
            scratch_code[base + pc] = encode_insn(OP_LOAD8, a, b, 0u, imm);
        }
    } else if (op == OP_STORE_IDX8 && b < OPT_TRACK_REGS && opt_is_bit(st.const_bits, b)) {
        long bv = st.const_val[b];
        if (bv >= 0L && bv < 4096L) {
            op = OP_STORE8;
            if (imm != 0) {
                b = 0u;
                c = 1u;
            } else {
                b = c;
                c = 0u;
            }
            imm = int(bv);
            scratch_code[base + pc] = encode_insn(OP_STORE8, a, b, c, imm);
        }
    }

    if (op == OP_LOAD64) {
        if (b < OPT_TRACK_REGS && opt_is_bit(st.mem.add_imm_bits, b) &&
            uint(st.mem.add_imm_src[b]) < OPT_TRACK_REGS &&
            st.last_mod_pc[uint(st.mem.add_imm_src[b])] == st.mem.add_imm_src_mod[b]) {
            long new_off = long(imm) + long(st.mem.add_imm_off[b]);
            if (new_off >= 0L && new_off < 32768L && (new_off & 7L) == 0L) {
                b = uint(st.mem.add_imm_src[b]);
                imm = int(new_off);
                scratch_code[base + pc] = encode_insn(OP_LOAD64, a, b, 0u, imm);
            }
        }
        uint prev_r = opt_mem_lookup_load(st.mem, b, 255u, imm, 0);
        if (prev_r != 0xFFFFFFFFu) {
            if (prev_r == a) {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            } else {
                bool p_const = (prev_r < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, prev_r);
                long pv = p_const ? st.const_val[prev_r] : 0L;
                uchar p_zh = (prev_r < OPT_TRACK_REGS) ? st.zero_hi[prev_r] : 0;
                scratch_code[base + pc] = encode_insn(OP_MOV, a, prev_r, 0u, 0);
                opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
                if (a < OPT_TRACK_REGS) {
                    if (p_const) {
                        opt_set_bit(st.const_bits, a);
                        st.const_val[a] = pv;
                        st.zero_hi[a] = opt_val_bit_width(pv);
                    } else if (prev_r < OPT_TRACK_REGS) {
                        opt_set_bit(st.copy_bits, a);
                        st.copy_src[a] = uchar(prev_r);
                        st.zero_hi[a] = p_zh;
                    }
                }
            }
            return;
        }
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (a != b) {
            opt_mem_record_load(st.mem, b, 255u, imm, a, 0);
        }
        return;
    }

    if (op == OP_STORE64) {
        if (a < OPT_TRACK_REGS && opt_is_bit(st.mem.add_imm_bits, a) &&
            uint(st.mem.add_imm_src[a]) < OPT_TRACK_REGS &&
            st.last_mod_pc[uint(st.mem.add_imm_src[a])] == st.mem.add_imm_src_mod[a]) {
            long new_off = long(imm) + long(st.mem.add_imm_off[a]);
            if (new_off >= 0L && new_off < 32768L && (new_off & 7L) == 0L) {
                a = uint(st.mem.add_imm_src[a]);
                imm = int(new_off);
                scratch_code[base + pc] = encode_insn(OP_STORE64, a, b, 0u, imm);
            }
        }
        st.mem.ld_valid = 0u;
        opt_mem_record_load(st.mem, a, 255u, imm, b, 0);
        return;
    }

    if (op == OP_LOAD8) {
        bool fused_idx8 = false;
        if (imm == 0 && b < OPT_TRACK_REGS && opt_is_bit(st.add_bits, b)) {
            uint lhs = uint(st.add_lhs[b]);
            uint rhs = uint(st.add_rhs[b]);
            if (lhs < OPT_TRACK_REGS && rhs < OPT_TRACK_REGS &&
                st.last_mod_pc[lhs] == st.add_lhs_mod[b] && st.last_mod_pc[rhs] == st.add_rhs_mod[b]) {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IDX8, a, lhs, rhs, 0);
                fused_idx8 = true;
            }
        }
        if (!fused_idx8) {
            if (b < OPT_TRACK_REGS && opt_is_bit(st.mem.add_imm_bits, b) &&
                uint(st.mem.add_imm_src[b]) < OPT_TRACK_REGS &&
                st.last_mod_pc[uint(st.mem.add_imm_src[b])] == st.mem.add_imm_src_mod[b]) {
                long new_off = long(imm) + long(st.mem.add_imm_off[b]);
                if (new_off >= 0L && new_off < 4096L) {
                    b = uint(st.mem.add_imm_src[b]);
                    imm = int(new_off);
                    scratch_code[base + pc] = encode_insn(OP_LOAD8, a, b, 0u, imm);
                }
            }
            uint prev_r = opt_mem_lookup_load(st.mem, b, 255u, imm, 1);
            if (prev_r != 0xFFFFFFFFu) {
                if (prev_r == a) {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else {
                    bool p_const = (prev_r < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, prev_r);
                    long pv = p_const ? (st.const_val[prev_r] & 255L) : 0L;
                    scratch_code[base + pc] = encode_insn(OP_MOV, a, prev_r, 0u, 0);
                    opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
                    if (a < OPT_TRACK_REGS) {
                        if (p_const) {
                            opt_set_bit(st.const_bits, a);
                            st.const_val[a] = pv;
                            st.zero_hi[a] = opt_val_bit_width(pv);
                        } else {
                            if (prev_r < OPT_TRACK_REGS) {
                                opt_set_bit(st.copy_bits, a);
                                st.copy_src[a] = uchar(prev_r);
                            }
                            st.zero_hi[a] = 8;
                        }
                    }
                }
                return;
            }
        }
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (a < OPT_TRACK_REGS) st.zero_hi[a] = 8;
        if (!fused_idx8 && a != b) {
            opt_mem_record_load(st.mem, b, 255u, imm, a, 1);
        }
        return;
    }

    if (op == OP_STORE8) {
        bool fused_idx8 = false;
        bool b_zero = (c != 0u) || ((b < OPT_TRACK_REGS) &&
            ((opt_is_bit(st.const_bits, b) && st.const_val[b] == 0L) ||
             (opt_is_bit(st.single_const_bits, b) && st.single_const_val[b] == 0UL)));
        if (imm == 0 && a < OPT_TRACK_REGS && opt_is_bit(st.add_bits, a)) {
            uint lhs = uint(st.add_lhs[a]);
            uint rhs = uint(st.add_rhs[a]);
            if (lhs < OPT_TRACK_REGS && rhs < OPT_TRACK_REGS &&
                st.last_mod_pc[lhs] == st.add_lhs_mod[a] && st.last_mod_pc[rhs] == st.add_rhs_mod[a]) {
                scratch_code[base + pc] = encode_insn(OP_STORE_IDX8, lhs, rhs, b_zero ? 0u : b, b_zero ? 1 : 0);
                fused_idx8 = true;
            }
        }
        if (!fused_idx8) {
            bool rewrite_s8 = false;
            if (c == 0u && b_zero) {
                b = 0u;
                c = 1u;
                rewrite_s8 = true;
            }
            if (a < OPT_TRACK_REGS && opt_is_bit(st.mem.add_imm_bits, a) &&
                uint(st.mem.add_imm_src[a]) < OPT_TRACK_REGS &&
                st.last_mod_pc[uint(st.mem.add_imm_src[a])] == st.mem.add_imm_src_mod[a]) {
                long new_off = long(imm) + long(st.mem.add_imm_off[a]);
                if (new_off >= 0L && new_off < 4096L) {
                    a = uint(st.mem.add_imm_src[a]);
                    imm = int(new_off);
                    rewrite_s8 = true;
                }
            }
            if (rewrite_s8) {
                scratch_code[base + pc] = encode_insn(OP_STORE8, a, b, c, imm);
            }
        }
        st.mem.ld_valid = 0u;
        if (!fused_idx8 && c == 0u && b < OPT_TRACK_REGS && st.zero_hi[b] > 0 && st.zero_hi[b] <= 8) {
            opt_mem_record_load(st.mem, a, 255u, imm, b, 1);
        }
        return;
    }

    if (op == OP_STORE_IDX64 || op == OP_STORE_IDX8) {
        if (imm == 0 && c < OPT_TRACK_REGS &&
            ((opt_is_bit(st.const_bits, c) && st.const_val[c] == 0L) ||
             (opt_is_bit(st.single_const_bits, c) && st.single_const_val[c] == 0UL))) {
            scratch_code[base + pc] = encode_insn(op, a, b, 0u, 1);
        }
        st.mem.ld_valid = 0u;
        return;
    }

    if (op == OP_LOAD_IDX64 || op == OP_LOAD_IDX8) {
        uchar kind = (op == OP_LOAD_IDX64) ? 2 : 3;
        uint sym_i = c;
        int sym_off = 0;
        opt_mem_resolve_sym_idx(st.mem, st.last_mod_pc, c, sym_i, sym_off);
        uint prev_r = opt_mem_lookup_load(st.mem, b, sym_i, sym_off, kind);
        if (prev_r != 0xFFFFFFFFu) {
            if (prev_r == a) {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            } else {
                bool p_const = (prev_r < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, prev_r);
                long pv = p_const ? ((kind == 3) ? (st.const_val[prev_r] & 255L) : st.const_val[prev_r]) : 0L;
                uchar p_zh = (prev_r < OPT_TRACK_REGS) ? st.zero_hi[prev_r] : 0;
                scratch_code[base + pc] = encode_insn(OP_MOV, a, prev_r, 0u, 0);
                opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
                if (a < OPT_TRACK_REGS) {
                    if (p_const) {
                        opt_set_bit(st.const_bits, a);
                        st.const_val[a] = pv;
                        st.zero_hi[a] = opt_val_bit_width(pv);
                    } else {
                        if (prev_r < OPT_TRACK_REGS) {
                            opt_set_bit(st.copy_bits, a);
                            st.copy_src[a] = uchar(prev_r);
                        }
                        st.zero_hi[a] = (kind == 3) ? 8 : p_zh;
                    }
                }
            }
            return;
        }
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (kind == 3 && a < OPT_TRACK_REGS) st.zero_hi[a] = 8;
        if (a != b && a != sym_i) {
            opt_mem_record_load(st.mem, b, sym_i, sym_off, a, kind);
        }
        return;
    }

    if (op == OP_LDP64) {
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, c, mod_stamp);
        return;
    }

    if (op == OP_STP64) {
        st.mem.ld_valid = 0u;
        return;
    }

    if (op == OP_CMP_JZ) {
        // Opt v13-E: Fold float `OP_CMP_JZ` against constant `±0.0` into 1-insn ARM64 `FCMP Dn, #0.0`.
        if ((c & CMP_FLAG_FLOAT) != 0u && (c & CMP_FLAG_IMM8) == 0u) {
            if (opt_is_const_fp_zero(st, b)) {
                scratch_code[base + pc] = encode_insn(OP_CMP_JZ, a, 0u, c | CMP_FLAG_IMM8, imm);
                return;
            } else if (opt_is_const_fp_zero(st, a)) {
                uint nc = (c & ~7u) | opt_swap_cmp_cond(c & 7u) | CMP_FLAG_IMM8;
                scratch_code[base + pc] = encode_insn(OP_CMP_JZ, b, 0u, nc, imm);
                return;
            }
        }
        // Branchless if-conversion: `CMP_JZ !(a != #0 | a == #0) -> tgt` wrapping a single
        // `ADD_IMM rd, rd, ±1` (ignoring intervening OP_NOPs) becomes `BOOL_NORM/NOT; ADD/SUB`!
        if (imm >= 2 && int(pc) + imm <= int(n) &&
            (c & CMP_FLAG_FLOAT) == 0u && (c & CMP_FLAG_IMM8) != 0u &&
            (c & CMP_FLAG_IMM_SH12) == 0u && b == 0u &&
            ((c & 7u) == CMP_COND_NE || (c & 7u) == CMP_COND_EQ)) {
            uint tgt = uint(int(pc) + imm);
            uint body_pc = pc + 1u;
            while (body_pc < tgt && opt_op(scratch_code[base + body_pc]) == OP_NOP && !opt_is_bit(st.target_bits, body_pc)) {
                body_pc++;
            }
            bool tail_all_nop = (body_pc < tgt) && !opt_is_bit(st.target_bits, body_pc);
            if (tail_all_nop) {
                for (uint q = body_pc + 1u; q < tgt; q++) {
                    if (opt_op(scratch_code[base + q]) != OP_NOP || opt_is_bit(st.target_bits, q)) {
                        tail_all_nop = false;
                        break;
                    }
                }
            }
            if (tail_all_nop) {
                ulong nw = scratch_code[base + body_pc];
                uint nop = opt_op(nw);
                uint na  = opt_a(nw);
                uint nb  = opt_b(nw);
                int nimm = opt_imm(nw);
                if (nop == OP_ADD_IMM && na == nb && na != a && (nimm == 1 || nimm == -1) &&
                    (st.use_cnt[a] == 1u || opt_is_dead_from(scratch_code, base, n, st.leader_bits, tgt, a))) {
                    bool inc_nz = (((c & 7u) == CMP_COND_NE) != ((c & CMP_FLAG_JNZ) != 0u));
                    bool a_is_bool = (a < OPT_TRACK_REGS) && (st.zero_hi[a] == 1);
                    if (nimm == 1 && !(inc_nz && a_is_bool)) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        scratch_code[base + body_pc] = encode_insn(OP_CINC, na, na, a, inc_nz ? 0 : 1);
                    } else {
                        if (inc_nz) {
                            scratch_code[base + pc] = a_is_bool
                                ? encode_insn(OP_NOP, 0u, 0u, 0u, 0)
                                : encode_insn(OP_BOOL_NORM, a, a, 0u, 0);
                        } else {
                            scratch_code[base + pc] = encode_insn(OP_NOT, a, a, 0u, 0);
                        }
                        scratch_code[base + body_pc] = encode_insn((nimm == 1) ? OP_ADD : OP_SUB, na, na, a, 0);
                        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
                        if (a < OPT_TRACK_REGS) st.zero_hi[a] = 1;
                    }
                    opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, na, body_pc + 1u);
                    pc = tgt - 1u;
                    return;
                }
            }
        }
        // Record dominating unsigned upper bound on fallthrough path (`pc + 1` if not a jump target).
        if ((c & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0u && (c & CMP_FLAG_UNSIGNED) != 0u) {
            uint cc_k = c & 7u;
            if (cc_k == CMP_COND_LT && (c & CMP_FLAG_IMM8) == 0u) {
                opt_mem_record_chk(st.mem, a, 0, b, 0, 0);
            }
            if (a < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE)) {
                bool has_k = false;
                ulong kval = 0UL;
                if ((c & CMP_FLAG_IMM8) != 0u) {
                    has_k = true;
                    kval = ((c & CMP_FLAG_IMM_SH12) != 0u) ? (ulong(b) << 12) : ulong(b);
                } else if (b < OPT_TRACK_REGS && opt_is_bit(st.const_bits, b) && st.const_val[b] >= 0L) {
                    has_k = true;
                    kval = as_type<ulong>(st.const_val[b]);
                } else if (b < OPT_TRACK_REGS && opt_is_bit(st.single_const_bits, b)) {
                    has_k = true;
                    kval = st.single_const_val[b];
                }
                if (has_k && kval < 0x7FFFFFFFUL) {
                    ulong excl = (cc_k == CMP_COND_LT) ? kval : (kval + 1UL);
                    if (!opt_is_bit(st.ub_bits, a) || excl < st.ub_excl[a]) {
                        opt_set_bit(st.ub_bits, a);
                        st.ub_excl[a] = excl;
                    }
                }
            }
        }
        return;
    }

    if ((op >= OP_EQ && op <= OP_GE) || (op >= OP_ULT && op <= OP_UGE)) {
        bool bc = (b < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, b);
        bool cc = (c < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, c);
        long bv = bc ? st.const_val[b] : 0L;
        long cv = cc ? st.const_val[c] : 0L;

        uint next_pc = pc + 1u;
        while (next_pc < n && opt_op(scratch_code[base + next_pc]) == OP_NOP && !opt_is_bit(st.leader_bits, next_pc)) {
            next_pc++;
        }
        if (next_pc < n && !opt_is_bit(st.leader_bits, next_pc)) {
            ulong nw = scratch_code[base + next_pc];
            uint nop = opt_op(nw);
            OptSelectMatch sm_chk;
            if ((nop == OP_JZ || nop == OP_JNZ) && opt_a(nw) == a &&
                !opt_match_select_diamond(scratch_code, base, n, st.target_bits, next_pc, sm_chk)) {
                int jrel = opt_imm(nw);
                int jtgt = int(next_pc) + jrel;
                bool dead_after = (st.use_cnt[a] == 1u) || (
                    jtgt >= 0 && uint(jtgt) < n &&
                    opt_is_dead_from(scratch_code, base, n, st.leader_bits, next_pc + 1u, a) &&
                    opt_is_dead_from(scratch_code, base, n, st.leader_bits, uint(jtgt), a)
                );
                if (dead_after) {
                    uint cond = opt_cmp_op_to_cond(op);
                    if (nop == OP_JNZ) cond ^= 1u;
                    uint f_a = b;
                    uint f_b = c;
                    uint f_c = cond;
                    uint ib = 0u;
                    uint ic = 0u;
                    if (cc && opt_try_cmp_jz_imm(cond, cv, ib, ic)) {
                        f_a = b; f_b = ib; f_c = ic;
                    } else if (bc && opt_try_cmp_jz_imm(opt_swap_cmp_cond(cond), bv, ib, ic)) {
                        f_a = c; f_b = ib; f_c = ic;
                    }
                    scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, f_a, f_b, f_c, jrel);
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
                    // Also propagate dominating unsigned bound from this newly fused CMP_JZ!
                    if ((f_c & CMP_FLAG_UNSIGNED) != 0u) {
                        uint cc_k = f_c & 7u;
                        if (cc_k == CMP_COND_LT && (f_c & CMP_FLAG_IMM8) == 0u) {
                            opt_mem_record_chk(st.mem, f_a, 0, f_b, 0, 0);
                        }
                        if (f_a < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE)) {
                            bool has_k = false;
                            ulong kval = 0UL;
                            if ((f_c & CMP_FLAG_IMM8) != 0u) {
                                has_k = true;
                                kval = ((f_c & CMP_FLAG_IMM_SH12) != 0u) ? (ulong(f_b) << 12) : ulong(f_b);
                            } else if (f_b < OPT_TRACK_REGS && opt_is_bit(st.const_bits, f_b) && st.const_val[f_b] >= 0L) {
                                has_k = true; kval = as_type<ulong>(st.const_val[f_b]);
                            } else if (f_b < OPT_TRACK_REGS && opt_is_bit(st.single_const_bits, f_b)) {
                                has_k = true; kval = st.single_const_val[f_b];
                            }
                            if (has_k && kval < 0x7FFFFFFFUL) {
                                ulong excl = (cc_k == CMP_COND_LT) ? kval : (kval + 1UL);
                                if (!opt_is_bit(st.ub_bits, f_a) || excl < st.ub_excl[f_a]) {
                                    opt_set_bit(st.ub_bits, f_a);
                                    st.ub_excl[f_a] = excl;
                                }
                            }
                        }
                    }
                    pc = next_pc;
                    return;
                }
            } else if (nop == OP_SELECT && !(bc && cc)) {
                uint sa = opt_a(nw);
                uint sb = opt_b(nw);
                uint sc = opt_c(nw);
                uint scond = as_type<uint>(opt_imm(nw)) & 0xFFu;
                if (scond == a && sb != a && sc != a) {
                    bool dead_after = (st.use_cnt[a] == 1u) || (
                        (next_pc + 1u) < n &&
                        opt_is_dead_from(scratch_code, base, n, st.leader_bits, next_pc + 1u, a)
                    );
                    if (dead_after) {
                        uint cond = opt_cmp_op_to_cond(op);
                        uint f_lhs = b;
                        uint f_rhs = c;
                        uint f_fl = cond;
                        uint ib = 0u;
                        uint ic = 0u;
                        if (cc && opt_try_cmp_jz_imm(cond, cv, ib, ic)) {
                            f_lhs = b; f_rhs = ib; f_fl = ic;
                        } else if (bc && opt_try_cmp_jz_imm(opt_swap_cmp_cond(cond), bv, ib, ic)) {
                            f_lhs = c; f_rhs = ib; f_fl = ic;
                        }
                        int packed = int(f_lhs | (f_rhs << 8) | (f_fl << 16));
                        scratch_code[base + next_pc] = encode_insn(OP_CMP_SELECT, sa, sb, sc, packed);
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
                        pc = next_pc - 1u;
                        return;
                    }
                }
            }
        }

        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (bc && cc) {
            long rv = 0L;
            ulong bu = as_type<ulong>(bv);
            ulong cu = as_type<ulong>(cv);
            if (op == OP_EQ) rv = (bv == cv) ? 1L : 0L;
            else if (op == OP_NE) rv = (bv != cv) ? 1L : 0L;
            else if (op == OP_LT) rv = (bv < cv) ? 1L : 0L;
            else if (op == OP_LE) rv = (bv <= cv) ? 1L : 0L;
            else if (op == OP_GT) rv = (bv > cv) ? 1L : 0L;
            else if (op == OP_GE) rv = (bv >= cv) ? 1L : 0L;
            else if (op == OP_ULT) rv = (bu < cu) ? 1L : 0L;
            else if (op == OP_ULE) rv = (bu <= cu) ? 1L : 0L;
            else if (op == OP_UGT) rv = (bu > cu) ? 1L : 0L;
            else rv = (bu >= cu) ? 1L : 0L;
            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
            if (a < OPT_TRACK_REGS) {
                opt_set_bit(st.const_bits, a);
                st.const_val[a] = rv;
                st.zero_hi[a] = 1;
            }
        } else if (a < OPT_TRACK_REGS) {
            st.zero_hi[a] = 1;
        }
        return;
    }

    if (op >= OP_FEQ && op <= OP_FGE) {
        uint next_pc = pc + 1u;
        while (next_pc < n && opt_op(scratch_code[base + next_pc]) == OP_NOP && !opt_is_bit(st.leader_bits, next_pc)) {
            next_pc++;
        }
        if (next_pc < n && !opt_is_bit(st.leader_bits, next_pc)) {
            ulong nw = scratch_code[base + next_pc];
            uint nop = opt_op(nw);
            OptSelectMatch sm_chk;
            if ((nop == OP_JZ || nop == OP_JNZ) && opt_a(nw) == a &&
                !opt_match_select_diamond(scratch_code, base, n, st.target_bits, next_pc, sm_chk)) {
                int jrel = opt_imm(nw);
                int jtgt = int(next_pc) + jrel;
                bool dead_after = (st.use_cnt[a] == 1u) || (
                    jtgt >= 0 && uint(jtgt) < n &&
                    opt_is_dead_from(scratch_code, base, n, st.leader_bits, next_pc + 1u, a) &&
                    opt_is_dead_from(scratch_code, base, n, st.leader_bits, uint(jtgt), a)
                );
                if (dead_after) {
                    uint flhs = b, frhs = c, fcc = opt_fcmp_op_to_cond(op), fimm = 0u;
                    if (opt_is_const_fp_zero(st, c)) {
                        frhs = 0u; fimm = CMP_FLAG_IMM8;
                    } else if (opt_is_const_fp_zero(st, b)) {
                        flhs = c; frhs = 0u; fcc = opt_swap_cmp_cond(fcc); fimm = CMP_FLAG_IMM8;
                    }
                    uint fcond = fcc | CMP_FLAG_FLOAT | fimm | ((nop == OP_JNZ) ? CMP_FLAG_JNZ : 0u);
                    scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, flhs, frhs, fcond, jrel);
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
                    pc = next_pc;
                    return;
                }
            } else if (nop == OP_SELECT) {
                uint sa = opt_a(nw);
                uint sb = opt_b(nw);
                uint sc = opt_c(nw);
                uint scond = as_type<uint>(opt_imm(nw)) & 0xFFu;
                if (scond == a && sb != a && sc != a) {
                    bool dead_after = (st.use_cnt[a] == 1u) || (
                        (next_pc + 1u) < n &&
                        opt_is_dead_from(scratch_code, base, n, st.leader_bits, next_pc + 1u, a)
                    );
                    if (dead_after) {
                        uint flhs = b, frhs = c, fcc = opt_fcmp_op_to_cond(op), fimm = 0u;
                        if (opt_is_const_fp_zero(st, c)) {
                            frhs = 0u; fimm = CMP_FLAG_IMM8;
                        } else if (opt_is_const_fp_zero(st, b)) {
                            flhs = c; frhs = 0u; fcc = opt_swap_cmp_cond(fcc); fimm = CMP_FLAG_IMM8;
                        }
                        uint ffl = fcc | CMP_FLAG_FLOAT | fimm;
                        int packed = int(flhs | (frhs << 8) | (ffl << 16));
                        scratch_code[base + next_pc] = encode_insn(OP_CMP_SELECT, sa, sb, sc, packed);
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
                        pc = next_pc - 1u;
                        return;
                    }
                }
            }
        }
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (a < OPT_TRACK_REGS) st.zero_hi[a] = 1;
        return;
    }

    if (op == OP_JZ || op == OP_JNZ) {
        OptSelectMatch sm;
        if (opt_match_select_diamond(scratch_code, base, n, st.target_bits, pc, sm)) {
            uint tv = opt_resolve_copy(st.copy_bits, st.copy_src, sm.true_v);
            uint fv = opt_resolve_copy(st.copy_bits, st.copy_src, sm.false_v);
            bool cond_const = (a < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, a);
            if (sm.jmp_pc == 0xFFFFFFFEu) {
                ulong sel_w;
                uint ret_r;
                if (tv == fv) {
                    sel_w = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    ret_r = tv;
                } else if (cond_const) {
                    uint chosen = (st.const_val[a] != 0L) ? tv : fv;
                    sel_w = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    ret_r = chosen;
                } else {
                    sel_w = encode_insn(OP_SELECT, tv, tv, fv, int(a));
                    ret_r = tv;
                }
                scratch_code[base + pc] = sel_w;
                scratch_code[base + sm.t_pc] = encode_insn(OP_RET, ret_r, 0u, 0u, 0);
                uint clear_end = (sm.fv_pc != 0xFFFFFFFFu) ? (sm.fv_pc + 1u) : sm.m_pc;
                for (uint q = sm.t_pc + 1u; q < clear_end; q++) {
                    scratch_code[base + q] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                }
                opt_clear_forward_state(st);
                pc = sm.m_pc - 1u;
                return;
            }
            ulong sel_w;
            if (tv == fv) {
                sel_w = (sm.dst == tv) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, sm.dst, tv, 0u, 0);
            } else if (cond_const) {
                uint chosen = (st.const_val[a] != 0L) ? tv : fv;
                sel_w = (sm.dst == chosen) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, sm.dst, chosen, 0u, 0);
            } else {
                sel_w = encode_insn(OP_SELECT, sm.dst, tv, fv, int(a));
            }
            scratch_code[base + pc] = sel_w;
            scratch_code[base + sm.t_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            if (sm.jmp_pc != 0xFFFFFFFFu) {
                scratch_code[base + sm.jmp_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                scratch_code[base + sm.fv_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            }
            opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, sm.dst, mod_stamp);
            pc = sm.m_pc - 1u;
            return;
        }
        return;
    }

    if (op == OP_SELECT) {
        uint d = as_type<uint>(imm) & 0xFFu;
        bool dc = (d < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, d);
        bool has_ch = false;
        uint ch = 0u;
        if (b == c) {
            has_ch = true;
            ch = b;
        } else if (dc) {
            has_ch = true;
            ch = (st.const_val[d] != 0L) ? b : c;
        }
        if (has_ch) {
            if (ch == a) {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                return;
            }
            scratch_code[base + pc] = encode_insn(OP_MOV, a, ch, 0u, 0);
            bool ch_const = (ch < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, ch);
            long ch_cv = ch_const ? st.const_val[ch] : 0L;
            uchar ch_zh = (ch < OPT_TRACK_REGS) ? st.zero_hi[ch] : 0;
            opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
            if (a < OPT_TRACK_REGS) {
                if (ch_const) {
                    opt_set_bit(st.const_bits, a);
                    st.const_val[a] = ch_cv;
                    st.zero_hi[a] = opt_val_bit_width(ch_cv);
                } else {
                    if (ch < OPT_TRACK_REGS) {
                        opt_set_bit(st.copy_bits, a);
                        st.copy_src[a] = uchar(ch);
                    }
                    st.zero_hi[a] = ch_zh;
                }
            }
            return;
        }
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        return;
    }

    if (op == OP_CMP_SELECT) {
        uint u = as_type<uint>(imm);
        uint lhs = u & 0xFFu;
        uint rhs = (u >> 8) & 0xFFu;
        uint fl = (u >> 16) & 0xFFu;
        bool has_ch = false;
        uint ch = 0u;
        if (b == c) {
            has_ch = true;
            ch = b;
        } else if ((fl & CMP_FLAG_FLOAT) == 0u) {
            bool lc = (lhs < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, lhs);
            bool rc = ((fl & CMP_FLAG_IMM8) != 0u) || ((rhs < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, rhs));
            if (lc && rc) {
                long lv = st.const_val[lhs];
                long rv = ((fl & CMP_FLAG_IMM8) != 0u)
                    ? (((fl & CMP_FLAG_IMM_SH12) != 0u) ? (long(rhs) << 12) : long(rhs))
                    : st.const_val[rhs];
                uint cc_k = fl & 7u;
                bool cond_t = false;
                if ((fl & CMP_FLAG_UNSIGNED) != 0u) {
                    ulong lu = as_type<ulong>(lv);
                    ulong ru = as_type<ulong>(rv);
                    if (cc_k == CMP_COND_EQ) cond_t = (lu == ru);
                    else if (cc_k == CMP_COND_NE) cond_t = (lu != ru);
                    else if (cc_k == CMP_COND_LT) cond_t = (lu < ru);
                    else if (cc_k == CMP_COND_GE) cond_t = (lu >= ru);
                    else if (cc_k == CMP_COND_LE) cond_t = (lu <= ru);
                    else cond_t = (lu > ru);
                } else {
                    if (cc_k == CMP_COND_EQ) cond_t = (lv == rv);
                    else if (cc_k == CMP_COND_NE) cond_t = (lv != rv);
                    else if (cc_k == CMP_COND_LT) cond_t = (lv < rv);
                    else if (cc_k == CMP_COND_GE) cond_t = (lv >= rv);
                    else if (cc_k == CMP_COND_LE) cond_t = (lv <= rv);
                    else cond_t = (lv > rv);
                }
                has_ch = true;
                ch = cond_t ? b : c;
            }
        } else if ((fl & CMP_FLAG_IMM8) == 0u) {
            if (opt_is_const_fp_zero(st, rhs)) {
                int packed = int(lhs | ((fl | CMP_FLAG_IMM8) << 16));
                scratch_code[base + pc] = encode_insn(OP_CMP_SELECT, a, b, c, packed);
            } else if (opt_is_const_fp_zero(st, lhs)) {
                uint nfl = (fl & ~7u) | opt_swap_cmp_cond(fl & 7u) | CMP_FLAG_IMM8;
                int packed = int(rhs | (nfl << 16));
                scratch_code[base + pc] = encode_insn(OP_CMP_SELECT, a, b, c, packed);
            }
        }
        if (has_ch) {
            if (ch == a) {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                return;
            }
            scratch_code[base + pc] = encode_insn(OP_MOV, a, ch, 0u, 0);
            bool ch_const = (ch < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, ch);
            long ch_cv = ch_const ? st.const_val[ch] : 0L;
            uchar ch_zh = (ch < OPT_TRACK_REGS) ? st.zero_hi[ch] : 0;
            opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
            if (a < OPT_TRACK_REGS) {
                if (ch_const) {
                    opt_set_bit(st.const_bits, a);
                    st.const_val[a] = ch_cv;
                    st.zero_hi[a] = opt_val_bit_width(ch_cv);
                } else {
                    if (ch < OPT_TRACK_REGS) {
                        opt_set_bit(st.copy_bits, a);
                        st.copy_src[a] = uchar(ch);
                    }
                    st.zero_hi[a] = ch_zh;
                }
            }
            return;
        }
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        return;
    }

    if (op == OP_BOUNDS_CHK) {
        bool ac = (a < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, a);
        long av = ac ? st.const_val[a] : 0L;
        bool lc = (c != 0u) || ((b < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, b));
        long lv = (c != 0u) ? long(imm) : (lc ? st.const_val[b] : 0L);
        bool eff_const = (c != 0u) || (lc && lv >= 0L && lv <= 2147483647L);
        int eff_imm = (c != 0u) ? imm : int(lv);
        uint sym_a = a;
        int sym_off = 0;
        opt_mem_resolve_sym_idx(st.mem, st.last_mod_pc, a, sym_a, sym_off);
        if (ac && lc && av >= 0L && lv > av) {
            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
        } else if (lc && lv > 0L && a < OPT_TRACK_REGS && opt_is_bit(st.ub_bits, a) && st.ub_excl[a] <= as_type<ulong>(lv)) {
            // Dominating unsigned loop guard proves `(u64)r[a] < (u64)len`!
            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
        } else if (opt_mem_has_chk(st.mem, a, 0, b, eff_imm, eff_const ? 1 : 0) ||
                   (sym_a != a && opt_mem_has_chk(st.mem, sym_a, sym_off, b, eff_imm, eff_const ? 1 : 0)) ||
                   (c == 0u && (opt_has_entry_chk(st, a, b) || opt_has_transitive_entry_chk(st, a, b)))) {
            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
        } else {
            if (c == 0u && lc && lv >= 0L && lv <= 2147483647L) {
                scratch_code[base + pc] = encode_insn(OP_BOUNDS_CHK, a, 0u, 1u, int(lv));
            }
            if (!eff_const || eff_imm >= 0) {
                opt_mem_record_chk(st.mem, a, 0, b, eff_imm, eff_const ? 1 : 0);
                if (sym_a != a) {
                    opt_mem_record_chk(st.mem, sym_a, sym_off, b, eff_imm, eff_const ? 1 : 0);
                }
            }
            if (c == 0u && st.backedge_to_0 == 0 && pc < st.entry_end_pc &&
                a < OPT_TRACK_REGS && b < OPT_TRACK_REGS &&
                uint(st.last_def_pc[a]) <= pc && uint(st.last_def_pc[b]) <= pc) {
                opt_record_entry_chk(st, a, b);
            }
        }
        return;
    }

    if (op == OP_CALL || op == OP_EXTERN_CALL || op == OP_JMP || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) {
        opt_clear_forward_state(st);
        return;
    }

    uint def_r = opt_insn_def(w);
    if (def_r != 0xFFFFFFFFu) {
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, def_r, mod_stamp);
    }
}

__attribute__((noinline))
static void opt_pass_dce(
    device ulong*        scratch_code,
    uint                 base,
    uint                 n,
    thread OptIterState& st
) {
    // Step 2c: Single-use temp-MOV destination folding & dead pure-op elimination.
    opt_count_uses(scratch_code, base, n, st.leader_bits, st.use_cnt);
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_NOP) continue;

        if (op == OP_LOAD_IMM && pc + 1u < n && !opt_is_bit(st.leader_bits, pc + 1u)) {
            ulong hw = scratch_code[base + pc + 1u];
            uint r = opt_a(w);
            if (opt_op(hw) == OP_LOAD_HI32 && opt_a(hw) == r) {
                uint next_pc = pc + 2u;
                while (next_pc < n && opt_op(scratch_code[base + next_pc]) == OP_NOP && !opt_is_bit(st.leader_bits, next_pc)) {
                    next_pc++;
                }
                if (next_pc < n && !opt_is_bit(st.leader_bits, next_pc)) {
                    ulong nw = scratch_code[base + next_pc];
                    if (opt_op(nw) == OP_MOV && opt_b(nw) == r && opt_a(nw) != r &&
                        opt_is_dead_from(scratch_code, base, n, st.leader_bits, next_pc + 1u, r)) {
                        uint na = opt_a(nw);
                        scratch_code[base + pc] = (w & ~0xFF00UL) | (ulong(na & 0xFFu) << 8);
                        scratch_code[base + pc + 1u] = (hw & ~0xFF00UL) | (ulong(na & 0xFFu) << 8);
                        scratch_code[base + next_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        pc++;
                        continue;
                    }
                }
            }
        }

        uint def_r = opt_insn_def(w);
        if (def_r != 0xFFFFFFFFu) {
            uint next_pc = pc + 1u;
            while (next_pc < n && opt_op(scratch_code[base + next_pc]) == OP_NOP && !opt_is_bit(st.leader_bits, next_pc)) {
                next_pc++;
            }
            if (next_pc < n && !opt_is_bit(st.leader_bits, next_pc)) {
                ulong nw = scratch_code[base + next_pc];
                uint nop = opt_op(nw);
                if (nop == OP_MOV && opt_b(nw) == def_r && opt_a(nw) != def_r) {
                    bool dead_t = (st.use_cnt[def_r] == 1u)
                        || opt_is_dead_from(scratch_code, base, n, st.leader_bits, next_pc + 1u, def_r);
                    if (dead_t) {
                        uint new_dst = opt_a(nw);
                        ulong rewritten = (w & ~0xFF00UL) | (ulong(new_dst & 0xFFu) << 8);
                        scratch_code[base + pc] = rewritten;
                        scratch_code[base + next_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        continue;
                    }
                }
            }
        }

        if (opt_is_pure_def(op)) {
            uint r = opt_a(w);
            if (op == OP_LOAD_IMM && pc + 1u < n && !opt_is_bit(st.leader_bits, pc + 1u)) {
                ulong nw = scratch_code[base + pc + 1u];
                if (opt_op(nw) == OP_LOAD_HI32 && opt_a(nw) == r) {
                    if (st.use_cnt[r] == 0u || opt_is_dead_from(scratch_code, base, n, st.leader_bits, pc + 2u, r)) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        scratch_code[base + pc + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    }
                    pc++;
                    continue;
                }
            }
            if (st.use_cnt[r] == 0u || opt_is_dead_from(scratch_code, base, n, st.leader_bits, pc + 1u, r)) {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            }
        }
    }
}
