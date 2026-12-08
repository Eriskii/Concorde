// Pass 2a + 2b (Part 1a): Copy propagation, constant folding, immediate/unary/shift/bit-intrinsic passes.

__attribute__((noinline))
static bool opt_step_alu(
    device ulong*        scratch_code,
    uint                 base,
    uint                 n,
    thread uint&         pc,
    uint                 op,
    thread uint&         a,
    thread uint&         b,
    thread uint&         c,
    thread int&          imm,
    thread ulong&        w,
    uint                 mod_stamp,
    thread OptIterState& st
) {
    // Step 2a: Copy propagation into non-CALL scalar operands.
    bool changed_ops = false;
    if (op == OP_MOV || op == OP_NEG || op == OP_NOT || op == OP_BIT_NOT || op == OP_BOOL_NORM ||
        op == OP_LOAD64 || op == OP_LDP64 || op == OP_LOAD8 || op == OP_ADD_IMM ||
        op == OP_FNEG || op == OP_FSQRT || op == OP_FABS ||
        (op >= OP_FFLOOR && op <= OP_FTRUNC) ||
        (op >= OP_I64_TO_F64 && op <= OP_F64_TO_U64) ||
        (op >= OP_SHL_IMM && op <= OP_ROR_IMM) ||
        (op >= OP_CLZ && op <= OP_POPCNT) ||
        op == OP_UDIV_IMM || op == OP_UMOD_IMM) {
        uint nb = opt_resolve_copy(st.copy_bits, st.copy_src, b);
        if (nb != b) { b = nb; changed_ops = true; }
    } else if (op == OP_STP64) {
        uint na = opt_resolve_copy(st.copy_bits, st.copy_src, a);
        uint nb = opt_resolve_copy(st.copy_bits, st.copy_src, b);
        uint nc = opt_resolve_copy(st.copy_bits, st.copy_src, c);
        if (na != a || nb != b || nc != c) { a = na; b = nb; c = nc; changed_ops = true; }
    } else if (op == OP_STORE64) {
        uint na = opt_resolve_copy(st.copy_bits, st.copy_src, a);
        uint nb = opt_resolve_copy(st.copy_bits, st.copy_src, b);
        if (na != a || nb != b) { a = na; b = nb; changed_ops = true; }
    } else if (op == OP_STORE8) {
        uint na = opt_resolve_copy(st.copy_bits, st.copy_src, a);
        uint nb = (c == 0u) ? opt_resolve_copy(st.copy_bits, st.copy_src, b) : b;
        if (na != a || nb != b) { a = na; b = nb; changed_ops = true; }
    } else if (op == OP_STORE_IDX64 || op == OP_STORE_IDX8) {
        uint na = opt_resolve_copy(st.copy_bits, st.copy_src, a);
        uint nb = opt_resolve_copy(st.copy_bits, st.copy_src, b);
        uint nc = (imm == 0) ? opt_resolve_copy(st.copy_bits, st.copy_src, c) : c;
        if (na != a || nb != b || nc != c) { a = na; b = nb; c = nc; changed_ops = true; }
    } else if (op == OP_BOUNDS_CHK) {
        uint na = opt_resolve_copy(st.copy_bits, st.copy_src, a);
        uint nb = (c == 0u) ? opt_resolve_copy(st.copy_bits, st.copy_src, b) : b;
        if (na != a || nb != b) { a = na; b = nb; changed_ops = true; }
    } else if (op == OP_CMP_JZ) {
        uint na = opt_resolve_copy(st.copy_bits, st.copy_src, a);
        uint nb = ((c & CMP_FLAG_IMM8) == 0u) ? opt_resolve_copy(st.copy_bits, st.copy_src, b) : b;
        if (na != a || nb != b) { a = na; b = nb; changed_ops = true; }
    } else if (op == OP_JZ || op == OP_JNZ || op == OP_TBZ || op == OP_RET) {
        uint na = opt_resolve_copy(st.copy_bits, st.copy_src, a);
        if (na != a) { a = na; changed_ops = true; }
    } else if (op == OP_MADD || op == OP_MSUB || op == OP_FMADD || op == OP_SELECT) {
        uint d = as_type<uint>(imm) & 0xFFu;
        uint nb = opt_resolve_copy(st.copy_bits, st.copy_src, b);
        uint nc = opt_resolve_copy(st.copy_bits, st.copy_src, c);
        uint nd = opt_resolve_copy(st.copy_bits, st.copy_src, d);
        if (nb != b || nc != c || nd != d) {
            b = nb; c = nc; imm = int(nd); changed_ops = true;
        }
    } else if (op == OP_CMP_SELECT) {
        uint u = as_type<uint>(imm);
        uint lhs = u & 0xFFu;
        uint rhs = (u >> 8) & 0xFFu;
        uint fl = (u >> 16) & 0xFFu;
        uint nb = opt_resolve_copy(st.copy_bits, st.copy_src, b);
        uint nc = opt_resolve_copy(st.copy_bits, st.copy_src, c);
        uint nl = opt_resolve_copy(st.copy_bits, st.copy_src, lhs);
        uint nr = ((fl & CMP_FLAG_IMM8) == 0u) ? opt_resolve_copy(st.copy_bits, st.copy_src, rhs) : rhs;
        if (nb != b || nc != c || nl != lhs || nr != rhs) {
            b = nb; c = nc; imm = int(nl | (nr << 8) | (fl << 16)); changed_ops = true;
        }
    } else if ((op >= OP_ADD && op <= OP_SHR) || (op >= OP_EQ && op <= OP_GE) ||
               op == OP_LOAD_IDX64 || op == OP_LOAD_IDX8 ||
               op == OP_BIT_BIC || op == OP_ADD_SHL || op == OP_XOR_SHIFT || op == OP_CINC ||
               (op >= OP_UDIV && op <= OP_FDIV) || (op >= OP_FEQ && op <= OP_FGE)) {
        uint nb = opt_resolve_copy(st.copy_bits, st.copy_src, b);
        uint nc = opt_resolve_copy(st.copy_bits, st.copy_src, c);
        if (nb != b || nc != c) { b = nb; c = nc; changed_ops = true; }
    }
    if (changed_ops) {
        w = encode_insn(op, a, b, c, imm);
        scratch_code[base + pc] = w;
    }

    // Step 2b: Constant folding, strength reduction, immediate ops, ROR/IDX8 fusion, BCE, CMP_JZ.
    if (op == OP_LOAD_IMM) {
        long v = long(imm);
        bool next_is_hi32 = (pc + 1u < n) && !opt_is_bit(st.leader_bits, pc + 1u) &&
                            (opt_op(scratch_code[base + pc + 1u]) == OP_LOAD_HI32) &&
                            (opt_a(scratch_code[base + pc + 1u]) == a);
        if (!next_is_hi32 && a < OPT_TRACK_REGS && opt_is_bit(st.const_bits, a) && st.const_val[a] == v) {
            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            return true;
        }
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (pc + 1u < n && !opt_is_bit(st.leader_bits, pc + 1u)) {
            ulong nw = scratch_code[base + pc + 1u];
            if (opt_op(nw) == OP_LOAD_HI32 && opt_a(nw) == a) {
                ulong lo32 = ulong(as_type<uint>(imm));
                ulong hi32 = ulong(as_type<uint>(opt_imm(nw)));
                v = as_type<long>(lo32 | (hi32 << 32));
                if (a < OPT_TRACK_REGS) {
                    opt_set_bit(st.const_bits, a);
                    st.const_val[a] = v;
                    st.zero_hi[a] = opt_val_bit_width(v);
                    st.last_mod_pc[a] = ushort(pc + 2u);
                }
                pc++;
                return true;
            }
        }
        if (a < OPT_TRACK_REGS) {
            opt_set_bit(st.const_bits, a);
            st.const_val[a] = v;
            st.zero_hi[a] = opt_val_bit_width(v);
        }
        return true;
    }

    if (op == OP_LOAD_HI32) {
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (imm == 0 && a < OPT_TRACK_REGS) st.zero_hi[a] = 32;
        return true;
    }

    if (op == OP_MOV) {
        if (a == b) {
            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            return true;
        }
        bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, b);
        long bv = b_const ? st.const_val[b] : 0L;
        uchar b_zh = (b < OPT_TRACK_REGS) ? st.zero_hi[b] : 0;
        uchar b_sk = (b < OPT_TRACK_REGS) ? st.shift_kind[b] : 0;
        uchar b_ss = (b < OPT_TRACK_REGS) ? st.shift_src[b] : 0;
        uchar b_sa = (b < OPT_TRACK_REGS) ? st.shift_amt[b] : 0;
        ushort b_sm = (b < OPT_TRACK_REGS) ? st.shift_src_mod[b] : 0;
        bool b_ub = (b < OPT_TRACK_REGS) && opt_is_bit(st.ub_bits, b);
        ulong b_ube = b_ub ? st.ub_excl[b] : 0UL;
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (b_const) {
            if (opt_fits_i32(bv)) {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(bv));
            }
            if (a < OPT_TRACK_REGS) {
                opt_set_bit(st.const_bits, a);
                st.const_val[a] = bv;
                st.zero_hi[a] = opt_val_bit_width(bv);
            }
        } else if (a < OPT_TRACK_REGS) {
            if (b < OPT_TRACK_REGS) {
                opt_set_bit(st.copy_bits, a);
                st.copy_src[a] = uchar(b);
            }
            st.zero_hi[a] = b_zh;
            if (b_sk != 0) {
                st.shift_kind[a] = b_sk;
                st.shift_src[a] = b_ss;
                st.shift_amt[a] = b_sa;
                st.shift_src_mod[a] = b_sm;
            }
            if (b_ub) {
                opt_set_bit(st.ub_bits, a);
                st.ub_excl[a] = b_ube;
            }
        }
        return true;
    }

    if (op == OP_ADD_IMM) {
        bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, b);
        long bv = b_const ? st.const_val[b] : 0L;
        ushort b_mod = (b < OPT_TRACK_REGS) ? st.last_mod_pc[b] : 0;
        bool b_has_ai = !b_const && (b < OPT_TRACK_REGS) && opt_is_bit(st.mem.add_imm_bits, b) &&
                        (uint(st.mem.add_imm_src[b]) < OPT_TRACK_REGS) &&
                        (st.last_mod_pc[uint(st.mem.add_imm_src[b])] == st.mem.add_imm_src_mod[b]);
        uint ai_src = b_has_ai ? uint(st.mem.add_imm_src[b]) : b;
        long ai_off = b_has_ai ? (long(st.mem.add_imm_off[b]) + long(imm)) : long(imm);
        ushort ai_mod = b_has_ai ? st.mem.add_imm_src_mod[b] : b_mod;
        // Opt v7-C: Clobbered-temp symbolic `ADD_IMM a, b, imm; LOAD_IDX64/8 na, [nb + a]` CSE!
        if (!b_const && ai_src < OPT_TRACK_REGS && opt_fits_i32(ai_off)) {
            uint np = pc + 1u;
            while (np < n && opt_op(scratch_code[base + np]) == OP_NOP && !opt_is_bit(st.leader_bits, np)) {
                np++;
            }
            if (np < n && !opt_is_bit(st.leader_bits, np)) {
                ulong nw = scratch_code[base + np];
                uint nop = opt_op(nw);
                uint na = opt_a(nw);
                uint nb = opt_b(nw);
                uint nc = opt_c(nw);
                if ((nop == OP_LOAD_IDX64 || nop == OP_LOAD_IDX8) && nc == a && nb != a) {
                    uchar is8 = (nop == OP_LOAD_IDX8) ? 3 : 2;
                    uint prev_r = opt_mem_lookup_load(st.mem, nb, ai_src, int(ai_off), is8);
                    if (prev_r != 0xFFFFFFFFu &&
                        (na == a || opt_is_dead_from(scratch_code, base, n, st.leader_bits, np + 1u, a))) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        scratch_code[base + np] = (na == prev_r)
                            ? encode_insn(OP_NOP, 0u, 0u, 0u, 0)
                            : encode_insn(OP_MOV, na, prev_r, 0u, 0);
                        return true;
                    }
                }
            }
        }
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (b_const) {
            long rv = as_type<long>(as_type<ulong>(bv) + as_type<ulong>(long(imm)));
            if (opt_fits_i32(rv)) {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
                if (a < OPT_TRACK_REGS) {
                    opt_set_bit(st.const_bits, a);
                    st.const_val[a] = rv;
                    st.zero_hi[a] = opt_val_bit_width(rv);
                }
            }
        } else if (imm == 0) {
            if (a == b) {
                scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            } else {
                scratch_code[base + pc] = encode_insn(OP_MOV, a, b, 0u, 0);
                if (a < OPT_TRACK_REGS && b < OPT_TRACK_REGS) {
                    opt_set_bit(st.copy_bits, a);
                    st.copy_src[a] = uchar(b);
                }
            }
        } else {
            if (b_has_ai && ai_off >= -4095L && ai_off <= 4095L) {
                if (ai_off == 0L) {
                    if (a == ai_src) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    } else {
                        scratch_code[base + pc] = encode_insn(OP_MOV, a, ai_src, 0u, 0);
                        if (a < OPT_TRACK_REGS && ai_src < OPT_TRACK_REGS) {
                            opt_set_bit(st.copy_bits, a);
                            st.copy_src[a] = uchar(ai_src);
                        }
                    }
                    return true;
                } else {
                    scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, ai_src, 0u, int(ai_off));
                }
            }
            if (a < OPT_TRACK_REGS && ai_src < OPT_TRACK_REGS && a != ai_src && opt_fits_i32(ai_off)) {
                opt_set_bit(st.mem.add_imm_bits, a);
                st.mem.add_imm_src[a] = uchar(ai_src);
                st.mem.add_imm_off[a] = int(ai_off);
                st.mem.add_imm_src_mod[a] = ai_mod;
            }
        }
        return true;
    }

    if (op == OP_SHL_IMM || op == OP_SHR_IMM || op == OP_LSHR_IMM || op == OP_AND_MASK || op == OP_ROR_IMM) {
        bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, b);
        long bv = b_const ? st.const_val[b] : 0L;
        uchar b_zh = (b < OPT_TRACK_REGS) ? st.zero_hi[b] : 0;
        uchar b_sk = (b < OPT_TRACK_REGS) ? st.shift_kind[b] : 0;
        uchar b_ss = (b < OPT_TRACK_REGS) ? st.shift_src[b] : 0;
        uchar b_sa = (b < OPT_TRACK_REGS) ? st.shift_amt[b] : 0;
        ushort b_sm = (b < OPT_TRACK_REGS) ? st.shift_src_mod[b] : 0;
        ushort b_mod = (b < OPT_TRACK_REGS) ? st.last_mod_pc[b] : 0;
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);

        uint uimm = as_type<uint>(imm);
        if (b_const) {
            ulong bu = as_type<ulong>(bv);
            long rv = 0L;
            if (op == OP_SHL_IMM)       rv = as_type<long>(bu << (uimm & 63u));
            else if (op == OP_SHR_IMM)  rv = bv >> (uimm & 63u);
            else if (op == OP_LSHR_IMM) rv = as_type<long>(bu >> (uimm & 63u));
            else if (op == OP_AND_MASK) {
                uint k = (uimm < 1u) ? 1u : ((uimm > 63u) ? 63u : uimm);
                rv = as_type<long>(bu & ((1UL << k) - 1UL));
            } else {
                if (c != 0u) {
                    uint s = uimm & 31u;
                    uint x32 = uint(bu);
                    uint r32 = (s == 0u) ? x32 : ((x32 >> s) | (x32 << (32u - s)));
                    rv = as_type<long>(ulong(r32));
                } else {
                    uint s = uimm & 63u;
                    ulong r64 = (s == 0u) ? bu : ((bu >> s) | (bu << (64u - s)));
                    rv = as_type<long>(r64);
                }
            }
            if (opt_fits_i32(rv)) {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
                if (a < OPT_TRACK_REGS) {
                    opt_set_bit(st.const_bits, a);
                    st.const_val[a] = rv;
                    st.zero_hi[a] = opt_val_bit_width(rv);
                }
                return true;
            }
        }

        if (op == OP_AND_MASK) {
            uint k = (uimm < 1u) ? 1u : ((uimm > 63u) ? 63u : uimm);
            bool mask_redundant = (b_zh != 0 && uint(b_zh) <= k) ||
                opt_is_and_mask_redundant(scratch_code, base, n, pc, a, k, st);
            if (mask_redundant) {
                if (a == b) {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else {
                    scratch_code[base + pc] = encode_insn(OP_MOV, a, b, 0u, 0);
                    if (a < OPT_TRACK_REGS && b < OPT_TRACK_REGS) {
                        opt_set_bit(st.copy_bits, a);
                        st.copy_src[a] = uchar(b);
                    }
                }
                if (a < OPT_TRACK_REGS) {
                    st.zero_hi[a] = b_zh;
                    if (b_sk != 0) {
                        st.shift_kind[a] = b_sk;
                        st.shift_src[a] = b_ss;
                        st.shift_amt[a] = b_sa;
                        st.shift_src_mod[a] = b_sm;
                    }
                }
            } else {
                uint fused_next = 0u;
                if (k == 1u && opt_try_fuse_tbz(scratch_code, base, n, pc, a, b, 0u, st, fused_next)) {
                    pc = fused_next;
                    return true;
                }
                if (a < OPT_TRACK_REGS) {
                    st.zero_hi[a] = uchar(k);
                    if (k == 32u && b_sk == 3 && uint(b_ss) != a) {
                        st.shift_kind[a] = 4;
                        st.shift_src[a] = b_ss;
                        st.shift_amt[a] = b_sa;
                        st.shift_src_mod[a] = b_sm;
                    } else if (k == 32u && b < OPT_TRACK_REGS && a != b) {
                        st.shift_kind[a] = 5;
                        st.shift_src[a] = uchar(b);
                        st.shift_amt[a] = 0;
                        st.shift_src_mod[a] = b_mod;
                    }
                }
            }
        } else if (op == OP_SHL_IMM) {
            uint s = uimm & 63u;
            if (s > 0u) {
                uint np = pc + 1u;
                while (np < n && opt_op(scratch_code[base + np]) == OP_NOP && !opt_is_bit(st.leader_bits, np)) np++;
                if (np < n && !opt_is_bit(st.leader_bits, np)) {
                    ulong nw = scratch_code[base + np];
                    uint nop = opt_op(nw), na = opt_a(nw), nb = opt_b(nw), nc = opt_c(nw);
                    int nimm = opt_imm(nw);
                    uint other = 0xFFFFFFFFu;
                    uint fimm = s;
                    if (nimm == 0 && nop == OP_ADD && ((nb == a && nc != a) || (nc == a && nb != a))) {
                        other = (nb == a) ? nc : nb;
                    } else if (nimm == 0 && nop == OP_SUB && nc == a && nb != a) {
                        other = nb;
                        fimm = s | 0x100u;
                    }
                    if (other != 0xFFFFFFFFu &&
                        (na == a || opt_is_dead_from(scratch_code, base, n, st.leader_bits, np + 1u, a))) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        scratch_code[base + np] = encode_insn(OP_ADD_SHL, na, other, b, int(fimm));
                        return true;
                    }
                }
                if (opt_try_fuse_xor_shift(scratch_code, base, n, pc, a, b, 0u, s, false, b_zh, st)) {
                    return true;
                }
            }
            if (a < OPT_TRACK_REGS && s > 0u && b < OPT_TRACK_REGS && a != b) {
                st.shift_kind[a] = 3;
                st.shift_src[a] = uchar(b);
                st.shift_amt[a] = uchar(s);
                st.shift_src_mod[a] = b_mod;
            }
        } else if (op == OP_LSHR_IMM) {
            uint s = uimm & 63u;
            if (s > 0u && opt_try_fuse_xor_shift(scratch_code, base, n, pc, a, b, 1u, s, false, b_zh, st)) {
                return true;
            }
            if (a < OPT_TRACK_REGS) {
                if (b_zh != 0) {
                    st.zero_hi[a] = (uint(b_zh) > s) ? uchar(uint(b_zh) - s) : 1;
                } else if (s > 0u) {
                    st.zero_hi[a] = uchar(64u - s);
                }
                if (s > 0u && b < OPT_TRACK_REGS && a != b) {
                    st.shift_kind[a] = 1;
                    st.shift_src[a] = uchar(b);
                    st.shift_amt[a] = uchar(s);
                    st.shift_src_mod[a] = b_mod;
                }
            }
        } else if (op == OP_SHR_IMM) {
            uint s = uimm & 63u;
            if (s > 0u && opt_try_fuse_xor_shift(scratch_code, base, n, pc, a, b, 2u, s, false, b_zh, st)) {
                return true;
            }
            if (a < OPT_TRACK_REGS && b_zh != 0 && b_zh < 64) {
                st.zero_hi[a] = (uint(b_zh) > s) ? uchar(uint(b_zh) - s) : 1;
                if (s > 0u && b_zh <= 32 && b < OPT_TRACK_REGS && a != b) {
                    st.shift_kind[a] = 2;
                    st.shift_src[a] = uchar(b);
                    st.shift_amt[a] = uchar(s);
                    st.shift_src_mod[a] = b_mod;
                }
            }
        } else if (op == OP_ROR_IMM) {
            uint src = (c != 0u && b_sk == 5 && uint(b_ss) < OPT_TRACK_REGS && st.last_mod_pc[b_ss] == b_sm)
                ? uint(b_ss) : b;
            uint s = (c != 0u) ? (uimm & 31u) : (uimm & 63u);
            if (opt_try_fuse_xor_shift(scratch_code, base, n, pc, a, src, 3u, s, c != 0u, b_zh, st)) {
                return true;
            }
            if (c != 0u) {
                if (src != b) {
                    scratch_code[base + pc] = encode_insn(OP_ROR_IMM, a, src, c, imm);
                }
                if (a < OPT_TRACK_REGS) {
                    st.zero_hi[a] = 32;
                }
            }
        }
        return true;
    }

    if (op == OP_CLZ || op == OP_CTZ || op == OP_BSWAP || op == OP_POPCNT) {
        bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, b);
        long bv = b_const ? st.const_val[b] : 0L;
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (b_const) {
            ulong bu = as_type<ulong>(bv);
            long rv = 0L;
            if (op == OP_CLZ) {
                if (c != 0u) {
                    uint v = uint(bu);
                    uint cnt = 0u;
                    if (v == 0u) cnt = 32u;
                    else {
                        if ((v & 0xFFFF0000u) == 0u) { cnt += 16u; v <<= 16u; }
                        if ((v & 0xFF000000u) == 0u) { cnt += 8u;  v <<= 8u; }
                        if ((v & 0xF0000000u) == 0u) { cnt += 4u;  v <<= 4u; }
                        if ((v & 0xC0000000u) == 0u) { cnt += 2u;  v <<= 2u; }
                        if ((v & 0x80000000u) == 0u) { cnt += 1u; }
                    }
                    rv = long(cnt);
                } else {
                    ulong v = bu;
                    uint cnt = 0u;
                    if (v == 0UL) cnt = 64u;
                    else {
                        if ((v & 0xFFFFFFFF00000000UL) == 0UL) { cnt += 32u; v <<= 32u; }
                        if ((v & 0xFFFF000000000000UL) == 0UL) { cnt += 16u; v <<= 16u; }
                        if ((v & 0xFF00000000000000UL) == 0UL) { cnt += 8u;  v <<= 8u; }
                        if ((v & 0xF000000000000000UL) == 0UL) { cnt += 4u;  v <<= 4u; }
                        if ((v & 0xC000000000000000UL) == 0UL) { cnt += 2u;  v <<= 2u; }
                        if ((v & 0x8000000000000000UL) == 0UL) { cnt += 1u; }
                    }
                    rv = long(cnt);
                }
            } else if (op == OP_CTZ) {
                if (c != 0u) {
                    uint v = uint(bu);
                    uint cnt = 0u;
                    if (v == 0u) cnt = 32u;
                    else {
                        if ((v & 0x0000FFFFu) == 0u) { cnt += 16u; v >>= 16u; }
                        if ((v & 0x000000FFu) == 0u) { cnt += 8u;  v >>= 8u; }
                        if ((v & 0x0000000Fu) == 0u) { cnt += 4u;  v >>= 4u; }
                        if ((v & 0x00000003u) == 0u) { cnt += 2u;  v >>= 2u; }
                        if ((v & 0x00000001u) == 0u) { cnt += 1u; }
                    }
                    rv = long(cnt);
                } else {
                    ulong v = bu;
                    uint cnt = 0u;
                    if (v == 0UL) cnt = 64u;
                    else {
                        if ((v & 0x00000000FFFFFFFFUL) == 0UL) { cnt += 32u; v >>= 32u; }
                        if ((v & 0x000000000000FFFFUL) == 0UL) { cnt += 16u; v >>= 16u; }
                        if ((v & 0x00000000000000FFUL) == 0UL) { cnt += 8u;  v >>= 8u; }
                        if ((v & 0x000000000000000FUL) == 0UL) { cnt += 4u;  v >>= 4u; }
                        if ((v & 0x0000000000000003UL) == 0UL) { cnt += 2u;  v >>= 2u; }
                        if ((v & 0x0000000000000001UL) == 0UL) { cnt += 1u; }
                    }
                    rv = long(cnt);
                }
            } else if (op == OP_BSWAP) {
                if (c != 0u) {
                    uint v = uint(bu);
                    uint s = ((v & 0xFFu) << 24u) | ((v & 0xFF00u) << 8u) |
                             ((v >> 8u) & 0xFF00u) | ((v >> 24u) & 0xFFu);
                    rv = as_type<long>(ulong(s));
                } else {
                    ulong v = bu;
                    v = ((v & 0x00FF00FF00FF00FFUL) << 8u) | ((v >> 8u) & 0x00FF00FF00FF00FFUL);
                    v = ((v & 0x0000FFFF0000FFFFUL) << 16u) | ((v >> 16u) & 0x0000FFFF0000FFFFUL);
                    v = (v << 32u) | (v >> 32u);
                    rv = as_type<long>(v);
                }
            } else {
                ulong v = (c != 0u) ? ulong(uint(bu)) : bu;
                v = v - ((v >> 1u) & 0x5555555555555555UL);
                v = (v & 0x3333333333333333UL) + ((v >> 2u) & 0x3333333333333333UL);
                v = (v + (v >> 4u)) & 0x0F0F0F0F0F0F0F0FUL;
                rv = long((v * 0x0101010101010101UL) >> 56u);
            }
            if (opt_fits_i32(rv)) {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
                if (a < OPT_TRACK_REGS) {
                    opt_set_bit(st.const_bits, a);
                    st.const_val[a] = rv;
                    st.zero_hi[a] = opt_val_bit_width(rv);
                }
                return true;
            }
        }
        if (a < OPT_TRACK_REGS) {
            if (op == OP_BSWAP) {
                if (c != 0u) st.zero_hi[a] = 32;
            } else {
                st.zero_hi[a] = 7;
            }
        }
        return true;
    }

    if (op == OP_FNEG || op == OP_FABS) {
        bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, b);
        bool rv_known = b_const;
        long rv = 0L;
        if (b_const) {
            ulong bu64 = as_type<ulong>(st.const_val[b]);
            rv = as_type<long>((op == OP_FNEG) ? (bu64 ^ 0x8000000000000000UL) : (bu64 & 0x7FFFFFFFFFFFFFFFUL));
        }
        if (pc >= 2u && !opt_is_bit(st.leader_bits, pc) && !opt_is_bit(st.leader_bits, pc - 1u)) {
            ulong w0 = scratch_code[base + pc - 2u];
            ulong w1 = scratch_code[base + pc - 1u];
            if (opt_op(w0) == OP_LOAD_IMM && opt_a(w0) == b &&
                opt_op(w1) == OP_LOAD_HI32 && opt_a(w1) == b &&
                (a == b || opt_is_dead_from(scratch_code, base, n, st.leader_bits, pc + 1u, b))) {
                int p0imm = opt_imm(w0);
                uint hi_u = as_type<uint>(opt_imm(w1));
                int new_hi = as_type<int>((op == OP_FNEG) ? (hi_u ^ 0x80000000u) : (hi_u & 0x7FFFFFFFu));
                scratch_code[base + pc - 2u] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, p0imm);
                scratch_code[base + pc - 1u] = encode_insn(OP_LOAD_HI32, a, 0u, 0u, new_hi);
                scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                rv = as_type<long>(ulong(as_type<uint>(p0imm)) | (ulong(as_type<uint>(new_hi)) << 32u));
                rv_known = true;
                if (a != b) {
                    opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, b, mod_stamp);
                }
            }
        }
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (rv_known && a < OPT_TRACK_REGS) {
            opt_set_bit(st.const_bits, a);
            st.const_val[a] = rv;
            st.zero_hi[a] = opt_val_bit_width(rv);
        }
        return true;
    }

    if (op == OP_NEG || op == OP_NOT || op == OP_BIT_NOT || op == OP_BOOL_NORM) {
        bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, b);
        long bv = b_const ? st.const_val[b] : 0L;
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        if (b_const) {
            long rv = 0L;
            if (op == OP_NEG) rv = as_type<long>(0UL - as_type<ulong>(bv));
            else if (op == OP_NOT) rv = (bv == 0L) ? 1L : 0L;
            else if (op == OP_BIT_NOT) rv = ~bv;
            else rv = (bv != 0L) ? 1L : 0L;
            if (opt_fits_i32(rv)) {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
                if (a < OPT_TRACK_REGS) {
                    opt_set_bit(st.const_bits, a);
                    st.const_val[a] = rv;
                    st.zero_hi[a] = opt_val_bit_width(rv);
                }
            }
        } else if (op == OP_BIT_NOT) {
            uint np = pc + 1u;
            while (np < n && opt_op(scratch_code[base + np]) == OP_NOP && !opt_is_bit(st.leader_bits, np)) np++;
            if (np < n && !opt_is_bit(st.leader_bits, np)) {
                ulong nw = scratch_code[base + np];
                uint nop = opt_op(nw), na = opt_a(nw), nb = opt_b(nw), nc = opt_c(nw);
                if (nop == OP_BIT_AND && ((nb == a && nc != a) || (nc == a && nb != a)) &&
                    (na == a || opt_is_dead_from(scratch_code, base, n, st.leader_bits, np + 1u, a))) {
                    uint other = (nb == a) ? nc : nb;
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    scratch_code[base + np] = encode_insn(OP_BIT_BIC, na, other, b, opt_imm(nw));
                }
            }
        } else if (op == OP_NOT || op == OP_BOOL_NORM) {
            if (!opt_try_fuse_cinc(scratch_code, base, n, pc, op, a, b, st) && a < OPT_TRACK_REGS) {
                st.zero_hi[a] = 1;
            }
        }
        return true;
    }

    if (op == OP_UDIV_IMM || op == OP_UMOD_IMM) {
        bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, b);
        long bv = b_const ? st.const_val[b] : 0L;
        uchar b_zh = (b < OPT_TRACK_REGS) ? st.zero_hi[b] : 0;
        opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);
        ulong d = ulong(as_type<uint>(imm));
        if (b_const && d > 0UL) {
            ulong bu = as_type<ulong>(bv);
            long rv = (op == OP_UDIV_IMM) ? as_type<long>(bu / d) : as_type<long>(bu % d);
            if (opt_fits_i32(rv)) {
                scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
                if (a < OPT_TRACK_REGS) {
                    opt_set_bit(st.const_bits, a);
                    st.const_val[a] = rv;
                    st.zero_hi[a] = opt_val_bit_width(rv);
                }
                return true;
            }
        }
        if (a < OPT_TRACK_REGS && d > 0UL) {
            if (op == OP_UMOD_IMM) {
                st.zero_hi[a] = opt_val_bit_width(long(d - 1UL));
            } else if (b_zh != 0) {
                st.zero_hi[a] = b_zh;
            }
        }
        return true;
    }

    return opt_step_alu_bin(scratch_code, base, n, pc, op, a, b, c, imm, mod_stamp, st);
}
