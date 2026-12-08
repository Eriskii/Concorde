// Pass 2b (Part 1b): Binary integer ALU constant folding, strength reduction, MADD/MSUB/ROR/TBZ/ALU32 fusion.

inline uint opt_mul_add_shl_k(long v) {
    if (v == 3L)  return 1u;
    if (v == 5L)  return 2u;
    if (v == 9L)  return 3u;
    if (v == 17L) return 4u;
    if (v == 33L) return 5u;
    if (v == 65L) return 6u;
    return 0u;
}

__attribute__((noinline))
static bool opt_step_alu_bin(
    device ulong*        scratch_code,
    uint                 base,
    uint                 n,
    thread uint&         pc,
    uint                 op,
    uint                 a,
    uint                 b,
    uint                 c,
    int                  imm,
    uint                 mod_stamp,
    thread OptIterState& st
) {
    if (!((op >= OP_ADD && op <= OP_SHR) || (op >= OP_UDIV && op <= OP_LSHR) ||
          op == OP_BIT_BIC || op == OP_ADD_SHL || op == OP_XOR_SHIFT || op == OP_CINC)) {
        return false;
    }
    bool bc = (b < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, b);
    bool cc = (c < OPT_TRACK_REGS) && opt_is_bit(st.const_bits, c);
    long bv = bc ? st.const_val[b] : 0L;
    long cv = cc ? st.const_val[c] : 0L;
    uchar b_zh = (b < OPT_TRACK_REGS) ? st.zero_hi[b] : 0;
    uchar c_zh = (c < OPT_TRACK_REGS) ? st.zero_hi[c] : 0;
    uchar b_sk = (b < OPT_TRACK_REGS) ? st.shift_kind[b] : 0;
    uchar c_sk = (c < OPT_TRACK_REGS) ? st.shift_kind[c] : 0;
    uchar b_ss = (b < OPT_TRACK_REGS) ? st.shift_src[b] : 0;
    uchar c_ss = (c < OPT_TRACK_REGS) ? st.shift_src[c] : 0;
    uchar b_sa = (b < OPT_TRACK_REGS) ? st.shift_amt[b] : 0;
    uchar c_sa = (c < OPT_TRACK_REGS) ? st.shift_amt[c] : 0;
    ushort b_sm = (b < OPT_TRACK_REGS) ? st.shift_src_mod[b] : 0;
    ushort c_sm = (c < OPT_TRACK_REGS) ? st.shift_src_mod[c] : 0;
    ushort b_mod = (b < OPT_TRACK_REGS) ? st.last_mod_pc[b] : 0;
    ushort c_mod = (c < OPT_TRACK_REGS) ? st.last_mod_pc[c] : 0;

    // Check 32/64-bit ROR fusion on OP_BIT_OR BEFORE invalidating `a`!
    bool fused_ror = false;
    uint ror_src = 0u;
    uint ror_amt = 0u;
    uint ror_is32 = 0u;
    if (op == OP_BIT_OR && imm == 0 && b_sk != 0 && c_sk != 0) {
        uchar rk = 0, lk = 0, r_s = 0, l_s = 0, r_a = 0, l_a = 0;
        ushort r_m = 0, l_m = 0;
        if ((b_sk == 1 || b_sk == 2) && (c_sk == 3 || c_sk == 4)) {
            rk = b_sk; r_s = b_ss; r_a = b_sa; r_m = b_sm;
            lk = c_sk; l_s = c_ss; l_a = c_sa; l_m = c_sm;
        } else if ((c_sk == 1 || c_sk == 2) && (b_sk == 3 || b_sk == 4)) {
            rk = c_sk; r_s = c_ss; r_a = c_sa; r_m = c_sm;
            lk = b_sk; l_s = b_ss; l_a = b_sa; l_m = b_sm;
        }
        if (rk != 0 && r_s == l_s && uint(r_s) < OPT_TRACK_REGS &&
            st.last_mod_pc[r_s] == r_m && st.last_mod_pc[r_s] == l_m) {
            if (rk == 1 && lk == 3 && uint(r_a) + uint(l_a) == 64u) {
                fused_ror = true;
                ror_src = uint(r_s);
                ror_amt = uint(r_a);
                ror_is32 = 0u;
            } else if ((rk == 1 || rk == 2) && lk == 4 && uint(r_a) + uint(l_a) == 32u &&
                       st.zero_hi[r_s] != 0 && st.zero_hi[r_s] <= 32) {
                fused_ror = true;
                ror_src = uint(r_s);
                if (st.shift_kind[r_s] == 5 && uint(st.shift_src[r_s]) < OPT_TRACK_REGS &&
                    st.last_mod_pc[st.shift_src[r_s]] == st.shift_src_mod[r_s]) {
                    ror_src = uint(st.shift_src[r_s]);
                }
                ror_amt = uint(r_a);
                ror_is32 = 1u;
            }
        }
    }

    opt_invalidate_reg(st.const_bits, st.copy_bits, st.copy_src, st.ub_bits, st.zero_hi, st.shift_kind, st.add_bits, st.last_mod_pc, st.mem, a, mod_stamp);

    if (fused_ror) {
        scratch_code[base + pc] = encode_insn(OP_ROR_IMM, a, ror_src, ror_is32, int(ror_amt));
        if (ror_is32 != 0u && a < OPT_TRACK_REGS) st.zero_hi[a] = 32;
        return true;
    }

    if (bc && cc) {
        bool ok = true;
        long rv = 0L;
        ulong bu = as_type<ulong>(bv);
        ulong cu = as_type<ulong>(cv);
        if (op == OP_ADD) rv = as_type<long>(bu + cu);
        else if (op == OP_SUB) rv = as_type<long>(bu - cu);
        else if (op == OP_MUL) rv = as_type<long>(bu * cu);
        else if (op == OP_DIV) {
            if (cv == 0L || (bv == (-9223372036854775807L - 1L) && cv == -1L)) ok = false;
            else rv = bv / cv;
        } else if (op == OP_MOD) {
            if (cv == 0L || (bv == (-9223372036854775807L - 1L) && cv == -1L)) ok = false;
            else rv = bv % cv;
        } else if (op == OP_UDIV) {
            if (cu == 0UL) ok = false;
            else rv = as_type<long>(bu / cu);
        } else if (op == OP_UMOD) {
            if (cu == 0UL) ok = false;
            else rv = as_type<long>(bu % cu);
        } else if (op == OP_BIT_AND) rv = bv & cv;
        else if (op == OP_BIT_OR)  rv = bv | cv;
        else if (op == OP_BIT_XOR) rv = bv ^ cv;
        else if (op == OP_BIT_BIC) rv = bv & ~cv;
        else if (op == OP_ADD_SHL) {
            uint sh = as_type<uint>(imm) & 63u;
            ulong shifted = cu << sh;
            rv = ((as_type<uint>(imm) & 0x100u) != 0u) ? as_type<long>(bu - shifted) : as_type<long>(bu + shifted);
        }
        else if (op == OP_SHL)     rv = as_type<long>(bu << (uint(cu) & 63u));
        else if (op == OP_LSHR)    rv = as_type<long>(bu >> (uint(cu) & 63u));
        else if (op == OP_XOR_SHIFT) {
            uint u = as_type<uint>(imm);
            uint st_c = (u >> 6) & 3u;
            if (((u >> 8) & 1u) != 0u) {
                uint sh = u & 31u;
                uint b32 = uint(bu);
                uint c32 = uint(cu);
                uint sc = (st_c == 0u) ? (c32 << sh)
                    : ((st_c == 1u) ? (c32 >> sh)
                    : ((st_c == 2u) ? as_type<uint>(as_type<int>(c32) >> int(sh))
                    : ((sh == 0u) ? c32 : ((c32 >> sh) | (c32 << (32u - sh))))));
                rv = as_type<long>(ulong(b32 ^ sc));
            } else {
                uint sh = u & 63u;
                ulong sc = (st_c == 0u) ? (cu << sh)
                    : ((st_c == 1u) ? (cu >> sh)
                    : ((st_c == 2u) ? as_type<ulong>(cv >> int(sh))
                    : ((sh == 0u) ? cu : ((cu >> sh) | (cu << (64u - sh))))));
                rv = as_type<long>(bu ^ sc);
            }
        } else if (op == OP_CINC) {
            bool take = (imm != 0) ? (cv == 0L) : (cv != 0L);
            rv = as_type<long>(bu + (take ? 1UL : 0UL));
        }
        else                       rv = bv >> (uint(cu) & 63u);

        if (opt_is_alu32_op(op) && imm == 1) rv = as_type<long>(as_type<ulong>(rv) & 0xFFFFFFFFUL);
        if (ok && opt_fits_i32(rv)) {
            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
            if (a < OPT_TRACK_REGS) {
                opt_set_bit(st.const_bits, a);
                st.const_val[a] = rv;
                st.zero_hi[a] = opt_val_bit_width(rv);
            }
            return true;
        }
    }
    if (opt_is_alu32_op(op) && imm == 1) {
        if (a < OPT_TRACK_REGS) st.zero_hi[a] = 32;
        return true;
    }

    // Immediate fusion, strength reduction & algebraic identities
    if (op == OP_ADD) {
        if (cc && cv == 0L) {
            scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
        } else if (bc && bv == 0L) {
            scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
        } else if (cc && opt_fits_i32(cv)) {
            scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, b, 0u, int(cv));
        } else if (bc && opt_fits_i32(bv)) {
            scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, c, 0u, int(bv));
        } else if (st.prev_mul_pc != 0xFFFFFFFFu &&
                   ((b == st.prev_mul_dst && c != st.prev_mul_dst) || (c == st.prev_mul_dst && b != st.prev_mul_dst)) &&
                   (a == st.prev_mul_dst || opt_is_dead_from(scratch_code, base, n, st.leader_bits, pc + 1u, st.prev_mul_dst))) {
            uint acc = (b == st.prev_mul_dst) ? c : b;
            scratch_code[base + st.prev_mul_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            scratch_code[base + pc] = encode_insn(OP_MADD, a, st.prev_mul_b, st.prev_mul_c, int(acc));
        } else if (a < OPT_TRACK_REGS && b < OPT_TRACK_REGS && c < OPT_TRACK_REGS && a != b && a != c) {
            opt_set_bit(st.add_bits, a);
            st.add_lhs[a] = uchar(b);
            st.add_rhs[a] = uchar(c);
            st.add_lhs_mod[a] = b_mod;
            st.add_rhs_mod[a] = c_mod;
        }
    } else if (op == OP_SUB) {
        if (cc && cv == 0L) {
            scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
        } else if (cc && cv > -2147483648L && cv <= 2147483647L) {
            scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, b, 0u, int(-cv));
        } else if (st.prev_mul_pc != 0xFFFFFFFFu &&
                   c == st.prev_mul_dst && b != st.prev_mul_dst &&
                   (a == st.prev_mul_dst || opt_is_dead_from(scratch_code, base, n, st.leader_bits, pc + 1u, st.prev_mul_dst))) {
            scratch_code[base + st.prev_mul_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
            scratch_code[base + pc] = encode_insn(OP_MSUB, a, st.prev_mul_b, st.prev_mul_c, int(b));
        }
    } else if (op == OP_MUL) {
        if ((cc && cv == 0L) || (bc && bv == 0L)) {
            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, 0);
            if (a < OPT_TRACK_REGS) { opt_set_bit(st.const_bits, a); st.const_val[a] = 0L; st.zero_hi[a] = 1; }
        } else if (cc && cv == 1L) {
            scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
        } else if (bc && bv == 1L) {
            scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
        } else if (cc && opt_pow2_shift(as_type<ulong>(cv)) != 0u) {
            uint k = opt_pow2_shift(as_type<ulong>(cv));
            scratch_code[base + pc] = encode_insn(OP_SHL_IMM, a, b, 0u, int(k));
        } else if (bc && opt_pow2_shift(as_type<ulong>(bv)) != 0u) {
            uint k = opt_pow2_shift(as_type<ulong>(bv));
            scratch_code[base + pc] = encode_insn(OP_SHL_IMM, a, c, 0u, int(k));
        } else if (cc && opt_mul_add_shl_k(cv) != 0u) {
            scratch_code[base + pc] = encode_insn(OP_ADD_SHL, a, b, b, int(opt_mul_add_shl_k(cv)));
        } else if (bc && opt_mul_add_shl_k(bv) != 0u) {
            scratch_code[base + pc] = encode_insn(OP_ADD_SHL, a, c, c, int(opt_mul_add_shl_k(bv)));
        } else {
            st.last_mul_pc = pc;
            st.last_mul_dst = a;
            st.last_mul_b = b;
            st.last_mul_c = c;
        }
    } else if (op == OP_DIV || op == OP_UDIV) {
        bool non_neg = (op == OP_UDIV) || (b_zh != 0 && b_zh <= 63);
        if (cc && cv == 1L) {
            scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
            if (a < OPT_TRACK_REGS) st.zero_hi[a] = b_zh;
        } else if (non_neg && cc && cv >= 2L && opt_pow2_shift(as_type<ulong>(cv)) != 0u) {
            uint k = opt_pow2_shift(as_type<ulong>(cv));
            scratch_code[base + pc] = encode_insn(OP_LSHR_IMM, a, b, 0u, int(k));
            if (a < OPT_TRACK_REGS) {
                st.zero_hi[a] = (b_zh != 0) ? ((uint(b_zh) > k) ? uchar(uint(b_zh) - k) : 1) : uchar(64u - k);
            }
        } else if (b_zh != 0 && b_zh <= 63 && cc && cv >= 3L && cv <= 2147483647L) {
            scratch_code[base + pc] = encode_insn(OP_UDIV_IMM, a, b, 0u, int(cv));
            if (a < OPT_TRACK_REGS) st.zero_hi[a] = b_zh;
        }
    } else if (op == OP_MOD || op == OP_UMOD) {
        bool non_neg = (op == OP_UMOD) || (b_zh != 0 && b_zh <= 63);
        if (non_neg && cc && cv == 1L) {
            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, 0);
            if (a < OPT_TRACK_REGS) { opt_set_bit(st.const_bits, a); st.const_val[a] = 0L; st.zero_hi[a] = 1; }
        } else if (non_neg && cc && cv >= 2L && opt_pow2_shift(as_type<ulong>(cv)) != 0u) {
            uint k = opt_pow2_shift(as_type<ulong>(cv));
            scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, b, 0u, int(k));
            if (a < OPT_TRACK_REGS) st.zero_hi[a] = uchar(k);
        } else if (b_zh != 0 && b_zh <= 63 && cc && cv >= 3L && cv <= 2147483647L) {
            scratch_code[base + pc] = encode_insn(OP_UMOD_IMM, a, b, 0u, int(cv));
            if (a < OPT_TRACK_REGS) st.zero_hi[a] = opt_val_bit_width(cv - 1L);
        }
    } else if (op == OP_BIT_AND) {
        if ((cc && cv == 0L) || (bc && bv == 0L)) {
            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, 0);
            if (a < OPT_TRACK_REGS) { opt_set_bit(st.const_bits, a); st.const_val[a] = 0L; st.zero_hi[a] = 1; }
        } else if (cc && cv == -1L) {
            scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
        } else if (bc && bv == -1L) {
            scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
        } else if (cc && opt_low_mask_bits(as_type<ulong>(cv)) != 0u) {
            uint k = opt_low_mask_bits(as_type<ulong>(cv));
            if (b_zh != 0 && uint(b_zh) <= k) {
                scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                if (a < OPT_TRACK_REGS) {
                    st.zero_hi[a] = b_zh;
                    if (a != b && b < OPT_TRACK_REGS) { opt_set_bit(st.copy_bits, a); st.copy_src[a] = uchar(b); }
                }
            } else {
                uint fused_next = 0u;
                if (k == 1u && opt_try_fuse_tbz(scratch_code, base, n, pc, a, b, 0u, st, fused_next)) {
                    pc = fused_next;
                    return true;
                }
                scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, b, 0u, int(k));
                if (a < OPT_TRACK_REGS) {
                    st.zero_hi[a] = uchar(k);
                    if (k == 32u && b_sk == 3 && uint(b_ss) != a) {
                        st.shift_kind[a] = 4; st.shift_src[a] = b_ss; st.shift_amt[a] = b_sa; st.shift_src_mod[a] = b_sm;
                    } else if (k == 32u && b < OPT_TRACK_REGS && a != b) {
                        st.shift_kind[a] = 5; st.shift_src[a] = uchar(b); st.shift_amt[a] = 0; st.shift_src_mod[a] = b_mod;
                    }
                }
            }
        } else if (bc && opt_low_mask_bits(as_type<ulong>(bv)) != 0u) {
            uint k = opt_low_mask_bits(as_type<ulong>(bv));
            if (c_zh != 0 && uint(c_zh) <= k) {
                scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
                if (a < OPT_TRACK_REGS) {
                    st.zero_hi[a] = c_zh;
                    if (a != c && c < OPT_TRACK_REGS) { opt_set_bit(st.copy_bits, a); st.copy_src[a] = uchar(c); }
                }
            } else {
                uint fused_next = 0u;
                if (k == 1u && opt_try_fuse_tbz(scratch_code, base, n, pc, a, c, 0u, st, fused_next)) {
                    pc = fused_next;
                    return true;
                }
                scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, c, 0u, int(k));
                if (a < OPT_TRACK_REGS) {
                    st.zero_hi[a] = uchar(k);
                    if (k == 32u && c_sk == 3 && uint(c_ss) != a) {
                        st.shift_kind[a] = 4; st.shift_src[a] = c_ss; st.shift_amt[a] = c_sa; st.shift_src_mod[a] = c_sm;
                    } else if (k == 32u && c < OPT_TRACK_REGS && a != c) {
                        st.shift_kind[a] = 5; st.shift_src[a] = uchar(c); st.shift_amt[a] = 0; st.shift_src_mod[a] = c_mod;
                    }
                }
            }
        } else if (cc && opt_pow2_shift(as_type<ulong>(cv)) != 0u) {
            uint bit = opt_pow2_shift(as_type<ulong>(cv));
            uint fused_next = 0u;
            if (opt_try_fuse_tbz(scratch_code, base, n, pc, a, b, bit, st, fused_next)) {
                pc = fused_next;
                return true;
            }
            if (a < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0) st.zero_hi[a] = min(b_zh, c_zh);
        } else if (bc && opt_pow2_shift(as_type<ulong>(bv)) != 0u) {
            uint bit = opt_pow2_shift(as_type<ulong>(bv));
            uint fused_next = 0u;
            if (opt_try_fuse_tbz(scratch_code, base, n, pc, a, c, bit, st, fused_next)) {
                pc = fused_next;
                return true;
            }
            if (a < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0) st.zero_hi[a] = min(b_zh, c_zh);
        } else if (a < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0) {
            st.zero_hi[a] = min(b_zh, c_zh);
        }
    } else if (op == OP_BIT_OR || op == OP_BIT_XOR) {
        if (cc && cv == 0L) {
            scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
            if (a < OPT_TRACK_REGS) st.zero_hi[a] = b_zh;
        } else if (bc && bv == 0L) {
            scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
            if (a < OPT_TRACK_REGS) st.zero_hi[a] = c_zh;
        } else if (a < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0) {
            st.zero_hi[a] = max(b_zh, c_zh);
        }
    } else if (op == OP_SHL || op == OP_SHR || op == OP_LSHR) {
        if (cc) {
            uint s = uint(as_type<ulong>(cv)) & 63u;
            if (s == 0u) {
                scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                if (a < OPT_TRACK_REGS) st.zero_hi[a] = b_zh;
            } else {
                uint iop = (op == OP_SHL) ? OP_SHL_IMM : ((op == OP_SHR) ? OP_SHR_IMM : OP_LSHR_IMM);
                scratch_code[base + pc] = encode_insn(iop, a, b, 0u, int(s));
                if (a < OPT_TRACK_REGS) {
                    if (iop == OP_SHL_IMM && b < OPT_TRACK_REGS && a != b) {
                        st.shift_kind[a] = 3; st.shift_src[a] = uchar(b); st.shift_amt[a] = uchar(s); st.shift_src_mod[a] = b_mod;
                    } else if (iop == OP_LSHR_IMM) {
                        st.zero_hi[a] = (b_zh != 0) ? ((uint(b_zh) > s) ? uchar(uint(b_zh) - s) : 1) : uchar(64u - s);
                        if (b < OPT_TRACK_REGS && a != b) {
                            st.shift_kind[a] = 1; st.shift_src[a] = uchar(b); st.shift_amt[a] = uchar(s); st.shift_src_mod[a] = b_mod;
                        }
                    } else if (iop == OP_SHR_IMM && b_zh != 0 && b_zh < 64) {
                        st.zero_hi[a] = (uint(b_zh) > s) ? uchar(uint(b_zh) - s) : 1;
                        if (b_zh <= 32 && b < OPT_TRACK_REGS && a != b) {
                            st.shift_kind[a] = 2; st.shift_src[a] = uchar(b); st.shift_amt[a] = uchar(s); st.shift_src_mod[a] = b_mod;
                        }
                    }
                }
            }
        }
    } else if (op == OP_BIT_BIC) {
        if (b == c || (bc && bv == 0L) || (cc && cv == -1L)) {
            scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, 0);
            if (a < OPT_TRACK_REGS) { opt_set_bit(st.const_bits, a); st.const_val[a] = 0L; st.zero_hi[a] = 1; }
        } else if (cc && cv == 0L) {
            scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
            if (a < OPT_TRACK_REGS) st.zero_hi[a] = b_zh;
        } else if (a < OPT_TRACK_REGS && b_zh != 0) {
            st.zero_hi[a] = b_zh;
        }
    } else if (op == OP_ADD_SHL) {
        if (cc && cv == 0L) {
            scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
            if (a < OPT_TRACK_REGS) st.zero_hi[a] = b_zh;
        } else if (bc && bv == 0L && (as_type<uint>(imm) & 0x100u) == 0u) {
            scratch_code[base + pc] = encode_insn(OP_SHL_IMM, a, c, 0u, int(as_type<uint>(imm) & 63u));
        }
    } else if (op == OP_XOR_SHIFT) {
        uint u = as_type<uint>(imm);
        uint st_c = (u >> 6) & 3u;
        bool is32 = ((u >> 8) & 1u) != 0u;
        if (is32) {
            if (a < OPT_TRACK_REGS) st.zero_hi[a] = 32;
        } else {
            uint sh = u & 63u;
            if (cc && cv == 0L) {
                scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                if (a < OPT_TRACK_REGS) st.zero_hi[a] = b_zh;
            } else if (bc && bv == 0L) {
                uint iop = (st_c == 0u) ? OP_SHL_IMM : ((st_c == 1u) ? OP_LSHR_IMM : ((st_c == 2u) ? OP_SHR_IMM : OP_ROR_IMM));
                scratch_code[base + pc] = encode_insn(iop, a, c, 0u, int(sh));
            } else if (a < OPT_TRACK_REGS && b_zh != 0) {
                uchar c_sh_zh = 0;
                if (st_c == 1u) {
                    if (c_zh != 0) c_sh_zh = (uint(c_zh) > sh) ? uchar(uint(c_zh) - sh) : 1;
                    else if (sh > 0u) c_sh_zh = uchar(64u - sh);
                } else if (st_c == 0u && c_zh != 0 && uint(c_zh) + sh <= 64u) {
                    c_sh_zh = uchar(uint(c_zh) + sh);
                } else if (st_c == 2u && c_zh != 0 && c_zh < 64) {
                    c_sh_zh = (uint(c_zh) > sh) ? uchar(uint(c_zh) - sh) : 1;
                }
                if (c_sh_zh != 0) st.zero_hi[a] = max(b_zh, c_sh_zh);
            }
        }
    } else if (op == OP_CINC) {
        if (cc) {
            bool take = (imm != 0) ? (cv == 0L) : (cv != 0L);
            if (take) {
                scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, b, 0u, 1);
            } else {
                scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
            }
        }
    }
    uint fused_npc = 0u;
    if (opt_op(scratch_code[base + pc]) == op) {
        if (op == OP_BIT_AND && (imm == 0 || imm == 1) && pc + 2u < n) {
            uint p1 = 0xFFFFFFFFu;
            for (uint q = pc + 1u; q < n; q++) {
                if (opt_is_bit(st.leader_bits, q)) break;
                if (opt_op(scratch_code[base + q]) != OP_NOP) { p1 = q; break; }
            }
            if (p1 != 0xFFFFFFFFu) {
                ulong w1 = scratch_code[base + p1];
                uint op1 = opt_op(w1), d1 = opt_a(w1), x1 = opt_b(w1), y1 = opt_c(w1);
                int imm1 = opt_imm(w1);
                if (op1 == OP_BIT_AND && imm1 == imm && d1 != a && x1 != a && y1 != a) {
                    uint p2 = 0xFFFFFFFFu;
                    for (uint q = p1 + 1u; q < n; q++) {
                        if (opt_is_bit(st.leader_bits, q)) break;
                        if (opt_op(scratch_code[base + q]) != OP_NOP) { p2 = q; break; }
                    }
                    if (p2 != 0xFFFFFFFFu) {
                        ulong w2 = scratch_code[base + p2];
                        uint op2 = opt_op(w2), d2 = opt_a(w2), s0 = opt_b(w2), s1 = opt_c(w2);
                        int imm2 = opt_imm(w2);
                        if ((op2 == OP_BIT_XOR || op2 == OP_BIT_OR) && (imm2 == 0 || imm2 == 1) &&
                            ((s0 == a && s1 == d1) || (s0 == d1 && s1 == a))) {
                            uint common = 0xFFFFFFFFu, o0 = 0u, o1 = 0u;
                            if (b == x1)      { common = b; o0 = c; o1 = y1; }
                            else if (b == y1) { common = b; o0 = c; o1 = x1; }
                            else if (c == x1) { common = c; o0 = b; o1 = y1; }
                            else if (c == y1) { common = c; o0 = b; o1 = x1; }
                            if (common != 0xFFFFFFFFu &&
                                (d2 == a || opt_is_dead_from(scratch_code, base, n, st.leader_bits, p2 + 1u, a)) &&
                                (d2 == d1 || opt_is_dead_from(scratch_code, base, n, st.leader_bits, p2 + 1u, d1))) {
                                uint tmp = (d1 != common) ? d1 : a;
                                int imm_out = imm | imm2;
                                scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                                scratch_code[base + p1] = encode_insn(op2, tmp, o0, o1, 0);
                                scratch_code[base + p2] = encode_insn(OP_BIT_AND, d2, common, tmp, imm_out);
                                return true;
                            }
                        }
                    }
                }
            }
        }
        if (opt_try_fuse_alu32(scratch_code, base, n, pc, op, a, b, c, mod_stamp, st, fused_npc)) {
            pc = fused_npc;
        }
    }
    return true;
}
