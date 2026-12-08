inline bool opt_insn_reads(ulong word, uint r) {
    uint op = opt_op(word);
    uint a  = opt_a(word);
    uint b  = opt_b(word);
    uint c  = opt_c(word);
    int imm = opt_imm(word);
    switch (op) {
        case OP_NOP:
        case OP_LOAD_IMM:
        case OP_JMP:
        case OP_RET_VOID:
        case OP_ALLOCA:
        case OP_RODATA_ADDR:
        case OP_TRAP:
            return false;
        case OP_LOAD_HI32:
        case OP_JZ:
        case OP_JNZ:
        case OP_TBZ:
        case OP_RET:
            return a == r;
        case OP_MOV:
        case OP_NEG:
        case OP_NOT:
        case OP_BIT_NOT:
        case OP_BOOL_NORM:
        case OP_LOAD64:
        case OP_LDP64:
        case OP_LOAD8:
        case OP_ADD_IMM:
        case OP_FNEG:
        case OP_FSQRT:
        case OP_FABS:
        case OP_FFLOOR:
        case OP_FCEIL:
        case OP_FROUND:
        case OP_FTRUNC:
        case OP_I64_TO_F64:
        case OP_U64_TO_F64:
        case OP_F64_TO_I64:
        case OP_F64_TO_U64:
        case OP_SHL_IMM:
        case OP_SHR_IMM:
        case OP_LSHR_IMM:
        case OP_AND_MASK:
        case OP_ROR_IMM:
        case OP_CLZ:
        case OP_CTZ:
        case OP_BSWAP:
        case OP_POPCNT:
        case OP_UDIV_IMM:
        case OP_UMOD_IMM:
            return b == r;
        case OP_STORE64:
            return (a == r) || (b == r);
        case OP_STORE8:
            return (a == r) || (c == 0u && b == r);
        case OP_BOUNDS_CHK:
            return (a == r) || (c == 0u && b == r);
        case OP_CMP_JZ:
            return (a == r) || ((c & CMP_FLAG_IMM8) == 0u && b == r);
        case OP_STP64:
            return (a == r) || (b == r) || (c == r);
        case OP_STORE_IDX64:
        case OP_STORE_IDX8:
            return (a == r) || (b == r) || (imm == 0 && c == r);
        case OP_CALL:
        case OP_EXTERN_CALL:
            return (c > 0u) && (r >= b) && (r < b + c);
        case OP_MADD:
        case OP_MSUB:
        case OP_FMADD:
        case OP_SELECT:
            return (b == r) || (c == r) || ((as_type<uint>(imm) & 0xFFu) == r);
        case OP_CMP_SELECT: {
            uint u = as_type<uint>(imm);
            uint fl = (u >> 16) & 0xFFu;
            return (b == r) || (c == r) || ((u & 0xFFu) == r) ||
                   ((fl & CMP_FLAG_IMM8) == 0u && (((u >> 8) & 0xFFu) == r));
        }
        default:
            return (b == r) || (c == r);
    }
}

// Replace READ operands matching `old_r` with `new_r` (preserving destination register).
inline ulong opt_replace_reg_reads(ulong word, uint old_r, uint new_r) {
    uint op = opt_op(word);
    uint a  = opt_a(word);
    uint b  = opt_b(word);
    uint c  = opt_c(word);
    int imm = opt_imm(word);
    switch (op) {
        case OP_NOP: case OP_LOAD_IMM: case OP_JMP: case OP_RET_VOID:
        case OP_ALLOCA: case OP_RODATA_ADDR: case OP_TRAP: case OP_CALL: case OP_EXTERN_CALL:
            return word;
        case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_TBZ: case OP_RET:
            if (a == old_r) a = new_r;
            break;
        case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
        case OP_LOAD64: case OP_LDP64: case OP_LOAD8: case OP_ADD_IMM:
        case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
        case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
        case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
        case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: case OP_UDIV_IMM: case OP_UMOD_IMM:
            if (b == old_r) b = new_r;
            break;
        case OP_STORE64:
            if (a == old_r) a = new_r;
            if (b == old_r) b = new_r;
            break;
        case OP_STORE8:
            if (a == old_r) a = new_r;
            if (c == 0u && b == old_r) b = new_r;
            break;
        case OP_BOUNDS_CHK:
            if (a == old_r) a = new_r;
            if (c == 0u && b == old_r) b = new_r;
            break;
        case OP_CMP_JZ:
            if (a == old_r) a = new_r;
            if ((c & CMP_FLAG_IMM8) == 0u && b == old_r) b = new_r;
            break;
        case OP_STP64:
            if (a == old_r) a = new_r;
            if (b == old_r) b = new_r;
            if (c == old_r) c = new_r;
            break;
        case OP_STORE_IDX64:
        case OP_STORE_IDX8:
            if (a == old_r) a = new_r;
            if (b == old_r) b = new_r;
            if (imm == 0 && c == old_r) c = new_r;
            break;
        case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT:
            if (b == old_r) b = new_r;
            if (c == old_r) c = new_r;
            if ((as_type<uint>(imm) & 0xFFu) == old_r) imm = int(new_r);
            break;
        case OP_CMP_SELECT: {
            uint u = as_type<uint>(imm);
            uint ql = u & 0xFFu;
            uint qr = (u >> 8) & 0xFFu;
            uint qfl = (u >> 16) & 0xFFu;
            if (b == old_r) b = new_r;
            if (c == old_r) c = new_r;
            if (ql == old_r) ql = new_r;
            if ((qfl & CMP_FLAG_IMM8) == 0u && qr == old_r) qr = new_r;
            imm = int(ql | (qr << 8) | (qfl << 16));
            break;
        }
        default:
            if (b == old_r) b = new_r;
            if (c == old_r) c = new_r;
            break;
    }
    return encode_insn(op, a, b, c, imm);
}

// Returns the register unconditionally overwritten by `word`, or `0xFFFFFFFFu` if none.
inline uint opt_insn_def(ulong word) {
    uint op = opt_op(word);
    switch (op) {
        case OP_LOAD_IMM:
        case OP_MOV:
        case OP_ADD:
        case OP_SUB:
        case OP_MUL:
        case OP_DIV:
        case OP_MOD:
        case OP_BIT_AND:
        case OP_BIT_OR:
        case OP_BIT_XOR:
        case OP_SHL:
        case OP_SHR:
        case OP_NEG:
        case OP_NOT:
        case OP_BIT_NOT:
        case OP_BOOL_NORM:
        case OP_EQ:
        case OP_NE:
        case OP_LT:
        case OP_LE:
        case OP_GT:
        case OP_GE:
        case OP_CALL:
        case OP_ALLOCA:
        case OP_LOAD64:
        case OP_LOAD_IDX64:
        case OP_ADD_IMM:
        case OP_EXTERN_CALL:
        case OP_LOAD8:
        case OP_RODATA_ADDR:
        case OP_UDIV:
        case OP_UMOD:
        case OP_LSHR:
        case OP_ULT:
        case OP_ULE:
        case OP_UGT:
        case OP_UGE:
        case OP_FADD:
        case OP_FSUB:
        case OP_FMUL:
        case OP_FDIV:
        case OP_FNEG:
        case OP_FSQRT:
        case OP_FABS:
        case OP_FFLOOR:
        case OP_FCEIL:
        case OP_FROUND:
        case OP_FTRUNC:
        case OP_FEQ:
        case OP_FNE:
        case OP_FLT:
        case OP_FLE:
        case OP_FGT:
        case OP_FGE:
        case OP_I64_TO_F64:
        case OP_U64_TO_F64:
        case OP_F64_TO_I64:
        case OP_F64_TO_U64:
        case OP_SHL_IMM:
        case OP_SHR_IMM:
        case OP_LSHR_IMM:
        case OP_AND_MASK:
        case OP_ROR_IMM:
        case OP_CLZ:
        case OP_CTZ:
        case OP_BSWAP:
        case OP_POPCNT:
        case OP_LOAD_IDX8:
        case OP_MADD:
        case OP_MSUB:
        case OP_FMADD:
        case OP_SELECT:
        case OP_CMP_SELECT:
        case OP_UDIV_IMM:
        case OP_UMOD_IMM:
        case OP_BIT_BIC:
        case OP_ADD_SHL:
        case OP_XOR_SHIFT:
        case OP_CINC:
            return opt_a(word);
        default:
            return 0xFFFFFFFFu;
    }
}

// Pure (no side effects / traps) single-register-defining op eligible for DCE.
inline bool opt_is_pure_def(uint op) {
    switch (op) {
        case OP_LOAD_IMM:
        case OP_LOAD_HI32:
        case OP_MOV:
        case OP_ADD:
        case OP_SUB:
        case OP_MUL:
        case OP_BIT_AND:
        case OP_BIT_OR:
        case OP_BIT_XOR:
        case OP_SHL:
        case OP_SHR:
        case OP_NEG:
        case OP_NOT:
        case OP_BIT_NOT:
        case OP_BOOL_NORM:
        case OP_EQ:
        case OP_NE:
        case OP_LT:
        case OP_LE:
        case OP_GT:
        case OP_GE:
        case OP_ADD_IMM:
        case OP_RODATA_ADDR:
        case OP_LSHR:
        case OP_ULT:
        case OP_ULE:
        case OP_UGT:
        case OP_UGE:
        case OP_FADD:
        case OP_FSUB:
        case OP_FMUL:
        case OP_FDIV:
        case OP_FNEG:
        case OP_FSQRT:
        case OP_FABS:
        case OP_FFLOOR:
        case OP_FCEIL:
        case OP_FROUND:
        case OP_FTRUNC:
        case OP_FEQ:
        case OP_FNE:
        case OP_FLT:
        case OP_FLE:
        case OP_FGT:
        case OP_FGE:
        case OP_I64_TO_F64:
        case OP_U64_TO_F64:
        case OP_F64_TO_I64:
        case OP_F64_TO_U64:
        case OP_SHL_IMM:
        case OP_SHR_IMM:
        case OP_LSHR_IMM:
        case OP_AND_MASK:
        case OP_ROR_IMM:
        case OP_CLZ:
        case OP_CTZ:
        case OP_BSWAP:
        case OP_POPCNT:
        case OP_MADD:
        case OP_MSUB:
        case OP_FMADD:
        case OP_SELECT:
        case OP_CMP_SELECT:
        case OP_UDIV_IMM:
        case OP_UMOD_IMM:
        case OP_BIT_BIC:
        case OP_ADD_SHL:
        case OP_XOR_SHIFT:
        case OP_CINC:
            return true;
        default:
            return false;
    }
}

// Bounded CFG worklist liveness check (follows arbitrary forward/cyclic paths, zero recursion, AGX-safe).
__attribute__((noinline))
static bool opt_is_dead_from(
    device const ulong* code,
    uint                base,
    uint                n,
    thread const uint*,
    uint                start_pc,
    uint                reg
) {
    if (start_pc >= n) return true;
    ushort stack[24];
    ushort seen[24];
    uint sp = 1u;
    uint seen_cnt = 1u;
    stack[0] = ushort(start_pc);
    seen[0]  = ushort(start_pc);
    uint steps = 0u;
    while (sp > 0u) {
        sp -= 1u;
        uint q = uint(stack[sp]);
        while (q < n) {
            ulong w = code[base + q];
            uint op = opt_op(w);
            if (op == OP_NOP) {
                q += 1u;
                continue;
            }
            steps += 1u;
            if (steps > 512u) return false;
            if (opt_insn_reads(w, reg)) return false;
            if (op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) break;
            if (op == OP_JMP) {
                int t = int(q) + opt_imm(w);
                if (t >= 0 && uint(t) < n) {
                    ushort tu = ushort(t);
                    bool dup = false;
                    for (uint i = 0u; i < seen_cnt; i++) {
                        if (seen[i] == tu) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) break;
                    if (seen_cnt >= 24u) return false;
                    seen[seen_cnt++] = tu;
                    q = uint(tu);
                    continue;
                }
                return false;
            }
            if (op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
                int t = int(q) + opt_imm(w);
                if (t >= 0 && uint(t) < n && q + 1u < n) {
                    ushort tu = ushort(t);
                    bool dup = false;
                    for (uint i = 0u; i < seen_cnt; i++) {
                        if (seen[i] == tu) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        if (seen_cnt >= 24u || sp >= 24u) return false;
                        seen[seen_cnt++] = tu;
                        stack[sp++] = tu;
                    }
                    q += 1u;
                    continue;
                }
                return false;
            }
            if (opt_insn_def(w) == reg || (op == OP_LDP64 && (opt_a(w) == reg || opt_c(w) == reg))) break;
            q += 1u;
        }
    }
    return true;
}

inline uint opt_cmp_op_to_cond(uint op) {
    if (op == OP_EQ)  return CMP_COND_EQ;
    if (op == OP_NE)  return CMP_COND_NE;
    if (op == OP_LT)  return CMP_COND_LT;
    if (op == OP_GE)  return CMP_COND_GE;
    if (op == OP_LE)  return CMP_COND_LE;
    if (op == OP_GT)  return CMP_COND_GT;
    if (op == OP_ULT) return CMP_COND_LT | CMP_FLAG_UNSIGNED;
    if (op == OP_UGE) return CMP_COND_GE | CMP_FLAG_UNSIGNED;
    if (op == OP_ULE) return CMP_COND_LE | CMP_FLAG_UNSIGNED;
    return CMP_COND_GT | CMP_FLAG_UNSIGNED;
}

inline uint opt_swap_cmp_cond(uint cond) {
    uint uns = cond & CMP_FLAG_UNSIGNED;
    uint cc = cond & 7u;
    if (cc == CMP_COND_LT) return CMP_COND_GT | uns;
    if (cc == CMP_COND_GT) return CMP_COND_LT | uns;
    if (cc == CMP_COND_LE) return CMP_COND_GE | uns;
    if (cc == CMP_COND_GE) return CMP_COND_LE | uns;
    return cond;
}

inline bool opt_try_cmp_jz_imm(uint cond, long cv, thread uint& out_b, thread uint& out_c) {
    if (cv >= 0L && cv <= 255L) {
        out_b = uint(cv);
        out_c = cond | CMP_FLAG_IMM8;
        return true;
    }
    if (cv == 256L) {
        uint cc = cond & 7u;
        uint flags = cond & ~7u;
        if (cc == CMP_COND_LT) {
            out_b = 255u;
            out_c = flags | CMP_COND_LE | CMP_FLAG_IMM8;
            return true;
        }
        if (cc == CMP_COND_GE) {
            out_b = 255u;
            out_c = flags | CMP_COND_GT | CMP_FLAG_IMM8;
            return true;
        }
    }
    if ((cv & 0xFFFL) == 0L && cv >= 4096L && (cv >> 12) <= 255L) {
        out_b = uint(cv >> 12);
        out_c = cond | CMP_FLAG_IMM8 | CMP_FLAG_IMM_SH12;
        return true;
    }
    return false;
}

inline uint opt_fcmp_op_to_cond(uint op) {
    if (op == OP_FEQ) return CMP_COND_EQ;
    if (op == OP_FNE) return CMP_COND_NE;
    if (op == OP_FLT) return CMP_COND_LT;
    if (op == OP_FGE) return CMP_COND_GE;
    if (op == OP_FLE) return CMP_COND_LE;
    return CMP_COND_GT;
}

constant uint OPT_LD_SLOTS  = 8u;
constant uint OPT_CHK_SLOTS = 8u;

struct OptMemState {
    uint   add_imm_bits[2];
    uchar  add_imm_src[OPT_TRACK_REGS];
    int    add_imm_off[OPT_TRACK_REGS];
    ushort add_imm_src_mod[OPT_TRACK_REGS];
    uint   ld_valid;
    uint   ld_next;
    uchar  ld_base[OPT_LD_SLOTS];
    uchar  ld_idx[OPT_LD_SLOTS];
    int    ld_off[OPT_LD_SLOTS];
    uchar  ld_reg[OPT_LD_SLOTS];
    uchar  ld_is8[OPT_LD_SLOTS];
    uint   chk_valid;
    uint   chk_next;
    uchar  chk_idx[OPT_CHK_SLOTS];
    int    chk_idx_off[OPT_CHK_SLOTS];
    uchar  chk_len_reg[OPT_CHK_SLOTS];
    int    chk_len_imm[OPT_CHK_SLOTS];
    uchar  chk_is_const[OPT_CHK_SLOTS];
};

inline void opt_mem_clear_all(thread OptMemState& m) {
    m.add_imm_bits[0] = 0u;
    m.add_imm_bits[1] = 0u;
    m.ld_valid  = 0u;
    m.ld_next   = 0u;
    m.chk_valid = 0u;
    m.chk_next  = 0u;
}

inline void opt_mem_resolve_sym_idx(
    thread const OptMemState& m,
    thread const ushort*      last_mod_pc,
    uint                      r,
    thread uint&              out_idx,
    thread int&               out_off
) {
    if (r < OPT_TRACK_REGS && opt_is_bit(m.add_imm_bits, r) &&
        uint(m.add_imm_src[r]) < OPT_TRACK_REGS &&
        last_mod_pc[uint(m.add_imm_src[r])] == m.add_imm_src_mod[r]) {
        out_idx = uint(m.add_imm_src[r]);
        out_off = m.add_imm_off[r];
    } else {
        out_idx = r;
        out_off = 0;
    }
}

inline void opt_mem_invalidate_reg(thread OptMemState& m, uint reg) {
    if (reg < OPT_TRACK_REGS) {
        opt_clr_bit(m.add_imm_bits, reg);
    }
    for (uint s = 0u; s < OPT_LD_SLOTS; s++) {
        if ((m.ld_valid & (1u << s)) != 0u &&
            (uint(m.ld_base[s]) == reg || uint(m.ld_reg[s]) == reg ||
             (m.ld_is8[s] >= 2 && uint(m.ld_idx[s]) == reg))) {
            m.ld_valid &= ~(1u << s);
        }
    }
    for (uint s = 0u; s < OPT_CHK_SLOTS; s++) {
        if ((m.chk_valid & (1u << s)) != 0u &&
            (uint(m.chk_idx[s]) == reg || (m.chk_is_const[s] == 0 && uint(m.chk_len_reg[s]) == reg))) {
            m.chk_valid &= ~(1u << s);
        }
    }
}

inline uint opt_mem_lookup_load(thread const OptMemState& m, uint base, uint idx, int off, uchar is8) {
    for (uint s = 0u; s < OPT_LD_SLOTS; s++) {
        if ((m.ld_valid & (1u << s)) != 0u &&
            uint(m.ld_base[s]) == base && uint(m.ld_idx[s]) == idx &&
            m.ld_off[s] == off && m.ld_is8[s] == is8) {
            return uint(m.ld_reg[s]);
        }
    }
    return 0xFFFFFFFFu;
}

inline void opt_mem_record_load(thread OptMemState& m, uint base, uint idx, int off, uint reg, uchar is8) {
    uint slot = m.ld_next & 7u;
    for (uint s = 0u; s < OPT_LD_SLOTS; s++) {
        if ((m.ld_valid & (1u << s)) == 0u) {
            slot = s;
            break;
        }
    }
    m.ld_base[slot] = uchar(base);
    m.ld_idx[slot]  = uchar(idx);
    m.ld_off[slot]  = off;
    m.ld_reg[slot]  = uchar(reg);
    m.ld_is8[slot]  = is8;
    m.ld_valid |= (1u << slot);
    m.ld_next = (slot + 1u) & 7u;
}

inline bool opt_mem_has_chk(thread const OptMemState& m, uint idx, int idx_off, uint len_reg, int len_imm, uchar is_const) {
    for (uint s = 0u; s < OPT_CHK_SLOTS; s++) {
        if ((m.chk_valid & (1u << s)) != 0u && uint(m.chk_idx[s]) == idx && m.chk_idx_off[s] == idx_off) {
            if (is_const != 0) {
                if (m.chk_is_const[s] != 0 && m.chk_len_imm[s] >= 0 && m.chk_len_imm[s] <= len_imm) {
                    return true;
                }
            } else if (m.chk_is_const[s] == 0 && uint(m.chk_len_reg[s]) == len_reg) {
                return true;
            }
        }
    }
    return false;
}

inline void opt_mem_record_chk(thread OptMemState& m, uint idx, int idx_off, uint len_reg, int len_imm, uchar is_const) {
    if (opt_mem_has_chk(m, idx, idx_off, len_reg, len_imm, is_const)) return;
    uint slot = m.chk_next & 7u;
    for (uint s = 0u; s < OPT_CHK_SLOTS; s++) {
        if ((m.chk_valid & (1u << s)) == 0u) {
            slot = s;
            break;
        }
    }
    m.chk_idx[slot]      = uchar(idx);
    m.chk_idx_off[slot]  = idx_off;
    m.chk_len_reg[slot]  = uchar(len_reg);
    m.chk_len_imm[slot]  = len_imm;
    m.chk_is_const[slot] = is_const;
    m.chk_valid |= (1u << slot);
    m.chk_next = (slot + 1u) & 7u;
}

inline void opt_invalidate_reg(
    thread uint*       const_bits,
    thread uint*       copy_bits,
    thread const uchar* copy_src,
    thread uint*       ub_bits,
    thread uchar*      zero_hi,
    thread uchar*      shift_kind,
    thread uint*       add_bits,
    thread ushort*     last_mod_pc,
    thread OptMemState& mem,
    uint               reg,
    uint               mod_stamp
) {
    if (reg < OPT_TRACK_REGS) {
        opt_clr_bit(const_bits, reg);
        opt_clr_bit(copy_bits, reg);
        opt_clr_bit(ub_bits, reg);
        opt_clr_bit(add_bits, reg);
        zero_hi[reg] = 0;
        shift_kind[reg] = 0;
        last_mod_pc[reg] = ushort(mod_stamp);
    }
    opt_mem_invalidate_reg(mem, reg);
    for (uint k = 0u; k < OPT_TRACK_REGS; k++) {
        if (opt_is_bit(copy_bits, k) && uint(copy_src[k]) == reg) {
            opt_clr_bit(copy_bits, k);
        }
    }
}

inline uint opt_resolve_copy(thread const uint* copy_bits, thread const uchar* copy_src, uint r) {
    if (r < OPT_TRACK_REGS && opt_is_bit(copy_bits, r)) {
        return uint(copy_src[r]);
    }
    return r;
}

__attribute__((noinline))
static void opt_count_uses(
    device const ulong* code,
    uint                base,
    uint                n,
    thread const uint*  leader_bits,
    thread ushort*      use_cnt
) {
    for (uint r = 0u; r < 256u; r++) use_cnt[r] = 0;
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = code[base + pc];
        uint op = opt_op(w);
        uint a  = opt_a(w);
        uint b  = opt_b(w);
        uint c  = opt_c(w);
        int imm = opt_imm(w);
        switch (op) {
            case OP_NOP:
            case OP_LOAD_IMM:
            case OP_JMP:
            case OP_RET_VOID:
            case OP_ALLOCA:
            case OP_RODATA_ADDR:
            case OP_TRAP:
                break;
            case OP_LOAD_HI32:
                if (!(pc > 0u && !opt_is_bit(leader_bits, pc) &&
                      opt_op(code[base + pc - 1u]) == OP_LOAD_IMM &&
                      opt_a(code[base + pc - 1u]) == a)) {
                    if (use_cnt[a] < 65000u) use_cnt[a]++;
                }
                break;
            case OP_JZ:
            case OP_JNZ:
            case OP_TBZ:
            case OP_RET:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                break;
            case OP_MOV:
            case OP_NEG:
            case OP_NOT:
            case OP_BIT_NOT:
            case OP_BOOL_NORM:
            case OP_LOAD64:
            case OP_LDP64:
            case OP_LOAD8:
            case OP_ADD_IMM:
            case OP_FNEG:
            case OP_FSQRT:
            case OP_FABS:
            case OP_FFLOOR:
            case OP_FCEIL:
            case OP_FROUND:
            case OP_FTRUNC:
            case OP_I64_TO_F64:
            case OP_U64_TO_F64:
            case OP_F64_TO_I64:
            case OP_F64_TO_U64:
            case OP_SHL_IMM:
            case OP_SHR_IMM:
            case OP_LSHR_IMM:
            case OP_AND_MASK:
            case OP_ROR_IMM:
        case OP_CLZ:
        case OP_CTZ:
        case OP_BSWAP:
        case OP_POPCNT:
        case OP_UDIV_IMM:
        case OP_UMOD_IMM:
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                break;
            case OP_STORE64:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                break;
            case OP_STORE8:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                if (c == 0u && use_cnt[b] < 65000u) use_cnt[b]++;
                break;
            case OP_BOUNDS_CHK:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                if (c == 0u && use_cnt[b] < 65000u) use_cnt[b]++;
                break;
            case OP_CMP_JZ:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                if ((c & CMP_FLAG_IMM8) == 0u && use_cnt[b] < 65000u) use_cnt[b]++;
                break;
            case OP_STP64:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                if (use_cnt[c] < 65000u) use_cnt[c]++;
                break;
            case OP_STORE_IDX64:
            case OP_STORE_IDX8:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                if (imm == 0 && use_cnt[c] < 65000u) use_cnt[c]++;
                break;
            case OP_CALL:
            case OP_EXTERN_CALL:
                for (uint k = 0u; k < c && (b + k) < 256u; k++) {
                    if (use_cnt[b + k] < 65000u) use_cnt[b + k]++;
                }
                break;
            case OP_MADD:
            case OP_MSUB:
            case OP_FMADD:
            case OP_SELECT: {
                uint d = as_type<uint>(imm) & 0xFFu;
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                if (use_cnt[c] < 65000u) use_cnt[c]++;
                if (use_cnt[d] < 65000u) use_cnt[d]++;
                break;
            }
            case OP_CMP_SELECT: {
                uint u = as_type<uint>(imm);
                uint lhs = u & 0xFFu;
                uint rhs = (u >> 8) & 0xFFu;
                uint fl = (u >> 16) & 0xFFu;
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                if (use_cnt[c] < 65000u) use_cnt[c]++;
                if (use_cnt[lhs] < 65000u) use_cnt[lhs]++;
                if ((fl & CMP_FLAG_IMM8) == 0u && use_cnt[rhs] < 65000u) use_cnt[rhs]++;
                break;
            }
            default:
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                if (use_cnt[c] < 65000u) use_cnt[c]++;
                break;
        }
    }
}


