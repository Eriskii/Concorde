// 100% GPU-parallel MIR Peephole, Constant-Folding, Compare-Branch Fusion & DCE Optimizer.
//
// Assumes `common.metal` is prepended (providing `<metal_stdlib>`, `OP_*`, `CMP_*`, `encode_insn`).
// Strictly Apple M5 AGX safe: no null pointers, strictly forward loops only, zero recursion,
// bounded thread-private footprint, `__attribute__((noinline))` on large helpers.
//
// 3-pass parallel pipeline:
//   Pass O1 (`opt_optimize_functions`): 1 GPU thread per function performs intra-block constant
//                                       propagation/folding, copy propagation, algebraic identities,
//                                       constant-index bounds-check elimination, CMP+JZ/JNZ fusion
//                                       into OP_CMP_JZ, single-use temp-MOV fusion, dead pure-op
//                                       elimination, NOP compaction, and tight max_regs computation.
//   Pass O2 (`scan_u32_*`):             Hardware-SIMD GPU exclusive prefix sum -> exact compacted
//                                       PC offset of every function.
//   Pass O3 (`opt_pack_and_patch_calls`): 1 GPU thread per function packs compacted bytecode into
//                                       final dense buffer and remaps every OP_CALL target PC.

struct OptFnMeta {
    uint old_pc;
    uint old_len;
    uint param_count;
    uint old_max_regs;
};

constant uint OPT_MAX_FN_INSNS = 2048u;
constant uint OPT_TRACK_REGS   = 64u;

inline uint opt_op(ulong w)    { return uint(w & 0xFFUL); }
inline uint opt_a(ulong w)     { return uint((w >> 8) & 0xFFUL); }
inline uint opt_b(ulong w)     { return uint((w >> 16) & 0xFFUL); }
inline uint opt_c(ulong w)     { return uint((w >> 24) & 0xFFUL); }
inline int  opt_imm(ulong w)   { return as_type<int>(uint(w >> 32)); }

inline bool opt_fits_i32(long v) {
    return v >= -2147483648L && v <= 2147483647L;
}

inline bool opt_is_bit(thread const uint* bits, uint idx) {
    return ((bits[idx >> 5] >> (idx & 31u)) & 1u) != 0u;
}

inline void opt_set_bit(thread uint* bits, uint idx) {
    bits[idx >> 5] |= (1u << (idx & 31u));
}

inline void opt_clr_bit(thread uint* bits, uint idx) {
    bits[idx >> 5] &= ~(1u << (idx & 31u));
}

// Does `word` read virtual register `r`?
inline bool opt_insn_reads(ulong word, uint r) {
    uint op = opt_op(word);
    uint a  = opt_a(word);
    uint b  = opt_b(word);
    uint c  = opt_c(word);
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
        case OP_RET:
            return a == r;
        case OP_MOV:
        case OP_NEG:
        case OP_NOT:
        case OP_BIT_NOT:
        case OP_BOOL_NORM:
        case OP_LOAD64:
        case OP_LOAD8:
        case OP_ADD_IMM:
        case OP_FNEG:
        case OP_FSQRT:
        case OP_FABS:
        case OP_I64_TO_F64:
        case OP_U64_TO_F64:
        case OP_F64_TO_I64:
        case OP_F64_TO_U64:
            return b == r;
        case OP_STORE64:
        case OP_STORE8:
            return (a == r) || (b == r);
        case OP_BOUNDS_CHK:
            return (a == r) || (c == 0u && b == r);
        case OP_CMP_JZ:
            return (a == r) || ((c & CMP_FLAG_IMM8) == 0u && b == r);
        case OP_STORE_IDX64:
            return (a == r) || (b == r) || (c == r);
        case OP_CALL:
        case OP_EXTERN_CALL:
            return (c > 0u) && (r >= b) && (r < b + c);
        default:
            // All binary ALU, comparisons, and OP_LOAD_IDX64 read `b` and `c`.
            return (b == r) || (c == r);
    }
}

// Returns the register unconditionally overwritten by `word`, or `0xFFFFFFFFu` if none.
// Note: `OP_LOAD_HI32` is read-modify-write so it returns `0xFFFFFFFFu` here.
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
            return true;
        default:
            return false;
    }
}

// Straight-line bounded forward liveness helper (zero branches followed, zero recursion).
inline bool opt_is_dead_straight(
    device const ulong* code,
    uint                base,
    uint                n,
    thread const uint*  leader_bits,
    uint                start_pc,
    uint                reg
) {
    uint limit = min(n, start_pc + 32u);
    for (uint q = start_pc; q < limit; q++) {
        if (q > start_pc && opt_is_bit(leader_bits, q)) {
            return false;
        }
        ulong w = code[base + q];
        uint op = opt_op(w);
        if (op == OP_NOP) continue;
        if (opt_insn_reads(w, reg)) return false;
        if (op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) return true;
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) return false;
        if (opt_insn_def(w) == reg) return true;
    }
    return (limit >= n);
}

// Forward-only bounded liveness check (follows 1-level forward conditional/unconditional branches):
// returns `true` ONLY when `reg` is provably dead on ALL paths starting at `start_pc`.
// Strictly forward loops, zero recursion (Apple M5 AGX safe).
__attribute__((noinline))
static bool opt_is_dead_from(
    device const ulong* code,
    uint                base,
    uint                n,
    thread const uint*  leader_bits,
    uint                start_pc,
    uint                reg
) {
    uint limit = min(n, start_pc + 64u);
    for (uint q = start_pc; q < limit; q++) {
        if (q > start_pc && opt_is_bit(leader_bits, q)) {
            return false;
        }
        ulong w = code[base + q];
        uint op = opt_op(w);
        if (op == OP_NOP) continue;
        if (opt_insn_reads(w, reg)) return false;
        if (op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) return true;
        if (op == OP_JMP) {
            int t = int(q) + opt_imm(w);
            if (t > int(q) && uint(t) < n) {
                return opt_is_dead_straight(code, base, n, leader_bits, uint(t), reg);
            }
            return false;
        }
        if (op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
            int t = int(q) + opt_imm(w);
            if (t > int(q) && uint(t) < n && q + 1u < n) {
                return opt_is_dead_straight(code, base, n, leader_bits, q + 1u, reg)
                    && opt_is_dead_straight(code, base, n, leader_bits, uint(t), reg);
            }
            return false;
        }
        if (opt_insn_def(w) == reg) return true;
    }
    return (limit >= n);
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
    return cond; // EQ, NE are symmetric
}

// Invalidate all copy aliases involving `reg` (either `copy[reg]` or any `copy[k] == reg`).
inline void opt_invalidate_reg(
    thread uint*  const_bits,
    thread uint*  copy_bits,
    thread uchar* copy_src,
    uint          reg
) {
    if (reg < OPT_TRACK_REGS) {
        opt_clr_bit(const_bits, reg);
        opt_clr_bit(copy_bits, reg);
    }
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

inline void opt_count_uses(device const ulong* code, uint base, uint n, thread ushort* use_cnt) {
    for (uint r = 0u; r < 256u; r++) use_cnt[r] = 0;
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = code[base + pc];
        uint op = opt_op(w);
        uint a  = opt_a(w);
        uint b  = opt_b(w);
        uint c  = opt_c(w);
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
            case OP_JZ:
            case OP_JNZ:
            case OP_RET:
                if (use_cnt[a] < 65000) use_cnt[a]++;
                break;
            case OP_MOV:
            case OP_NEG:
            case OP_NOT:
            case OP_BIT_NOT:
            case OP_BOOL_NORM:
            case OP_LOAD64:
            case OP_LOAD8:
            case OP_ADD_IMM:
            case OP_FNEG:
            case OP_FSQRT:
            case OP_FABS:
            case OP_I64_TO_F64:
            case OP_U64_TO_F64:
            case OP_F64_TO_I64:
            case OP_F64_TO_U64:
                if (use_cnt[b] < 65000) use_cnt[b]++;
                break;
            case OP_STORE64:
            case OP_STORE8:
                if (use_cnt[a] < 65000) use_cnt[a]++;
                if (use_cnt[b] < 65000) use_cnt[b]++;
                break;
            case OP_BOUNDS_CHK:
                if (use_cnt[a] < 65000) use_cnt[a]++;
                if (c == 0u && use_cnt[b] < 65000) use_cnt[b]++;
                break;
            case OP_CMP_JZ:
                if (use_cnt[a] < 65000) use_cnt[a]++;
                if ((c & CMP_FLAG_IMM8) == 0u && use_cnt[b] < 65000) use_cnt[b]++;
                break;
            case OP_STORE_IDX64:
                if (use_cnt[a] < 65000) use_cnt[a]++;
                if (use_cnt[b] < 65000) use_cnt[b]++;
                if (use_cnt[c] < 65000) use_cnt[c]++;
                break;
            case OP_CALL:
            case OP_EXTERN_CALL:
                for (uint k = 0u; k < c && (b + k) < 256u; k++) {
                    if (use_cnt[b + k] < 65000) use_cnt[b + k]++;
                }
                break;
            default:
                if (use_cnt[b] < 65000) use_cnt[b]++;
                if (use_cnt[c] < 65000) use_cnt[c]++;
                break;
        }
    }
}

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

    // Copy original instructions into this function's disjoint scratch slice.
    for (uint i = 0u; i < n; i++) {
        scratch_code[base + i] = in_code[base + i];
    }

    if (n == 0u || n > OPT_MAX_FN_INSNS) {
        new_lens[fid] = n;
        new_max_regs[fid] = fn.old_max_regs;
        return;
    }

    // 1. Mark basic-block leaders (all branch targets and post-branch fallthroughs).
    uint leader_bits[64]; // 2048 bits
    for (uint i = 0u; i < 64u; i++) leader_bits[i] = 0u;
    opt_set_bit(leader_bits, 0u);

    for (uint pc = 0u; pc < n; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
            int t = int(pc) + opt_imm(w);
            if (t >= 0 && uint(t) < n) {
                opt_set_bit(leader_bits, uint(t));
            }
            if (pc + 1u < n) {
                opt_set_bit(leader_bits, pc + 1u);
            }
        }
    }

    // 2. Run 2 optimization iterations (folding + copy prop + CMP_JZ/MOV fusion + DCE).
    uint   const_bits[2];
    long   const_val[OPT_TRACK_REGS];
    uint   copy_bits[2];
    uchar  copy_src[OPT_TRACK_REGS];
    ushort use_cnt[256];

    for (uint iter = 0u; iter < 2u; iter++) {
        opt_count_uses(scratch_code, base, n, use_cnt);
        const_bits[0] = 0u; const_bits[1] = 0u;
        copy_bits[0]  = 0u; copy_bits[1]  = 0u;

        for (uint pc = 0u; pc < n; pc++) {
            if (opt_is_bit(leader_bits, pc)) {
                const_bits[0] = 0u; const_bits[1] = 0u;
                copy_bits[0]  = 0u; copy_bits[1]  = 0u;
            }

            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_NOP) continue;

            uint a  = opt_a(w);
            uint b  = opt_b(w);
            uint c  = opt_c(w);
            int imm = opt_imm(w);

            // Step 2a: Copy propagation into non-CALL scalar operands.
            bool changed_ops = false;
            if (op == OP_MOV || op == OP_NEG || op == OP_NOT || op == OP_BIT_NOT || op == OP_BOOL_NORM ||
                op == OP_LOAD64 || op == OP_LOAD8 || op == OP_ADD_IMM ||
                op == OP_FNEG || op == OP_FSQRT || op == OP_FABS ||
                (op >= OP_I64_TO_F64 && op <= OP_F64_TO_U64)) {
                uint nb = opt_resolve_copy(copy_bits, copy_src, b);
                if (nb != b) { b = nb; changed_ops = true; }
            } else if (op == OP_STORE64 || op == OP_STORE8) {
                uint na = opt_resolve_copy(copy_bits, copy_src, a);
                uint nb = opt_resolve_copy(copy_bits, copy_src, b);
                if (na != a || nb != b) { a = na; b = nb; changed_ops = true; }
            } else if (op == OP_STORE_IDX64) {
                uint na = opt_resolve_copy(copy_bits, copy_src, a);
                uint nb = opt_resolve_copy(copy_bits, copy_src, b);
                uint nc = opt_resolve_copy(copy_bits, copy_src, c);
                if (na != a || nb != b || nc != c) { a = na; b = nb; c = nc; changed_ops = true; }
            } else if (op == OP_BOUNDS_CHK) {
                uint na = opt_resolve_copy(copy_bits, copy_src, a);
                uint nb = (c == 0u) ? opt_resolve_copy(copy_bits, copy_src, b) : b;
                if (na != a || nb != b) { a = na; b = nb; changed_ops = true; }
            } else if (op == OP_CMP_JZ) {
                uint na = opt_resolve_copy(copy_bits, copy_src, a);
                uint nb = ((c & CMP_FLAG_IMM8) == 0u) ? opt_resolve_copy(copy_bits, copy_src, b) : b;
                if (na != a || nb != b) { a = na; b = nb; changed_ops = true; }
            } else if (op == OP_JZ || op == OP_JNZ || op == OP_RET) {
                uint na = opt_resolve_copy(copy_bits, copy_src, a);
                if (na != a) { a = na; changed_ops = true; }
            } else if ((op >= OP_ADD && op <= OP_SHR) || (op >= OP_EQ && op <= OP_GE) || op == OP_LOAD_IDX64 ||
                       (op >= OP_UDIV && op <= OP_FDIV) || (op >= OP_FEQ && op <= OP_FGE)) {
                uint nb = opt_resolve_copy(copy_bits, copy_src, b);
                uint nc = opt_resolve_copy(copy_bits, copy_src, c);
                if (nb != b || nc != c) { b = nb; c = nc; changed_ops = true; }
            }
            if (changed_ops) {
                w = encode_insn(op, a, b, c, imm);
                scratch_code[base + pc] = w;
            }

            // Step 2b: Constant folding, algebraic simplification & immediate fusion.
            if (op == OP_LOAD_IMM) {
                long v = long(imm);
                opt_invalidate_reg(const_bits, copy_bits, copy_src, a);
                if (pc + 1u < n && !opt_is_bit(leader_bits, pc + 1u)) {
                    ulong nw = scratch_code[base + pc + 1u];
                    if (opt_op(nw) == OP_LOAD_HI32 && opt_a(nw) == a) {
                        ulong lo32 = ulong(as_type<uint>(imm));
                        ulong hi32 = ulong(as_type<uint>(opt_imm(nw)));
                        v = as_type<long>(lo32 | (hi32 << 32));
                        if (a < OPT_TRACK_REGS) {
                            opt_set_bit(const_bits, a);
                            const_val[a] = v;
                        }
                        pc++; // skip paired LOAD_HI32
                        continue;
                    }
                }
                if (a < OPT_TRACK_REGS) {
                    opt_set_bit(const_bits, a);
                    const_val[a] = v;
                }
                continue;
            }

            if (op == OP_LOAD_HI32) {
                opt_invalidate_reg(const_bits, copy_bits, copy_src, a);
                continue;
            }

            if (op == OP_MOV) {
                if (a == b) {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    continue;
                }
                bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                long bv = b_const ? const_val[b] : 0L;
                opt_invalidate_reg(const_bits, copy_bits, copy_src, a);
                if (b_const) {
                    if (opt_fits_i32(bv)) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(bv));
                    }
                    if (a < OPT_TRACK_REGS) {
                        opt_set_bit(const_bits, a);
                        const_val[a] = bv;
                    }
                } else if (a < OPT_TRACK_REGS && b < OPT_TRACK_REGS) {
                    opt_set_bit(copy_bits, a);
                    copy_src[a] = uchar(b);
                }
                continue;
            }

            if (op == OP_ADD_IMM) {
                bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                long bv = b_const ? const_val[b] : 0L;
                opt_invalidate_reg(const_bits, copy_bits, copy_src, a);
                if (b_const) {
                    long rv = as_type<long>(as_type<ulong>(bv) + as_type<ulong>(long(imm)));
                    if (opt_fits_i32(rv)) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
                        if (a < OPT_TRACK_REGS) {
                            opt_set_bit(const_bits, a);
                            const_val[a] = rv;
                        }
                    }
                } else if (imm == 0) {
                    if (a == b) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    } else {
                        scratch_code[base + pc] = encode_insn(OP_MOV, a, b, 0u, 0);
                        if (a < OPT_TRACK_REGS && b < OPT_TRACK_REGS) {
                            opt_set_bit(copy_bits, a);
                            copy_src[a] = uchar(b);
                        }
                    }
                }
                continue;
            }

            if (op == OP_NEG || op == OP_NOT || op == OP_BIT_NOT || op == OP_BOOL_NORM) {
                bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                long bv = b_const ? const_val[b] : 0L;
                opt_invalidate_reg(const_bits, copy_bits, copy_src, a);
                if (b_const) {
                    long rv = 0L;
                    if (op == OP_NEG) rv = as_type<long>(0UL - as_type<ulong>(bv));
                    else if (op == OP_NOT) rv = (bv == 0L) ? 1L : 0L;
                    else if (op == OP_BIT_NOT) rv = ~bv;
                    else rv = (bv != 0L) ? 1L : 0L;
                    if (opt_fits_i32(rv)) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
                        if (a < OPT_TRACK_REGS) {
                            opt_set_bit(const_bits, a);
                            const_val[a] = rv;
                        }
                    }
                }
                continue;
            }

            if ((op >= OP_ADD && op <= OP_SHR) || (op >= OP_UDIV && op <= OP_LSHR)) {
                bool bc = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                bool cc = (c < OPT_TRACK_REGS) && opt_is_bit(const_bits, c);
                long bv = bc ? const_val[b] : 0L;
                long cv = cc ? const_val[c] : 0L;
                opt_invalidate_reg(const_bits, copy_bits, copy_src, a);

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
                    else if (op == OP_SHL)     rv = as_type<long>(bu << (uint(cu) & 63u));
                    else if (op == OP_LSHR)    rv = as_type<long>(bu >> (uint(cu) & 63u));
                    else                       rv = bv >> (uint(cu) & 63u);

                    if (ok && opt_fits_i32(rv)) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
                        if (a < OPT_TRACK_REGS) {
                            opt_set_bit(const_bits, a);
                            const_val[a] = rv;
                        }
                        continue;
                    }
                }

                // Immediate fusion & algebraic identities
                if (op == OP_ADD) {
                    if (cc && cv == 0L) {
                        scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                    } else if (bc && bv == 0L) {
                        scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
                    } else if (cc && opt_fits_i32(cv)) {
                        scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, b, 0u, int(cv));
                    } else if (bc && opt_fits_i32(bv)) {
                        scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, c, 0u, int(bv));
                    }
                } else if (op == OP_SUB) {
                    if (cc && cv == 0L) {
                        scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                    } else if (cc && cv > -2147483648L && cv <= 2147483647L) {
                        scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, b, 0u, int(-cv));
                    }
                } else if (op == OP_MUL) {
                    if ((cc && cv == 0L) || (bc && bv == 0L)) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, 0);
                        if (a < OPT_TRACK_REGS) { opt_set_bit(const_bits, a); const_val[a] = 0L; }
                    } else if (cc && cv == 1L) {
                        scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                    } else if (bc && bv == 1L) {
                        scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
                    }
                } else if (op == OP_DIV || op == OP_UDIV) {
                    if (cc && cv == 1L) {
                        scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                    }
                } else if (op == OP_BIT_AND) {
                    if ((cc && cv == 0L) || (bc && bv == 0L)) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, 0);
                        if (a < OPT_TRACK_REGS) { opt_set_bit(const_bits, a); const_val[a] = 0L; }
                    }
                } else if (op == OP_BIT_OR || op == OP_BIT_XOR) {
                    if (cc && cv == 0L) {
                        scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                    } else if (bc && bv == 0L) {
                        scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
                    }
                } else if (op == OP_SHL || op == OP_SHR || op == OP_LSHR) {
                    if (cc && cv == 0L) {
                        scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                    }
                }
                continue;
            }

            if ((op >= OP_EQ && op <= OP_GE) || (op >= OP_ULT && op <= OP_UGE)) {
                bool bc = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                bool cc = (c < OPT_TRACK_REGS) && opt_is_bit(const_bits, c);
                long bv = bc ? const_val[b] : 0L;
                long cv = cc ? const_val[c] : 0L;

                // Try CMP + JZ/JNZ fusion BEFORE invalidating `a` (needs `bc`/`cc` of `b`/`c`)!
                uint next_pc = pc + 1u;
                while (next_pc < n && opt_op(scratch_code[base + next_pc]) == OP_NOP && !opt_is_bit(leader_bits, next_pc)) {
                    next_pc++;
                }
                if (next_pc < n && !opt_is_bit(leader_bits, next_pc)) {
                    ulong nw = scratch_code[base + next_pc];
                    uint nop = opt_op(nw);
                    if ((nop == OP_JZ || nop == OP_JNZ) && opt_a(nw) == a) {
                        int jrel = opt_imm(nw);
                        int jtgt = int(next_pc) + jrel;
                        bool dead_after = (use_cnt[a] == 1u) || (
                            jtgt >= 0 && uint(jtgt) < n &&
                            opt_is_dead_from(scratch_code, base, n, leader_bits, next_pc + 1u, a) &&
                            opt_is_dead_from(scratch_code, base, n, leader_bits, uint(jtgt), a)
                        );
                        if (dead_after) {
                            uint cond = opt_cmp_op_to_cond(op);
                            if (nop == OP_JNZ) cond ^= 1u;
                            if (cc && cv >= 0L && cv <= 255L) {
                                scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, b, uint(cv), cond | CMP_FLAG_IMM8, jrel);
                            } else if (bc && bv >= 0L && bv <= 255L) {
                                scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, c, uint(bv), opt_swap_cmp_cond(cond) | CMP_FLAG_IMM8, jrel);
                            } else {
                                scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, b, c, cond, jrel);
                            }
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                            opt_invalidate_reg(const_bits, copy_bits, copy_src, a);
                            pc = next_pc;
                            continue;
                        }
                    }
                }

                opt_invalidate_reg(const_bits, copy_bits, copy_src, a);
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
                        opt_set_bit(const_bits, a);
                        const_val[a] = rv;
                    }
                }
                continue;
            }

            if (op == OP_BOUNDS_CHK) {
                bool ac = (a < OPT_TRACK_REGS) && opt_is_bit(const_bits, a);
                long av = ac ? const_val[a] : 0L;
                bool lc = (c != 0u) || ((b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b));
                long lv = (c != 0u) ? long(imm) : (lc ? const_val[b] : 0L);
                if (ac && lc && av >= 0L && lv > av) {
                    // Provably in-bounds at compile time!
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else if (c == 0u && lc && lv >= 0L && lv <= 2147483647L) {
                    scratch_code[base + pc] = encode_insn(OP_BOUNDS_CHK, a, 0u, 1u, int(lv));
                }
                continue;
            }

            if (op == OP_CALL || op == OP_EXTERN_CALL) {
                const_bits[0] = 0u; const_bits[1] = 0u;
                copy_bits[0]  = 0u; copy_bits[1]  = 0u;
                continue;
            }

            uint def_r = opt_insn_def(w);
            if (def_r != 0xFFFFFFFFu) {
                opt_invalidate_reg(const_bits, copy_bits, copy_src, def_r);
            }
        }

        // Step 2c: Single-use temp-MOV destination folding (`OP t, ...; MOV dst, t` -> `OP dst, ...`)
        //          and dead pure-instruction elimination!
        opt_count_uses(scratch_code, base, n, use_cnt);
        for (uint pc = 0u; pc < n; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_NOP) continue;

            uint def_r = opt_insn_def(w);
            if (def_r != 0xFFFFFFFFu) {
                // Check if immediately followed (skipping NOPs in same block) by `MOV dst, def_r`
                uint next_pc = pc + 1u;
                while (next_pc < n && opt_op(scratch_code[base + next_pc]) == OP_NOP && !opt_is_bit(leader_bits, next_pc)) {
                    next_pc++;
                }
                if (next_pc < n && !opt_is_bit(leader_bits, next_pc)) {
                    ulong nw = scratch_code[base + next_pc];
                    uint nop = opt_op(nw);
                    // Guard against `OP_LOAD_IMM t; OP_LOAD_HI32 t`
                    if (nop == OP_MOV && opt_b(nw) == def_r && opt_a(nw) != def_r) {
                        bool dead_t = (use_cnt[def_r] == 1u)
                            || opt_is_dead_from(scratch_code, base, n, leader_bits, next_pc + 1u, def_r);
                        if (dead_t) {
                            uint new_dst = opt_a(nw);
                            // Rewrite destination `a` of `w` to `new_dst` and NOP the `MOV`.
                            ulong rewritten = (w & ~0xFF00UL) | (ulong(new_dst & 0xFFu) << 8);
                            scratch_code[base + pc] = rewritten;
                            scratch_code[base + next_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                            continue;
                        }
                    }
                }
            }

            // Dead pure-op elimination
            if (opt_is_pure_def(op)) {
                uint r = opt_a(w);
                if (op == OP_LOAD_IMM && pc + 1u < n && !opt_is_bit(leader_bits, pc + 1u)) {
                    ulong nw = scratch_code[base + pc + 1u];
                    if (opt_op(nw) == OP_LOAD_HI32 && opt_a(nw) == r) {
                        if (use_cnt[r] == 0u || opt_is_dead_from(scratch_code, base, n, leader_bits, pc + 2u, r)) {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                            scratch_code[base + pc + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        }
                        pc++;
                        continue;
                    }
                }
                if (use_cnt[r] == 0u || opt_is_dead_from(scratch_code, base, n, leader_bits, pc + 1u, r)) {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                }
            }
        }
    }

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
        // Keep a single RET_VOID if function somehow emptied out.
        scratch_code[base] = encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0);
        new_lens[fid] = 1u;
        new_max_regs[fid] = max(fn.param_count, 1u);
        return;
    }

    uint max_reg_plus1 = max(fn.param_count, 1u);
    uint out_pc = 0u;
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_NOP) continue;

        uint a = opt_a(w);
        uint b = opt_b(w);
        uint c = opt_c(w);
        int imm = opt_imm(w);

        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
            int old_t = int(pc) + imm;
            uint new_t = live;
            if (old_t >= 0 && uint(old_t) < n) {
                new_t = uint(old_to_new[uint(old_t)]);
            }
            int new_rel = int(new_t) - int(out_pc);
            w = encode_insn(op, a, b, c, new_rel);
        }

        // Track exact max register index referenced by surviving instructions
        switch (op) {
            case OP_JMP:
            case OP_RET_VOID:
            case OP_TRAP:
                break;
            case OP_LOAD_IMM:
            case OP_LOAD_HI32:
            case OP_JZ:
            case OP_JNZ:
            case OP_RET:
            case OP_ALLOCA:
            case OP_RODATA_ADDR:
                if (a + 1u > max_reg_plus1) max_reg_plus1 = a + 1u;
                break;
            case OP_MOV:
            case OP_NEG:
            case OP_NOT:
            case OP_BIT_NOT:
            case OP_BOOL_NORM:
            case OP_LOAD64:
            case OP_STORE64:
            case OP_LOAD8:
            case OP_STORE8:
            case OP_ADD_IMM:
            case OP_FNEG:
            case OP_FSQRT:
            case OP_FABS:
            case OP_I64_TO_F64:
            case OP_U64_TO_F64:
            case OP_F64_TO_I64:
            case OP_F64_TO_U64:
                if (a + 1u > max_reg_plus1) max_reg_plus1 = a + 1u;
                if (b + 1u > max_reg_plus1) max_reg_plus1 = b + 1u;
                break;
            case OP_BOUNDS_CHK:
                if (a + 1u > max_reg_plus1) max_reg_plus1 = a + 1u;
                if (c == 0u && b + 1u > max_reg_plus1) max_reg_plus1 = b + 1u;
                break;
            case OP_CMP_JZ:
                if (a + 1u > max_reg_plus1) max_reg_plus1 = a + 1u;
                if ((c & CMP_FLAG_IMM8) == 0u && b + 1u > max_reg_plus1) max_reg_plus1 = b + 1u;
                break;
            case OP_CALL:
            case OP_EXTERN_CALL:
                if (a + 1u > max_reg_plus1) max_reg_plus1 = a + 1u;
                if (c > 0u && b + c > max_reg_plus1) max_reg_plus1 = b + c;
                break;
            default:
                if (a + 1u > max_reg_plus1) max_reg_plus1 = a + 1u;
                if (b + 1u > max_reg_plus1) max_reg_plus1 = b + 1u;
                if (c + 1u > max_reg_plus1) max_reg_plus1 = c + 1u;
                break;
        }

        scratch_code[base + out_pc] = w;
        out_pc++;
    }

    // 4. Pinned-aware dense register compaction (packs sparse temps into hardware regs r0..r7
    //    while keeping 0..param_count and every OP_CALL/OP_EXTERN_CALL arg window contiguous).
    uint pinned_bits[8];
    uint used_bits[8];
    for (uint i = 0u; i < 8u; i++) {
        pinned_bits[i] = 0u;
        used_bits[i] = 0u;
    }
    for (uint r = 0u; r < fn.param_count && r < 256u; r++) {
        opt_set_bit(pinned_bits, r);
        opt_set_bit(used_bits, r);
    }
    for (uint pc = 0u; pc < live; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        uint a = opt_a(w);
        uint b = opt_b(w);
        uint c = opt_c(w);
        if (op == OP_CALL || op == OP_EXTERN_CALL) {
            for (uint k = 0u; k < c && (b + k) < 256u; k++) {
                opt_set_bit(pinned_bits, b + k);
                opt_set_bit(used_bits, b + k);
            }
        }
        switch (op) {
            case OP_JMP: case OP_RET_VOID: case OP_TRAP: break;
            case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ:
            case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
                opt_set_bit(used_bits, a); break;
            case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
            case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
            case OP_FNEG: case OP_FSQRT: case OP_FABS:
            case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); break;
            case OP_BOUNDS_CHK:
                opt_set_bit(used_bits, a);
                if (c == 0u) opt_set_bit(used_bits, b);
                break;
            case OP_CMP_JZ:
                opt_set_bit(used_bits, a);
                if ((c & CMP_FLAG_IMM8) == 0u) opt_set_bit(used_bits, b);
                break;
            case OP_CALL: case OP_EXTERN_CALL:
                opt_set_bit(used_bits, a);
                break;
            default:
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); opt_set_bit(used_bits, c);
                break;
        }
    }

    uchar remap[256];
    uint next_free = 0u;
    uint compact_max_plus1 = max(fn.param_count, 1u);
    for (uint r = 0u; r < 256u; r++) {
        if (!opt_is_bit(used_bits, r)) {
            remap[r] = uchar(r);
        } else if (opt_is_bit(pinned_bits, r)) {
            remap[r] = uchar(r);
            if (r + 1u > compact_max_plus1) compact_max_plus1 = r + 1u;
        } else {
            while (next_free < 256u && opt_is_bit(pinned_bits, next_free)) {
                next_free++;
            }
            uint nr = (next_free < r) ? next_free : r;
            opt_set_bit(pinned_bits, nr);
            if (nr == next_free) {
                next_free++;
            }
            remap[r] = uchar(nr);
            if (nr + 1u > compact_max_plus1) compact_max_plus1 = nr + 1u;
        }
    }

    if (compact_max_plus1 < max_reg_plus1) {
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            uint a = opt_a(w);
            uint b = opt_b(w);
            uint c = opt_c(w);
            int imm = opt_imm(w);
            switch (op) {
                case OP_JMP: case OP_RET_VOID: case OP_TRAP: break;
                case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ:
                case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
                    a = uint(remap[a]); break;
                case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
                case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
                case OP_FNEG: case OP_FSQRT: case OP_FABS:
                case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
                    a = uint(remap[a]); b = uint(remap[b]); break;
                case OP_BOUNDS_CHK:
                    a = uint(remap[a]);
                    if (c == 0u) b = uint(remap[b]);
                    break;
                case OP_CMP_JZ:
                    a = uint(remap[a]);
                    if ((c & CMP_FLAG_IMM8) == 0u) b = uint(remap[b]);
                    break;
                case OP_CALL: case OP_EXTERN_CALL:
                    a = uint(remap[a]);
                    break;
                default:
                    a = uint(remap[a]); b = uint(remap[b]); c = uint(remap[c]);
                    break;
            }
            scratch_code[base + pc] = encode_insn(op, a, b, c, imm);
        }
        max_reg_plus1 = compact_max_plus1;
    }

    new_lens[fid] = live;
    new_max_regs[fid] = min(max_reg_plus1, 256u);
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
            // Binary search sorted `fn_metas[].old_pc` for exact callee match.
            uint lo = 0u;
            uint hi = num_fns;
            while (lo < hi) {
                uint mid = (lo + hi) >> 1;
                if (fn_metas[mid].old_pc < old_target) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            if (lo < num_fns && fn_metas[lo].old_pc == old_target) {
                uint new_target = new_pcs[lo];
                w = (w & 0xFFFFFFFFUL) | (ulong(new_target) << 32);
            }
        }
        out_code[dst_base + i] = w;
    }
}
