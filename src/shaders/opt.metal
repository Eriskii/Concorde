// 100% GPU-parallel MIR Inliner, Peephole, Strength-Reduction, Rotate-Fusion, Bounds-Check-Elim,
// Tail-Recursion-Elimination, Compare-Branch Fusion, DCE & Register Compaction Optimizer.
//
// Assumes `common.metal` is prepended (providing `<metal_stdlib>`, `OP_*`, `CMP_*`, `encode_insn`).
// Strictly Apple M5 AGX safe: no null pointers, strictly forward loops only, zero recursion,
// bounded thread-private footprint, `__attribute__((noinline))` on large helpers.
//
// 5-pass GPU-parallel pipeline:
//   Pass O0A (`opt_measure_inline`):       1 thread/fn measures expanded len (+8 TRE headroom) after
//                                          inlining eligible single-exit small leaf functions (<=32 insns).
//   Pass O0B (`scan_u32_*`):               Hardware-SIMD GPU exclusive prefix sum -> expanded offsets.
//   Pass O0C (`opt_expand_inline`):        1 thread/fn splices small leaf callees inline, offsetting regs
//                                          and remapping jumps & OP_CALL targets.
//   Pass O1  (`opt_optimize_functions`):   1 thread/fn runs 3 iters of copy/const prop & folding,
//                                          strength reduction (SHL/SHR/LSHR_IMM, AND_MASK), zero-hi-bits
//                                          redundant-mask elim, 32/64-bit ROR_IMM fusion, LOAD/STORE_IDX8
//                                          fusion, dominating unsigned CMP_JZ bounds-check elimination,
//                                          CMP+JZ/JNZ -> CMP_JZ fusion, single-use MOV folding, DCE,
//                                          NOP compaction, direct + associative-accumulator TRE, and
//                                          pinned-aware dense register compaction.
//   Pass O2  (`scan_u32_*`):               Hardware-SIMD GPU exclusive prefix sum -> dense final PCs.
//   Pass O3  (`opt_pack_and_patch_calls`): 1 thread/fn packs final bytecode and patches OP_CALL PCs.

struct OptFnMeta {
    uint old_pc;
    uint old_len;
    uint param_count;
    uint old_max_regs;
};

constant uint OPT_MAX_FN_INSNS        = 2048u;
constant uint OPT_MAX_INLINE_CALLEE   = 32u;
constant uint OPT_MAX_INLINE_FN_INSNS = 1900u;
constant uint OPT_TRE_SLACK           = 8u;
constant uint OPT_TRACK_REGS          = 64u;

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

// Returns `k` in 1..=63 if `u == (1UL << k)`, else `0`.
inline uint opt_pow2_shift(ulong u) {
    if (u < 2UL || (u & (u - 1UL)) != 0UL) return 0u;
    uint k = 0u;
    ulong t = u;
    while ((t & 1UL) == 0UL && k < 63u) {
        t >>= 1;
        k++;
    }
    return k;
}

// Returns `k` in 1..=63 if `u == ((1UL << k) - 1UL)`, else `0`.
inline uint opt_low_mask_bits(ulong u) {
    if (u == 0UL || u == 0xFFFFFFFFFFFFFFFFUL) return 0u;
    ulong p = u + 1UL;
    if ((p & u) != 0UL) return 0u;
    uint k = 0u;
    ulong t = p;
    while ((t & 1UL) == 0UL && k < 63u) {
        t >>= 1;
        k++;
    }
    return k;
}

// Compute minimum bit-width (1..=64) guaranteed to cover unsigned value `u` (64 if negative/high bit set).
inline uchar opt_val_bit_width(long v) {
    if (v < 0L) return 64;
    ulong u = as_type<ulong>(v);
    if (u == 0UL) return 1;
    uint bits = 0u;
    while (u != 0UL && bits < 64u) {
        u >>= 1;
        bits++;
    }
    return uchar(bits);
}

// Binary search sorted `fn_metas[].old_pc` for exact function entry PC; returns `0xFFFFFFFFu` if not found.
inline uint opt_find_fn_by_pc(device const OptFnMeta* fn_metas, uint num_fns, uint target_pc) {
    uint lo = 0u;
    uint hi = num_fns;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (fn_metas[mid].old_pc < target_pc) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo < num_fns && fn_metas[lo].old_pc == target_pc) {
        return lo;
    }
    return 0xFFFFFFFFu;
}

// Returns true iff callee `cid` is a small, single-exit, call-free, alloca-free leaf eligible for inlining.
inline bool opt_is_inline_leaf(
    device const ulong*     in_code,
    device const OptFnMeta* fn_metas,
    uint                    cid
) {
    OptFnMeta cm = fn_metas[cid];
    if (cm.old_len == 0u || cm.old_len > OPT_MAX_INLINE_CALLEE) return false;
    if (cm.param_count > 8u || cm.old_max_regs > 48u) return false;
    uint cbase = cm.old_pc;
    for (uint i = 0u; i < cm.old_len; i++) {
        uint op = opt_op(in_code[cbase + i]);
        if (op == OP_CALL || op == OP_EXTERN_CALL || op == OP_ALLOCA || op == OP_RODATA_ADDR) {
            return false;
        }
        if (i + 1u < cm.old_len) {
            if (op == OP_RET || op == OP_RET_VOID) return false;
        } else {
            if (op != OP_RET && op != OP_RET_VOID) return false;
        }
    }
    return true;
}

// Compute strict upper bound of all virtual registers referenced in `in_code[base .. base + len]`.
inline uint opt_scan_max_reg_plus1(device const ulong* code, uint base, uint len, uint param_count) {
    uint m = max(param_count, 1u);
    for (uint pc = 0u; pc < len; pc++) {
        ulong w = code[base + pc];
        uint op = opt_op(w);
        uint a  = opt_a(w);
        uint b  = opt_b(w);
        uint c  = opt_c(w);
        int imm = opt_imm(w);
        switch (op) {
            case OP_NOP: case OP_JMP: case OP_RET_VOID: case OP_TRAP:
                break;
            case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ:
            case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
                if (a + 1u > m) m = a + 1u;
                break;
            case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
            case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
            case OP_FNEG: case OP_FSQRT: case OP_FABS:
            case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
            case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
                if (a + 1u > m) m = a + 1u;
                if (b + 1u > m) m = b + 1u;
                break;
            case OP_BOUNDS_CHK:
                if (a + 1u > m) m = a + 1u;
                if (c == 0u && b + 1u > m) m = b + 1u;
                break;
            case OP_CMP_JZ:
                if (a + 1u > m) m = a + 1u;
                if ((c & CMP_FLAG_IMM8) == 0u && b + 1u > m) m = b + 1u;
                break;
            case OP_STORE_IDX8:
                if (a + 1u > m) m = a + 1u;
                if (b + 1u > m) m = b + 1u;
                if (imm == 0 && c + 1u > m) m = c + 1u;
                break;
            case OP_CALL: case OP_EXTERN_CALL:
                if (a + 1u > m) m = a + 1u;
                if (c > 0u && b + c > m) m = b + c;
                break;
            default:
                if (a + 1u > m) m = a + 1u;
                if (b + 1u > m) m = b + 1u;
                if (c + 1u > m) m = c + 1u;
                break;
        }
    }
    return m;
}

// Offset every virtual register operand in `w` by `+reg_off` (used when splicing a callee inline).
inline ulong opt_offset_insn_regs(ulong w, uint reg_off) {
    uint op = opt_op(w);
    uint a  = opt_a(w);
    uint b  = opt_b(w);
    uint c  = opt_c(w);
    int imm = opt_imm(w);
    switch (op) {
        case OP_NOP: case OP_JMP: case OP_RET_VOID: case OP_TRAP:
            return w;
        case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ:
        case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
            return encode_insn(op, a + reg_off, b, c, imm);
        case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
        case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
        case OP_FNEG: case OP_FSQRT: case OP_FABS:
        case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
        case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
            return encode_insn(op, a + reg_off, b + reg_off, c, imm);
        case OP_BOUNDS_CHK:
            return encode_insn(op, a + reg_off, (c == 0u) ? (b + reg_off) : b, c, imm);
        case OP_CMP_JZ:
            return encode_insn(op, a + reg_off, ((c & CMP_FLAG_IMM8) == 0u) ? (b + reg_off) : b, c, imm);
        case OP_STORE_IDX8:
            return encode_insn(op, a + reg_off, b + reg_off, (imm == 0) ? (c + reg_off) : c, imm);
        default:
            return encode_insn(op, a + reg_off, b + reg_off, c + reg_off, imm);
    }
}

// Shift every virtual register operand `>= thresh` in `w` by `+1` (for inserting `r_acc = param_count` below all CALL arg windows).
inline ulong opt_shift_regs_ge(ulong w, uint thresh) {
    uint op = opt_op(w);
    uint a  = opt_a(w);
    uint b  = opt_b(w);
    uint c  = opt_c(w);
    int imm = opt_imm(w);
    uint sa = (a >= thresh) ? (a + 1u) : a;
    uint sb = (b >= thresh) ? (b + 1u) : b;
    uint sc = (c >= thresh) ? (c + 1u) : c;
    switch (op) {
        case OP_NOP: case OP_JMP: case OP_RET_VOID: case OP_TRAP:
            return w;
        case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ:
        case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
            return encode_insn(op, sa, b, c, imm);
        case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
        case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
        case OP_FNEG: case OP_FSQRT: case OP_FABS:
        case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
        case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
            return encode_insn(op, sa, sb, c, imm);
        case OP_BOUNDS_CHK:
            return encode_insn(op, sa, (c == 0u) ? sb : b, c, imm);
        case OP_CMP_JZ:
            return encode_insn(op, sa, ((c & CMP_FLAG_IMM8) == 0u) ? sb : b, c, imm);
        case OP_STORE_IDX8:
            return encode_insn(op, sa, sb, (imm == 0) ? sc : c, imm);
        case OP_CALL: case OP_EXTERN_CALL:
            return encode_insn(op, sa, (c > 0u) ? sb : b, c, imm);
        default:
            return encode_insn(op, sa, sb, sc, imm);
    }
}

// --- Pass O0A: Measure expanded instruction length & buffer stride (+8 TRE headroom) per function ---
kernel void opt_measure_inline(
    device const ulong*     in_code   [[buffer(0)]],
    device const OptFnMeta* fn_metas  [[buffer(1)]],
    device uint*            exp_lens  [[buffer(2)]],
    device uint*            exp_caps  [[buffer(3)]],
    constant uint&          num_fns   [[buffer(4)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;
    OptFnMeta fn = fn_metas[fid];
    uint n = fn.old_len;
    if (n == 0u || n > OPT_MAX_INLINE_FN_INSNS) {
        exp_lens[fid] = n;
        exp_caps[fid] = n + OPT_TRE_SLACK;
        return;
    }

    uint caller_base_reg = opt_scan_max_reg_plus1(in_code, fn.old_pc, n, max(fn.param_count, fn.old_max_regs));
    uint out_len = 0u;
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = in_code[fn.old_pc + pc];
        uint op = opt_op(w);
        bool did_inline = false;
        if (op == OP_CALL) {
            uint target_pc = as_type<uint>(opt_imm(w));
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, target_pc);
            if (cid != 0xFFFFFFFFu && cid != fid && opt_is_inline_leaf(in_code, fn_metas, cid)) {
                OptFnMeta cm = fn_metas[cid];
                uint argc = opt_c(w);
                uint callee_regs = opt_scan_max_reg_plus1(in_code, cm.old_pc, cm.old_len, max(cm.param_count, cm.old_max_regs));
                uint site_len = argc + cm.old_len; // argc MOVs + (old_len - 1) body + 1 (MOV or NOP)
                uint rem_orig = n - pc - 1u;
                if (argc == cm.param_count &&
                    caller_base_reg + callee_regs <= 240u &&
                    out_len + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS) {
                    out_len += site_len;
                    did_inline = true;
                }
            }
        }
        if (!did_inline) {
            out_len += 1u;
        }
    }
    exp_lens[fid] = out_len;
    exp_caps[fid] = out_len + OPT_TRE_SLACK;
}

// --- Pass O0C: Splice eligible small leaf callees inline in parallel ---
kernel void opt_expand_inline(
    device const ulong*     in_code   [[buffer(0)]],
    device const OptFnMeta* fn_metas  [[buffer(1)]],
    device const uint*      exp_lens  [[buffer(2)]],
    device const uint*      exp_pcs   [[buffer(3)]],
    device ulong*           exp_code  [[buffer(4)]],
    device OptFnMeta*       exp_metas [[buffer(5)]],
    constant uint&          num_fns   [[buffer(6)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;
    OptFnMeta fn = fn_metas[fid];
    uint n = fn.old_len;
    uint out_base = exp_pcs[fid];
    uint out_len_expected = exp_lens[fid];

    if (n == 0u || n > OPT_MAX_INLINE_FN_INSNS) {
        for (uint pc = 0u; pc < n; pc++) {
            ulong w = in_code[fn.old_pc + pc];
            if (opt_op(w) == OP_CALL) {
                uint cid = opt_find_fn_by_pc(fn_metas, num_fns, as_type<uint>(opt_imm(w)));
                if (cid != 0xFFFFFFFFu) {
                    w = (w & 0xFFFFFFFFUL) | (ulong(exp_pcs[cid]) << 32);
                }
            }
            exp_code[out_base + pc] = w;
        }
        OptFnMeta em;
        em.old_pc = out_base;
        em.old_len = n;
        em.param_count = fn.param_count;
        em.old_max_regs = fn.old_max_regs;
        exp_metas[fid] = em;
        return;
    }

    uint caller_base_reg = opt_scan_max_reg_plus1(in_code, fn.old_pc, n, max(fn.param_count, fn.old_max_regs));

    // Pass 1: Build old_pc -> expanded_pc map (identical predicate to `opt_measure_inline`).
    ushort old_to_exp[OPT_MAX_FN_INSNS];
    uint cur = 0u;
    uint out_max_regs = caller_base_reg;
    for (uint pc = 0u; pc < n; pc++) {
        old_to_exp[pc] = ushort(cur);
        ulong w = in_code[fn.old_pc + pc];
        bool did_inline = false;
        if (opt_op(w) == OP_CALL) {
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, as_type<uint>(opt_imm(w)));
            if (cid != 0xFFFFFFFFu && cid != fid && opt_is_inline_leaf(in_code, fn_metas, cid)) {
                OptFnMeta cm = fn_metas[cid];
                uint argc = opt_c(w);
                uint callee_regs = opt_scan_max_reg_plus1(in_code, cm.old_pc, cm.old_len, max(cm.param_count, cm.old_max_regs));
                uint site_len = argc + cm.old_len;
                uint rem_orig = n - pc - 1u;
                if (argc == cm.param_count &&
                    caller_base_reg + callee_regs <= 240u &&
                    cur + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS) {
                    cur += site_len;
                    if (caller_base_reg + callee_regs > out_max_regs) {
                        out_max_regs = caller_base_reg + callee_regs;
                    }
                    did_inline = true;
                }
            }
        }
        if (!did_inline) cur += 1u;
    }

    // Pass 2: Emit expanded instructions with remapped branch offsets & CALL targets.
    cur = 0u;
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = in_code[fn.old_pc + pc];
        uint op = opt_op(w);
        bool did_inline = false;
        if (op == OP_CALL) {
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, as_type<uint>(opt_imm(w)));
            if (cid != 0xFFFFFFFFu && cid != fid && opt_is_inline_leaf(in_code, fn_metas, cid)) {
                OptFnMeta cm = fn_metas[cid];
                uint argc = opt_c(w);
                uint callee_regs = opt_scan_max_reg_plus1(in_code, cm.old_pc, cm.old_len, max(cm.param_count, cm.old_max_regs));
                uint site_len = argc + cm.old_len;
                uint rem_orig = n - pc - 1u;
                if (argc == cm.param_count &&
                    caller_base_reg + callee_regs <= 240u &&
                    cur + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS) {
                    uint call_dst = opt_a(w);
                    uint arg_base = opt_b(w);
                    uint reg_off  = caller_base_reg;
                    for (uint k = 0u; k < argc; k++) {
                        exp_code[out_base + cur++] = encode_insn(OP_MOV, reg_off + k, arg_base + k, 0u, 0);
                    }
                    for (uint ci = 0u; ci + 1u < cm.old_len; ci++) {
                        exp_code[out_base + cur++] = opt_offset_insn_regs(in_code[cm.old_pc + ci], reg_off);
                    }
                    ulong last_w = in_code[cm.old_pc + cm.old_len - 1u];
                    if (opt_op(last_w) == OP_RET) {
                        exp_code[out_base + cur++] = encode_insn(OP_MOV, call_dst, opt_a(last_w) + reg_off, 0u, 0);
                    } else {
                        exp_code[out_base + cur++] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    }
                    did_inline = true;
                }
            }
        }
        if (!did_inline) {
            if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
                int old_t = int(pc) + opt_imm(w);
                uint new_t = out_len_expected;
                if (old_t >= 0 && uint(old_t) < n) {
                    new_t = uint(old_to_exp[uint(old_t)]);
                }
                int new_rel = int(new_t) - int(cur);
                w = encode_insn(op, opt_a(w), opt_b(w), opt_c(w), new_rel);
            } else if (op == OP_CALL) {
                uint cid = opt_find_fn_by_pc(fn_metas, num_fns, as_type<uint>(opt_imm(w)));
                if (cid != 0xFFFFFFFFu) {
                    w = (w & 0xFFFFFFFFUL) | (ulong(exp_pcs[cid]) << 32);
                }
            }
            exp_code[out_base + cur++] = w;
        }
    }

    OptFnMeta em;
    em.old_pc = out_base;
    em.old_len = cur;
    em.param_count = fn.param_count;
    em.old_max_regs = min(out_max_regs, 256u);
    exp_metas[fid] = em;
}

// Does `word` read virtual register `r`?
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
        case OP_SHL_IMM:
        case OP_SHR_IMM:
        case OP_LSHR_IMM:
        case OP_AND_MASK:
        case OP_ROR_IMM:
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
        case OP_STORE_IDX8:
            return (a == r) || (b == r) || (imm == 0 && c == r);
        case OP_CALL:
        case OP_EXTERN_CALL:
            return (c > 0u) && (r >= b) && (r < b + c);
        default:
            return (b == r) || (c == r);
    }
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
        case OP_LOAD_IDX8:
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
        case OP_SHL_IMM:
        case OP_SHR_IMM:
        case OP_LSHR_IMM:
        case OP_AND_MASK:
        case OP_ROR_IMM:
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

// Bounded liveness check (follows 1-level unconditional forward/backward JMP and forward branches).
__attribute__((noinline))
static bool opt_is_dead_from(
    device const ulong* code,
    uint                base,
    uint                n,
    thread const uint*  leader_bits,
    uint                start_pc,
    uint                reg
) {
    uint limit = min(n, start_pc + 128u);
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
            if (t >= 0 && uint(t) < n) {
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
    return cond;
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
    int    ld_off[OPT_LD_SLOTS];
    uchar  ld_reg[OPT_LD_SLOTS];
    uchar  ld_is8[OPT_LD_SLOTS];
    uint   chk_valid;
    uint   chk_next;
    uchar  chk_idx[OPT_CHK_SLOTS];
    uchar  chk_len_reg[OPT_CHK_SLOTS];
    int    chk_len_imm[OPT_CHK_SLOTS];
    uchar  chk_is_const[OPT_CHK_SLOTS];
};

inline void opt_mem_clear_on_target(thread OptMemState& m) {
    m.ld_valid  = 0u;
    m.chk_valid = 0u;
}

inline void opt_mem_clear_on_leader(thread OptMemState& m) {
    m.add_imm_bits[0] = 0u;
    m.add_imm_bits[1] = 0u;
}

inline void opt_mem_clear_all(thread OptMemState& m) {
    m.add_imm_bits[0] = 0u;
    m.add_imm_bits[1] = 0u;
    m.ld_valid  = 0u;
    m.ld_next   = 0u;
    m.chk_valid = 0u;
    m.chk_next  = 0u;
}

inline void opt_mem_invalidate_reg(thread OptMemState& m, uint reg) {
    if (reg < OPT_TRACK_REGS) {
        opt_clr_bit(m.add_imm_bits, reg);
    }
    for (uint s = 0u; s < OPT_LD_SLOTS; s++) {
        if ((m.ld_valid & (1u << s)) != 0u && (uint(m.ld_base[s]) == reg || uint(m.ld_reg[s]) == reg)) {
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

inline uint opt_mem_lookup_load(thread const OptMemState& m, uint base, int off, uchar is8) {
    for (uint s = 0u; s < OPT_LD_SLOTS; s++) {
        if ((m.ld_valid & (1u << s)) != 0u &&
            uint(m.ld_base[s]) == base && m.ld_off[s] == off && m.ld_is8[s] == is8) {
            return uint(m.ld_reg[s]);
        }
    }
    return 0xFFFFFFFFu;
}

inline void opt_mem_record_load(thread OptMemState& m, uint base, int off, uint reg, uchar is8) {
    uint slot = m.ld_next & 7u;
    for (uint s = 0u; s < OPT_LD_SLOTS; s++) {
        if ((m.ld_valid & (1u << s)) == 0u) {
            slot = s;
            break;
        }
    }
    m.ld_base[slot] = uchar(base);
    m.ld_off[slot]  = off;
    m.ld_reg[slot]  = uchar(reg);
    m.ld_is8[slot]  = is8;
    m.ld_valid |= (1u << slot);
    m.ld_next = (slot + 1u) & 7u;
}

inline bool opt_mem_has_chk(thread const OptMemState& m, uint idx, uint len_reg, int len_imm, uchar is_const) {
    for (uint s = 0u; s < OPT_CHK_SLOTS; s++) {
        if ((m.chk_valid & (1u << s)) != 0u && uint(m.chk_idx[s]) == idx) {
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

inline void opt_mem_record_chk(thread OptMemState& m, uint idx, uint len_reg, int len_imm, uchar is_const) {
    if (opt_mem_has_chk(m, idx, len_reg, len_imm, is_const)) return;
    uint slot = m.chk_next & 7u;
    for (uint s = 0u; s < OPT_CHK_SLOTS; s++) {
        if ((m.chk_valid & (1u << s)) == 0u) {
            slot = s;
            break;
        }
    }
    m.chk_idx[slot]      = uchar(idx);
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
            case OP_RET:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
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
            case OP_SHL_IMM:
            case OP_SHR_IMM:
            case OP_LSHR_IMM:
            case OP_AND_MASK:
            case OP_ROR_IMM:
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                break;
            case OP_STORE64:
            case OP_STORE8:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                break;
            case OP_BOUNDS_CHK:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                if (c == 0u && use_cnt[b] < 65000u) use_cnt[b]++;
                break;
            case OP_CMP_JZ:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                if ((c & CMP_FLAG_IMM8) == 0u && use_cnt[b] < 65000u) use_cnt[b]++;
                break;
            case OP_STORE_IDX64:
                if (use_cnt[a] < 65000u) use_cnt[a]++;
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                if (use_cnt[c] < 65000u) use_cnt[c]++;
                break;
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
            default:
                if (use_cnt[b] < 65000u) use_cnt[b]++;
                if (use_cnt[c] < 65000u) use_cnt[c]++;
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

    for (uint i = 0u; i < n; i++) {
        scratch_code[base + i] = in_code[base + i];
    }

    if (n == 0u || n > OPT_MAX_FN_INSNS) {
        new_lens[fid] = n;
        new_max_regs[fid] = fn.old_max_regs;
        return;
    }

    // 1. Mark basic-block leaders & actual branch targets.
    uint leader_bits[64];
    uint target_bits[64];
    for (uint i = 0u; i < 64u; i++) {
        leader_bits[i] = 0u;
        target_bits[i] = 0u;
    }
    opt_set_bit(leader_bits, 0u);
    opt_set_bit(target_bits, 0u);

    for (uint pc = 0u; pc < n; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
            int t = int(pc) + opt_imm(w);
            if (t >= 0 && uint(t) < n) {
                opt_set_bit(leader_bits, uint(t));
                opt_set_bit(target_bits, uint(t));
            }
            if (pc + 1u < n) {
                opt_set_bit(leader_bits, pc + 1u);
            }
        }
    }

    // 1b. Identify whole-function single-def non-negative constant registers (for dominating loop-guard BCE).
    uint single_const_bits[2];
    ulong single_const_val[OPT_TRACK_REGS];
    uchar def_cnt[OPT_TRACK_REGS];
    single_const_bits[0] = 0u;
    single_const_bits[1] = 0u;
    for (uint r = 0u; r < OPT_TRACK_REGS; r++) {
        def_cnt[r] = (r < fn.param_count) ? 2 : 0;
        single_const_val[r] = 0UL;
    }
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_LOAD_HI32) {
            uint a = opt_a(w);
            if (a < OPT_TRACK_REGS) {
                def_cnt[a] = 2;
                opt_clr_bit(single_const_bits, a);
            }
            continue;
        }
        uint dr = opt_insn_def(w);
        if (dr < OPT_TRACK_REGS) {
            if (def_cnt[dr] == 0 && op == OP_LOAD_IMM && opt_imm(w) >= 0) {
                def_cnt[dr] = 1;
                opt_set_bit(single_const_bits, dr);
                single_const_val[dr] = ulong(opt_imm(w));
            } else {
                def_cnt[dr] = 2;
                opt_clr_bit(single_const_bits, dr);
            }
        }
    }

    // 2. Run 3 optimization iterations.
    uint   const_bits[2];
    long   const_val[OPT_TRACK_REGS];
    uint   copy_bits[2];
    uchar  copy_src[OPT_TRACK_REGS];
    uint   ub_bits[2];
    ulong  ub_excl[OPT_TRACK_REGS];
    uchar  zero_hi[OPT_TRACK_REGS];
    uchar  shift_kind[OPT_TRACK_REGS]; // 1=LSHR, 2=SHR(<=32b), 3=SHL, 4=SHL+AND32
    uchar  shift_src[OPT_TRACK_REGS];
    uchar  shift_amt[OPT_TRACK_REGS];
    ushort shift_src_mod[OPT_TRACK_REGS];
    uint   add_bits[2];
    uchar  add_lhs[OPT_TRACK_REGS];
    uchar  add_rhs[OPT_TRACK_REGS];
    ushort add_lhs_mod[OPT_TRACK_REGS];
    ushort add_rhs_mod[OPT_TRACK_REGS];
    ushort last_mod_pc[OPT_TRACK_REGS];
    ushort use_cnt[256];

    OptMemState mem;
    for (uint iter = 0u; iter < 3u; iter++) {
        opt_count_uses(scratch_code, base, n, leader_bits, use_cnt);
        const_bits[0] = 0u; const_bits[1] = 0u;
        copy_bits[0]  = 0u; copy_bits[1]  = 0u;
        ub_bits[0]    = 0u; ub_bits[1]    = 0u;
        add_bits[0]   = 0u; add_bits[1]   = 0u;
        for (uint r = 0u; r < OPT_TRACK_REGS; r++) {
            zero_hi[r] = 0;
            shift_kind[r] = 0;
            last_mod_pc[r] = 0;
        }
        opt_mem_clear_all(mem);

        for (uint pc = 0u; pc < n; pc++) {
            if (opt_is_bit(target_bits, pc)) {
                ub_bits[0] = 0u; ub_bits[1] = 0u;
                opt_mem_clear_on_target(mem);
            }
            if (opt_is_bit(leader_bits, pc)) {
                const_bits[0] = 0u; const_bits[1] = 0u;
                copy_bits[0]  = 0u; copy_bits[1]  = 0u;
                add_bits[0]   = 0u; add_bits[1]   = 0u;
                for (uint r = 0u; r < OPT_TRACK_REGS; r++) {
                    zero_hi[r] = 0;
                    shift_kind[r] = 0;
                    last_mod_pc[r] = 0;
                }
                opt_mem_clear_on_leader(mem);
            }

            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_NOP) continue;

            uint a  = opt_a(w);
            uint b  = opt_b(w);
            uint c  = opt_c(w);
            int imm = opt_imm(w);
            uint mod_stamp = pc + 1u;

            // Step 2a: Copy propagation into non-CALL scalar operands.
            bool changed_ops = false;
            if (op == OP_MOV || op == OP_NEG || op == OP_NOT || op == OP_BIT_NOT || op == OP_BOOL_NORM ||
                op == OP_LOAD64 || op == OP_LOAD8 || op == OP_ADD_IMM ||
                op == OP_FNEG || op == OP_FSQRT || op == OP_FABS ||
                (op >= OP_I64_TO_F64 && op <= OP_F64_TO_U64) ||
                (op >= OP_SHL_IMM && op <= OP_ROR_IMM)) {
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
            } else if (op == OP_STORE_IDX8) {
                uint na = opt_resolve_copy(copy_bits, copy_src, a);
                uint nb = opt_resolve_copy(copy_bits, copy_src, b);
                uint nc = (imm == 0) ? opt_resolve_copy(copy_bits, copy_src, c) : c;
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
            } else if ((op >= OP_ADD && op <= OP_SHR) || (op >= OP_EQ && op <= OP_GE) ||
                       op == OP_LOAD_IDX64 || op == OP_LOAD_IDX8 ||
                       (op >= OP_UDIV && op <= OP_FDIV) || (op >= OP_FEQ && op <= OP_FGE)) {
                uint nb = opt_resolve_copy(copy_bits, copy_src, b);
                uint nc = opt_resolve_copy(copy_bits, copy_src, c);
                if (nb != b || nc != c) { b = nb; c = nc; changed_ops = true; }
            }
            if (changed_ops) {
                w = encode_insn(op, a, b, c, imm);
                scratch_code[base + pc] = w;
            }

            // Step 2b: Constant folding, strength reduction, immediate ops, ROR/IDX8 fusion, BCE, CMP_JZ.
            if (op == OP_LOAD_IMM) {
                long v = long(imm);
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                if (pc + 1u < n && !opt_is_bit(leader_bits, pc + 1u)) {
                    ulong nw = scratch_code[base + pc + 1u];
                    if (opt_op(nw) == OP_LOAD_HI32 && opt_a(nw) == a) {
                        ulong lo32 = ulong(as_type<uint>(imm));
                        ulong hi32 = ulong(as_type<uint>(opt_imm(nw)));
                        v = as_type<long>(lo32 | (hi32 << 32));
                        if (a < OPT_TRACK_REGS) {
                            opt_set_bit(const_bits, a);
                            const_val[a] = v;
                            zero_hi[a] = opt_val_bit_width(v);
                            last_mod_pc[a] = ushort(pc + 2u);
                        }
                        pc++;
                        continue;
                    }
                }
                if (a < OPT_TRACK_REGS) {
                    opt_set_bit(const_bits, a);
                    const_val[a] = v;
                    zero_hi[a] = opt_val_bit_width(v);
                }
                continue;
            }

            if (op == OP_LOAD_HI32) {
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                if (imm == 0 && a < OPT_TRACK_REGS) zero_hi[a] = 32;
                continue;
            }

            if (op == OP_MOV) {
                if (a == b) {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    continue;
                }
                bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                long bv = b_const ? const_val[b] : 0L;
                uchar b_zh = (b < OPT_TRACK_REGS) ? zero_hi[b] : 0;
                uchar b_sk = (b < OPT_TRACK_REGS) ? shift_kind[b] : 0;
                uchar b_ss = (b < OPT_TRACK_REGS) ? shift_src[b] : 0;
                uchar b_sa = (b < OPT_TRACK_REGS) ? shift_amt[b] : 0;
                ushort b_sm = (b < OPT_TRACK_REGS) ? shift_src_mod[b] : 0;
                bool b_ub = (b < OPT_TRACK_REGS) && opt_is_bit(ub_bits, b);
                ulong b_ube = b_ub ? ub_excl[b] : 0UL;
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                if (b_const) {
                    if (opt_fits_i32(bv)) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(bv));
                    }
                    if (a < OPT_TRACK_REGS) {
                        opt_set_bit(const_bits, a);
                        const_val[a] = bv;
                        zero_hi[a] = opt_val_bit_width(bv);
                    }
                } else if (a < OPT_TRACK_REGS) {
                    if (b < OPT_TRACK_REGS) {
                        opt_set_bit(copy_bits, a);
                        copy_src[a] = uchar(b);
                    }
                    zero_hi[a] = b_zh;
                    if (b_sk != 0) {
                        shift_kind[a] = b_sk;
                        shift_src[a] = b_ss;
                        shift_amt[a] = b_sa;
                        shift_src_mod[a] = b_sm;
                    }
                    if (b_ub) {
                        opt_set_bit(ub_bits, a);
                        ub_excl[a] = b_ube;
                    }
                }
                continue;
            }

            if (op == OP_ADD_IMM) {
                bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                long bv = b_const ? const_val[b] : 0L;
                ushort b_mod = (b < OPT_TRACK_REGS) ? last_mod_pc[b] : 0;
                bool b_has_ai = !b_const && (b < OPT_TRACK_REGS) && opt_is_bit(mem.add_imm_bits, b) &&
                                (uint(mem.add_imm_src[b]) < OPT_TRACK_REGS) &&
                                (last_mod_pc[uint(mem.add_imm_src[b])] == mem.add_imm_src_mod[b]);
                uint ai_src = b_has_ai ? uint(mem.add_imm_src[b]) : b;
                long ai_off = b_has_ai ? (long(mem.add_imm_off[b]) + long(imm)) : long(imm);
                ushort ai_mod = b_has_ai ? mem.add_imm_src_mod[b] : b_mod;
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                if (b_const) {
                    long rv = as_type<long>(as_type<ulong>(bv) + as_type<ulong>(long(imm)));
                    if (opt_fits_i32(rv)) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
                        if (a < OPT_TRACK_REGS) {
                            opt_set_bit(const_bits, a);
                            const_val[a] = rv;
                            zero_hi[a] = opt_val_bit_width(rv);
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
                } else if (a < OPT_TRACK_REGS && ai_src < OPT_TRACK_REGS && a != ai_src && opt_fits_i32(ai_off)) {
                    opt_set_bit(mem.add_imm_bits, a);
                    mem.add_imm_src[a] = uchar(ai_src);
                    mem.add_imm_off[a] = int(ai_off);
                    mem.add_imm_src_mod[a] = ai_mod;
                }
                continue;
            }

            if (op == OP_SHL_IMM || op == OP_SHR_IMM || op == OP_LSHR_IMM || op == OP_AND_MASK || op == OP_ROR_IMM) {
                bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                long bv = b_const ? const_val[b] : 0L;
                uchar b_zh = (b < OPT_TRACK_REGS) ? zero_hi[b] : 0;
                uchar b_sk = (b < OPT_TRACK_REGS) ? shift_kind[b] : 0;
                uchar b_ss = (b < OPT_TRACK_REGS) ? shift_src[b] : 0;
                uchar b_sa = (b < OPT_TRACK_REGS) ? shift_amt[b] : 0;
                ushort b_sm = (b < OPT_TRACK_REGS) ? shift_src_mod[b] : 0;
                ushort b_mod = (b < OPT_TRACK_REGS) ? last_mod_pc[b] : 0;
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);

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
                            opt_set_bit(const_bits, a);
                            const_val[a] = rv;
                            zero_hi[a] = opt_val_bit_width(rv);
                        }
                        continue;
                    }
                }

                if (op == OP_AND_MASK) {
                    uint k = (uimm < 1u) ? 1u : ((uimm > 63u) ? 63u : uimm);
                    if (b_zh != 0 && uint(b_zh) <= k) {
                        if (a == b) {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        } else {
                            scratch_code[base + pc] = encode_insn(OP_MOV, a, b, 0u, 0);
                            if (a < OPT_TRACK_REGS && b < OPT_TRACK_REGS) {
                                opt_set_bit(copy_bits, a);
                                copy_src[a] = uchar(b);
                            }
                        }
                        if (a < OPT_TRACK_REGS) {
                            zero_hi[a] = b_zh;
                            if (b_sk != 0) {
                                shift_kind[a] = b_sk;
                                shift_src[a] = b_ss;
                                shift_amt[a] = b_sa;
                                shift_src_mod[a] = b_sm;
                            }
                        }
                    } else if (a < OPT_TRACK_REGS) {
                        zero_hi[a] = uchar(k);
                        if (k == 32u && b_sk == 3 && uint(b_ss) != a) {
                            shift_kind[a] = 4;
                            shift_src[a] = b_ss;
                            shift_amt[a] = b_sa;
                            shift_src_mod[a] = b_sm;
                        } else if (k == 32u && b < OPT_TRACK_REGS && a != b) {
                            shift_kind[a] = 5;
                            shift_src[a] = uchar(b);
                            shift_amt[a] = 0;
                            shift_src_mod[a] = b_mod;
                        }
                    }
                } else if (op == OP_SHL_IMM) {
                    uint s = uimm & 63u;
                    if (a < OPT_TRACK_REGS && s > 0u && b < OPT_TRACK_REGS && a != b) {
                        shift_kind[a] = 3;
                        shift_src[a] = uchar(b);
                        shift_amt[a] = uchar(s);
                        shift_src_mod[a] = b_mod;
                    }
                } else if (op == OP_LSHR_IMM) {
                    uint s = uimm & 63u;
                    if (a < OPT_TRACK_REGS) {
                        if (b_zh != 0) {
                            zero_hi[a] = (uint(b_zh) > s) ? uchar(uint(b_zh) - s) : 1;
                        } else if (s > 0u) {
                            zero_hi[a] = uchar(64u - s);
                        }
                        if (s > 0u && b < OPT_TRACK_REGS && a != b) {
                            shift_kind[a] = 1;
                            shift_src[a] = uchar(b);
                            shift_amt[a] = uchar(s);
                            shift_src_mod[a] = b_mod;
                        }
                    }
                } else if (op == OP_SHR_IMM) {
                    uint s = uimm & 63u;
                    if (a < OPT_TRACK_REGS && b_zh != 0 && b_zh < 64) {
                        zero_hi[a] = (uint(b_zh) > s) ? uchar(uint(b_zh) - s) : 1;
                        if (s > 0u && b_zh <= 32 && b < OPT_TRACK_REGS && a != b) {
                            shift_kind[a] = 2;
                            shift_src[a] = uchar(b);
                            shift_amt[a] = uchar(s);
                            shift_src_mod[a] = b_mod;
                        }
                    }
                } else if (op == OP_ROR_IMM) {
                    if (c != 0u) {
                        if (b_sk == 5 && uint(b_ss) < OPT_TRACK_REGS && last_mod_pc[b_ss] == b_sm) {
                            scratch_code[base + pc] = encode_insn(OP_ROR_IMM, a, uint(b_ss), c, imm);
                        }
                        if (a < OPT_TRACK_REGS) {
                            zero_hi[a] = 32;
                        }
                    }
                }
                continue;
            }

            if (op == OP_NEG || op == OP_NOT || op == OP_BIT_NOT || op == OP_BOOL_NORM) {
                bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                long bv = b_const ? const_val[b] : 0L;
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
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
                            zero_hi[a] = opt_val_bit_width(rv);
                        }
                    }
                } else if ((op == OP_NOT || op == OP_BOOL_NORM) && a < OPT_TRACK_REGS) {
                    zero_hi[a] = 1;
                }
                continue;
            }

            if ((op >= OP_ADD && op <= OP_SHR) || (op >= OP_UDIV && op <= OP_LSHR)) {
                bool bc = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                bool cc = (c < OPT_TRACK_REGS) && opt_is_bit(const_bits, c);
                long bv = bc ? const_val[b] : 0L;
                long cv = cc ? const_val[c] : 0L;
                uchar b_zh = (b < OPT_TRACK_REGS) ? zero_hi[b] : 0;
                uchar c_zh = (c < OPT_TRACK_REGS) ? zero_hi[c] : 0;
                uchar b_sk = (b < OPT_TRACK_REGS) ? shift_kind[b] : 0;
                uchar c_sk = (c < OPT_TRACK_REGS) ? shift_kind[c] : 0;
                uchar b_ss = (b < OPT_TRACK_REGS) ? shift_src[b] : 0;
                uchar c_ss = (c < OPT_TRACK_REGS) ? shift_src[c] : 0;
                uchar b_sa = (b < OPT_TRACK_REGS) ? shift_amt[b] : 0;
                uchar c_sa = (c < OPT_TRACK_REGS) ? shift_amt[c] : 0;
                ushort b_sm = (b < OPT_TRACK_REGS) ? shift_src_mod[b] : 0;
                ushort c_sm = (c < OPT_TRACK_REGS) ? shift_src_mod[c] : 0;
                ushort b_mod = (b < OPT_TRACK_REGS) ? last_mod_pc[b] : 0;
                ushort c_mod = (c < OPT_TRACK_REGS) ? last_mod_pc[c] : 0;

                // Check 32/64-bit ROR fusion on OP_BIT_OR BEFORE invalidating `a`!
                bool fused_ror = false;
                uint ror_src = 0u;
                uint ror_amt = 0u;
                uint ror_is32 = 0u;
                if (op == OP_BIT_OR && b_sk != 0 && c_sk != 0) {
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
                        last_mod_pc[r_s] == r_m && last_mod_pc[r_s] == l_m) {
                        if (rk == 1 && lk == 3 && uint(r_a) + uint(l_a) == 64u) {
                            fused_ror = true;
                            ror_src = uint(r_s);
                            ror_amt = uint(r_a);
                            ror_is32 = 0u;
                        } else if ((rk == 1 || rk == 2) && lk == 4 && uint(r_a) + uint(l_a) == 32u &&
                                   zero_hi[r_s] != 0 && zero_hi[r_s] <= 32) {
                            fused_ror = true;
                            ror_src = uint(r_s);
                            if (shift_kind[r_s] == 5 && uint(shift_src[r_s]) < OPT_TRACK_REGS &&
                                last_mod_pc[shift_src[r_s]] == shift_src_mod[r_s]) {
                                ror_src = uint(shift_src[r_s]);
                            }
                            ror_amt = uint(r_a);
                            ror_is32 = 1u;
                        }
                    }
                }

                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);

                if (fused_ror) {
                    scratch_code[base + pc] = encode_insn(OP_ROR_IMM, a, ror_src, ror_is32, int(ror_amt));
                    if (ror_is32 != 0u && a < OPT_TRACK_REGS) zero_hi[a] = 32;
                    continue;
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
                    else if (op == OP_SHL)     rv = as_type<long>(bu << (uint(cu) & 63u));
                    else if (op == OP_LSHR)    rv = as_type<long>(bu >> (uint(cu) & 63u));
                    else                       rv = bv >> (uint(cu) & 63u);

                    if (ok && opt_fits_i32(rv)) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, int(rv));
                        if (a < OPT_TRACK_REGS) {
                            opt_set_bit(const_bits, a);
                            const_val[a] = rv;
                            zero_hi[a] = opt_val_bit_width(rv);
                        }
                        continue;
                    }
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
                    } else if (a < OPT_TRACK_REGS && b < OPT_TRACK_REGS && c < OPT_TRACK_REGS && a != b && a != c) {
                        opt_set_bit(add_bits, a);
                        add_lhs[a] = uchar(b);
                        add_rhs[a] = uchar(c);
                        add_lhs_mod[a] = b_mod;
                        add_rhs_mod[a] = c_mod;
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
                        if (a < OPT_TRACK_REGS) { opt_set_bit(const_bits, a); const_val[a] = 0L; zero_hi[a] = 1; }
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
                    }
                } else if (op == OP_DIV || op == OP_UDIV) {
                    if (cc && cv == 1L) {
                        scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                    } else if (op == OP_UDIV && cc && opt_pow2_shift(as_type<ulong>(cv)) != 0u) {
                        uint k = opt_pow2_shift(as_type<ulong>(cv));
                        scratch_code[base + pc] = encode_insn(OP_LSHR_IMM, a, b, 0u, int(k));
                        if (a < OPT_TRACK_REGS) zero_hi[a] = uchar(64u - k);
                    }
                } else if (op == OP_UMOD) {
                    if (cc && opt_pow2_shift(as_type<ulong>(cv)) != 0u) {
                        uint k = opt_pow2_shift(as_type<ulong>(cv));
                        scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, b, 0u, int(k));
                        if (a < OPT_TRACK_REGS) zero_hi[a] = uchar(k);
                    }
                } else if (op == OP_BIT_AND) {
                    if ((cc && cv == 0L) || (bc && bv == 0L)) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IMM, a, 0u, 0u, 0);
                        if (a < OPT_TRACK_REGS) { opt_set_bit(const_bits, a); const_val[a] = 0L; zero_hi[a] = 1; }
                    } else if (cc && cv == -1L) {
                        scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                    } else if (bc && bv == -1L) {
                        scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
                    } else if (cc && opt_low_mask_bits(as_type<ulong>(cv)) != 0u) {
                        uint k = opt_low_mask_bits(as_type<ulong>(cv));
                        if (b_zh != 0 && uint(b_zh) <= k) {
                            scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                            if (a < OPT_TRACK_REGS) {
                                zero_hi[a] = b_zh;
                                if (a != b && b < OPT_TRACK_REGS) { opt_set_bit(copy_bits, a); copy_src[a] = uchar(b); }
                            }
                        } else {
                            scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, b, 0u, int(k));
                            if (a < OPT_TRACK_REGS) {
                                zero_hi[a] = uchar(k);
                                if (k == 32u && b_sk == 3 && uint(b_ss) != a) {
                                    shift_kind[a] = 4; shift_src[a] = b_ss; shift_amt[a] = b_sa; shift_src_mod[a] = b_sm;
                                } else if (k == 32u && b < OPT_TRACK_REGS && a != b) {
                                    shift_kind[a] = 5; shift_src[a] = uchar(b); shift_amt[a] = 0; shift_src_mod[a] = b_mod;
                                }
                            }
                        }
                    } else if (bc && opt_low_mask_bits(as_type<ulong>(bv)) != 0u) {
                        uint k = opt_low_mask_bits(as_type<ulong>(bv));
                        if (c_zh != 0 && uint(c_zh) <= k) {
                            scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
                            if (a < OPT_TRACK_REGS) {
                                zero_hi[a] = c_zh;
                                if (a != c && c < OPT_TRACK_REGS) { opt_set_bit(copy_bits, a); copy_src[a] = uchar(c); }
                            }
                        } else {
                            scratch_code[base + pc] = encode_insn(OP_AND_MASK, a, c, 0u, int(k));
                            if (a < OPT_TRACK_REGS) {
                                zero_hi[a] = uchar(k);
                                if (k == 32u && c_sk == 3 && uint(c_ss) != a) {
                                    shift_kind[a] = 4; shift_src[a] = c_ss; shift_amt[a] = c_sa; shift_src_mod[a] = c_sm;
                                } else if (k == 32u && c < OPT_TRACK_REGS && a != c) {
                                    shift_kind[a] = 5; shift_src[a] = uchar(c); shift_amt[a] = 0; shift_src_mod[a] = c_mod;
                                }
                            }
                        }
                    } else if (a < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0) {
                        zero_hi[a] = min(b_zh, c_zh);
                    }
                } else if (op == OP_BIT_OR || op == OP_BIT_XOR) {
                    if (cc && cv == 0L) {
                        scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                        if (a < OPT_TRACK_REGS) zero_hi[a] = b_zh;
                    } else if (bc && bv == 0L) {
                        scratch_code[base + pc] = (a == c) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, c, 0u, 0);
                        if (a < OPT_TRACK_REGS) zero_hi[a] = c_zh;
                    } else if (a < OPT_TRACK_REGS && b_zh != 0 && c_zh != 0) {
                        zero_hi[a] = max(b_zh, c_zh);
                    }
                } else if (op == OP_SHL || op == OP_SHR || op == OP_LSHR) {
                    if (cc) {
                        uint s = uint(as_type<ulong>(cv)) & 63u;
                        if (s == 0u) {
                            scratch_code[base + pc] = (a == b) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, a, b, 0u, 0);
                            if (a < OPT_TRACK_REGS) zero_hi[a] = b_zh;
                        } else {
                            uint iop = (op == OP_SHL) ? OP_SHL_IMM : ((op == OP_SHR) ? OP_SHR_IMM : OP_LSHR_IMM);
                            scratch_code[base + pc] = encode_insn(iop, a, b, 0u, int(s));
                            if (a < OPT_TRACK_REGS) {
                                if (iop == OP_SHL_IMM && b < OPT_TRACK_REGS && a != b) {
                                    shift_kind[a] = 3; shift_src[a] = uchar(b); shift_amt[a] = uchar(s); shift_src_mod[a] = b_mod;
                                } else if (iop == OP_LSHR_IMM) {
                                    zero_hi[a] = (b_zh != 0) ? ((uint(b_zh) > s) ? uchar(uint(b_zh) - s) : 1) : uchar(64u - s);
                                    if (b < OPT_TRACK_REGS && a != b) {
                                        shift_kind[a] = 1; shift_src[a] = uchar(b); shift_amt[a] = uchar(s); shift_src_mod[a] = b_mod;
                                    }
                                } else if (iop == OP_SHR_IMM && b_zh != 0 && b_zh < 64) {
                                    zero_hi[a] = (uint(b_zh) > s) ? uchar(uint(b_zh) - s) : 1;
                                    if (b_zh <= 32 && b < OPT_TRACK_REGS && a != b) {
                                        shift_kind[a] = 2; shift_src[a] = uchar(b); shift_amt[a] = uchar(s); shift_src_mod[a] = b_mod;
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }

            if (op == OP_LOAD64) {
                if (b < OPT_TRACK_REGS && opt_is_bit(mem.add_imm_bits, b) &&
                    uint(mem.add_imm_src[b]) < OPT_TRACK_REGS &&
                    last_mod_pc[uint(mem.add_imm_src[b])] == mem.add_imm_src_mod[b]) {
                    long new_off = long(imm) + long(mem.add_imm_off[b]);
                    if (new_off >= 0L && new_off < 32768L && (new_off & 7L) == 0L) {
                        b = uint(mem.add_imm_src[b]);
                        imm = int(new_off);
                        scratch_code[base + pc] = encode_insn(OP_LOAD64, a, b, 0u, imm);
                    }
                }
                uint prev_r = opt_mem_lookup_load(mem, b, imm, 0);
                if (prev_r != 0xFFFFFFFFu) {
                    if (prev_r == a) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    } else {
                        bool p_const = (prev_r < OPT_TRACK_REGS) && opt_is_bit(const_bits, prev_r);
                        long pv = p_const ? const_val[prev_r] : 0L;
                        uchar p_zh = (prev_r < OPT_TRACK_REGS) ? zero_hi[prev_r] : 0;
                        scratch_code[base + pc] = encode_insn(OP_MOV, a, prev_r, 0u, 0);
                        opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                        if (a < OPT_TRACK_REGS) {
                            if (p_const) {
                                opt_set_bit(const_bits, a);
                                const_val[a] = pv;
                                zero_hi[a] = opt_val_bit_width(pv);
                            } else if (prev_r < OPT_TRACK_REGS) {
                                opt_set_bit(copy_bits, a);
                                copy_src[a] = uchar(prev_r);
                                zero_hi[a] = p_zh;
                            }
                        }
                    }
                    continue;
                }
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                if (a != b) {
                    opt_mem_record_load(mem, b, imm, a, 0);
                }
                continue;
            }

            if (op == OP_STORE64) {
                if (a < OPT_TRACK_REGS && opt_is_bit(mem.add_imm_bits, a) &&
                    uint(mem.add_imm_src[a]) < OPT_TRACK_REGS &&
                    last_mod_pc[uint(mem.add_imm_src[a])] == mem.add_imm_src_mod[a]) {
                    long new_off = long(imm) + long(mem.add_imm_off[a]);
                    if (new_off >= 0L && new_off < 32768L && (new_off & 7L) == 0L) {
                        a = uint(mem.add_imm_src[a]);
                        imm = int(new_off);
                        scratch_code[base + pc] = encode_insn(OP_STORE64, a, b, 0u, imm);
                    }
                }
                mem.ld_valid = 0u;
                opt_mem_record_load(mem, a, imm, b, 0);
                continue;
            }

            if (op == OP_LOAD8) {
                bool fused_idx8 = false;
                if (imm == 0 && b < OPT_TRACK_REGS && opt_is_bit(add_bits, b)) {
                    uint lhs = uint(add_lhs[b]);
                    uint rhs = uint(add_rhs[b]);
                    if (lhs < OPT_TRACK_REGS && rhs < OPT_TRACK_REGS &&
                        last_mod_pc[lhs] == add_lhs_mod[b] && last_mod_pc[rhs] == add_rhs_mod[b]) {
                        scratch_code[base + pc] = encode_insn(OP_LOAD_IDX8, a, lhs, rhs, 0);
                        fused_idx8 = true;
                    }
                }
                if (!fused_idx8) {
                    if (b < OPT_TRACK_REGS && opt_is_bit(mem.add_imm_bits, b) &&
                        uint(mem.add_imm_src[b]) < OPT_TRACK_REGS &&
                        last_mod_pc[uint(mem.add_imm_src[b])] == mem.add_imm_src_mod[b]) {
                        long new_off = long(imm) + long(mem.add_imm_off[b]);
                        if (new_off >= 0L && new_off < 4096L) {
                            b = uint(mem.add_imm_src[b]);
                            imm = int(new_off);
                            scratch_code[base + pc] = encode_insn(OP_LOAD8, a, b, 0u, imm);
                        }
                    }
                    uint prev_r = opt_mem_lookup_load(mem, b, imm, 1);
                    if (prev_r != 0xFFFFFFFFu) {
                        if (prev_r == a) {
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        } else {
                            bool p_const = (prev_r < OPT_TRACK_REGS) && opt_is_bit(const_bits, prev_r);
                            long pv = p_const ? (const_val[prev_r] & 255L) : 0L;
                            scratch_code[base + pc] = encode_insn(OP_MOV, a, prev_r, 0u, 0);
                            opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                            if (a < OPT_TRACK_REGS) {
                                if (p_const) {
                                    opt_set_bit(const_bits, a);
                                    const_val[a] = pv;
                                    zero_hi[a] = opt_val_bit_width(pv);
                                } else {
                                    if (prev_r < OPT_TRACK_REGS) {
                                        opt_set_bit(copy_bits, a);
                                        copy_src[a] = uchar(prev_r);
                                    }
                                    zero_hi[a] = 8;
                                }
                            }
                        }
                        continue;
                    }
                }
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                if (a < OPT_TRACK_REGS) zero_hi[a] = 8;
                if (!fused_idx8 && a != b) {
                    opt_mem_record_load(mem, b, imm, a, 1);
                }
                continue;
            }

            if (op == OP_STORE8) {
                bool fused_idx8 = false;
                if (imm == 0 && a < OPT_TRACK_REGS && opt_is_bit(add_bits, a)) {
                    uint lhs = uint(add_lhs[a]);
                    uint rhs = uint(add_rhs[a]);
                    if (lhs < OPT_TRACK_REGS && rhs < OPT_TRACK_REGS &&
                        last_mod_pc[lhs] == add_lhs_mod[a] && last_mod_pc[rhs] == add_rhs_mod[a]) {
                        bool b_zero = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b) && const_val[b] == 0L;
                        scratch_code[base + pc] = encode_insn(OP_STORE_IDX8, lhs, rhs, b_zero ? 0u : b, b_zero ? 1 : 0);
                        fused_idx8 = true;
                    }
                }
                if (!fused_idx8 && a < OPT_TRACK_REGS && opt_is_bit(mem.add_imm_bits, a) &&
                    uint(mem.add_imm_src[a]) < OPT_TRACK_REGS &&
                    last_mod_pc[uint(mem.add_imm_src[a])] == mem.add_imm_src_mod[a]) {
                    long new_off = long(imm) + long(mem.add_imm_off[a]);
                    if (new_off >= 0L && new_off < 4096L) {
                        a = uint(mem.add_imm_src[a]);
                        imm = int(new_off);
                        scratch_code[base + pc] = encode_insn(OP_STORE8, a, b, 0u, imm);
                    }
                }
                mem.ld_valid = 0u;
                if (!fused_idx8 && b < OPT_TRACK_REGS && zero_hi[b] > 0 && zero_hi[b] <= 8) {
                    opt_mem_record_load(mem, a, imm, b, 1);
                }
                continue;
            }

            if (op == OP_STORE_IDX64 || op == OP_STORE_IDX8) {
                mem.ld_valid = 0u;
                continue;
            }

            if (op == OP_LOAD_IDX8) {
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                if (a < OPT_TRACK_REGS) zero_hi[a] = 8;
                continue;
            }

            if (op == OP_CMP_JZ) {
                // Record dominating unsigned upper bound on fallthrough path (`pc + 1` if not a jump target).
                if ((c & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0u && (c & CMP_FLAG_UNSIGNED) != 0u) {
                    uint cc_k = c & 7u;
                    if (cc_k == CMP_COND_LT && (c & CMP_FLAG_IMM8) == 0u) {
                        opt_mem_record_chk(mem, a, b, 0, 0);
                    }
                    if (a < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE)) {
                        bool has_k = false;
                        ulong kval = 0UL;
                        if ((c & CMP_FLAG_IMM8) != 0u) {
                            has_k = true;
                            kval = ulong(b);
                        } else if (b < OPT_TRACK_REGS && opt_is_bit(const_bits, b) && const_val[b] >= 0L) {
                            has_k = true;
                            kval = as_type<ulong>(const_val[b]);
                        } else if (b < OPT_TRACK_REGS && opt_is_bit(single_const_bits, b)) {
                            has_k = true;
                            kval = single_const_val[b];
                        }
                        if (has_k && kval < 0x7FFFFFFFUL) {
                            ulong excl = (cc_k == CMP_COND_LT) ? kval : (kval + 1UL);
                            if (!opt_is_bit(ub_bits, a) || excl < ub_excl[a]) {
                                opt_set_bit(ub_bits, a);
                                ub_excl[a] = excl;
                            }
                        }
                    }
                }
                continue;
            }

            if ((op >= OP_EQ && op <= OP_GE) || (op >= OP_ULT && op <= OP_UGE)) {
                bool bc = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                bool cc = (c < OPT_TRACK_REGS) && opt_is_bit(const_bits, c);
                long bv = bc ? const_val[b] : 0L;
                long cv = cc ? const_val[c] : 0L;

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
                            uint f_a = b;
                            uint f_b = c;
                            uint f_c = cond;
                            if (cc && cv >= 0L && cv <= 255L) {
                                f_a = b; f_b = uint(cv); f_c = cond | CMP_FLAG_IMM8;
                            } else if (bc && bv >= 0L && bv <= 255L) {
                                f_a = c; f_b = uint(bv); f_c = opt_swap_cmp_cond(cond) | CMP_FLAG_IMM8;
                            }
                            scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, f_a, f_b, f_c, jrel);
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                            opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                            // Also propagate dominating unsigned bound from this newly fused CMP_JZ!
                            if ((f_c & CMP_FLAG_UNSIGNED) != 0u) {
                                uint cc_k = f_c & 7u;
                                if (cc_k == CMP_COND_LT && (f_c & CMP_FLAG_IMM8) == 0u) {
                                    opt_mem_record_chk(mem, f_a, f_b, 0, 0);
                                }
                                if (f_a < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE)) {
                                    bool has_k = false;
                                    ulong kval = 0UL;
                                    if ((f_c & CMP_FLAG_IMM8) != 0u) {
                                        has_k = true; kval = ulong(f_b);
                                    } else if (f_b < OPT_TRACK_REGS && opt_is_bit(const_bits, f_b) && const_val[f_b] >= 0L) {
                                        has_k = true; kval = as_type<ulong>(const_val[f_b]);
                                    } else if (f_b < OPT_TRACK_REGS && opt_is_bit(single_const_bits, f_b)) {
                                        has_k = true; kval = single_const_val[f_b];
                                    }
                                    if (has_k && kval < 0x7FFFFFFFUL) {
                                        ulong excl = (cc_k == CMP_COND_LT) ? kval : (kval + 1UL);
                                        if (!opt_is_bit(ub_bits, f_a) || excl < ub_excl[f_a]) {
                                            opt_set_bit(ub_bits, f_a);
                                            ub_excl[f_a] = excl;
                                        }
                                    }
                                }
                            }
                            pc = next_pc;
                            continue;
                        }
                    }
                }

                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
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
                        zero_hi[a] = 1;
                    }
                } else if (a < OPT_TRACK_REGS) {
                    zero_hi[a] = 1;
                }
                continue;
            }

            if (op >= OP_FEQ && op <= OP_FGE) {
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
                            uint fcond = opt_fcmp_op_to_cond(op) | CMP_FLAG_FLOAT | ((nop == OP_JNZ) ? CMP_FLAG_JNZ : 0u);
                            scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, b, c, fcond, jrel);
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                            opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                            pc = next_pc;
                            continue;
                        }
                    }
                }
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                if (a < OPT_TRACK_REGS) zero_hi[a] = 1;
                continue;
            }

            if (op == OP_BOUNDS_CHK) {
                bool ac = (a < OPT_TRACK_REGS) && opt_is_bit(const_bits, a);
                long av = ac ? const_val[a] : 0L;
                bool lc = (c != 0u) || ((b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b));
                long lv = (c != 0u) ? long(imm) : (lc ? const_val[b] : 0L);
                bool eff_const = (c != 0u) || (lc && lv >= 0L && lv <= 2147483647L);
                int eff_imm = (c != 0u) ? imm : int(lv);
                if (ac && lc && av >= 0L && lv > av) {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else if (lc && lv > 0L && a < OPT_TRACK_REGS && opt_is_bit(ub_bits, a) && ub_excl[a] <= as_type<ulong>(lv)) {
                    // Dominating unsigned loop guard proves `(u64)r[a] < (u64)len`!
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else if (opt_mem_has_chk(mem, a, b, eff_imm, eff_const ? 1 : 0)) {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else {
                    if (c == 0u && lc && lv >= 0L && lv <= 2147483647L) {
                        scratch_code[base + pc] = encode_insn(OP_BOUNDS_CHK, a, 0u, 1u, int(lv));
                    }
                    if (!eff_const || eff_imm >= 0) {
                        opt_mem_record_chk(mem, a, b, eff_imm, eff_const ? 1 : 0);
                    }
                }
                continue;
            }

            if (op == OP_CALL || op == OP_EXTERN_CALL) {
                const_bits[0] = 0u; const_bits[1] = 0u;
                copy_bits[0]  = 0u; copy_bits[1]  = 0u;
                ub_bits[0]    = 0u; ub_bits[1]    = 0u;
                add_bits[0]   = 0u; add_bits[1]   = 0u;
                for (uint r = 0u; r < OPT_TRACK_REGS; r++) {
                    zero_hi[r] = 0;
                    shift_kind[r] = 0;
                    last_mod_pc[r] = 0;
                }
                opt_mem_clear_all(mem);
                continue;
            }

            if (op == OP_JMP || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) {
                ub_bits[0] = 0u; ub_bits[1] = 0u;
                opt_mem_clear_on_target(mem);
                continue;
            }

            uint def_r = opt_insn_def(w);
            if (def_r != 0xFFFFFFFFu) {
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, def_r, mod_stamp);
            }
        }

        // Step 2c: Single-use temp-MOV destination folding & dead pure-op elimination.
        opt_count_uses(scratch_code, base, n, leader_bits, use_cnt);
        for (uint pc = 0u; pc < n; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_NOP) continue;

            uint def_r = opt_insn_def(w);
            if (def_r != 0xFFFFFFFFu) {
                uint next_pc = pc + 1u;
                while (next_pc < n && opt_op(scratch_code[base + next_pc]) == OP_NOP && !opt_is_bit(leader_bits, next_pc)) {
                    next_pc++;
                }
                if (next_pc < n && !opt_is_bit(leader_bits, next_pc)) {
                    ulong nw = scratch_code[base + next_pc];
                    uint nop = opt_op(nw);
                    if (nop == OP_MOV && opt_b(nw) == def_r && opt_a(nw) != def_r) {
                        bool dead_t = (use_cnt[def_r] == 1u)
                            || opt_is_dead_from(scratch_code, base, n, leader_bits, next_pc + 1u, def_r);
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
        scratch_code[base] = encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0);
        new_lens[fid] = 1u;
        new_max_regs[fid] = max(fn.param_count, 1u);
        return;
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

        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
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

    // 3b. Tail-Recursion Elimination (only when no OP_ALLOCA so looping cannot grow the stack!).
    uint scratch_cap = n + OPT_TRE_SLACK;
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
                    if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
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
                        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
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
            bool assoc_ok = (aop == OP_ADD || aop == OP_MUL || aop == OP_BIT_OR || aop == OP_BIT_XOR);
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
                    if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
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
            if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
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
                    if (qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_RET || qop == OP_RET_VOID) break;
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
                            if (qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_RET || qop == OP_RET_VOID) break;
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
            if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
                int old_t = int(pc) + opt_imm(w);
                uint new_t = (old_t >= 0 && uint(old_t) < live) ? uint(old_to_new[uint(old_t)]) : live2;
                w = encode_insn(op, opt_a(w), opt_b(w), opt_c(w), int(new_t) - int(out2));
            }
            scratch_code[base + out2++] = w;
        }
        live = live2;
        max_reg_plus1 = opt_scan_max_reg_plus1(scratch_code, base, live, fn.param_count);
    }

    // 4. Pinned-aware dense register compaction.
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
        int imm = opt_imm(w);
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
            case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); break;
            case OP_BOUNDS_CHK:
                opt_set_bit(used_bits, a);
                if (c == 0u) opt_set_bit(used_bits, b);
                break;
            case OP_CMP_JZ:
                opt_set_bit(used_bits, a);
                if ((c & CMP_FLAG_IMM8) == 0u) opt_set_bit(used_bits, b);
                break;
            case OP_STORE_IDX8:
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b);
                if (imm == 0) opt_set_bit(used_bits, c);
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
                case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
                    a = uint(remap[a]); b = uint(remap[b]); break;
                case OP_BOUNDS_CHK:
                    a = uint(remap[a]);
                    if (c == 0u) b = uint(remap[b]);
                    break;
                case OP_CMP_JZ:
                    a = uint(remap[a]);
                    if ((c & CMP_FLAG_IMM8) == 0u) b = uint(remap[b]);
                    break;
                case OP_STORE_IDX8:
                    a = uint(remap[a]); b = uint(remap[b]);
                    if (imm == 0) c = uint(remap[c]);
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
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, old_target);
            if (cid != 0xFFFFFFFFu) {
                uint new_target = new_pcs[cid];
                w = (w & 0xFFFFFFFFUL) | (ulong(new_target) << 32);
            }
        }
        out_code[dst_base + i] = w;
    }
}
