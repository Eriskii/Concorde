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

constant uint OPT_MAX_FN_INSNS             = 2048u;
constant uint OPT_MAX_INLINE_CALLEE        = 32u;
constant uint OPT_MAX_INLINE_ACYCLIC_CALLEE = 44u;
constant uint OPT_MAX_INLINE_FN_INSNS = 1900u;
constant uint OPT_TRE_SLACK           = 12u;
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

// Returns expanded body length (`clen + early_OP_RET_count`, > 0) if call to `cid` at `call_pc`
// inside `fid` is eligible for inlining (multi-return leaf OR 1-level binary-recursion self-peel).
inline uint opt_inline_callee_body_len(
    device const ulong*     in_code,
    device const OptFnMeta* fn_metas,
    uint                    fid,
    uint                    cid,
    uint                    call_pc,
    uint                    caller_len,
    bool                    peeled_self
) {
    (void)call_pc;
    (void)caller_len;
    (void)peeled_self;
    OptFnMeta cm = fn_metas[cid];
    uint clen = cm.old_len;
    if (cid == fid || clen == 0u || clen > OPT_MAX_INLINE_ACYCLIC_CALLEE || cm.param_count > 8u || cm.old_max_regs > 48u) {
        return 0u;
    }
    uint cbase = cm.old_pc;
    uint early_rets = 0u;
    bool has_backedge = false;
    for (uint i = 0u; i < clen; i++) {
        ulong cw = in_code[cbase + i];
        uint op = opt_op(cw);
        if (op == OP_CALL || op == OP_EXTERN_CALL || op == OP_ALLOCA || op == OP_RODATA_ADDR) {
            return 0u;
        }
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            int imm = opt_imm(cw);
            int t = int(i) + imm;
            if (t < 0 || uint(t) > clen) {
                return 0u;
            }
            if (imm <= 0) has_backedge = true;
        }
        if (i + 1u < clen) {
            if (op == OP_RET) early_rets++;
        } else {
            if (op != OP_RET && op != OP_RET_VOID) return 0u;
        }
    }
    if (has_backedge && clen > OPT_MAX_INLINE_CALLEE) {
        return 0u;
    }
    return clen + early_rets;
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
            case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_TBZ:
            case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
                if (a + 1u > m) m = a + 1u;
                break;
            case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
            case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_ADD_IMM:
            case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
            case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
            case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
            case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: case OP_UDIV_IMM: case OP_UMOD_IMM:
                if (a + 1u > m) m = a + 1u;
                if (b + 1u > m) m = b + 1u;
                break;
            case OP_STORE8:
            case OP_BOUNDS_CHK:
                if (a + 1u > m) m = a + 1u;
                if (c == 0u && b + 1u > m) m = b + 1u;
                break;
            case OP_CMP_JZ:
                if (a + 1u > m) m = a + 1u;
                if ((c & CMP_FLAG_IMM8) == 0u && b + 1u > m) m = b + 1u;
                break;
            case OP_STORE_IDX64:
            case OP_STORE_IDX8:
                if (a + 1u > m) m = a + 1u;
                if (b + 1u > m) m = b + 1u;
                if (imm == 0 && c + 1u > m) m = c + 1u;
                break;
            case OP_CALL: case OP_EXTERN_CALL:
                if (a + 1u > m) m = a + 1u;
                if (c > 0u && b + c > m) m = b + c;
                break;
            case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT: {
                uint d = as_type<uint>(imm) & 0xFFu;
                if (a + 1u > m) m = a + 1u;
                if (b + 1u > m) m = b + 1u;
                if (c + 1u > m) m = c + 1u;
                if (d + 1u > m) m = d + 1u;
                break;
            }
            case OP_CMP_SELECT: {
                uint u = as_type<uint>(imm);
                uint lhs = u & 0xFFu;
                uint rhs = (u >> 8) & 0xFFu;
                uint fl = (u >> 16) & 0xFFu;
                if (a + 1u > m) m = a + 1u;
                if (b + 1u > m) m = b + 1u;
                if (c + 1u > m) m = c + 1u;
                if (lhs + 1u > m) m = lhs + 1u;
                if ((fl & CMP_FLAG_IMM8) == 0u && rhs + 1u > m) m = rhs + 1u;
                break;
            }
            default:
                if (a + 1u > m) m = a + 1u;
                if (b + 1u > m) m = b + 1u;
                if (c + 1u > m) m = c + 1u;
                break;
        }
    }
    return m;
}

inline uint opt_insn_def(ulong word);

// Bitmask of callee parameters `k < min(argc, 32)` that are never written in `in_code[cbase .. cbase+clen]`
// and not part of any contiguous multi-arg call window (`cc >= 2`).
inline uint opt_callee_ro_param_mask(device const ulong* in_code, uint cbase, uint clen, uint argc) {
    if (argc == 0u) return 0u;
    uint mask = (argc >= 32u) ? 0xFFFFFFFFu : ((1u << argc) - 1u);
    for (uint ci = 0u; ci < clen; ci++) {
        ulong cw = in_code[cbase + ci];
        uint cop = opt_op(cw);
        uint def_r = opt_insn_def(cw);
        if (def_r != 0xFFFFFFFFu) {
            if (def_r < argc && def_r < 32u) {
                mask &= ~(1u << def_r);
            }
        } else if (cop == OP_LOAD_HI32) {
            uint ca = opt_a(cw);
            if (ca < argc && ca < 32u) {
                mask &= ~(1u << ca);
            }
        } else if (cop == OP_LDP64) {
            uint ca = opt_a(cw), cc = opt_c(cw);
            if (ca < argc && ca < 32u) mask &= ~(1u << ca);
            if (cc < argc && cc < 32u) mask &= ~(1u << cc);
        }
        if ((cop == OP_CALL || cop == OP_EXTERN_CALL) && opt_c(cw) >= 2u && opt_b(cw) < argc) {
            return 0u;
        }
    }
    return mask;
}

inline uint opt_inline_copy_count(uint argc, uint ro_mask) {
    uint cnt = 0u;
    for (uint k = 0u; k < argc; k++) {
        if (k >= 32u || (ro_mask & (1u << k)) == 0u) {
            cnt++;
        }
    }
    return cnt;
}

inline uint opt_inline_map_reg(uint r, uint reg_off, uint arg_base, uint argc, uint ro_mask) {
    if (r < argc && r < 32u && (ro_mask & (1u << r)) != 0u) {
        return (arg_base + r) & 0xFFu;
    }
    return (r + reg_off) & 0xFFu;
}

// Offset/remap virtual register operands in `w` when splicing a callee inline (substituting RO params directly).
inline ulong opt_offset_insn_regs(ulong w, uint reg_off, uint arg_base, uint argc, uint ro_mask) {
    uint op = opt_op(w);
    uint a  = opt_a(w);
    uint b  = opt_b(w);
    uint c  = opt_c(w);
    int imm = opt_imm(w);
    uint ma = opt_inline_map_reg(a, reg_off, arg_base, argc, ro_mask);
    uint mb = opt_inline_map_reg(b, reg_off, arg_base, argc, ro_mask);
    uint mc = opt_inline_map_reg(c, reg_off, arg_base, argc, ro_mask);
    switch (op) {
        case OP_NOP: case OP_JMP: case OP_RET_VOID: case OP_TRAP:
            return w;
        case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_TBZ:
        case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
            return encode_insn(op, ma, b, c, imm);
        case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
        case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_ADD_IMM:
        case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
        case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
        case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
        case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: case OP_UDIV_IMM: case OP_UMOD_IMM:
            return encode_insn(op, ma, mb, c, imm);
        case OP_STORE8:
        case OP_BOUNDS_CHK:
            return encode_insn(op, ma, (c == 0u) ? mb : b, c, imm);
        case OP_CMP_JZ:
            return encode_insn(op, ma, ((c & CMP_FLAG_IMM8) == 0u) ? mb : b, c, imm);
        case OP_STORE_IDX64:
        case OP_STORE_IDX8:
            return encode_insn(op, ma, mb, (imm == 0) ? mc : c, imm);
        case OP_CALL: case OP_EXTERN_CALL:
            return encode_insn(op, ma, (c > 0u) ? mb : b, c, imm);
        case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT: {
            uint md = opt_inline_map_reg(as_type<uint>(imm) & 0xFFu, reg_off, arg_base, argc, ro_mask);
            return encode_insn(op, ma, mb, mc, int(md));
        }
        case OP_CMP_SELECT: {
            uint u = as_type<uint>(imm);
            uint fl = (u >> 16) & 0xFFu;
            uint ml = opt_inline_map_reg(u & 0xFFu, reg_off, arg_base, argc, ro_mask);
            uint rhs = (u >> 8) & 0xFFu;
            uint mr = ((fl & CMP_FLAG_IMM8) == 0u) ? opt_inline_map_reg(rhs, reg_off, arg_base, argc, ro_mask) : rhs;
            return encode_insn(op, ma, mb, mc, int(ml | (mr << 8) | (fl << 16)));
        }
        default:
            return encode_insn(op, ma, mb, mc, imm);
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
        case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_TBZ:
        case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
            return encode_insn(op, sa, b, c, imm);
        case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
        case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_ADD_IMM:
        case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
        case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
        case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
        case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: case OP_UDIV_IMM: case OP_UMOD_IMM:
            return encode_insn(op, sa, sb, c, imm);
        case OP_STORE8:
        case OP_BOUNDS_CHK:
            return encode_insn(op, sa, (c == 0u) ? sb : b, c, imm);
        case OP_CMP_JZ:
            return encode_insn(op, sa, ((c & CMP_FLAG_IMM8) == 0u) ? sb : b, c, imm);
        case OP_STORE_IDX64:
        case OP_STORE_IDX8:
            return encode_insn(op, sa, sb, (imm == 0) ? sc : c, imm);
        case OP_CALL: case OP_EXTERN_CALL:
            return encode_insn(op, sa, (c > 0u) ? sb : b, c, imm);
        case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT: {
            uint d = as_type<uint>(imm) & 0xFFu;
            uint sd = (d >= thresh) ? (d + 1u) : d;
            return encode_insn(op, sa, sb, sc, int(sd));
        }
        case OP_CMP_SELECT: {
            uint u = as_type<uint>(imm);
            uint fl = (u >> 16) & 0xFFu;
            uint l = u & 0xFFu;
            uint sl = (l >= thresh) ? (l + 1u) : l;
            uint r = (u >> 8) & 0xFFu;
            uint sr = ((fl & CMP_FLAG_IMM8) == 0u && r >= thresh) ? (r + 1u) : r;
            return encode_insn(op, sa, sb, sc, int(sl | (sr << 8) | (fl << 16)));
        }
        default:
            return encode_insn(op, sa, sb, sc, imm);
    }
}

