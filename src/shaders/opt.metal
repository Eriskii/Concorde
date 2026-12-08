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
    if (cid == fid || clen == 0u || clen > OPT_MAX_INLINE_CALLEE || cm.param_count > 8u || cm.old_max_regs > 48u) {
        return 0u;
    }
    uint cbase = cm.old_pc;
    uint early_rets = 0u;
    for (uint i = 0u; i < clen; i++) {
        ulong cw = in_code[cbase + i];
        uint op = opt_op(cw);
        if (op == OP_CALL || op == OP_EXTERN_CALL || op == OP_ALLOCA || op == OP_RODATA_ADDR) {
            return 0u;
        }
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
            int t = int(i) + opt_imm(cw);
            if (t < 0 || uint(t) > clen) {
                return 0u;
            }
        }
        if (i + 1u < clen) {
            if (op == OP_RET) early_rets++;
        } else {
            if (op != OP_RET && op != OP_RET_VOID) return 0u;
        }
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
            case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ:
            case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
                if (a + 1u > m) m = a + 1u;
                break;
            case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
            case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
            case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
            case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
            case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
            case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT:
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
        case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ:
        case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
            return encode_insn(op, ma, b, c, imm);
        case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
        case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
        case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
        case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
        case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
        case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT:
            return encode_insn(op, ma, mb, c, imm);
        case OP_BOUNDS_CHK:
            return encode_insn(op, ma, (c == 0u) ? mb : b, c, imm);
        case OP_CMP_JZ:
            return encode_insn(op, ma, ((c & CMP_FLAG_IMM8) == 0u) ? mb : b, c, imm);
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
        case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ:
        case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
            return encode_insn(op, sa, b, c, imm);
        case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
        case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
        case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
        case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
        case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
        case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT:
            return encode_insn(op, sa, sb, c, imm);
        case OP_BOUNDS_CHK:
            return encode_insn(op, sa, (c == 0u) ? sb : b, c, imm);
        case OP_CMP_JZ:
            return encode_insn(op, sa, ((c & CMP_FLAG_IMM8) == 0u) ? sb : b, c, imm);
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
    bool peeled_self = false;
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = in_code[fn.old_pc + pc];
        uint op = opt_op(w);
        bool did_inline = false;
        if (op == OP_CALL) {
            uint target_pc = as_type<uint>(opt_imm(w));
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, target_pc);
            if (cid != 0xFFFFFFFFu) {
                uint body_len = opt_inline_callee_body_len(in_code, fn_metas, fid, cid, pc, n, peeled_self);
                if (body_len > 0u) {
                    OptFnMeta cm = fn_metas[cid];
                    uint argc = opt_c(w);
                    uint callee_regs = opt_scan_max_reg_plus1(in_code, cm.old_pc, cm.old_len, max(cm.param_count, cm.old_max_regs));
                    uint ro_mask = opt_callee_ro_param_mask(in_code, cm.old_pc, cm.old_len, argc);
                    uint site_len = opt_inline_copy_count(argc, ro_mask) + body_len;
                    uint rem_orig = n - pc - 1u;
                    if (argc == cm.param_count &&
                        caller_base_reg + callee_regs <= 240u &&
                        out_len + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS) {
                        out_len += site_len;
                        did_inline = true;
                        if (cid == fid) peeled_self = true;
                    }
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
    bool peeled_self = false;
    for (uint pc = 0u; pc < n; pc++) {
        old_to_exp[pc] = ushort(cur);
        ulong w = in_code[fn.old_pc + pc];
        bool did_inline = false;
        if (opt_op(w) == OP_CALL) {
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, as_type<uint>(opt_imm(w)));
            if (cid != 0xFFFFFFFFu) {
                uint body_len = opt_inline_callee_body_len(in_code, fn_metas, fid, cid, pc, n, peeled_self);
                if (body_len > 0u) {
                    OptFnMeta cm = fn_metas[cid];
                    uint argc = opt_c(w);
                    uint callee_regs = opt_scan_max_reg_plus1(in_code, cm.old_pc, cm.old_len, max(cm.param_count, cm.old_max_regs));
                    uint ro_mask = opt_callee_ro_param_mask(in_code, cm.old_pc, cm.old_len, argc);
                    uint site_len = opt_inline_copy_count(argc, ro_mask) + body_len;
                    uint rem_orig = n - pc - 1u;
                    if (argc == cm.param_count &&
                        caller_base_reg + callee_regs <= 240u &&
                        cur + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS) {
                        cur += site_len;
                        if (caller_base_reg + callee_regs > out_max_regs) {
                            out_max_regs = caller_base_reg + callee_regs;
                        }
                        did_inline = true;
                        if (cid == fid) peeled_self = true;
                    }
                }
            }
        }
        if (!did_inline) cur += 1u;
    }

    // Pass 2: Emit expanded instructions with remapped branch offsets & CALL targets.
    cur = 0u;
    peeled_self = false;
    ushort callee_map[OPT_MAX_INLINE_CALLEE];
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = in_code[fn.old_pc + pc];
        uint op = opt_op(w);
        bool did_inline = false;
        if (op == OP_CALL) {
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, as_type<uint>(opt_imm(w)));
            if (cid != 0xFFFFFFFFu) {
                uint body_len = opt_inline_callee_body_len(in_code, fn_metas, fid, cid, pc, n, peeled_self);
                if (body_len > 0u) {
                    OptFnMeta cm = fn_metas[cid];
                    uint argc = opt_c(w);
                    uint callee_regs = opt_scan_max_reg_plus1(in_code, cm.old_pc, cm.old_len, max(cm.param_count, cm.old_max_regs));
                    uint ro_mask = opt_callee_ro_param_mask(in_code, cm.old_pc, cm.old_len, argc);
                    uint site_len = opt_inline_copy_count(argc, ro_mask) + body_len;
                    uint rem_orig = n - pc - 1u;
                    if (argc == cm.param_count &&
                        caller_base_reg + callee_regs <= 240u &&
                        cur + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS) {
                        uint call_dst = opt_a(w);
                        uint arg_base = opt_b(w);
                        uint reg_off  = caller_base_reg;
                        uint clen     = cm.old_len;
                        uint cbase    = cm.old_pc;
                        uint cm_pos   = 0u;
                        for (uint ci = 0u; ci < clen; ci++) {
                            callee_map[ci] = ushort(cm_pos);
                            uint cop = opt_op(in_code[cbase + ci]);
                            cm_pos += (ci + 1u < clen && cop == OP_RET) ? 2u : 1u;
                        }
                        uint inline_end = cur + site_len;
                        for (uint k = 0u; k < argc; k++) {
                            if (k >= 32u || (ro_mask & (1u << k)) == 0u) {
                                exp_code[out_base + cur++] = encode_insn(OP_MOV, reg_off + k, arg_base + k, 0u, 0);
                            }
                        }
                        uint body_start = cur;
                        for (uint ci = 0u; ci + 1u < clen; ci++) {
                            ulong cw = in_code[cbase + ci];
                            uint cop = opt_op(cw);
                            if (cop == OP_RET) {
                                uint ma = opt_inline_map_reg(opt_a(cw), reg_off, arg_base, argc, ro_mask);
                                exp_code[out_base + cur++] = encode_insn(OP_MOV, call_dst, ma, 0u, 0);
                                exp_code[out_base + cur] = encode_insn(OP_JMP, 0u, 0u, 0u, int(inline_end) - int(cur));
                                cur++;
                            } else if (cop == OP_RET_VOID) {
                                exp_code[out_base + cur] = encode_insn(OP_JMP, 0u, 0u, 0u, int(inline_end) - int(cur));
                                cur++;
                            } else {
                                ulong ow = opt_offset_insn_regs(cw, reg_off, arg_base, argc, ro_mask);
                                if (cop == OP_JMP || cop == OP_JZ || cop == OP_JNZ || cop == OP_CMP_JZ) {
                                    int ot = int(ci) + opt_imm(cw);
                                    uint nt = inline_end;
                                    if (ot >= 0 && uint(ot) < clen) {
                                        nt = body_start + uint(callee_map[uint(ot)]);
                                    }
                                    ow = encode_insn(opt_op(ow), opt_a(ow), opt_b(ow), opt_c(ow), int(nt) - int(cur));
                                } else if (cop == OP_CALL) {
                                    ow = (ow & 0xFFFFFFFFUL) | (ulong(exp_pcs[cid]) << 32);
                                }
                                exp_code[out_base + cur++] = ow;
                            }
                        }
                        ulong last_w = in_code[cbase + clen - 1u];
                        if (opt_op(last_w) == OP_RET) {
                            uint ma = opt_inline_map_reg(opt_a(last_w), reg_off, arg_base, argc, ro_mask);
                            exp_code[out_base + cur++] = encode_insn(OP_MOV, call_dst, ma, 0u, 0);
                        } else {
                            exp_code[out_base + cur++] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        }
                        did_inline = true;
                        if (cid == fid) peeled_self = true;
                    }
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
        case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_RET:
            if (a == old_r) a = new_r;
            break;
        case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
        case OP_LOAD64: case OP_LOAD8: case OP_ADD_IMM:
        case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
        case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
        case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
        case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT:
            if (b == old_r) b = new_r;
            break;
        case OP_STORE64: case OP_STORE8:
            if (a == old_r) a = new_r;
            if (b == old_r) b = new_r;
            break;
        case OP_BOUNDS_CHK:
            if (a == old_r) a = new_r;
            if (c == 0u && b == old_r) b = new_r;
            break;
        case OP_CMP_JZ:
            if (a == old_r) a = new_r;
            if ((c & CMP_FLAG_IMM8) == 0u && b == old_r) b = new_r;
            break;
        case OP_STORE_IDX64:
            if (a == old_r) a = new_r;
            if (b == old_r) b = new_r;
            if (c == old_r) c = new_r;
            break;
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
            steps += 1u;
            if (steps > 384u) return false;
            ulong w = code[base + q];
            uint op = opt_op(w);
            if (op == OP_NOP) {
                q += 1u;
                continue;
            }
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
            if (op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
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
            if (opt_insn_def(w) == reg) break;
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

struct OptSelectMatch {
    uint dst;
    uint true_v;
    uint false_v;
    uint t_pc;
    uint jmp_pc; // 0xFFFFFFFFu for 1-arm guarded MOV
    uint fv_pc;  // 0xFFFFFFFFu for 1-arm guarded MOV
    uint m_pc;
};

__attribute__((noinline))
static bool opt_match_select_diamond(
    device const ulong* code,
    uint                base,
    uint                n,
    thread const uint*  target_bits,
    uint                jpc,
    thread OptSelectMatch& out
) {
    ulong jw = code[base + jpc];
    uint jop = opt_op(jw);
    if (jop != OP_JZ && jop != OP_JNZ) return false;
    int tgt = int(jpc) + opt_imm(jw);
    if (tgt <= int(jpc) || uint(tgt) > n) return false;
    uint tgt_u = uint(tgt);
    uint t_pc = jpc + 1u;
    while (t_pc < tgt_u && opt_op(code[base + t_pc]) == OP_NOP && !opt_is_bit(target_bits, t_pc)) {
        t_pc++;
    }
    if (t_pc >= tgt_u || opt_is_bit(target_bits, t_pc)) return false;
    ulong tw = code[base + t_pc];
    uint top = opt_op(tw);
    if (top == OP_RET) {
        // Tail-return select diamond: `JZ/JNZ cond -> tgt_u; RET ta; [dead JMP]; tgt_u: RET fa`
        for (uint q = t_pc + 1u; q < tgt_u; q++) {
            uint qop = opt_op(code[base + q]);
            if ((qop != OP_NOP && qop != OP_JMP) || opt_is_bit(target_bits, q)) return false;
        }
        if (tgt_u >= n) return false;
        uint fv_pc = tgt_u;
        while (fv_pc < n && opt_op(code[base + fv_pc]) == OP_NOP && (fv_pc == tgt_u || !opt_is_bit(target_bits, fv_pc))) {
            fv_pc++;
        }
        if (fv_pc >= n || (fv_pc != tgt_u && opt_is_bit(target_bits, fv_pc))) return false;
        ulong fw = code[base + fv_pc];
        if (opt_op(fw) != OP_RET) return false;
        bool sole_pred = true;
        for (uint q = 0u; q < n; q++) {
            if (q == jpc) continue;
            ulong qw = code[base + q];
            uint qop = opt_op(qw);
            if ((qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ) && int(q) + opt_imm(qw) == tgt) {
                sole_pred = false;
                break;
            }
        }
        uint ta_r = opt_a(tw);
        uint fa_r = opt_a(fw);
        uint tv = (jop == OP_JZ) ? ta_r : fa_r;
        uint fv = (jop == OP_JZ) ? fa_r : ta_r;
        out.dst = tv;
        out.true_v = tv;
        out.false_v = fv;
        out.t_pc = t_pc;
        out.jmp_pc = 0xFFFFFFFEu; // sentinel: tail-return select
        out.fv_pc = sole_pred ? fv_pc : 0xFFFFFFFFu;
        out.m_pc = sole_pred ? (fv_pc + 1u) : tgt_u;
        return true;
    }
    if (top != OP_MOV) return false;
    uint ta = opt_a(tw);
    uint tb = opt_b(tw);

    uint p2 = t_pc + 1u;
    while (p2 < tgt_u && opt_op(code[base + p2]) == OP_NOP && !opt_is_bit(target_bits, p2)) {
        p2++;
    }
    if (p2 == tgt_u) {
        out.dst = ta;
        out.true_v = (jop == OP_JZ) ? tb : ta;
        out.false_v = (jop == OP_JZ) ? ta : tb;
        out.t_pc = t_pc;
        out.jmp_pc = 0xFFFFFFFFu;
        out.fv_pc = 0xFFFFFFFFu;
        out.m_pc = tgt_u;
        return true;
    }
    if (opt_is_bit(target_bits, p2) || tgt_u >= n) return false;
    ulong j2w = code[base + p2];
    if (opt_op(j2w) != OP_JMP) return false;
    int m_i = int(p2) + opt_imm(j2w);
    if (m_i <= tgt || uint(m_i) > n) return false;
    uint m_u = uint(m_i);
    for (uint q = p2 + 1u; q < tgt_u; q++) {
        if (opt_op(code[base + q]) != OP_NOP || opt_is_bit(target_bits, q)) return false;
    }
    for (uint q = 0u; q < n; q++) {
        if (q == jpc) continue;
        ulong qw = code[base + q];
        uint qop = opt_op(qw);
        if ((qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ) && int(q) + opt_imm(qw) == tgt) {
            return false;
        }
    }
    uint fv_pc = tgt_u;
    while (fv_pc < m_u && opt_op(code[base + fv_pc]) == OP_NOP && (fv_pc == tgt_u || !opt_is_bit(target_bits, fv_pc))) {
        fv_pc++;
    }
    if (fv_pc >= m_u || (fv_pc != tgt_u && opt_is_bit(target_bits, fv_pc))) return false;
    ulong fw = code[base + fv_pc];
    if (opt_op(fw) != OP_MOV || opt_a(fw) != ta) return false;
    uint fb = opt_b(fw);
    for (uint q = fv_pc + 1u; q < m_u; q++) {
        if (opt_op(code[base + q]) != OP_NOP || opt_is_bit(target_bits, q)) return false;
    }
    out.dst = ta;
    out.true_v = (jop == OP_JZ) ? tb : fb;
    out.false_v = (jop == OP_JZ) ? fb : tb;
    out.t_pc = t_pc;
    out.jmp_pc = p2;
    out.fv_pc = fv_pc;
    out.m_pc = m_u;
    return true;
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
        // 2a-pre (once after iter 0 copy-prop & inlined-arg cleanup): Read-only fat-pointer
        // slice-header parameter promotion (`LOAD64 [param + 0/8]` -> register-held ptr/len).
        if (iter == 1u && fn.param_count > 0u) {
            uint block0_end = n;
            bool has_call_24a = false;
            bool backedge_to_0 = false;
            for (uint pc = 0u; pc < n; pc++) {
                ulong w = scratch_code[base + pc];
                uint op = opt_op(w);
                if (op == OP_CALL || op == OP_EXTERN_CALL) {
                    has_call_24a = true;
                    break;
                }
                if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
                    if (pc + 1u < block0_end) block0_end = pc + 1u;
                    int t = int(pc) + opt_imm(w);
                    if (t == 0) {
                        backedge_to_0 = true;
                    } else if (t > 0 && uint(t) < block0_end) {
                        block0_end = uint(t);
                    }
                } else if (op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) {
                    if (pc + 1u < block0_end) block0_end = pc + 1u;
                }
            }
            if (!has_call_24a && !backedge_to_0 && block0_end >= 2u) {
                uint max_reg_24a = opt_scan_max_reg_plus1(scratch_code, base, n, fn.param_count);
                uint p_lim = (fn.param_count < 8u) ? fn.param_count : 8u;
                for (uint p = 0u; p < p_lim; p++) {
                    bool p_ok = true;
                    uint n_ld0 = 0u;
                    uint n_ld8 = 0u;
                    uint first_pc0 = 0xFFFFFFFFu;
                    uint first_pc8 = 0xFFFFFFFFu;
                    bool used_as_slice = false;
                    uint last_ptr_reg = 255u;
                    uint last_len_reg = 255u;
                    for (uint pc = 0u; pc < n; pc++) {
                        ulong w = scratch_code[base + pc];
                        uint op = opt_op(w);
                        if (op == OP_NOP) continue;
                        uint a = opt_a(w);
                        uint b = opt_b(w);
                        uint c = opt_c(w);
                        int imm = opt_imm(w);
                        if (opt_insn_def(w) == p || (op == OP_LOAD_HI32 && a == p)) {
                            p_ok = false;
                            break;
                        }
                        if (opt_insn_reads(w, p)) {
                            if (op == OP_LOAD64 && b == p && a != p && (imm == 0 || imm == 8)) {
                                if (imm == 0) {
                                    n_ld0++;
                                    if (pc < block0_end && first_pc0 == 0xFFFFFFFFu) first_pc0 = pc;
                                    last_ptr_reg = a;
                                } else {
                                    n_ld8++;
                                    if (pc < block0_end && first_pc8 == 0xFFFFFFFFu) first_pc8 = pc;
                                    last_len_reg = a;
                                }
                            } else {
                                p_ok = false;
                                break;
                            }
                        } else {
                            if (last_ptr_reg != 255u) {
                                if (((op == OP_LOAD_IDX64 || op == OP_LOAD_IDX8) && b == last_ptr_reg) ||
                                    ((op == OP_STORE_IDX64 || op == OP_STORE_IDX8) && a == last_ptr_reg)) {
                                    used_as_slice = true;
                                }
                                if (opt_insn_def(w) == last_ptr_reg) last_ptr_reg = 255u;
                            }
                            if (last_len_reg != 255u) {
                                if (op == OP_BOUNDS_CHK && c == 0u && b == last_len_reg) {
                                    used_as_slice = true;
                                }
                                if (opt_insn_def(w) == last_len_reg) last_len_reg = 255u;
                            }
                        }
                    }
                    if (!p_ok || !used_as_slice || n_ld0 == 0u || n_ld8 == 0u || (n_ld0 + n_ld8) < 3u) {
                        continue;
                    }
                    uint slot_pc[2];
                    int  slot_off[2];
                    uint slot_cnt = 0u;
                    if (first_pc0 < block0_end && n_ld0 >= 2u) {
                        slot_pc[slot_cnt] = first_pc0;
                        slot_off[slot_cnt] = 0;
                        slot_cnt++;
                    }
                    if (first_pc8 < block0_end && n_ld8 >= 2u) {
                        slot_pc[slot_cnt] = first_pc8;
                        slot_off[slot_cnt] = 8;
                        slot_cnt++;
                    }
                    if (slot_cnt == 2u && slot_pc[1] < slot_pc[0]) {
                        uint tp = slot_pc[0]; slot_pc[0] = slot_pc[1]; slot_pc[1] = tp;
                        int  to = slot_off[0]; slot_off[0] = slot_off[1]; slot_off[1] = to;
                    }
                    for (uint si = 0u; si < slot_cnt; si++) {
                        uint pc_first = slot_pc[si];
                        int off = slot_off[si];
                        ulong fw = scratch_code[base + pc_first];
                        if (opt_op(fw) != OP_LOAD64 || opt_b(fw) != p || opt_imm(fw) != off) continue;
                        uint d_first = opt_a(fw);
                        uint r_hold = 255u;
                        if (d_first >= fn.param_count && d_first < OPT_TRACK_REGS) {
                            bool single_ok = true;
                            for (uint q = 0u; q < n; q++) {
                                if (q == pc_first) continue;
                                ulong qw = scratch_code[base + q];
                                if (opt_insn_def(qw) == d_first || (opt_op(qw) == OP_LOAD_HI32 && opt_a(qw) == d_first)) {
                                    single_ok = false;
                                    break;
                                }
                                if (q < pc_first && opt_insn_reads(qw, d_first)) {
                                    single_ok = false;
                                    break;
                                }
                            }
                            if (single_ok) r_hold = d_first;
                        }
                        if (r_hold == 255u && max_reg_24a < OPT_TRACK_REGS) {
                            uint redef_pc = 0xFFFFFFFFu;
                            for (uint q = pc_first + 1u; q < block0_end; q++) {
                                ulong qw = scratch_code[base + q];
                                if (opt_op(qw) == OP_LOAD_HI32 && opt_a(qw) == d_first) {
                                    redef_pc = 0xFFFFFFFFu;
                                    break;
                                }
                                if (opt_insn_def(qw) == d_first) {
                                    redef_pc = q;
                                    break;
                                }
                            }
                            if (redef_pc != 0xFFFFFFFFu) {
                                r_hold = max_reg_24a;
                                max_reg_24a++;
                                scratch_code[base + pc_first] = encode_insn(OP_LOAD64, r_hold, p, 0u, off);
                                for (uint q = pc_first + 1u; q <= redef_pc; q++) {
                                    scratch_code[base + q] = opt_replace_reg_reads(scratch_code[base + q], d_first, r_hold);
                                }
                            }
                        }
                        if (r_hold != 255u) {
                            for (uint pc = pc_first + 1u; pc < n; pc++) {
                                ulong w = scratch_code[base + pc];
                                if (opt_op(w) == OP_LOAD64 && opt_b(w) == p && opt_imm(w) == off) {
                                    scratch_code[base + pc] = encode_insn(OP_MOV, opt_a(w), r_hold, 0u, 0);
                                }
                            }
                        }
                    }
                }
            }
        }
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
        uint last_mul_pc = 0xFFFFFFFFu;
        uint last_mul_dst = 0u;
        uint last_mul_b = 0u;
        uint last_mul_c = 0u;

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
                last_mul_pc = 0xFFFFFFFFu;
            }

            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_NOP) continue;

            uint prev_mul_pc = last_mul_pc;
            uint prev_mul_dst = last_mul_dst;
            uint prev_mul_b = last_mul_b;
            uint prev_mul_c = last_mul_c;
            last_mul_pc = 0xFFFFFFFFu;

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
                (op >= OP_FFLOOR && op <= OP_FTRUNC) ||
                (op >= OP_I64_TO_F64 && op <= OP_F64_TO_U64) ||
                (op >= OP_SHL_IMM && op <= OP_ROR_IMM) ||
                (op >= OP_CLZ && op <= OP_POPCNT)) {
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
            } else if (op == OP_MADD || op == OP_MSUB || op == OP_FMADD || op == OP_SELECT) {
                uint d = as_type<uint>(imm) & 0xFFu;
                uint nb = opt_resolve_copy(copy_bits, copy_src, b);
                uint nc = opt_resolve_copy(copy_bits, copy_src, c);
                uint nd = opt_resolve_copy(copy_bits, copy_src, d);
                if (nb != b || nc != c || nd != d) {
                    b = nb; c = nc; imm = int(nd); changed_ops = true;
                }
            } else if (op == OP_CMP_SELECT) {
                uint u = as_type<uint>(imm);
                uint lhs = u & 0xFFu;
                uint rhs = (u >> 8) & 0xFFu;
                uint fl = (u >> 16) & 0xFFu;
                uint nb = opt_resolve_copy(copy_bits, copy_src, b);
                uint nc = opt_resolve_copy(copy_bits, copy_src, c);
                uint nl = opt_resolve_copy(copy_bits, copy_src, lhs);
                uint nr = ((fl & CMP_FLAG_IMM8) == 0u) ? opt_resolve_copy(copy_bits, copy_src, rhs) : rhs;
                if (nb != b || nc != c || nl != lhs || nr != rhs) {
                    b = nb; c = nc; imm = int(nl | (nr << 8) | (fl << 16)); changed_ops = true;
                }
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
                } else {
                    if (b_has_ai && ai_off >= -4095L && ai_off <= 4095L) {
                        if (ai_off == 0L) {
                            if (a == ai_src) {
                                scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                            } else {
                                scratch_code[base + pc] = encode_insn(OP_MOV, a, ai_src, 0u, 0);
                                if (a < OPT_TRACK_REGS && ai_src < OPT_TRACK_REGS) {
                                    opt_set_bit(copy_bits, a);
                                    copy_src[a] = uchar(ai_src);
                                }
                            }
                            continue;
                        } else {
                            scratch_code[base + pc] = encode_insn(OP_ADD_IMM, a, ai_src, 0u, int(ai_off));
                        }
                    }
                    if (a < OPT_TRACK_REGS && ai_src < OPT_TRACK_REGS && a != ai_src && opt_fits_i32(ai_off)) {
                        opt_set_bit(mem.add_imm_bits, a);
                        mem.add_imm_src[a] = uchar(ai_src);
                        mem.add_imm_off[a] = int(ai_off);
                        mem.add_imm_src_mod[a] = ai_mod;
                    }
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

            if (op == OP_CLZ || op == OP_CTZ || op == OP_BSWAP || op == OP_POPCNT) {
                bool b_const = (b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b);
                long bv = b_const ? const_val[b] : 0L;
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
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
                            opt_set_bit(const_bits, a);
                            const_val[a] = rv;
                            zero_hi[a] = opt_val_bit_width(rv);
                        }
                        continue;
                    }
                }
                if (a < OPT_TRACK_REGS) {
                    if (op == OP_BSWAP) {
                        if (c != 0u) zero_hi[a] = 32;
                    } else {
                        zero_hi[a] = 7;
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
                    } else if (prev_mul_pc != 0xFFFFFFFFu &&
                               ((b == prev_mul_dst && c != prev_mul_dst) || (c == prev_mul_dst && b != prev_mul_dst)) &&
                               (a == prev_mul_dst || opt_is_dead_from(scratch_code, base, n, leader_bits, pc + 1u, prev_mul_dst))) {
                        uint acc = (b == prev_mul_dst) ? c : b;
                        scratch_code[base + prev_mul_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        scratch_code[base + pc] = encode_insn(OP_MADD, a, prev_mul_b, prev_mul_c, int(acc));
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
                    } else if (prev_mul_pc != 0xFFFFFFFFu &&
                               c == prev_mul_dst && b != prev_mul_dst &&
                               (a == prev_mul_dst || opt_is_dead_from(scratch_code, base, n, leader_bits, pc + 1u, prev_mul_dst))) {
                        scratch_code[base + prev_mul_pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        scratch_code[base + pc] = encode_insn(OP_MSUB, a, prev_mul_b, prev_mul_c, int(b));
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
                    } else {
                        last_mul_pc = pc;
                        last_mul_dst = a;
                        last_mul_b = b;
                        last_mul_c = c;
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
                uint prev_r = opt_mem_lookup_load(mem, b, 255u, imm, 0);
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
                    opt_mem_record_load(mem, b, 255u, imm, a, 0);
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
                opt_mem_record_load(mem, a, 255u, imm, b, 0);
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
                    uint prev_r = opt_mem_lookup_load(mem, b, 255u, imm, 1);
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
                    opt_mem_record_load(mem, b, 255u, imm, a, 1);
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
                    opt_mem_record_load(mem, a, 255u, imm, b, 1);
                }
                continue;
            }

            if (op == OP_STORE_IDX64 || op == OP_STORE_IDX8) {
                mem.ld_valid = 0u;
                continue;
            }

            if (op == OP_LOAD_IDX64 || op == OP_LOAD_IDX8) {
                uchar kind = (op == OP_LOAD_IDX64) ? 2 : 3;
                uint sym_i = c;
                int sym_off = 0;
                opt_mem_resolve_sym_idx(mem, last_mod_pc, c, sym_i, sym_off);
                uint prev_r = opt_mem_lookup_load(mem, b, sym_i, sym_off, kind);
                if (prev_r != 0xFFFFFFFFu) {
                    if (prev_r == a) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                    } else {
                        bool p_const = (prev_r < OPT_TRACK_REGS) && opt_is_bit(const_bits, prev_r);
                        long pv = p_const ? ((kind == 3) ? (const_val[prev_r] & 255L) : const_val[prev_r]) : 0L;
                        uchar p_zh = (prev_r < OPT_TRACK_REGS) ? zero_hi[prev_r] : 0;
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
                                zero_hi[a] = (kind == 3) ? 8 : p_zh;
                            }
                        }
                    }
                    continue;
                }
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                if (kind == 3 && a < OPT_TRACK_REGS) zero_hi[a] = 8;
                if (a != b && a != sym_i) {
                    opt_mem_record_load(mem, b, sym_i, sym_off, a, kind);
                }
                continue;
            }

            if (op == OP_CMP_JZ) {
                // Branchless if-conversion: `CMP_JZ !(a != #0 | a == #0) -> tgt` wrapping a single
                // `ADD_IMM rd, rd, ±1` (ignoring intervening OP_NOPs) becomes `BOOL_NORM/NOT; ADD/SUB`!
                if (imm >= 2 && int(pc) + imm <= int(n) &&
                    (c & CMP_FLAG_FLOAT) == 0u && (c & CMP_FLAG_IMM8) != 0u &&
                    (c & CMP_FLAG_IMM_SH12) == 0u && b == 0u &&
                    ((c & 7u) == CMP_COND_NE || (c & 7u) == CMP_COND_EQ)) {
                    uint tgt = uint(int(pc) + imm);
                    uint body_pc = pc + 1u;
                    while (body_pc < tgt && opt_op(scratch_code[base + body_pc]) == OP_NOP && !opt_is_bit(target_bits, body_pc)) {
                        body_pc++;
                    }
                    bool tail_all_nop = (body_pc < tgt) && !opt_is_bit(target_bits, body_pc);
                    if (tail_all_nop) {
                        for (uint q = body_pc + 1u; q < tgt; q++) {
                            if (opt_op(scratch_code[base + q]) != OP_NOP || opt_is_bit(target_bits, q)) {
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
                            (use_cnt[a] == 1u || opt_is_dead_from(scratch_code, base, n, leader_bits, tgt, a))) {
                            bool inc_nz = (((c & 7u) == CMP_COND_NE) != ((c & CMP_FLAG_JNZ) != 0u));
                            bool a_is_bool = (a < OPT_TRACK_REGS) && (zero_hi[a] == 1);
                            if (inc_nz) {
                                scratch_code[base + pc] = a_is_bool
                                    ? encode_insn(OP_NOP, 0u, 0u, 0u, 0)
                                    : encode_insn(OP_BOOL_NORM, a, a, 0u, 0);
                            } else {
                                scratch_code[base + pc] = encode_insn(OP_NOT, a, a, 0u, 0);
                            }
                            scratch_code[base + body_pc] = encode_insn((nimm == 1) ? OP_ADD : OP_SUB, na, na, a, 0);
                            opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                            if (a < OPT_TRACK_REGS) zero_hi[a] = 1;
                            opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, na, body_pc + 1u);
                            pc = tgt - 1u;
                            continue;
                        }
                    }
                }
                // Record dominating unsigned upper bound on fallthrough path (`pc + 1` if not a jump target).
                if ((c & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0u && (c & CMP_FLAG_UNSIGNED) != 0u) {
                    uint cc_k = c & 7u;
                    if (cc_k == CMP_COND_LT && (c & CMP_FLAG_IMM8) == 0u) {
                        opt_mem_record_chk(mem, a, 0, b, 0, 0);
                    }
                    if (a < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE)) {
                        bool has_k = false;
                        ulong kval = 0UL;
                        if ((c & CMP_FLAG_IMM8) != 0u) {
                            has_k = true;
                            kval = ((c & CMP_FLAG_IMM_SH12) != 0u) ? (ulong(b) << 12) : ulong(b);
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
                    OptSelectMatch sm_chk;
                    if ((nop == OP_JZ || nop == OP_JNZ) && opt_a(nw) == a &&
                        !opt_match_select_diamond(scratch_code, base, n, target_bits, next_pc, sm_chk)) {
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
                            uint ib = 0u;
                            uint ic = 0u;
                            if (cc && opt_try_cmp_jz_imm(cond, cv, ib, ic)) {
                                f_a = b; f_b = ib; f_c = ic;
                            } else if (bc && opt_try_cmp_jz_imm(opt_swap_cmp_cond(cond), bv, ib, ic)) {
                                f_a = c; f_b = ib; f_c = ic;
                            }
                            scratch_code[base + next_pc] = encode_insn(OP_CMP_JZ, f_a, f_b, f_c, jrel);
                            scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                            opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                            // Also propagate dominating unsigned bound from this newly fused CMP_JZ!
                            if ((f_c & CMP_FLAG_UNSIGNED) != 0u) {
                                uint cc_k = f_c & 7u;
                                if (cc_k == CMP_COND_LT && (f_c & CMP_FLAG_IMM8) == 0u) {
                                    opt_mem_record_chk(mem, f_a, 0, f_b, 0, 0);
                                }
                                if (f_a < OPT_TRACK_REGS && (cc_k == CMP_COND_LT || cc_k == CMP_COND_LE)) {
                                    bool has_k = false;
                                    ulong kval = 0UL;
                                    if ((f_c & CMP_FLAG_IMM8) != 0u) {
                                        has_k = true;
                                        kval = ((f_c & CMP_FLAG_IMM_SH12) != 0u) ? (ulong(f_b) << 12) : ulong(f_b);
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
                    } else if (nop == OP_SELECT && !(bc && cc)) {
                        uint sa = opt_a(nw);
                        uint sb = opt_b(nw);
                        uint sc = opt_c(nw);
                        uint scond = as_type<uint>(opt_imm(nw)) & 0xFFu;
                        if (scond == a && sb != a && sc != a) {
                            bool dead_after = (use_cnt[a] == 1u) || (
                                (next_pc + 1u) < n &&
                                opt_is_dead_from(scratch_code, base, n, leader_bits, next_pc + 1u, a)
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
                                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                                pc = next_pc - 1u;
                                continue;
                            }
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
                    OptSelectMatch sm_chk;
                    if ((nop == OP_JZ || nop == OP_JNZ) && opt_a(nw) == a &&
                        !opt_match_select_diamond(scratch_code, base, n, target_bits, next_pc, sm_chk)) {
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
                    } else if (nop == OP_SELECT) {
                        uint sa = opt_a(nw);
                        uint sb = opt_b(nw);
                        uint sc = opt_c(nw);
                        uint scond = as_type<uint>(opt_imm(nw)) & 0xFFu;
                        if (scond == a && sb != a && sc != a) {
                            bool dead_after = (use_cnt[a] == 1u) || (
                                (next_pc + 1u) < n &&
                                opt_is_dead_from(scratch_code, base, n, leader_bits, next_pc + 1u, a)
                            );
                            if (dead_after) {
                                uint ffl = opt_fcmp_op_to_cond(op) | CMP_FLAG_FLOAT;
                                int packed = int(b | (c << 8) | (ffl << 16));
                                scratch_code[base + next_pc] = encode_insn(OP_CMP_SELECT, sa, sb, sc, packed);
                                scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                                pc = next_pc - 1u;
                                continue;
                            }
                        }
                    }
                }
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                if (a < OPT_TRACK_REGS) zero_hi[a] = 1;
                continue;
            }

            if (op == OP_JZ || op == OP_JNZ) {
                OptSelectMatch sm;
                if (opt_match_select_diamond(scratch_code, base, n, target_bits, pc, sm)) {
                    uint tv = opt_resolve_copy(copy_bits, copy_src, sm.true_v);
                    uint fv = opt_resolve_copy(copy_bits, copy_src, sm.false_v);
                    bool cond_const = (a < OPT_TRACK_REGS) && opt_is_bit(const_bits, a);
                    if (sm.jmp_pc == 0xFFFFFFFEu) {
                        ulong sel_w;
                        uint ret_r;
                        if (tv == fv) {
                            sel_w = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                            ret_r = tv;
                        } else if (cond_const) {
                            uint chosen = (const_val[a] != 0L) ? tv : fv;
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
                        opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, ret_r, mod_stamp);
                        pc = sm.m_pc - 1u;
                        continue;
                    }
                    ulong sel_w;
                    if (tv == fv) {
                        sel_w = (sm.dst == tv) ? encode_insn(OP_NOP, 0u, 0u, 0u, 0) : encode_insn(OP_MOV, sm.dst, tv, 0u, 0);
                    } else if (cond_const) {
                        uint chosen = (const_val[a] != 0L) ? tv : fv;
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
                    opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, sm.dst, mod_stamp);
                    pc = sm.m_pc - 1u;
                    continue;
                }
                continue;
            }

            if (op == OP_SELECT) {
                uint d = as_type<uint>(imm) & 0xFFu;
                bool dc = (d < OPT_TRACK_REGS) && opt_is_bit(const_bits, d);
                bool has_ch = false;
                uint ch = 0u;
                if (b == c) {
                    has_ch = true;
                    ch = b;
                } else if (dc) {
                    has_ch = true;
                    ch = (const_val[d] != 0L) ? b : c;
                }
                if (has_ch) {
                    if (ch == a) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        continue;
                    }
                    scratch_code[base + pc] = encode_insn(OP_MOV, a, ch, 0u, 0);
                    bool ch_const = (ch < OPT_TRACK_REGS) && opt_is_bit(const_bits, ch);
                    long ch_cv = ch_const ? const_val[ch] : 0L;
                    uchar ch_zh = (ch < OPT_TRACK_REGS) ? zero_hi[ch] : 0;
                    opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                    if (a < OPT_TRACK_REGS) {
                        if (ch_const) {
                            opt_set_bit(const_bits, a);
                            const_val[a] = ch_cv;
                            zero_hi[a] = opt_val_bit_width(ch_cv);
                        } else {
                            if (ch < OPT_TRACK_REGS) {
                                opt_set_bit(copy_bits, a);
                                copy_src[a] = uchar(ch);
                            }
                            zero_hi[a] = ch_zh;
                        }
                    }
                    continue;
                }
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                continue;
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
                    bool lc = (lhs < OPT_TRACK_REGS) && opt_is_bit(const_bits, lhs);
                    bool rc = ((fl & CMP_FLAG_IMM8) != 0u) || ((rhs < OPT_TRACK_REGS) && opt_is_bit(const_bits, rhs));
                    if (lc && rc) {
                        long lv = const_val[lhs];
                        long rv = ((fl & CMP_FLAG_IMM8) != 0u)
                            ? (((fl & CMP_FLAG_IMM_SH12) != 0u) ? (long(rhs) << 12) : long(rhs))
                            : const_val[rhs];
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
                }
                if (has_ch) {
                    if (ch == a) {
                        scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        continue;
                    }
                    scratch_code[base + pc] = encode_insn(OP_MOV, a, ch, 0u, 0);
                    bool ch_const = (ch < OPT_TRACK_REGS) && opt_is_bit(const_bits, ch);
                    long ch_cv = ch_const ? const_val[ch] : 0L;
                    uchar ch_zh = (ch < OPT_TRACK_REGS) ? zero_hi[ch] : 0;
                    opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                    if (a < OPT_TRACK_REGS) {
                        if (ch_const) {
                            opt_set_bit(const_bits, a);
                            const_val[a] = ch_cv;
                            zero_hi[a] = opt_val_bit_width(ch_cv);
                        } else {
                            if (ch < OPT_TRACK_REGS) {
                                opt_set_bit(copy_bits, a);
                                copy_src[a] = uchar(ch);
                            }
                            zero_hi[a] = ch_zh;
                        }
                    }
                    continue;
                }
                opt_invalidate_reg(const_bits, copy_bits, copy_src, ub_bits, zero_hi, shift_kind, add_bits, last_mod_pc, mem, a, mod_stamp);
                continue;
            }

            if (op == OP_BOUNDS_CHK) {
                bool ac = (a < OPT_TRACK_REGS) && opt_is_bit(const_bits, a);
                long av = ac ? const_val[a] : 0L;
                bool lc = (c != 0u) || ((b < OPT_TRACK_REGS) && opt_is_bit(const_bits, b));
                long lv = (c != 0u) ? long(imm) : (lc ? const_val[b] : 0L);
                bool eff_const = (c != 0u) || (lc && lv >= 0L && lv <= 2147483647L);
                int eff_imm = (c != 0u) ? imm : int(lv);
                uint sym_a = a;
                int sym_off = 0;
                opt_mem_resolve_sym_idx(mem, last_mod_pc, a, sym_a, sym_off);
                if (ac && lc && av >= 0L && lv > av) {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else if (lc && lv > 0L && a < OPT_TRACK_REGS && opt_is_bit(ub_bits, a) && ub_excl[a] <= as_type<ulong>(lv)) {
                    // Dominating unsigned loop guard proves `(u64)r[a] < (u64)len`!
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else if (opt_mem_has_chk(mem, a, 0, b, eff_imm, eff_const ? 1 : 0) ||
                           (sym_a != a && opt_mem_has_chk(mem, sym_a, sym_off, b, eff_imm, eff_const ? 1 : 0))) {
                    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                } else {
                    if (c == 0u && lc && lv >= 0L && lv <= 2147483647L) {
                        scratch_code[base + pc] = encode_insn(OP_BOUNDS_CHK, a, 0u, 1u, int(lv));
                    }
                    if (!eff_const || eff_imm >= 0) {
                        opt_mem_record_chk(mem, a, 0, b, eff_imm, eff_const ? 1 : 0);
                        if (sym_a != a) {
                            opt_mem_record_chk(mem, sym_a, sym_off, b, eff_imm, eff_const ? 1 : 0);
                        }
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

    // 3a. Loop-invariant OP_ALLOCA hoisting when immediately overwritten by a full `[val; N]` STORE_IDX64 loop.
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
            for (uint j = apc + 1u; j < live; j++) {
                ulong jw = scratch_code[base + j];
                uint jop = opt_op(jw);
                if (jop == OP_JMP || jop == OP_JZ || jop == OP_JNZ || jop == OP_CMP_JZ) {
                    int t = int(j) + opt_imm(jw);
                    if (t >= 0 && uint(t) <= apc) {
                        in_loop = true;
                        break;
                    }
                }
            }
            if (!in_loop) continue;
            bool reg_ok = true;
            for (uint pc = 0u; pc < live; pc++) {
                if (pc == apc) continue;
                ulong w = scratch_code[base + pc];
                uint wop = opt_op(w);
                if (opt_insn_def(w) == aa || (wop == OP_LOAD_HI32 && opt_a(w) == aa)) {
                    reg_ok = false;
                    break;
                }
                if (pc < apc && opt_insn_reads(w, aa)) {
                    reg_ok = false;
                    break;
                }
            }
            if (!reg_ok) continue;
            uchar c_reg[16];
            long  c_val[16];
            uint  c_valid = 0u;
            uint  c_cnt = 0u;
            bool  full_overwrite = false;
            uint  scan_end = min(live, apc + 12u);
            for (uint q = apc + 1u; q < scan_end; q++) {
                ulong qw = scratch_code[base + q];
                uint qop = opt_op(qw);
                uint qa  = opt_a(qw);
                uint qb  = opt_b(qw);
                uint qc  = opt_c(qw);
                int qimm = opt_imm(qw);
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
                                if (excl > 0L && excl * elem_bytes >= long(asz)) {
                                    full_overwrite = true;
                                }
                            }
                        }
                    }
                    break;
                }
                if (opt_is_pure_def(qop) && !opt_insn_reads(qw, aa)) {
                    for (uint ci = 0u; ci < c_cnt; ci++) {
                        if ((c_valid & (1u << ci)) != 0u && uint(c_reg[ci]) == qa) {
                            c_valid &= ~(1u << ci);
                        }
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
                ulong carry = scratch_code[base + apc];
                for (uint i = 0u; i <= apc; i++) {
                    ulong tmp = scratch_code[base + i];
                    scratch_code[base + i] = carry;
                    carry = tmp;
                }
                for (uint new_pc = 1u; new_pc < live; new_pc++) {
                    ulong w = scratch_code[base + new_pc];
                    uint op = opt_op(w);
                    if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
                        uint old_pc = (new_pc <= apc) ? (new_pc - 1u) : new_pc;
                        int old_t = int(old_pc) + opt_imm(w);
                        int new_t = (old_t < int(apc)) ? (old_t + 1)
                            : ((old_t == int(apc)) ? (int(apc) + 1) : old_t);
                        scratch_code[base + new_pc] = encode_insn(op, opt_a(w), opt_b(w), opt_c(w), new_t - int(new_pc));
                    }
                }
                hoisted++;
            }
        }
    }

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

    // 3d. Single-arg OP_CALL dst/arg coalescing (`CALL a = f(b)` -> `CALL b = f(b)` when `b > a`
    // and `a`'s entire live range is a straight-line post-call segment) so `A64_FN_SCRATCH_X0`
    // keeps both arg0 and return value directly in `x0` with ZERO MOVs around `BL`!
    if (live >= 2u && live <= OPT_MAX_FN_INSNS) {
        uint tgt_bits[64];
        for (uint i = 0u; i < 64u; i++) tgt_bits[i] = 0u;
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
                int t = int(pc) + opt_imm(w);
                if (t >= 0 && uint(t) < live) opt_set_bit(tgt_bits, uint(t));
            }
        }
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            uint a = opt_a(w);
            uint b = opt_b(w);
            uint c = opt_c(w);
            int imm = opt_imm(w);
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
                    qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_RET_VOID || qop == OP_TRAP) {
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
                    ulong qw = scratch_code[base + q];
                    uint qop = opt_op(qw);
                    uint qa = opt_a(qw);
                    uint qb = opt_b(qw);
                    uint qc = opt_c(qw);
                    int qimm = opt_imm(qw);
                    switch (qop) {
                        case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_RET:
                            if (qa == a) qa = b;
                            break;
                        case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
                        case OP_LOAD64: case OP_LOAD8: case OP_ADD_IMM:
                        case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
                        case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
                        case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
                        case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT:
                            if (qb == a) qb = b;
                            break;
                        case OP_STORE64: case OP_STORE8:
                            if (qa == a) qa = b;
                            if (qb == a) qb = b;
                            break;
                        case OP_BOUNDS_CHK:
                            if (qa == a) qa = b;
                            if (qc == 0u && qb == a) qb = b;
                            break;
                        case OP_STORE_IDX64:
                            if (qa == a) qa = b;
                            if (qb == a) qb = b;
                            if (qc == a) qc = b;
                            break;
                        case OP_STORE_IDX8:
                            if (qa == a) qa = b;
                            if (qb == a) qb = b;
                            if (qimm == 0 && qc == a) qc = b;
                            break;
                        case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT:
                            if (qb == a) qb = b;
                            if (qc == a) qc = b;
                            if ((as_type<uint>(qimm) & 0xFFu) == a) qimm = int(b);
                            break;
                        case OP_CMP_SELECT: {
                            uint u = as_type<uint>(qimm);
                            uint ql = u & 0xFFu;
                            uint qr = (u >> 8) & 0xFFu;
                            uint qfl = (u >> 16) & 0xFFu;
                            if (qb == a) qb = b;
                            if (qc == a) qc = b;
                            if (ql == a) ql = b;
                            if ((qfl & CMP_FLAG_IMM8) == 0u && qr == a) qr = b;
                            qimm = int(ql | (qr << 8) | (qfl << 16));
                            break;
                        }
                        default:
                            if (qb == a) qb = b;
                            if (qc == a) qc = b;
                            break;
                    }
                    scratch_code[base + q] = encode_insn(qop, qa, qb, qc, qimm);
                }
            }
        }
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
        }
    }

    // 4. Pinned-aware frequency + cross-call liveness guided register compaction.
    ushort loop_lo[16];
    ushort loop_hi[16];
    uint loop_cnt = 0u;
    bool has_user_call = false;
    bool has_call = false;
    for (uint pc = 0u; pc < live; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_CALL) { has_user_call = true; has_call = true; }
        else if (op == OP_EXTERN_CALL) { has_call = true; }
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
            int t = int(pc) + opt_imm(w);
            if (t >= 0 && uint(t) <= pc && loop_cnt < 16u) {
                loop_lo[loop_cnt] = ushort(t);
                loop_hi[loop_cnt] = ushort(pc);
                loop_cnt++;
            }
        }
    }

    uint pinned_bits[8];
    uint used_bits[8];
    ushort reg_weight[256];
    for (uint i = 0u; i < 8u; i++) {
        pinned_bits[i] = 0u;
        used_bits[i] = 0u;
    }
    for (uint r = 0u; r < 256u; r++) {
        reg_weight[r] = 0;
    }
    for (uint r = 0u; r < fn.param_count && r < 256u; r++) {
        opt_set_bit(pinned_bits, r);
        opt_set_bit(used_bits, r);
    }
    for (uint pc = 0u; pc < live; pc++) {
        uint depth = 0u;
        for (uint lk = 0u; lk < loop_cnt; lk++) {
            if (uint(loop_lo[lk]) <= pc && pc <= uint(loop_hi[lk])) {
                depth++;
            }
        }
        uint d = (depth < 3u) ? depth : 3u;
        uint w_pc = 1u << (d * 3u);
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        uint a = opt_a(w);
        uint b = opt_b(w);
        uint c = opt_c(w);
        int imm = opt_imm(w);
        if (op == OP_CALL || op == OP_EXTERN_CALL) {
            if (c >= 2u) {
                for (uint k = 0u; k < c && (b + k) < 256u; k++) {
                    opt_set_bit(pinned_bits, b + k);
                    opt_set_bit(used_bits, b + k);
                    uint s = uint(reg_weight[b + k]) + w_pc;
                    reg_weight[b + k] = ushort(s > 65000u ? 65000u : s);
                }
            } else if (c == 1u) {
                opt_set_bit(used_bits, b);
                uint s = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(s > 65000u ? 65000u : s);
            }
        }
        switch (op) {
            case OP_JMP: case OP_RET_VOID: case OP_TRAP: break;
            case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ:
            case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR: {
                opt_set_bit(used_bits, a);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                break;
            }
            case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
            case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
            case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
            case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
            case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
            case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: {
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                break;
            }
            case OP_BOUNDS_CHK: {
                opt_set_bit(used_bits, a);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                if (c == 0u) {
                    opt_set_bit(used_bits, b);
                    uint sb = uint(reg_weight[b]) + w_pc;
                    reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                }
                break;
            }
            case OP_CMP_JZ: {
                opt_set_bit(used_bits, a);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                if ((c & CMP_FLAG_IMM8) == 0u) {
                    opt_set_bit(used_bits, b);
                    uint sb = uint(reg_weight[b]) + w_pc;
                    reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                }
                break;
            }
            case OP_STORE_IDX8: {
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                if (imm == 0) {
                    opt_set_bit(used_bits, c);
                    uint sc = uint(reg_weight[c]) + w_pc;
                    reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                }
                break;
            }
            case OP_CALL: case OP_EXTERN_CALL: {
                opt_set_bit(used_bits, a);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                break;
            }
            case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT: {
                uint d = as_type<uint>(imm) & 0xFFu;
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); opt_set_bit(used_bits, c); opt_set_bit(used_bits, d);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                uint sc = uint(reg_weight[c]) + w_pc;
                reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                uint sd = uint(reg_weight[d]) + w_pc;
                reg_weight[d] = ushort(sd > 65000u ? 65000u : sd);
                break;
            }
            case OP_CMP_SELECT: {
                uint u = as_type<uint>(imm);
                uint lhs = u & 0xFFu;
                uint rhs = (u >> 8) & 0xFFu;
                uint fl = (u >> 16) & 0xFFu;
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); opt_set_bit(used_bits, c); opt_set_bit(used_bits, lhs);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                uint sc = uint(reg_weight[c]) + w_pc;
                reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                uint sl = uint(reg_weight[lhs]) + w_pc;
                reg_weight[lhs] = ushort(sl > 65000u ? 65000u : sl);
                if ((fl & CMP_FLAG_IMM8) == 0u) {
                    opt_set_bit(used_bits, rhs);
                    uint sr = uint(reg_weight[rhs]) + w_pc;
                    reg_weight[rhs] = ushort(sr > 65000u ? 65000u : sr);
                }
                break;
            }
            default: {
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); opt_set_bit(used_bits, c);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                uint sc = uint(reg_weight[c]) + w_pc;
                reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                break;
            }
        }
    }

    uint cross_mask = 0u;
    uint live_in[64];
    bool liveness_ok = false;
    if (has_call && live <= 64u && max_reg_plus1 <= 32u) {
        for (uint i = 0u; i < live; i++) live_in[i] = 0u;
        bool converged = false;
        for (uint iter = 0u; iter < 16u; iter++) {
            bool changed = false;
            for (uint k = 0u; k < live; k++) {
                uint i = (live - 1u) - k;
                ulong w = scratch_code[base + i];
                uint op = opt_op(w);
                uint a = opt_a(w);
                uint b = opt_b(w);
                uint c = opt_c(w);
                int imm = opt_imm(w);
                uint out = 0u;
                if (op == OP_JMP) {
                    int t = int(i) + imm;
                    if (t >= 0 && uint(t) < live) out |= live_in[uint(t)];
                } else if (op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ) {
                    if (i + 1u < live) out |= live_in[i + 1u];
                    int t = int(i) + imm;
                    if (t >= 0 && uint(t) < live) out |= live_in[uint(t)];
                } else if (op != OP_RET && op != OP_RET_VOID && op != OP_TRAP && i + 1u < live) {
                    out |= live_in[i + 1u];
                }
                uint in_s = out;
                uint d = opt_insn_def(w);
                if (d < 32u) in_s &= ~(1u << d);
                switch (op) {
                    case OP_NOP: case OP_LOAD_IMM: case OP_JMP: case OP_RET_VOID:
                    case OP_ALLOCA: case OP_RODATA_ADDR: case OP_TRAP:
                        break;
                    case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_RET:
                        if (a < 32u) in_s |= (1u << a);
                        break;
                    case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
                    case OP_LOAD64: case OP_LOAD8: case OP_ADD_IMM:
                    case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
                    case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
                    case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
                    case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT:
                        if (b < 32u) in_s |= (1u << b);
                        break;
                    case OP_STORE64: case OP_STORE8:
                        if (a < 32u) in_s |= (1u << a);
                        if (b < 32u) in_s |= (1u << b);
                        break;
                    case OP_BOUNDS_CHK:
                        if (a < 32u) in_s |= (1u << a);
                        if (c == 0u && b < 32u) in_s |= (1u << b);
                        break;
                    case OP_CMP_JZ:
                        if (a < 32u) in_s |= (1u << a);
                        if ((c & CMP_FLAG_IMM8) == 0u && b < 32u) in_s |= (1u << b);
                        break;
                    case OP_STORE_IDX64:
                        if (a < 32u) in_s |= (1u << a);
                        if (b < 32u) in_s |= (1u << b);
                        if (c < 32u) in_s |= (1u << c);
                        break;
                    case OP_STORE_IDX8:
                        if (a < 32u) in_s |= (1u << a);
                        if (b < 32u) in_s |= (1u << b);
                        if (imm == 0 && c < 32u) in_s |= (1u << c);
                        break;
                    case OP_CALL: case OP_EXTERN_CALL:
                        for (uint ak = 0u; ak < c; ak++) {
                            if (b + ak < 32u) in_s |= (1u << (b + ak));
                        }
                        break;
                    case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT: {
                        uint dm = as_type<uint>(imm) & 0xFFu;
                        if (b < 32u) in_s |= (1u << b);
                        if (c < 32u) in_s |= (1u << c);
                        if (dm < 32u) in_s |= (1u << dm);
                        break;
                    }
                    case OP_CMP_SELECT: {
                        uint u = as_type<uint>(imm);
                        uint lhs = u & 0xFFu;
                        uint rhs = (u >> 8) & 0xFFu;
                        uint fl = (u >> 16) & 0xFFu;
                        if (b < 32u) in_s |= (1u << b);
                        if (c < 32u) in_s |= (1u << c);
                        if (lhs < 32u) in_s |= (1u << lhs);
                        if ((fl & CMP_FLAG_IMM8) == 0u && rhs < 32u) in_s |= (1u << rhs);
                        break;
                    }
                    default:
                        if (b < 32u) in_s |= (1u << b);
                        if (c < 32u) in_s |= (1u << c);
                        break;
                }
                if (in_s != live_in[i]) {
                    live_in[i] = in_s;
                    changed = true;
                }
            }
            if (!changed) {
                converged = true;
                break;
            }
        }
        if (converged) {
            liveness_ok = true;
            for (uint i = 0u; i < live; i++) {
                ulong w = scratch_code[base + i];
                uint op = opt_op(w);
                if (op == OP_CALL || op == OP_EXTERN_CALL) {
                    uint a = opt_a(w);
                    uint out = (i + 1u < live) ? live_in[i + 1u] : 0u;
                    uint after = (a < 32u) ? (out & ~(1u << a)) : out;
                    cross_mask |= after;
                }
            }
        }
    }

    uchar remap[256];
    uint compact_max_plus1 = max(fn.param_count, 1u);
    bool any_remapped = false;
    bool use_freq_order = (!has_user_call || liveness_ok);

    if (use_freq_order) {
        uint done_bits[8];
        uint taken_slots[8];
        for (uint i = 0u; i < 8u; i++) {
            done_bits[i] = pinned_bits[i];
            taken_slots[i] = pinned_bits[i];
        }
        uint unpinned_cnt = 0u;
        for (uint r = 0u; r < 256u; r++) {
            remap[r] = uchar(r);
            if (opt_is_bit(used_bits, r)) {
                if (opt_is_bit(pinned_bits, r)) {
                    if (r + 1u > compact_max_plus1) compact_max_plus1 = r + 1u;
                } else {
                    unpinned_cnt++;
                }
            }
        }
        uint next_free = 0u;
        for (uint step = 0u; step < unpinned_cnt; step++) {
            uint best_r = 256u;
            bool best_cross = false;
            uint best_w = 0u;
            for (uint r = 0u; r < 256u; r++) {
                if (!opt_is_bit(used_bits, r) || opt_is_bit(done_bits, r)) continue;
                bool rc = (r < 32u) && (((cross_mask >> r) & 1u) != 0u);
                uint rw = uint(reg_weight[r]);
                if (best_r == 256u || (rc && !best_cross) || (rc == best_cross && rw > best_w)) {
                    best_r = r;
                    best_cross = rc;
                    best_w = rw;
                }
            }
            if (best_r >= 256u) break;
            while (next_free < 256u && opt_is_bit(taken_slots, next_free)) {
                next_free++;
            }
            if (next_free >= 256u) break;
            uint nr = next_free;
            opt_set_bit(done_bits, best_r);
            opt_set_bit(taken_slots, nr);
            next_free++;
            remap[best_r] = uchar(nr);
            if (nr != best_r) any_remapped = true;
            if (nr + 1u > compact_max_plus1) compact_max_plus1 = nr + 1u;
        }
        if (has_user_call) {
            for (uint i = 0u; i < live; i++) {
                ulong w = scratch_code[base + i];
                if (opt_op(w) == OP_CALL) {
                    uint a = opt_a(w);
                    uint b = opt_b(w);
                    uint c = opt_c(w);
                    uint out = (i + 1u < live) ? live_in[i + 1u] : 0u;
                    uint after = (a < 32u) ? (out & ~(1u << a)) : out;
                    uint new_b = (c == 1u) ? uint(remap[b]) : b;
                    for (uint r = 0u; r < 32u; r++) {
                        if (((after >> r) & 1u) != 0u && uint(remap[r]) >= new_b) {
                            use_freq_order = false;
                            break;
                        }
                    }
                    if (!use_freq_order) break;
                }
            }
        }
    }

    if (!use_freq_order) {
        uint mono_pinned[8];
        for (uint i = 0u; i < 8u; i++) mono_pinned[i] = pinned_bits[i];
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            if (opt_op(w) == OP_CALL && opt_c(w) == 1u) {
                opt_set_bit(mono_pinned, opt_b(w));
            }
        }
        uint next_free = 0u;
        compact_max_plus1 = max(fn.param_count, 1u);
        any_remapped = false;
        for (uint r = 0u; r < 256u; r++) {
            if (!opt_is_bit(used_bits, r)) {
                remap[r] = uchar(r);
            } else if (opt_is_bit(mono_pinned, r)) {
                remap[r] = uchar(r);
                if (r + 1u > compact_max_plus1) compact_max_plus1 = r + 1u;
            } else {
                while (next_free < 256u && opt_is_bit(mono_pinned, next_free)) {
                    next_free++;
                }
                uint nr = (next_free < r) ? next_free : r;
                opt_set_bit(mono_pinned, nr);
                if (nr == next_free) next_free++;
                remap[r] = uchar(nr);
                if (nr != r) any_remapped = true;
                if (nr + 1u > compact_max_plus1) compact_max_plus1 = nr + 1u;
            }
        }
    }

    if (any_remapped || compact_max_plus1 < max_reg_plus1) {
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
                case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
                case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
                case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
                case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT:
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
                    if (c == 1u) b = uint(remap[b]);
                    break;
                case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT:
                    a = uint(remap[a]); b = uint(remap[b]); c = uint(remap[c]);
                    imm = int(uint(remap[as_type<uint>(imm) & 0xFFu]));
                    break;
                case OP_CMP_SELECT: {
                    uint u = as_type<uint>(imm);
                    uint lhs = uint(remap[u & 0xFFu]);
                    uint rhs_raw = (u >> 8) & 0xFFu;
                    uint fl = (u >> 16) & 0xFFu;
                    uint rhs = ((fl & CMP_FLAG_IMM8) == 0u) ? uint(remap[rhs_raw]) : rhs_raw;
                    a = uint(remap[a]); b = uint(remap[b]); c = uint(remap[c]);
                    imm = int(lhs | (rhs << 8) | (fl << 16));
                    break;
                }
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
