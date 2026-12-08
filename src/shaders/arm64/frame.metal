// --- Shared Measure / Emit Compound Helpers (guaranteed 100% count parity) ---

inline uint a64_count_load_u32(uint u) {
    return ((u >> 16) == 0u) ? 1u : 2u;
}

inline uint a64_emit_load_u32(device uint* out, uint pos, uint rd, uint u) {
    uint lo16 = u & 0xFFFFu;
    uint hi16 = u >> 16;
    out[pos++] = a64_movz(rd, lo16, 0u);
    if (hi16 != 0u) {
        out[pos++] = a64_movk(rd, hi16, 1u);
    }
    return pos;
}

// Pure-64-bit exact unsigned magic reciprocal `(m, sh)` for `3 <= d <= 0x7FFF_FFFF`
// and all dividends `0 <= n < 2^63`: `floor(n / d) == umulh(n, m) >> sh`.
inline void a64_magic_div63(uint d_raw, thread ulong& out_m, thread uint& out_sh) {
    uint d = (d_raw < 3u) ? 3u : d_raw;
    uint l = 0u;
    uint tmp = d - 1u;
    while (tmp != 0u) {
        tmp >>= 1;
        l++;
    }
    uint sh = l - 1u;
    ulong hi = 1UL << sh;
    ulong d64 = ulong(d);
    ulong t1 = hi << 32;
    ulong q_hi = t1 / d64;
    ulong rem1 = t1 % d64;
    ulong t2 = rem1 << 32;
    ulong q_lo = t2 / d64;
    ulong rem2 = t2 % d64;
    out_m = ((q_hi << 32) | q_lo) + ((rem2 != 0UL) ? 1UL : 0UL);
    out_sh = sh;
}

inline uint a64_count_load_u64(ulong u) {
    uint cnt = 0u;
    for (uint hw = 0u; hw < 4u; hw++) {
        if (((u >> (hw * 16u)) & 0xFFFFUL) != 0UL) {
            cnt++;
        }
    }
    return (cnt > 0u) ? cnt : 1u;
}

inline uint a64_emit_load_u64(device uint* out, uint pos, uint rd, ulong u) {
    bool first = true;
    for (uint hw = 0u; hw < 4u; hw++) {
        uint chunk = uint((u >> (hw * 16u)) & 0xFFFFUL);
        if (chunk != 0u) {
            out[pos++] = first ? a64_movz(rd, chunk, hw) : a64_movk(rd, chunk, hw);
            first = false;
        }
    }
    if (first) {
        out[pos++] = a64_movz(rd, 0u, 0u);
    }
    return pos;
}

inline uint a64_count_load_imm32(int imm) {
    uint u = as_type<uint>(imm);
    if (imm >= 0) {
        return ((u >> 16) == 0u) ? 1u : 2u;
    }
    uint inv = ~u;
    uint inv_lo16 = inv & 0xFFFFu;
    uint inv_hi16 = inv >> 16;
    if (inv_hi16 == 0u || inv_lo16 == 0u) {
        return 1u;
    }
    return 2u;
}

inline uint a64_emit_load_imm32(device uint* out, uint pos, uint rd, int imm) {
    uint u = as_type<uint>(imm);
    if (imm >= 0) {
        uint lo16 = u & 0xFFFFu;
        uint hi16 = u >> 16;
        out[pos++] = a64_movz(rd, lo16, 0u);
        if (hi16 != 0u) {
            out[pos++] = a64_movk(rd, hi16, 1u);
        }
        return pos;
    }
    uint inv = ~u;
    uint inv_lo16 = inv & 0xFFFFu;
    uint inv_hi16 = inv >> 16;
    if (inv_hi16 == 0u) {
        out[pos++] = a64_movn(rd, inv_lo16, 0u);
    } else if (inv_lo16 == 0u) {
        out[pos++] = a64_movn(rd, inv_hi16, 1u);
    } else {
        out[pos++] = a64_movn(rd, inv_hi16, 1u);
        out[pos++] = a64_movk(rd, u & 0xFFFFu, 0u);
    }
    return pos;
}

inline uint a64_count_adjust_sp(uint bytes) {
    if (bytes == 0u) return 0u;
    if (bytes < 4096u) return 1u;
    if ((bytes & 0xFFFu) == 0u && (bytes >> 12) < 4096u) return 1u;
    return a64_count_load_u32(bytes) + 1u;
}

inline uint a64_emit_sub_sp(device uint* out, uint pos, uint bytes, uint tmp) {
    if (bytes == 0u) return pos;
    if (bytes < 4096u) {
        out[pos++] = a64_sub_imm(31u, 31u, bytes, 0u);
        return pos;
    }
    if ((bytes & 0xFFFu) == 0u && (bytes >> 12) < 4096u) {
        out[pos++] = a64_sub_imm(31u, 31u, bytes >> 12, 1u);
        return pos;
    }
    pos = a64_emit_load_u32(out, pos, tmp, bytes);
    out[pos++] = a64_sub_ext_sp(31u, 31u, tmp);
    return pos;
}

inline uint a64_emit_add_sp(device uint* out, uint pos, uint bytes, uint tmp) {
    if (bytes == 0u) return pos;
    if (bytes < 4096u) {
        out[pos++] = a64_add_imm(31u, 31u, bytes, 0u);
        return pos;
    }
    if ((bytes & 0xFFFu) == 0u && (bytes >> 12) < 4096u) {
        out[pos++] = a64_add_imm(31u, 31u, bytes >> 12, 1u);
        return pos;
    }
    pos = a64_emit_load_u32(out, pos, tmp, bytes);
    out[pos++] = a64_add_ext_sp(31u, 31u, tmp);
    return pos;
}

inline uint a64_count_add_imm32_reg(uint dst, uint src, int imm) {
    if (imm == 0) return (dst == src) ? 0u : 1u;
    if (imm > 0 && imm < 4096) return 1u;
    if (imm < 0 && imm > -4096) return 1u;
    return a64_count_load_imm32(imm) + 1u;
}

inline uint a64_emit_add_imm32_reg(device uint* out, uint pos, uint dst, uint src, uint tmp, int imm) {
    if (imm == 0) {
        if (dst != src) out[pos++] = a64_mov_reg(dst, src);
        return pos;
    }
    if (imm > 0 && imm < 4096) {
        out[pos++] = a64_add_imm(dst, src, uint(imm), 0u);
        return pos;
    }
    if (imm < 0 && imm > -4096) {
        out[pos++] = a64_sub_imm(dst, src, uint(-imm), 0u);
        return pos;
    }
    pos = a64_emit_load_imm32(out, pos, tmp, imm);
    out[pos++] = a64_add_reg(dst, src, tmp);
    return pos;
}

inline bool a64_is_scaled_uoff64(int imm) {
    if (imm < 0) return false;
    uint u = uint(imm);
    return ((u & 7u) == 0u) && ((u >> 3) < 4096u);
}

inline bool a64_is_uoff8(int imm) {
    return (imm >= 0) && (uint(imm) < 4096u);
}

inline bool a64_is_simm9(int imm) {
    return (imm >= -256) && (imm <= 255);
}

inline uint a64_alloca_aligned(int imm) {
    uint raw = (imm > 8) ? uint(imm) : 8u;
    return (raw + 15u) & ~15u;
}

// --- Hardware Register Promotion & Frame Helpers ---

inline bool a64_is_leaf_fast(Arm64FnMeta fn) {
    return (fn.max_regs & A64_FN_LEAF_FAST) != 0u;
}

inline bool a64_is_leaf_20(Arm64FnMeta fn) {
    return !a64_is_leaf_fast(fn) && ((fn.max_regs & A64_FN_LEAF_20) != 0u);
}

inline bool a64_is_scratch4(Arm64FnMeta fn) {
    return !a64_is_leaf_fast(fn) && !a64_is_leaf_20(fn) && ((fn.max_regs & A64_FN_SCRATCH4) != 0u);
}

inline uint a64_fn_param_count(Arm64FnMeta fn) {
    return fn.param_count & 0x1FFu;
}

inline bool a64_is_fp_reg(Arm64FnMeta fn, uint r) {
    return r < 20u && (((fn.param_count >> 9) >> r) & 1u) != 0u;
}

inline uint a64_fp_hw_reg(uint r) {
    return (r < 6u) ? (2u + r) : (16u + (r - 6u));
}

inline uint a64_fn_eff_regs(Arm64FnMeta fn) {
    uint mr = fn.max_regs & 0xFFFFu;
    uint pc = a64_fn_param_count(fn);
    uint regs = (mr > pc) ? mr : pc;
    if (regs < 1u) regs = 1u;
    if (regs > 256u) regs = 256u;
    return regs;
}

inline uint a64_fn_callee_hw(Arm64FnMeta fn) {
    if (a64_is_leaf_fast(fn)) return 0u;
    uint regs = a64_fn_eff_regs(fn);
    if (a64_is_leaf_20(fn)) {
        if (regs <= 15u) return 0u;
        return (regs <= 25u) ? (regs - 15u) : 9u;
    }
    if (a64_is_scratch4(fn)) {
        uint c = (fn.max_regs >> A64_FN_CALLEE_HW_SHIFT) & 0xFu;
        if (c > 10u) c = 10u;
        return (c < regs) ? c : regs;
    }
    return (regs < 8u) ? regs : 8u;
}

inline uint a64_fn_spill_base(Arm64FnMeta fn) {
    if (a64_is_leaf_fast(fn)) return 15u;
    if (a64_is_leaf_20(fn)) return (a64_fn_eff_regs(fn) <= 25u) ? 25u : 24u;
    if (a64_is_scratch4(fn)) return a64_fn_callee_hw(fn) + 7u;
    return 8u;
}

inline bool a64_fn_needs_x19(Arm64FnMeta fn) {
    return a64_fn_eff_regs(fn) > a64_fn_spill_base(fn);
}

inline uint a64_fn_hw_pairs(Arm64FnMeta fn) {
    uint hw = a64_fn_callee_hw(fn);
    if (a64_fn_needs_x19(fn)) {
        uint c8 = (hw < 8u) ? hw : 8u;
        return (c8 + 1u) >> 1;
    }
    return (hw + 1u) >> 1; // 0..5 pairs: x20..x27 plus optional (x28, x19)
}

inline uint a64_fn_spill_bytes(Arm64FnMeta fn) {
    uint regs = a64_fn_eff_regs(fn);
    uint sb = a64_fn_spill_base(fn);
    if (regs <= sb) return 0u;
    return ((regs - sb) * 8u + 15u) & ~15u;
}

inline bool a64_fn_fixed_sp(Arm64FnMeta fn) {
    return !a64_fn_needs_x19(fn) && ((fn.max_regs & A64_FN_NO_ALLOCA) != 0u);
}

inline bool a64_fn_leaf_no_fp_lr(Arm64FnMeta fn) {
    return a64_is_leaf_20(fn) && a64_fn_fixed_sp(fn) && (a64_fn_hw_pairs(fn) > 0u);
}

inline uint a64_fn_hw_base_slots(Arm64FnMeta fn) {
    if (a64_fn_leaf_no_fp_lr(fn)) return 0u;
    return a64_fn_needs_x19(fn) ? 4u : 2u; // [x29+32] if x19 saved else [x29+16]
}

inline uint a64_fn_save_slots(Arm64FnMeta fn) {
    return a64_fn_hw_base_slots(fn) + a64_fn_hw_pairs(fn) * 2u; // 2..12 slots (16..96B)
}

inline bool a64_is_hw(Arm64FnMeta fn, uint r) {
    return r < a64_fn_spill_base(fn);
}

inline uint a64_hw_reg(Arm64FnMeta fn, uint r) {
    if (a64_is_leaf_fast(fn)) {
        return (r < 9u) ? r : (r + 3u); // r0..r8 -> x0..x8, r9..r14 -> x12..x17
    }
    if (a64_is_leaf_20(fn)) {
        if (r < 9u) return r;           // r0..r8   -> x0..x8
        if (r < 15u) return r + 3u;     // r9..r14  -> x12..x17
        if (r < 23u) return 20u + (r - 15u); // r15..r22 -> x20..x27
        if (r == 23u) return 28u;       // r23      -> x28
        return 19u;                     // r24      -> x19 (zero-spill LEAF_25)
    }
    if (a64_is_scratch4(fn)) {
        uint c = a64_fn_callee_hw(fn);
        if (r < c) return (r < 8u) ? (20u + r) : ((r == 8u) ? 28u : 19u);
        if ((fn.max_regs & A64_FN_SCRATCH_X0) != 0u) {
            return (r == c) ? 0u : (12u + (r - c - 1u));
        }
        uint k = r - c;
        return (k < 6u) ? (12u + k) : 8u; // rC..C+5 -> x12..x17, r(C+6) -> x8
    }
    return 20u + r;
}

inline uint a64_count_load_vr(Arm64FnMeta fn, uint r) {
    return a64_is_hw(fn, r) ? 0u : 1u;
}

inline uint a64_count_store_vr(Arm64FnMeta fn, uint r) {
    return a64_is_hw(fn, r) ? 0u : 1u;
}

inline uint a64_dst_vr(Arm64FnMeta fn, uint r, uint tmp) {
    return a64_is_hw(fn, r) ? a64_hw_reg(fn, r) : tmp;
}

inline uint a64_emit_load_vr(device uint* out, thread uint& pos, Arm64FnMeta fn, uint r, uint tmp) {
    if (a64_is_hw(fn, r)) return a64_hw_reg(fn, r);
    out[pos++] = a64_ldr_uoff(tmp, 19u, r - a64_fn_spill_base(fn));
    return tmp;
}

inline void a64_emit_store_vr(device uint* out, thread uint& pos, Arm64FnMeta fn, uint r, uint val_reg) {
    if (!a64_is_hw(fn, r)) {
        out[pos++] = a64_str_uoff(val_reg, 19u, r - a64_fn_spill_base(fn));
    }
}

inline uint a64_count_load_fp(Arm64FnMeta fn, uint r) {
    return a64_is_fp_reg(fn, r) ? 0u : (a64_count_load_vr(fn, r) + 1u);
}

inline uint a64_count_store_fp(Arm64FnMeta fn, uint r) {
    return a64_is_fp_reg(fn, r) ? 0u : (1u + a64_count_store_vr(fn, r));
}

inline uint a64_dst_fp(Arm64FnMeta fn, uint r, uint d_tmp) {
    return a64_is_fp_reg(fn, r) ? a64_fp_hw_reg(r) : d_tmp;
}

inline uint a64_emit_load_fp(device uint* out, thread uint& pos, Arm64FnMeta fn, uint r, uint d_tmp, uint gpr_tmp) {
    if (a64_is_fp_reg(fn, r)) return a64_fp_hw_reg(r);
    uint rb = a64_emit_load_vr(out, pos, fn, r, gpr_tmp);
    out[pos++] = a64_fmov_d_x(d_tmp, rb);
    return d_tmp;
}

inline void a64_emit_store_fp(device uint* out, thread uint& pos, Arm64FnMeta fn, uint r, uint d_val) {
    if (!a64_is_fp_reg(fn, r)) {
        uint ra = a64_dst_vr(fn, r, 9u);
        out[pos++] = a64_fmov_x_d(ra, d_val);
        a64_emit_store_vr(out, pos, fn, r, ra);
    }
}

inline uint a64_cmp_cond_to_a64(uint c_flags) {
    uint cc = c_flags & 7u;
    bool uns = (c_flags & CMP_FLAG_UNSIGNED) != 0u;
    if (cc == CMP_COND_EQ) return A64_COND_EQ;
    if (cc == CMP_COND_NE) return A64_COND_NE;
    if (uns) {
        if (cc == CMP_COND_LT) return A64_COND_LO;
        if (cc == CMP_COND_GE) return A64_COND_HS;
        if (cc == CMP_COND_LE) return A64_COND_LS;
        return A64_COND_HI;
    }
    if (cc == CMP_COND_LT) return A64_COND_LT;
    if (cc == CMP_COND_GE) return A64_COND_GE;
    if (cc == CMP_COND_LE) return A64_COND_LE;
    return A64_COND_GT;
}

inline uint a64_cmp_float_jump_cond(uint c_flags) {
    uint cc = c_flags & 7u;
    bool is_jnz = (c_flags & CMP_FLAG_JNZ) != 0u;
    if (is_jnz) {
        if (cc == CMP_COND_EQ) return A64_COND_EQ;
        if (cc == CMP_COND_NE) return A64_COND_NE;
        if (cc == CMP_COND_LT) return A64_COND_MI;
        if (cc == CMP_COND_GE) return A64_COND_GE;
        if (cc == CMP_COND_LE) return A64_COND_LS;
        return A64_COND_GT;
    }
    if (cc == CMP_COND_EQ) return A64_COND_NE;
    if (cc == CMP_COND_NE) return A64_COND_EQ;
    if (cc == CMP_COND_LT) return A64_COND_PL;
    if (cc == CMP_COND_GE) return A64_COND_LT;
    if (cc == CMP_COND_LE) return A64_COND_HI;
    return A64_COND_LE;
}

inline bool a64_is_cmp_jz_cbz(uint c, uint b, bool short_br) {
    return short_br
        && ((c & (CMP_FLAG_FLOAT | CMP_FLAG_IMM_SH12)) == 0u)
        && ((c & CMP_FLAG_IMM8) != 0u)
        && (b == 0u)
        && (((c & 7u) == CMP_COND_EQ) || ((c & 7u) == CMP_COND_NE));
}

inline uint a64_count_prologue(Arm64FnMeta fn) {
    if (a64_is_leaf_fast(fn)) return 0u;
    if (a64_fn_leaf_no_fp_lr(fn)) return a64_fn_hw_pairs(fn);
    bool leaf20 = a64_is_leaf_20(fn);
    bool needs_x19 = a64_fn_needs_x19(fn);
    bool fixed_sp = a64_fn_fixed_sp(fn);
    uint hw_pairs = a64_fn_hw_pairs(fn);
    uint spill_bytes = a64_fn_spill_bytes(fn);
    uint pcnt = a64_fn_param_count(fn);
    uint reg_args = leaf20 ? 0u : ((pcnt < 8u) ? pcnt : 8u);
    uint stack_args = leaf20 ? 0u : ((pcnt > 8u) ? (pcnt - 8u) : 0u);
    uint param_movs = 0u;
    for (uint i = 0u; i < reg_args; i++) {
        if (a64_hw_reg(fn, i) != i) param_movs++;
    }
    uint words = (fixed_sp ? 1u : 2u) + hw_pairs + param_movs + stack_args * 2u;
    if (needs_x19) {
        words += 2u + a64_count_adjust_sp(spill_bytes);
    }
    return words;
}

inline uint a64_emit_prologue(device uint* out, uint pos, Arm64FnMeta fn) {
    if (a64_is_leaf_fast(fn)) return pos;
    if (a64_fn_leaf_no_fp_lr(fn)) {
        uint hw_pairs = a64_fn_hw_pairs(fn);
        uint save_slots = a64_fn_save_slots(fn);
        out[pos++] = a64_stp_pre(20u, 21u, 31u, -int(save_slots));
        for (uint p = 1u; p < hw_pairs; p++) {
            uint r0 = (p < 4u) ? (20u + p * 2u) : 28u;
            uint r1 = (p < 4u) ? (21u + p * 2u) : 19u;
            out[pos++] = a64_stp_off(r0, r1, 31u, int(p * 2u));
        }
        return pos;
    }
    bool leaf20 = a64_is_leaf_20(fn);
    bool needs_x19 = a64_fn_needs_x19(fn);
    bool fixed_sp = a64_fn_fixed_sp(fn);
    uint hw_pairs = a64_fn_hw_pairs(fn);
    uint hw_base = a64_fn_hw_base_slots(fn);
    uint save_slots = a64_fn_save_slots(fn);
    uint spill_bytes = a64_fn_spill_bytes(fn);
    uint frame_base = fixed_sp ? 31u : 29u;

    out[pos++] = a64_stp_pre(29u, 30u, 31u, -int(save_slots)); // STP x29, x30, [sp, #-save_bytes]!
    if (!fixed_sp) {
        out[pos++] = a64_mov_sp(29u, 31u);                     // MOV x29, sp
    }
    if (needs_x19) {
        out[pos++] = (a64_fn_callee_hw(fn) > 8u)
            ? a64_stp_off(19u, 28u, 29u, 2)
            : a64_str_uoff(19u, 29u, 2u);
    }
    for (uint p = 0u; p < hw_pairs; p++) {
        uint r0 = (p < 4u) ? (20u + p * 2u) : 28u;
        uint r1 = (p < 4u) ? (21u + p * 2u) : 19u;
        out[pos++] = a64_stp_off(r0, r1, frame_base, int(hw_base + p * 2u));
    }
    if (needs_x19) {
        pos = a64_emit_sub_sp(out, pos, spill_bytes, 9u);      // SUB sp, sp, #spill_bytes
        out[pos++] = a64_mov_sp(19u, 31u);                     // MOV x19, sp
    }
    if (!leaf20) {
        uint pcnt = a64_fn_param_count(fn);
        uint reg_args = (pcnt < 8u) ? pcnt : 8u;
        for (uint i = 0u; i < reg_args; i++) {
            uint dst = a64_hw_reg(fn, i);
            if (dst != i) {
                out[pos++] = a64_mov_reg(dst, i);              // MOV hw(i), x_i
            }
        }
        if (pcnt > 8u) {
            uint stack_args = pcnt - 8u;
            for (uint j = 0u; j < stack_args; j++) {
                out[pos++] = a64_ldr_uoff(9u, 29u, save_slots + j); // LDR x9, [x29, #(save_bytes + j*8)]
                out[pos++] = a64_str_uoff(9u, 19u, j);              // STR x9, [x19, #j*8]
            }
        }
    }
    return pos;
}

inline uint a64_count_epilogue(Arm64FnMeta fn, uint op, uint a) {
    if (a64_is_leaf_fast(fn)) {
        if (op == OP_RET && !a64_is_fp_reg(fn, a) && a == 0u) return 1u; // RET (result already in x0!)
        return 2u;                                                       // MOV/FMOV x0 + RET
    }
    uint hw_pairs = a64_fn_hw_pairs(fn);
    uint ret_w = (op == OP_RET && !a64_is_fp_reg(fn, a) && a64_is_hw(fn, a) && a64_hw_reg(fn, a) == 0u) ? 0u : 1u;
    if (a64_fn_leaf_no_fp_lr(fn)) return 1u + ret_w + hw_pairs;
    uint x19_w = a64_fn_needs_x19(fn) ? 1u : 0u;
    uint sp_w = a64_fn_fixed_sp(fn) ? 0u : 1u;
    return 2u + ret_w + sp_w + hw_pairs + x19_w;
}

inline uint a64_emit_epilogue(device uint* out, uint pos, Arm64FnMeta fn, uint op, uint a) {
    if (a64_is_leaf_fast(fn)) {
        if (op == OP_RET) {
            if (a64_is_fp_reg(fn, a)) {
                out[pos++] = a64_fmov_x_d(0u, a64_fp_hw_reg(a));
            } else {
                uint ra = a64_hw_reg(fn, a);
                if (ra != 0u) out[pos++] = a64_mov_reg(0u, ra);
            }
        } else {
            out[pos++] = a64_movz(0u, 0u, 0u);
        }
        out[pos++] = a64_ret();
        return pos;
    }
    bool needs_x19 = a64_fn_needs_x19(fn);
    bool fixed_sp = a64_fn_fixed_sp(fn);
    uint hw_pairs = a64_fn_hw_pairs(fn);
    uint hw_base = a64_fn_hw_base_slots(fn);
    uint save_slots = a64_fn_save_slots(fn);
    uint frame_base = fixed_sp ? 31u : 29u;

    if (op == OP_RET) {
        if (a64_is_fp_reg(fn, a)) {
            out[pos++] = a64_fmov_x_d(0u, a64_fp_hw_reg(a));
        } else if (a64_is_hw(fn, a)) {
            uint ra = a64_hw_reg(fn, a);
            if (ra != 0u) out[pos++] = a64_mov_reg(0u, ra);
        } else {
            out[pos++] = a64_ldr_uoff(0u, 19u, a - a64_fn_spill_base(fn));
        }
    } else {
        out[pos++] = a64_movz(0u, 0u, 0u);
    }
    if (a64_fn_leaf_no_fp_lr(fn)) {
        for (uint p = 1u; p < hw_pairs; p++) {
            uint r0 = (p < 4u) ? (20u + p * 2u) : 28u;
            uint r1 = (p < 4u) ? (21u + p * 2u) : 19u;
            out[pos++] = a64_ldp_off(r0, r1, 31u, int(p * 2u));
        }
        out[pos++] = a64_ldp_post(20u, 21u, 31u, int(save_slots));
        out[pos++] = a64_ret();
        return pos;
    }
    if (!fixed_sp) {
        out[pos++] = a64_mov_sp(31u, 29u);                     // MOV sp, x29 (reclaims spill + allocas)
    }
    for (uint p = 0u; p < hw_pairs; p++) {
        uint r0 = (p < 4u) ? (20u + p * 2u) : 28u;
        uint r1 = (p < 4u) ? (21u + p * 2u) : 19u;
        out[pos++] = a64_ldp_off(r0, r1, frame_base, int(hw_base + p * 2u));
    }
    if (needs_x19) {
        out[pos++] = (a64_fn_callee_hw(fn) > 8u)
            ? a64_ldp_off(19u, 28u, 29u, 2)
            : a64_ldr_uoff(19u, 29u, 2u);
    }
    out[pos++] = a64_ldp_post(29u, 30u, 31u, int(save_slots)); // LDP x29, x30, [sp], #save_bytes
    out[pos++] = a64_ret();
    return pos;
}

// Upper-bound binary search: find last function `f` with `fn_metas[f].pc <= gid`.
inline uint a64_find_fn(device const Arm64FnMeta* fn_metas, uint num_fns, uint gid) {
    uint lo = 0u;
    uint hi = num_fns;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (fn_metas[mid].pc <= gid) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo > 0u) ? (lo - 1u) : 0xFFFFFFFFu;
}

