// mode: 0 = starts_with, 1 = ends_with, 2 = contains
__attribute__((noinline))
static uchar fe_emit_seq_pred(
    thread FeState& st,
    uchar           obj_ptr,
    uchar           obj_len,
    uchar           pat_ptr,
    uchar           pat_len,
    uint            mode,
    bool            is_u8
) {
    uchar r_res  = fe_alloc_temp(st);
    uchar r_base = fe_alloc_temp(st);
    uchar r_i    = fe_alloc_temp(st);
    uchar r_cmp  = fe_alloc_temp(st);
    uchar r_e1   = fe_alloc_temp(st);
    uchar r_e2   = fe_alloc_temp(st);

    if (mode == 0u || mode == 1u) {
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(obj_len), uint(pat_len), 0));
        uint j_short = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        if (mode == 0u) {
            fe_emit(st, encode_insn(OP_MOV, uint(r_base), uint(obj_ptr), 0u, 0));
        } else {
            fe_emit(st, encode_insn(OP_SUB, uint(r_base), uint(obj_len), uint(pat_len), 0));
            if (!is_u8) {
                fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_base), uint(r_base), 0u, 3));
            }
            fe_emit(st, encode_insn(OP_ADD, uint(r_base), uint(obj_ptr), uint(r_base), 0));
        }
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
        uint loop_pc = st.pc;
        fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(pat_len), 0));
        uint j_hit = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        if (is_u8) {
            fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_e1), uint(r_base), uint(r_i), 0));
            fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_e2), uint(pat_ptr), uint(r_i), 0));
        } else {
            fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_e1), uint(r_base), uint(r_i), 0));
            fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_e2), uint(pat_ptr), uint(r_i), 0));
        }
        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_e1), uint(r_e2), 0));
        uint j_ne = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(loop_pc) - int(st.pc)));
        fe_patch_jmp(st, j_hit, st.pc);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
        fe_patch_jmp(st, j_short, st.pc);
        fe_patch_jmp(st, j_ne, st.pc);
        return r_res;
    }

    // mode == 2u: `contains`
    uchar r_s   = fe_alloc_temp(st);
    uchar r_lim = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
    uint j_empty_pat = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(pat_len), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(obj_len), uint(pat_len), 0));
    uint j_short2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_lim), uint(obj_len), uint(pat_len), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_s), 0u, 0u, 0));
    uint outer_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_s), uint(r_lim), 0));
    uint j_not_found = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    if (is_u8) {
        fe_emit(st, encode_insn(OP_ADD, uint(r_base), uint(obj_ptr), uint(r_s), 0));
    } else {
        fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_base), uint(r_s), 0u, 3));
        fe_emit(st, encode_insn(OP_ADD, uint(r_base), uint(obj_ptr), uint(r_base), 0));
    }
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    uint inner_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(pat_len), 0));
    uint j_found = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    if (is_u8) {
        fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_e1), uint(r_base), uint(r_i), 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_e2), uint(pat_ptr), uint(r_i), 0));
    } else {
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_e1), uint(r_base), uint(r_i), 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_e2), uint(pat_ptr), uint(r_i), 0));
    }
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_e1), uint(r_e2), 0));
    uint j_next_s = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(inner_pc) - int(st.pc)));
    fe_patch_jmp(st, j_next_s, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_s), uint(r_s), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(outer_pc) - int(st.pc)));
    fe_patch_jmp(st, j_found, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
    fe_patch_jmp(st, j_empty_pat, st.pc);
    fe_patch_jmp(st, j_short2, st.pc);
    fe_patch_jmp(st, j_not_found, st.pc);
    return r_res;
}

// Narrow a 64-bit integer register to exact width for `u8`, `u32`, `i32`.
inline void fe_emit_int_narrow(thread FeState& st, uchar reg, TypeDesc ty) {
    if (ty.kind == FE_TY_U8) {
        fe_emit(st, encode_insn(OP_AND_MASK, uint(reg), uint(reg), 0u, 8));
    } else if (ty.kind == FE_TY_U32) {
        fe_emit(st, encode_insn(OP_AND_MASK, uint(reg), uint(reg), 0u, 32));
    } else if (ty.kind == FE_TY_I32) {
        fe_emit(st, encode_insn(OP_SHL_IMM, uint(reg), uint(reg), 0u, 32));
        fe_emit(st, encode_insn(OP_SHR_IMM, uint(reg), uint(reg), 0u, 32));
    }
}

// Bounds-checked in-place swap `seq.swap(a, b)` for `u8`, 8B scalars, and aggregate elements.
__attribute__((noinline))
static void fe_emit_seq_swap(
    thread FeState& st,
    uchar           hdr_reg,
    uchar           idx_a,
    uchar           idx_b,
    uint            esz,
    bool            is_u8
) {
    uint need = max(uint(hdr_reg), max(uint(idx_a), uint(idx_b))) + 1u;
    if (st.temp_top < need) st.temp_top = need;
    uchar r_ptr = fe_alloc_temp(st);
    uchar r_len = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(hdr_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(hdr_reg), 0u, 8));
    fe_emit_bounds_check_reg(st, idx_a, r_len);
    fe_emit_bounds_check_reg(st, idx_b, r_len);
    if (is_u8) {
        uchar pa = fe_alloc_temp(st);
        uchar pb = fe_alloc_temp(st);
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ADD, uint(pa), uint(r_ptr), uint(idx_a), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pb), uint(r_ptr), uint(idx_b), 0));
        fe_emit(st, encode_insn(OP_LOAD8, uint(va), uint(pa), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD8, uint(vb), uint(pb), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(pa), uint(vb), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(pb), uint(va), 0u, 0));
    } else if (esz == 8u) {
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(va), uint(r_ptr), uint(idx_a), 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(vb), uint(r_ptr), uint(idx_b), 0));
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(idx_a), uint(vb), 0));
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(idx_b), uint(va), 0));
    } else {
        uchar r_sz = fe_alloc_temp(st);
        uchar pa = fe_alloc_temp(st);
        uchar pb = fe_alloc_temp(st);
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
        fe_emit(st, encode_insn(OP_MUL, uint(pa), uint(idx_a), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pa), uint(r_ptr), uint(pa), 0));
        fe_emit(st, encode_insn(OP_MUL, uint(pb), uint(idx_b), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pb), uint(r_ptr), uint(pb), 0));
        uint qwords = (esz + 7u) >> 3;
        for (uint qi = 0u; qi < qwords; qi++) {
            int off = int(qi * 8u);
            fe_emit(st, encode_insn(OP_LOAD64, uint(va), uint(pa), 0u, off));
            fe_emit(st, encode_insn(OP_LOAD64, uint(vb), uint(pb), 0u, off));
            fe_emit(st, encode_insn(OP_STORE64, uint(pa), uint(vb), 0u, off));
            fe_emit(st, encode_insn(OP_STORE64, uint(pb), uint(va), 0u, off));
        }
    }
}

// In-place reverse of half-open range `[r_lo_in, r_hi_excl)` in `r_ptr` for `u8`, 8B scalars, and aggregates.
__attribute__((noinline))
static void fe_emit_seq_reverse_range(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_lo_in,
    uchar           r_hi_excl,
    uint            esz,
    bool            is_u8
) {
    uint need = max(uint(r_ptr), max(uint(r_lo_in), uint(r_hi_excl))) + 1u;
    if (st.temp_top < need) st.temp_top = need;
    uchar saved_top = uchar(st.temp_top);
    uchar r_lo  = fe_alloc_temp(st);
    uchar r_hi  = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_MOV, uint(r_lo), uint(r_lo_in), 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_hi), uint(r_hi_excl), 0u, -1));
    uint lpc = st.pc;
    fe_emit(st, encode_insn(OP_LT, uint(r_cmp), uint(r_lo), uint(r_hi), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    if (is_u8) {
        uchar pa = fe_alloc_temp(st);
        uchar pb = fe_alloc_temp(st);
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ADD, uint(pa), uint(r_ptr), uint(r_lo), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pb), uint(r_ptr), uint(r_hi), 0));
        fe_emit(st, encode_insn(OP_LOAD8, uint(va), uint(pa), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD8, uint(vb), uint(pb), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(pa), uint(vb), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(pb), uint(va), 0u, 0));
    } else if (esz == 8u) {
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(va), uint(r_ptr), uint(r_lo), 0));
        fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(vb), uint(r_ptr), uint(r_hi), 0));
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(r_lo), uint(vb), 0));
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(r_hi), uint(va), 0));
    } else {
        uchar r_sz = fe_alloc_temp(st);
        uchar pa = fe_alloc_temp(st);
        uchar pb = fe_alloc_temp(st);
        uchar va = fe_alloc_temp(st);
        uchar vb = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
        fe_emit(st, encode_insn(OP_MUL, uint(pa), uint(r_lo), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pa), uint(r_ptr), uint(pa), 0));
        fe_emit(st, encode_insn(OP_MUL, uint(pb), uint(r_hi), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(pb), uint(r_ptr), uint(pb), 0));
        uint qwords = (esz + 7u) >> 3;
        for (uint qi = 0u; qi < qwords; qi++) {
            int off = int(qi * 8u);
            fe_emit(st, encode_insn(OP_LOAD64, uint(va), uint(pa), 0u, off));
            fe_emit(st, encode_insn(OP_LOAD64, uint(vb), uint(pb), 0u, off));
            fe_emit(st, encode_insn(OP_STORE64, uint(pa), uint(vb), 0u, off));
            fe_emit(st, encode_insn(OP_STORE64, uint(pb), uint(va), 0u, off));
        }
    }
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_lo), uint(r_lo), 0u, 1));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_hi), uint(r_hi), 0u, -1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lpc) - int(st.pc)));
    fe_patch_jmp(st, j_done, st.pc);
    st.temp_top = uint(saved_top);
}

// In-place reverse `seq.reverse()` for `u8`, 8B scalars, and aggregate elements.
__attribute__((noinline))
static void fe_emit_seq_reverse(
    thread FeState& st,
    uchar           hdr_reg,
    uint            esz,
    bool            is_u8
) {
    if (st.temp_top < uint(hdr_reg) + 1u) st.temp_top = uint(hdr_reg) + 1u;
    uchar r_ptr = fe_alloc_temp(st);
    uchar r_len = fe_alloc_temp(st);
    uchar r_z   = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(hdr_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(hdr_reg), 0u, 8));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    fe_emit_seq_reverse_range(st, r_ptr, r_z, r_len, esz, is_u8);
}

// In-place `seq.rotate_left(k)` / `seq.rotate_right(k)` via 3-reversal algorithm (O(n), O(1) space).
__attribute__((noinline))
static void fe_emit_seq_rotate(
    thread FeState& st,
    uchar           hdr_reg,
    uchar           k_reg,
    uint            esz,
    bool            is_u8,
    bool            is_right
) {
    uint need = max(uint(hdr_reg), uint(k_reg)) + 1u;
    if (st.temp_top < need) st.temp_top = need;
    uchar r_ptr = fe_alloc_temp(st);
    uchar r_len = fe_alloc_temp(st);
    uchar r_ok  = fe_alloc_temp(st);
    uchar r_mid = fe_alloc_temp(st);
    uchar r_z   = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(hdr_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(hdr_reg), 0u, 8));
    // Bounds check: `k <= len` (Rust panics if `k > len`)
    fe_emit(st, encode_insn(OP_ULE, uint(r_ok), uint(k_reg), uint(r_len), 0));
    fe_emit(st, encode_insn(OP_JNZ, uint(r_ok), 0u, 0u, 2));
    fe_emit(st, encode_insn(OP_TRAP, 0u, 0u, 0u, TRAP_BOUNDS));
    if (is_right) {
        fe_emit(st, encode_insn(OP_SUB, uint(r_mid), uint(r_len), uint(k_reg), 0));
    } else {
        fe_emit(st, encode_insn(OP_MOV, uint(r_mid), uint(k_reg), 0u, 0));
    }
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    // Skip if mid == 0 || mid == len
    uint j_zero = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_mid), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_ok), uint(r_mid), uint(r_len), 0));
    uint j_full = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_ok), 0u, 0u, 0));
    fe_emit_seq_reverse_range(st, r_ptr, r_z, r_mid, esz, is_u8);
    fe_emit_seq_reverse_range(st, r_ptr, r_mid, r_len, esz, is_u8);
    fe_emit_seq_reverse_range(st, r_ptr, r_z, r_len, esz, is_u8);
    fe_patch_jmp(st, j_zero, st.pc);
    fe_patch_jmp(st, j_full, st.pc);
}

// In-place fill `seq.fill(val)` for `u8`, 8B scalars, and aggregate elements.
__attribute__((noinline))
static void fe_emit_seq_fill(
    thread FeState& st,
    uchar           hdr_reg,
    uchar           val_reg,
    uint            esz,
    bool            is_u8
) {
    uint need = max(uint(hdr_reg), uint(val_reg)) + 1u;
    if (st.temp_top < need) st.temp_top = need;
    uchar r_ptr = fe_alloc_temp(st);
    uchar r_len = fe_alloc_temp(st);
    uchar r_i   = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(hdr_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(hdr_reg), 0u, 8));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    uint lpc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_len), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    if (is_u8) {
        uchar p = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ADD, uint(p), uint(r_ptr), uint(r_i), 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(p), uint(val_reg), 0u, 0));
    } else if (esz == 8u) {
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(r_i), uint(val_reg), 0));
    } else {
        uchar r_sz = fe_alloc_temp(st);
        uchar p = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
        fe_emit(st, encode_insn(OP_MUL, uint(p), uint(r_i), uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(p), uint(r_ptr), uint(p), 0));
        fe_emit_memcpy_qwords(st, p, 0u, val_reg, 0u, esz);
    }
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lpc) - int(st.pc)));
    fe_patch_jmp(st, j_done, st.pc);
}

// Emit bit manipulation intrinsics (`op_kind`: 0=count_ones, 1=leading_zeros, 2=trailing_zeros, 3=swap_bytes).
__attribute__((noinline))
static void fe_emit_bit_intrinsic(
    thread FeState& st,
    uchar           dst,
    uchar           src_r,
    TypeDesc        ty,
    uint            op_kind
) {
    uint need = max(uint(dst), uint(src_r)) + 1u;
    if (st.temp_top < need) st.temp_top = need;
    uint bits = (ty.kind == FE_TY_U8) ? 8u : ((ty.kind == FE_TY_U32 || ty.kind == FE_TY_I32) ? 32u : 64u);
    if (op_kind == 0u) {
        // count_ones -> hardware SIMD CNT + ADDV
        if (bits == 8u) {
            uchar r_x = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_AND_MASK, uint(r_x), uint(src_r), 0u, 8));
            fe_emit(st, encode_insn(OP_POPCNT, uint(dst), uint(r_x), 1u, 0));
        } else {
            fe_emit(st, encode_insn(OP_POPCNT, uint(dst), uint(src_r), (bits == 32u) ? 1u : 0u, 0));
        }
    } else if (op_kind == 1u) {
        // leading_zeros -> 1-insn hardware ARM64 CLZ
        if (bits == 8u) {
            uchar r_x = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_AND_MASK, uint(r_x), uint(src_r), 0u, 8));
            fe_emit(st, encode_insn(OP_CLZ, uint(dst), uint(r_x), 1u, 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(dst), uint(dst), 0u, -24));
        } else {
            fe_emit(st, encode_insn(OP_CLZ, uint(dst), uint(src_r), (bits == 32u) ? 1u : 0u, 0));
        }
    } else if (op_kind == 2u) {
        // trailing_zeros -> 2-insn hardware ARM64 RBIT + CLZ
        if (bits == 8u) {
            uchar r_x = fe_alloc_temp(st);
            uchar r_m = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_AND_MASK, uint(r_x), uint(src_r), 0u, 8));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_m), 0u, 0u, 256));
            fe_emit(st, encode_insn(OP_BIT_OR, uint(r_x), uint(r_x), uint(r_m), 0));
            fe_emit(st, encode_insn(OP_CTZ, uint(dst), uint(r_x), 1u, 0));
        } else {
            fe_emit(st, encode_insn(OP_CTZ, uint(dst), uint(src_r), (bits == 32u) ? 1u : 0u, 0));
        }
    } else {
        // swap_bytes -> 1-insn hardware ARM64 REV
        if (bits == 8u) {
            fe_emit(st, encode_insn(OP_AND_MASK, uint(dst), uint(src_r), 0u, 8));
        } else {
            fe_emit(st, encode_insn(OP_BSWAP, uint(dst), uint(src_r), (bits == 32u) ? 1u : 0u, 0));
            if (ty.kind == FE_TY_I32) {
                fe_emit_int_narrow(st, dst, ty);
            }
        }
    }
}

// Exact saturating_add / saturating_sub for `u8`, `u32`, `u64`, `i32`, `i64`.
__attribute__((noinline))
static void fe_emit_sat_arith(
    thread FeState& st,
    uchar           dst,
    uchar           r_a,
    uchar           r_b,
    TypeDesc        ty,
    bool            is_sub
) {
    uint need = max(uint(dst), max(uint(r_a), uint(r_b))) + 1u;
    if (st.temp_top < need) st.temp_top = need;
    uchar r_cmp = fe_alloc_temp(st);
    if (ty.kind == FE_TY_U8 || ty.kind == FE_TY_U32) {
        if (is_sub) {
            fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_a), uint(r_b), 0));
            uint j_ok = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, 0));
            uint j_done = st.pc;
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
            fe_patch_jmp(st, j_ok, st.pc);
            fe_emit(st, encode_insn(OP_SUB, uint(dst), uint(r_a), uint(r_b), 0));
            fe_patch_jmp(st, j_done, st.pc);
        } else {
            uchar r_max = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ADD, uint(dst), uint(r_a), uint(r_b), 0));
            if (ty.kind == FE_TY_U8) {
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_max), 0u, 0u, 255));
            } else {
                fe_emit_const_i64(st, r_max, 0xFFFFFFFFu, 0u);
            }
            fe_emit(st, encode_insn(OP_UGT, uint(r_cmp), uint(dst), uint(r_max), 0));
            uint j_ok = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_max), 0u, 0));
            fe_patch_jmp(st, j_ok, st.pc);
        }
    } else if (ty.kind == FE_TY_U64) {
        if (is_sub) {
            fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_a), uint(r_b), 0));
            uint j_ok = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, 0));
            uint j_done = st.pc;
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
            fe_patch_jmp(st, j_ok, st.pc);
            fe_emit(st, encode_insn(OP_SUB, uint(dst), uint(r_a), uint(r_b), 0));
            fe_patch_jmp(st, j_done, st.pc);
        } else {
            uchar r_sum = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ADD, uint(r_sum), uint(r_a), uint(r_b), 0));
            fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_sum), uint(r_a), 0));
            uint j_ok = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sum), 0u, 0u, -1));
            fe_patch_jmp(st, j_ok, st.pc);
            fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_sum), 0u, 0));
        }
    } else if (ty.kind == FE_TY_I32) {
        uchar r_lim = fe_alloc_temp(st);
        fe_emit(st, encode_insn(is_sub ? OP_SUB : OP_ADD, uint(dst), uint(r_a), uint(r_b), 0));
        fe_emit_const_i64(st, r_lim, 0x7FFFFFFFu, 0u);
        fe_emit(st, encode_insn(OP_GT, uint(r_cmp), uint(dst), uint(r_lim), 0));
        uint j1 = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_lim), 0u, 0));
        fe_patch_jmp(st, j1, st.pc);
        fe_emit_const_i64(st, r_lim, 0x80000000u, 0xFFFFFFFFu);
        fe_emit(st, encode_insn(OP_LT, uint(r_cmp), uint(dst), uint(r_lim), 0));
        uint j2 = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_lim), 0u, 0));
        fe_patch_jmp(st, j2, st.pc);
    } else {
        // Signed 64-bit i64 exact saturation
        uchar r_res = fe_alloc_temp(st);
        uchar r_t1  = fe_alloc_temp(st);
        uchar r_t2  = fe_alloc_temp(st);
        uchar r_z   = fe_alloc_temp(st);
        fe_emit(st, encode_insn(is_sub ? OP_SUB : OP_ADD, uint(r_res), uint(r_a), uint(r_b), 0));
        if (is_sub) {
            fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_t1), uint(r_a), uint(r_b), 0));
            fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_t2), uint(r_a), uint(r_res), 0));
        } else {
            fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_t1), uint(r_a), uint(r_res), 0));
            fe_emit(st, encode_insn(OP_BIT_XOR, uint(r_t2), uint(r_b), uint(r_res), 0));
        }
        fe_emit(st, encode_insn(OP_BIT_AND, uint(r_t1), uint(r_t1), uint(r_t2), 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_LT, uint(r_cmp), uint(r_t1), uint(r_z), 0));
        uint j_ok = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_LT, uint(r_cmp), uint(r_a), uint(r_z), 0));
        uint j_pos = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        fe_emit_const_i64(st, r_res, 0x00000000u, 0x80000000u);
        uint j_done = st.pc;
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
        fe_patch_jmp(st, j_pos, st.pc);
        fe_emit_const_i64(st, r_res, 0xFFFFFFFFu, 0x7FFFFFFFu);
        fe_patch_jmp(st, j_done, st.pc);
        fe_patch_jmp(st, j_ok, st.pc);
        fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_res), 0u, 0));
    }
}

// Find the monomorphized 2-variant `Option<inner_ty>` enum in `st.enums[]`.
inline bool fe_find_option_enum(
    thread const FeState& st,
    TypeDesc              inner_ty,
    thread uint&          out_eid,
    thread uint&          out_none_idx,
    thread uint&          out_some_idx
) {
    for (uint ei = 0u; ei < st.params.num_enums; ei++) {
        EnumDef cand = st.enums[ei];
        if (cand.variant_count != 2u) continue;
        uint c_none = 0xFFFFFFFFu;
        uint c_some = 0xFFFFFFFFu;
        for (uint vi = 0u; vi < 2u; vi++) {
            VariantDef vd = st.variants[cand.variant_start + vi];
            if (vd.name_hash == FE_HASH_NONE && vd.field_count == 0u) c_none = cand.variant_start + vi;
            if (vd.name_hash == FE_HASH_SOME && vd.field_count == 1u) c_some = cand.variant_start + vi;
        }
        if (c_none == 0xFFFFFFFFu || c_some == 0xFFFFFFFFu) continue;
        TypeDesc cty = st.variants[c_some].field_tys[0];
        bool uok = false;
        fe_unify_types(cty, inner_ty, uok);
        if (uok && cty.kind == inner_ty.kind) {
            out_eid = ei;
            out_none_idx = c_none;
            out_some_idx = c_some;
            return true;
        }
    }
    return false;
}

// Encode a UTF-8 `char` (Unicode scalar in `ch_reg`) into a stack 16B `&str` fat-pointer header `[ptr, len]`.
__attribute__((noinline))
static uchar fe_emit_char_to_str_hdr(
    thread FeState& st,
    uchar           ch_reg
) {
    if (st.temp_top <= uint(ch_reg)) st.temp_top = uint(ch_reg) + 1u;
    uchar r_hdr = fe_alloc_temp(st);
    uchar r_buf = fe_alloc_temp(st);
    uchar r_len = fe_alloc_temp(st);
    uchar r_lim = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_t1  = fe_alloc_temp(st);
    uchar r_t2  = fe_alloc_temp(st);
    uchar r_c   = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_buf), 0u, 0u, 16));
    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_hdr), 0u, 0u, 16));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_buf), 0u, 0));

    // if cp < 128: 1 byte
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lim), 0u, 0u, 128));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(ch_reg), uint(r_lim), 0));
    uint j_not1 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(ch_reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, 1));
    uint j_done1 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // else if cp < 2048: 2 bytes
    fe_patch_jmp(st, j_not1, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lim), 0u, 0u, 2048));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(ch_reg), uint(r_lim), 0));
    uint j_not2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0xC0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 0));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t2), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t2), uint(r_t2), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t2), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, 2));
    uint j_done2 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // else if cp < 65536: 3 bytes
    fe_patch_jmp(st, j_not2, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lim), 0u, 0u, 65536));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(ch_reg), uint(r_lim), 0));
    uint j_not3 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 12));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0xE0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 0));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t1), uint(r_t1), 0u, 6));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 1));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t2), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t2), uint(r_t2), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t2), 0u, 2));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, 3));
    uint j_done3 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // else: 4 bytes
    fe_patch_jmp(st, j_not3, st.pc);
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 18));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0xF0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 12));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t1), uint(r_t1), 0u, 6));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 1));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_t1), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t1), uint(r_t1), 0u, 6));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t1), uint(r_t1), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t1), 0u, 2));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_t2), uint(ch_reg), 0u, 6));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_t2), uint(r_t2), uint(r_c), 0));
    fe_emit(st, encode_insn(OP_STORE8, uint(r_buf), uint(r_t2), 0u, 3));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, 4));

    fe_patch_jmp(st, j_done1, st.pc);
    fe_patch_jmp(st, j_done2, st.pc);
    fe_patch_jmp(st, j_done3, st.pc);
    fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_len), 0u, 8));
    return r_hdr;
}

// Binary exponentiation by squaring: `base.pow(exp: u32)` for all integer widths.
__attribute__((noinline))
static void fe_emit_int_pow(
    thread FeState& st,
    uchar           dst,
    uchar           r_base,
    uchar           r_exp,
    TypeDesc        val_ty
) {
    uchar r_res = fe_alloc_temp(st);
    uchar r_b   = fe_alloc_temp(st);
    uchar r_e   = fe_alloc_temp(st);
    uchar r_bit = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_res), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_MOV, uint(r_b), uint(r_base), 0u, 0));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_e), uint(r_exp), 0u, 32));
    uint lp = st.pc;
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_e), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_AND_MASK, uint(r_bit), uint(r_e), 0u, 1));
    uint j_skip = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_bit), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MUL, uint(r_res), uint(r_res), uint(r_b), 0));
    fe_patch_jmp(st, j_skip, st.pc);
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_e), uint(r_e), 0u, 1));
    uint j_done2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_e), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MUL, uint(r_b), uint(r_b), uint(r_b), 0));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp) - int(st.pc)));
    fe_patch_jmp(st, j_done, st.pc);
    fe_patch_jmp(st, j_done2, st.pc);
    fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(r_res), 0u, 0));
    fe_emit_int_narrow(st, dst, val_ty);
}

// `&str::find(pat)` / `&str::rfind(pat)` returning `Option<usize>`.

// Iterative O(n log n) in-place Williams/Knuth heapsort for `[T; N]`, `&mut [T]`, and `Vec<T>` (integers & bool).
__attribute__((noinline))
static void fe_emit_seq_sort(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len,
    bool            is_u8,
    bool            is_unsigned
) {
    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    uint ld_op = is_u8 ? OP_LOAD_IDX8 : OP_LOAD_IDX64;
    uint st_op = is_u8 ? OP_STORE_IDX8 : OP_STORE_IDX64;
    uint lt_op = is_unsigned ? OP_ULT : OP_LT;

    uchar r_k2 = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_start = fe_alloc_temp(st);
    uchar r_end = fe_alloc_temp(st);
    uchar r_root = fe_alloc_temp(st);
    uchar r_child = fe_alloc_temp(st);
    uchar r_right = fe_alloc_temp(st);
    uchar r_vc = fe_alloc_temp(st);
    uchar r_vr = fe_alloc_temp(st);
    uchar r_vroot = fe_alloc_temp(st);
    uchar r_z = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k2), 0u, 0u, 2));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_len), uint(r_k2), 0));
    uint j_done_trivial = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_start), uint(r_len), 0u, 1));
    fe_emit(st, encode_insn(OP_MOV, uint(r_end), uint(r_len), 0u, 0));

    uint outer_pc = st.pc;
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_end), uint(r_k2), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    uint j_extract = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_start), 0u, 0u, 0));
    // Phase 1 (heapify): start -= 1; root = start;
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_start), uint(r_start), 0u, -1));
    fe_emit(st, encode_insn(OP_MOV, uint(r_root), uint(r_start), 0u, 0));
    uint j_sift_entry = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // Phase 2 (extract max): end -= 1; swap(0, end); root = 0;
    fe_patch_jmp(st, j_extract, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_end), uint(r_end), 0u, -1));
    fe_emit(st, encode_insn(ld_op, uint(r_vroot), uint(r_ptr), uint(r_z), 0));
    fe_emit(st, encode_insn(ld_op, uint(r_vc), uint(r_ptr), uint(r_end), 0));
    fe_emit(st, encode_insn(st_op, uint(r_ptr), uint(r_z), uint(r_vc), 0));
    fe_emit(st, encode_insn(st_op, uint(r_ptr), uint(r_end), uint(r_vroot), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_root), 0u, 0u, 0));

    // Shared sift-down loop(root, end)
    fe_patch_jmp(st, j_sift_entry, st.pc);
    uint sift_pc = st.pc;
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_child), uint(r_root), 0u, 1));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_child), uint(r_child), 0u, 1));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_child), uint(r_end), 0));
    uint j_sift_end1 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(ld_op, uint(r_vc), uint(r_ptr), uint(r_child), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_right), uint(r_child), 0u, 1));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_right), uint(r_end), 0));
    uint j_no_right = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(ld_op, uint(r_vr), uint(r_ptr), uint(r_right), 0));
    fe_emit(st, encode_insn(lt_op, uint(r_cmp), uint(r_vc), uint(r_vr), 0));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_child), uint(r_right), uint(r_child), int(r_cmp)));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_vc), uint(r_vr), uint(r_vc), int(r_cmp)));
    fe_patch_jmp(st, j_no_right, st.pc);

    fe_emit(st, encode_insn(ld_op, uint(r_vroot), uint(r_ptr), uint(r_root), 0));
    fe_emit(st, encode_insn(lt_op, uint(r_cmp), uint(r_vroot), uint(r_vc), 0));
    uint j_sift_end2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(st_op, uint(r_ptr), uint(r_root), uint(r_vc), 0));
    fe_emit(st, encode_insn(st_op, uint(r_ptr), uint(r_child), uint(r_vroot), 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_root), uint(r_child), 0u, 0));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(sift_pc) - int(st.pc)));

    fe_patch_jmp(st, j_sift_end1, st.pc);
    fe_patch_jmp(st, j_sift_end2, st.pc);
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(outer_pc) - int(st.pc)));

    fe_patch_jmp(st, j_done_trivial, st.pc);
    fe_patch_jmp(st, j_done, st.pc);
}

// Branchless lower-bound `slice/array/Vec::binary_search(&x) -> Result<usize, usize>`.
__attribute__((noinline))
static FeVal fe_emit_binary_search(
    thread FeState& st,
    uchar           call_dst,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_target,
    bool            is_u8,
    TypeDesc        elem_ty,
    uint            tok
) {
    uint cid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, FE_HASH_RES_USIZE_USIZE);
    if (cid == 0xFFFFFFFFu || st.consts[cid].ty_kind != FE_TY_TYPE_ALIAS) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    uint ename_h = st.tokens[st.consts[cid].start_tok].data;
    uint eid = fe_sym_lookup(st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask, ename_h);
    if (eid == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    EnumDef ed = st.enums[eid];
    uint ok_idx = 0xFFFFFFFFu, err_idx = 0xFFFFFFFFu;
    for (uint vi = 0u; vi < ed.variant_count; vi++) {
        VariantDef vd = st.variants[ed.variant_start + vi];
        if (vd.name_hash == FE_HASH_OK && vd.field_count == 1u) ok_idx = ed.variant_start + vi;
        if (vd.name_hash == FE_HASH_ERR && vd.field_count == 1u) err_idx = ed.variant_start + vi;
    }
    if (ok_idx == 0xFFFFFFFFu || err_idx == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    VariantDef v_ok = st.variants[ok_idx];
    VariantDef v_err = st.variants[err_idx];

    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    if (st.temp_top <= uint(r_target)) st.temp_top = uint(r_target) + 1u;
    if (st.temp_top <= uint(call_dst)) st.temp_top = uint(call_dst) + 1u;

    uint ld_op = is_u8 ? OP_LOAD_IDX8 : OP_LOAD_IDX64;
    bool is_f64 = (elem_ty.kind == FE_TY_F64);
    bool is_unsigned = (elem_ty.kind == FE_TY_BOOL) ||
                       (fe_ty_is_unsigned(elem_ty) && !fe_ty_is_untyped_int(elem_ty));
    uint lt_op = is_f64 ? OP_FLT : (is_unsigned ? OP_ULT : OP_LT);
    uint eq_op = is_f64 ? OP_FEQ : OP_EQ;

    uchar r_lo = fe_alloc_temp(st);
    uchar r_hi = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_diff = fe_alloc_temp(st);
    uchar r_mid = fe_alloc_temp(st);
    uchar r_mid1 = fe_alloc_temp(st);
    uchar r_val = fe_alloc_temp(st);
    uchar r_tag = fe_alloc_temp(st);
    uchar r_ok_tag = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_hi), uint(r_len), 0u, 0));

    uint lp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_lo), uint(r_hi), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_diff), uint(r_hi), uint(r_lo), 0));
    fe_emit(st, encode_insn(OP_LSHR_IMM, uint(r_diff), uint(r_diff), 0u, 1));
    fe_emit(st, encode_insn(OP_ADD, uint(r_mid), uint(r_lo), uint(r_diff), 0));
    fe_emit(st, encode_insn(ld_op, uint(r_val), uint(r_ptr), uint(r_mid), 0));
    fe_emit(st, encode_insn(lt_op, uint(r_cmp), uint(r_val), uint(r_target), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_mid1), uint(r_mid), 0u, 1));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_lo), uint(r_mid1), uint(r_lo), int(r_cmp)));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_hi), uint(r_hi), uint(r_mid), int(r_cmp)));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp) - int(st.pc)));
    fe_patch_jmp(st, j_done, st.pc);

    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(ed.byte_size)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_err.tag)));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_lo), uint(r_len), 0));
    uint j_miss = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(ld_op, uint(r_val), uint(r_ptr), uint(r_lo), 0));
    fe_emit(st, encode_insn(eq_op, uint(r_cmp), uint(r_val), uint(r_target), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_ok_tag), 0u, 0u, int(v_ok.tag)));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_tag), uint(r_ok_tag), uint(r_tag), int(r_cmp)));
    fe_patch_jmp(st, j_miss, st.pc);

    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_lo), 0u, int(v_ok.field_offsets[0])));
    if (v_err.field_offsets[0] != v_ok.field_offsets[0]) {
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_lo), 0u, int(v_err.field_offsets[0])));
    }
    return fe_val_make(call_dst, fe_ty_make(FE_TY_ENUM, eid, 0u, 0u), 0xFF, 1, 0, 0);
}

// Emit reverse UTF-8 codepoint decode for `for ch in s.chars().rev()`, writing `char` (`u32`) into `r_var`.

// Single-pass `slice/array/Vec::is_sorted() -> bool` on integer, `bool`, or `f64` elements.
__attribute__((noinline))
static void fe_emit_seq_is_sorted(
    thread FeState& st,
    uchar           call_dst,
    uchar           r_ptr,
    uchar           r_len,
    bool            is_u8,
    TypeDesc        elem_ty
) {
    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    if (st.temp_top <= uint(call_dst)) st.temp_top = uint(call_dst) + 1u;

    uint ld_op = is_u8 ? OP_LOAD_IDX8 : OP_LOAD_IDX64;
    bool is_f64 = (elem_ty.kind == FE_TY_F64);
    bool is_unsigned = (elem_ty.kind == FE_TY_BOOL) ||
                       (fe_ty_is_unsigned(elem_ty) && !fe_ty_is_untyped_int(elem_ty));
    uint le_op = is_f64 ? OP_FLE : (is_unsigned ? OP_ULE : OP_LE);

    uchar r_i = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_prev = fe_alloc_temp(st);
    uchar r_cur = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_len), 0));
    uint j_trivial = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    uchar r_z = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    fe_emit(st, encode_insn(ld_op, uint(r_prev), uint(r_ptr), uint(r_z), 0));
    uint lp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_len), 0));
    uint j_ok = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(ld_op, uint(r_cur), uint(r_ptr), uint(r_i), 0));
    fe_emit(st, encode_insn(le_op, uint(r_cmp), uint(r_prev), uint(r_cur), 0));
    uint j_fail = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_prev), uint(r_cur), 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp) - int(st.pc)));

    fe_patch_jmp(st, j_fail, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
    fe_patch_jmp(st, j_trivial, st.pc);
    fe_patch_jmp(st, j_ok, st.pc);
}

// `str/String::repeat(n: usize) -> String`.
