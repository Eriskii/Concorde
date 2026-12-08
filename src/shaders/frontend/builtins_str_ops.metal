__attribute__((noinline))
static FeVal fe_emit_str_find(
    thread FeState& st,
    uchar           call_dst,
    uchar           p1,
    uchar           l1,
    uchar           p2,
    uchar           l2,
    bool            is_rfind,
    uint            tok
) {
    uint dst_eid = 0xFFFFFFFFu, dst_none_idx = 0xFFFFFFFFu, dst_some_idx = 0xFFFFFFFFu;
    if (!fe_find_option_enum(st, fe_ty_make(FE_TY_U64, 0u, 0u, 0u), dst_eid, dst_none_idx, dst_some_idx)) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    EnumDef ed = st.enums[dst_eid];
    VariantDef v_none = st.variants[dst_none_idx];
    VariantDef v_some = st.variants[dst_some_idx];

    uchar r_tag = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_lim = fe_alloc_temp(st);
    uchar r_i   = fe_alloc_temp(st);
    uchar r_j   = fe_alloc_temp(st);
    uchar r_idx = fe_alloc_temp(st);
    uchar r_b1  = fe_alloc_temp(st);
    uchar r_b2  = fe_alloc_temp(st);
    uchar r_z   = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(ed.byte_size)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_none.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));

    // If l2 > l1: return None
    fe_emit(st, encode_insn(OP_UGT, uint(r_cmp), uint(l2), uint(l1), 0));
    uint j_too_long = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_SUB, uint(r_lim), uint(l1), uint(l2), 0));
    if (is_rfind) {
        fe_emit(st, encode_insn(OP_MOV, uint(r_i), uint(r_lim), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    } else {
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    }

    uint outer_lp = st.pc;
    if (is_rfind) {
        fe_emit(st, encode_insn(OP_GE, uint(r_cmp), uint(r_i), uint(r_z), 0));
    } else {
        fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_i), uint(r_lim), 0));
    }
    uint j_outer_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_j), 0u, 0u, 0));
    uint inner_lp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_j), uint(l2), 0));
    uint j_matched = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_idx), uint(r_i), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(p1), uint(r_idx), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b2), uint(p2), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_NE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    uint j_mismatch = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_j), uint(r_j), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(inner_lp) - int(st.pc)));

    fe_patch_jmp(st, j_matched, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_some.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_i), 0u, int(v_some.field_offsets[0])));
    uint j_found = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_mismatch, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, is_rfind ? -1 : 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(outer_lp) - int(st.pc)));

    fe_patch_jmp(st, j_too_long, st.pc);
    fe_patch_jmp(st, j_outer_done, st.pc);
    fe_patch_jmp(st, j_found, st.pc);
    return fe_val_make(call_dst, fe_ty_make(FE_TY_ENUM, dst_eid, 0u, 0u), 0xFF, 1, 0, 0);
}

// `&str::strip_prefix(pat)` / `&str::strip_suffix(pat)` returning `Option<&str>`.
__attribute__((noinline))
static FeVal fe_emit_str_strip(
    thread FeState& st,
    uchar           call_dst,
    uchar           p1,
    uchar           l1,
    uchar           p2,
    uchar           l2,
    bool            is_suffix,
    uint            tok
) {
    uint dst_eid = 0xFFFFFFFFu, dst_none_idx = 0xFFFFFFFFu, dst_some_idx = 0xFFFFFFFFu;
    if (!fe_find_option_enum(st, fe_ty_str(), dst_eid, dst_none_idx, dst_some_idx)) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    EnumDef ed = st.enums[dst_eid];
    VariantDef v_none = st.variants[dst_none_idx];
    VariantDef v_some = st.variants[dst_some_idx];

    uchar r_tag = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(ed.byte_size)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_none.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));

    uchar r_ok = fe_emit_seq_pred(st, p1, l1, p2, l2, is_suffix ? 1u : 0u, true);
    uint j_no = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_ok), 0u, 0u, 0));

    uchar r_np = fe_alloc_temp(st);
    uchar r_nl = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_some.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
    if (is_suffix) {
        fe_emit(st, encode_insn(OP_MOV, uint(r_np), uint(p1), 0u, 0));
    } else {
        fe_emit(st, encode_insn(OP_ADD, uint(r_np), uint(p1), uint(l2), 0));
    }
    fe_emit(st, encode_insn(OP_SUB, uint(r_nl), uint(l1), uint(l2), 0));
    int soff = int(v_some.field_offsets[0]);
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_np), 0u, soff));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_nl), 0u, soff + 8));

    fe_patch_jmp(st, j_no, st.pc);
    return fe_val_make(call_dst, fe_ty_make(FE_TY_ENUM, dst_eid, 0u, 0u), 0xFF, 1, 0, 0);
}


__attribute__((noinline))
static FeVal fe_emit_str_repeat(
    thread FeState& st,
    uchar           call_dst,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_cnt,
    uint            tok
) {
    uint sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, FE_HASH_STRING);
    if (sid == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    if (st.temp_top <= uint(r_cnt)) st.temp_top = uint(r_cnt) + 1u;
    if (st.temp_top <= uint(call_dst)) st.temp_top = uint(call_dst) + 1u;

    uchar r_tot = fe_alloc_temp(st);
    uchar r_z = fe_alloc_temp(st);
    uchar r_buf = fe_alloc_temp(st);
    uchar r_rep = fe_alloc_temp(st);
    uchar r_off = fe_alloc_temp(st);
    uchar r_i = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_b = fe_alloc_temp(st);
    uchar r_di = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, 24));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 8));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 16));

    fe_emit(st, encode_insn(OP_MUL, uint(r_tot), uint(r_len), uint(r_cnt), 0));
    uint j_empty = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_tot), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(r_buf), uint(r_tot), 1u, BUILTIN_ALLOC));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_buf), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tot), 0u, 8));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tot), 0u, 16));

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_rep), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_off), 0u, 0u, 0));
    uint olp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_rep), uint(r_cnt), 0));
    uint j_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    uint ilp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_len), 0));
    uint j_in_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_i), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_di), uint(r_off), uint(r_i), 0));
    fe_emit(st, encode_insn(OP_STORE_IDX8, uint(r_buf), uint(r_di), uint(r_b), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(ilp) - int(st.pc)));
    fe_patch_jmp(st, j_in_done, st.pc);
    fe_emit(st, encode_insn(OP_ADD, uint(r_off), uint(r_off), uint(r_len), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_rep), uint(r_rep), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(olp) - int(st.pc)));

    fe_patch_jmp(st, j_empty, st.pc);
    fe_patch_jmp(st, j_done, st.pc);
    return fe_val_make(call_dst, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
}

// Polymorphic formatter appending `&str`, `String`, `bool`, or signed/unsigned int into a `String` at `r_str_ptr`.
__attribute__((noinline))
static void fe_emit_fmt_push(
    thread FeState& st,
    uchar           r_str_ptr,
    uchar           r_val,
    TypeDesc        val_ty,
    uint            tok
) {
    if (st.temp_top <= uint(r_str_ptr)) st.temp_top = uint(r_str_ptr) + 1u;
    if (st.temp_top <= uint(r_val)) st.temp_top = uint(r_val) + 1u;
    uchar r_v = r_val;
    TypeDesc dty = val_ty;
    if (dty.kind == FE_TY_REF) {
        dty = fe_ty_deref(dty);
        if (!fe_ty_is_aggregate(dty)) {
            uchar r_ld = fe_alloc_temp(st);
            fe_emit(st, encode_insn((dty.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(r_ld), uint(r_v), 0u, 0));
            r_v = r_ld;
        }
    }
    uchar r_src_ptr = fe_alloc_temp(st);
    uchar r_src_len = fe_alloc_temp(st);
    bool is_str_v = (dty.kind == FE_TY_STR || fe_is_string_struct(st, dty));
    if (is_str_v) {
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_ptr), uint(r_v), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_len), uint(r_v), 0u, 8));
    } else if (dty.kind == FE_TY_BOOL) {
        uchar r_buf = fe_alloc_temp(st);
        uchar r_wt = fe_alloc_temp(st);
        uchar r_wf = fe_alloc_temp(st);
        uchar r_w = fe_alloc_temp(st);
        uchar r_l4 = fe_alloc_temp(st);
        uchar r_l5 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_buf), 0u, 0u, 8));
        fe_emit_const_i64(st, r_wt, 0x65757274u, 0x00000000u); // "true"
        fe_emit_const_i64(st, r_wf, 0x736c6166u, 0x00000065u); // "false"
        fe_emit(st, encode_insn(OP_SELECT, uint(r_w), uint(r_wt), uint(r_wf), int(r_v)));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_buf), uint(r_w), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_l4), 0u, 0u, 4));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_l5), 0u, 0u, 5));
        fe_emit(st, encode_insn(OP_SELECT, uint(r_src_len), uint(r_l4), uint(r_l5), int(r_v)));
        fe_emit(st, encode_insn(OP_MOV, uint(r_src_ptr), uint(r_buf), 0u, 0));
    } else if (fe_ty_is_char(dty)) {
        uchar r_hdr = fe_emit_char_to_str_hdr(st, r_v);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_ptr), uint(r_hdr), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_len), uint(r_hdr), 0u, 8));
    } else if (dty.kind == FE_TY_F64) {
        uint fmt_fid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, FE_HASH_ERIS_FMT_F64);
        if (fmt_fid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_FN, tok);
            return;
        }
        uchar r_sret = fe_alloc_temp(st);
        uchar r_a0 = fe_alloc_temp(st);
        uchar r_a1 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_sret), 0u, 0u, 24));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a0), uint(r_v), 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a1), uint(r_sret), 0u, 0));
        fe_emit(st, encode_insn(OP_CALL, uint(r_sret), uint(r_a0), 2u, int(fmt_fid)));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_ptr), uint(r_sret), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_src_len), uint(r_sret), 0u, 8));
    } else if (fe_ty_is_int(dty)) {
        bool is_signed = !fe_ty_is_unsigned(dty) || fe_ty_is_untyped_int(dty);
        uchar r_buf = fe_alloc_temp(st);
        uchar r_mag = fe_alloc_temp(st);
        uchar r_neg = fe_alloc_temp(st);
        uchar r_p = fe_alloc_temp(st);
        uchar r_ten = fe_alloc_temp(st);
        uchar r_d = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_buf), 0u, 0u, 24));
        if (is_signed) {
            uchar r_z = fe_alloc_temp(st);
            uchar r_nv = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LT, uint(r_neg), uint(r_v), uint(r_z), 0));
            fe_emit(st, encode_insn(OP_NEG, uint(r_nv), uint(r_v), 0u, 0));
            fe_emit(st, encode_insn(OP_SELECT, uint(r_mag), uint(r_nv), uint(r_v), int(r_neg)));
        } else {
            fe_emit(st, encode_insn(OP_MOV, uint(r_mag), uint(r_v), 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_neg), 0u, 0u, 0));
        }
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_p), 0u, 0u, 24));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_ten), 0u, 0u, 10));
        uint dlp = st.pc;
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_p), 0u, -1));
        fe_emit(st, encode_insn(OP_UMOD, uint(r_d), uint(r_mag), uint(r_ten), 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_d), uint(r_d), 0u, 48));
        fe_emit(st, encode_insn(OP_STORE_IDX8, uint(r_buf), uint(r_p), uint(r_d), 0));
        fe_emit(st, encode_insn(OP_UDIV, uint(r_mag), uint(r_mag), uint(r_ten), 0));
        fe_emit(st, encode_insn(OP_JNZ, uint(r_mag), 0u, 0u, int(dlp) - int(st.pc)));
        if (is_signed) {
            uint j_pos = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_neg), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_p), 0u, -1));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_d), 0u, 0u, 45)); // '-'
            fe_emit(st, encode_insn(OP_STORE_IDX8, uint(r_buf), uint(r_p), uint(r_d), 0));
            fe_patch_jmp(st, j_pos, st.pc);
        }
        uchar r_24 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_24), 0u, 0u, 24));
        fe_emit(st, encode_insn(OP_ADD, uint(r_src_ptr), uint(r_buf), uint(r_p), 0));
        fe_emit(st, encode_insn(OP_SUB, uint(r_src_len), uint(r_24), uint(r_p), 0));
    } else {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return;
    }

    // Append `(r_src_ptr, r_src_len)` bytes into `String { ptr, len, cap }` at `r_str_ptr`
    uchar r_cur_ptr = fe_alloc_temp(st);
    uchar r_cur_len = fe_alloc_temp(st);
    uchar r_cur_cap = fe_alloc_temp(st);
    uchar r_need = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_cur_ptr), uint(r_str_ptr), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_cur_len), uint(r_str_ptr), 0u, 8));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_cur_cap), uint(r_str_ptr), 0u, 16));
    fe_emit(st, encode_insn(OP_ADD, uint(r_need), uint(r_cur_len), uint(r_src_len), 0));
    fe_emit(st, encode_insn(OP_LE, uint(r_cmp), uint(r_need), uint(r_cur_cap), 0));
    uint j_no_grow = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));

    uchar r_ncap = fe_alloc_temp(st);
    uchar r_c16 = fe_alloc_temp(st);
    uchar r_c2 = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c16), 0u, 0u, 16));
    fe_emit(st, encode_insn(OP_ADD, uint(r_c2), uint(r_cur_cap), uint(r_cur_cap), 0));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_ncap), uint(r_c2), uint(r_c16), int(r_cur_cap)));
    uint glp = st.pc;
    fe_emit(st, encode_insn(OP_LT, uint(r_cmp), uint(r_ncap), uint(r_need), 0));
    uint j_cap_ok = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_ncap), uint(r_ncap), uint(r_ncap), 0));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(glp) - int(st.pc)));
    fe_patch_jmp(st, j_cap_ok, st.pc);

    // Contiguous 3-reg arg window `[r_a0, r_a1, r_a2]` for alloc/realloc
    uchar r_a0 = fe_alloc_temp(st);
    uchar r_a1 = fe_alloc_temp(st);
    uchar r_a2 = fe_alloc_temp(st);
    uchar r_nptr = fe_alloc_temp(st);
    uint j_do_realloc = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cur_ptr), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_a0), uint(r_ncap), 0u, 0));
    fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(r_nptr), uint(r_a0), 1u, BUILTIN_ALLOC));
    uint j_alloc_done = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
    fe_patch_jmp(st, j_do_realloc, st.pc);
    fe_emit(st, encode_insn(OP_MOV, uint(r_a0), uint(r_cur_ptr), 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_a1), uint(r_cur_cap), 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_a2), uint(r_ncap), 0u, 0));
    fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(r_nptr), uint(r_a0), 3u, BUILTIN_REALLOC));
    fe_patch_jmp(st, j_alloc_done, st.pc);

    fe_emit(st, encode_insn(OP_MOV, uint(r_cur_ptr), uint(r_nptr), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_str_ptr), uint(r_cur_ptr), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_str_ptr), uint(r_ncap), 0u, 16));
    fe_patch_jmp(st, j_no_grow, st.pc);

    uchar r_i = fe_alloc_temp(st);
    uchar r_ch = fe_alloc_temp(st);
    uchar r_di = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
    uint clp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_i), uint(r_src_len), 0));
    uint j_cp_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_ch), uint(r_src_ptr), uint(r_i), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_di), uint(r_cur_len), uint(r_i), 0));
    fe_emit(st, encode_insn(OP_STORE_IDX8, uint(r_cur_ptr), uint(r_di), uint(r_ch), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(clp) - int(st.pc)));
    fe_patch_jmp(st, j_cp_done, st.pc);
    fe_emit(st, encode_insn(OP_STORE64, uint(r_str_ptr), uint(r_need), 0u, 8));
}

// `str/String::replace(from, to) -> String` (supports `&str`, `String`, `char`, and empty `""` UTF-8 boundaries).
__attribute__((noinline))
static FeVal fe_emit_str_replace(
    thread FeState& st,
    uchar           call_dst,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_from_hdr,
    uchar           r_to_hdr,
    uint            tok
) {
    uint sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, FE_HASH_STRING);
    if (sid == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    if (st.temp_top <= uint(r_ptr)) st.temp_top = uint(r_ptr) + 1u;
    if (st.temp_top <= uint(r_len)) st.temp_top = uint(r_len) + 1u;
    if (st.temp_top <= uint(r_from_hdr)) st.temp_top = uint(r_from_hdr) + 1u;
    if (st.temp_top <= uint(r_to_hdr)) st.temp_top = uint(r_to_hdr) + 1u;
    if (st.temp_top <= uint(call_dst)) st.temp_top = uint(call_dst) + 1u;

    uchar r_z = fe_alloc_temp(st);
    uchar r_fp = fe_alloc_temp(st);
    uchar r_fl = fe_alloc_temp(st);
    uchar r_seg = fe_alloc_temp(st);
    uchar r_pos = fe_alloc_temp(st);
    uchar r_last = fe_alloc_temp(st);
    uchar r_lim = fe_alloc_temp(st);
    uchar r_j = fe_alloc_temp(st);
    uchar r_idx = fe_alloc_temp(st);
    uchar r_b1 = fe_alloc_temp(st);
    uchar r_b2 = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_sp = fe_alloc_temp(st);
    uchar r_sl = fe_alloc_temp(st);
    uint saved_top = st.temp_top;

    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, 24));
    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_seg), 0u, 0u, 16));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 8));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_z), 0u, 16));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_fp), uint(r_from_hdr), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_fl), uint(r_from_hdr), 0u, 8));

    uint j_nonempty = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_fl), 0u, 0u, 0));

    // Empty `from == ""`: emit `to`, then after each UTF-8 char emit char + `to`.
    fe_emit_fmt_push(st, call_dst, r_to_hdr, fe_ty_str(), tok);
    st.temp_top = saved_top;
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_pos), 0u, 0u, 0));
    uint elp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_emp_done = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sl), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_sl), uint(r_sl), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0xE0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_sl), uint(r_sl), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0xF0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_sl), uint(r_sl), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_sp), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sp), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sl), 0u, 8));
    fe_emit_fmt_push(st, call_dst, r_seg, fe_ty_str(), tok);
    st.temp_top = saved_top;
    fe_emit_fmt_push(st, call_dst, r_to_hdr, fe_ty_str(), tok);
    st.temp_top = saved_top;
    fe_emit(st, encode_insn(OP_ADD, uint(r_pos), uint(r_pos), uint(r_sl), 0));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(elp) - int(st.pc)));
    fe_patch_jmp(st, j_emp_done, st.pc);
    uint j_all_done = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // Non-empty `from`: left-to-right non-overlapping match & replace.
    fe_patch_jmp(st, j_nonempty, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_pos), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_last), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_len), uint(r_fl), 0));
    uint j_tail_short = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_lim), uint(r_len), uint(r_fl), 0));

    uint olp = st.pc;
    fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_pos), uint(r_lim), 0));
    uint j_tail_eof = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_j), 0u, 0u, 0));
    uint ilp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_j), uint(r_fl), 0));
    uint j_matched = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_idx), uint(r_pos), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_idx), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b2), uint(r_fp), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    uint j_mismatch = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_j), uint(r_j), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(ilp) - int(st.pc)));

    fe_patch_jmp(st, j_mismatch, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(olp) - int(st.pc)));

    fe_patch_jmp(st, j_matched, st.pc);
    fe_emit(st, encode_insn(OP_ADD, uint(r_sp), uint(r_ptr), uint(r_last), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_sl), uint(r_pos), uint(r_last), 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sp), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sl), 0u, 8));
    fe_emit_fmt_push(st, call_dst, r_seg, fe_ty_str(), tok);
    st.temp_top = saved_top;
    fe_emit_fmt_push(st, call_dst, r_to_hdr, fe_ty_str(), tok);
    st.temp_top = saved_top;
    fe_emit(st, encode_insn(OP_ADD, uint(r_pos), uint(r_pos), uint(r_fl), 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_last), uint(r_pos), 0u, 0));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(olp) - int(st.pc)));

    fe_patch_jmp(st, j_tail_short, st.pc);
    fe_patch_jmp(st, j_tail_eof, st.pc);
    fe_emit(st, encode_insn(OP_ADD, uint(r_sp), uint(r_ptr), uint(r_last), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_sl), uint(r_len), uint(r_last), 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sp), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_seg), uint(r_sl), 0u, 8));
    fe_emit_fmt_push(st, call_dst, r_seg, fe_ty_str(), tok);
    st.temp_top = saved_top;

    fe_patch_jmp(st, j_all_done, st.pc);
    return fe_val_make(call_dst, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
}

// `&str::parse::<T>()` for `i64`/`i32`/`isize`/`u64`/`u32`/`usize`/`u8` -> `Result<T, i64>`.
__attribute__((noinline))
static FeVal fe_emit_str_parse_int(
    thread FeState& st,
    uchar           call_dst,
    uchar           r_ptr,
    uchar           r_len,
    uint            alias_hash,
    bool            is_signed,
    uint            pos_lo,
    uint            pos_hi,
    uint            neg_lo,
    uint            neg_hi,
    uint            tok
) {
    uint cid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, alias_hash);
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
    if (st.temp_top <= uint(call_dst)) st.temp_top = uint(call_dst) + 1u;

    uchar r_tag = fe_alloc_temp(st);
    uchar r_one = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(ed.byte_size)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_err.tag)));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_one), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_one), 0u, int(v_err.field_offsets[0])));

    uint j_empty = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_len), 0u, 0u, 0));

    uchar r_pos = fe_alloc_temp(st);
    uchar r_neg = fe_alloc_temp(st);
    uchar r_b = fe_alloc_temp(st);
    uchar r_k = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_pos), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_neg), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_pos), 0));

    // Optional leading '+' (all int types) or '-' (signed only)
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 43)); // '+'
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_pos), uint(r_one), uint(r_pos), int(r_cmp)));
    if (is_signed) {
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 45)); // '-'
        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b), uint(r_k), 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(r_pos), uint(r_one), uint(r_pos), int(r_cmp)));
        fe_emit(st, encode_insn(OP_MOV, uint(r_neg), uint(r_cmp), 0u, 0));
    }
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_no_digits = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    uchar r_lim = fe_alloc_temp(st);
    fe_emit_const_i64(st, r_lim, pos_lo, pos_hi);
    if (is_signed) {
        uchar r_nlim = fe_alloc_temp(st);
        fe_emit_const_i64(st, r_nlim, neg_lo, neg_hi);
        fe_emit(st, encode_insn(OP_SELECT, uint(r_lim), uint(r_nlim), uint(r_lim), int(r_neg)));
    }
    uchar r_ten = fe_alloc_temp(st);
    uchar r_div10 = fe_alloc_temp(st);
    uchar r_rem10 = fe_alloc_temp(st);
    uchar r_acc = fe_alloc_temp(st);
    uchar r_d = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_ten), 0u, 0u, 10));
    fe_emit(st, encode_insn(OP_UDIV, uint(r_div10), uint(r_lim), uint(r_ten), 0));
    fe_emit(st, encode_insn(OP_UMOD, uint(r_rem10), uint(r_lim), uint(r_ten), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_acc), 0u, 0u, 0));

    uint lp = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_done_loop = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_d), uint(r_b), 0u, -48));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_d), uint(r_ten), 0));
    uint j_bad_digit = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_UGT, uint(r_cmp), uint(r_acc), uint(r_div10), 0));
    uint j_ovf1 = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_acc), uint(r_div10), 0));
    uint j_not_edge = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_UGT, uint(r_cmp), uint(r_d), uint(r_rem10), 0));
    uint j_ovf2 = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_patch_jmp(st, j_not_edge, st.pc);

    fe_emit(st, encode_insn(OP_MUL, uint(r_acc), uint(r_acc), uint(r_ten), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_acc), uint(r_acc), uint(r_d), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lp) - int(st.pc)));

    fe_patch_jmp(st, j_done_loop, st.pc);
    if (is_signed) {
        uchar r_nacc = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_NEG, uint(r_nacc), uint(r_acc), 0u, 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(r_acc), uint(r_nacc), uint(r_acc), int(r_neg)));
    }
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(v_ok.tag)));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_acc), 0u, int(v_ok.field_offsets[0])));

    fe_patch_jmp(st, j_empty, st.pc);
    fe_patch_jmp(st, j_no_digits, st.pc);
    fe_patch_jmp(st, j_bad_digit, st.pc);
    fe_patch_jmp(st, j_ovf1, st.pc);
    fe_patch_jmp(st, j_ovf2, st.pc);
    return fe_val_make(call_dst, fe_ty_make(FE_TY_ENUM, eid, 0u, 0u), 0xFF, 1, 0, 0);
}

// Emit bytecode for one of the runtime builtin intrinsics.
