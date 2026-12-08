__attribute__((noinline))
static FeVal fe_finish_builtin(
    thread FeState& st,
    uchar           call_dst,
    uchar           arg_base,
    uchar           argc,
    uint            bi,
    uint            trap_code,
    TypeDesc        arg0_ty,
    uint            tok
) {
    uint expected = fe_builtin_arity(bi);
    if (uint(argc) != expected) {
        fe_set_err(st, ERR_ARITY_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_MAKE_STR || bi == FE_BI_MAKE_BYTES) {
        fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(arg_base) + 1u, 0u, 8));
        TypeDesc rty = (bi == FE_BI_MAKE_STR) ? fe_ty_str() : fe_ty_make_slice(fe_ty_u8(), false);
        return fe_val_make(call_dst, rty, 0xFF, 1, 0, 0);
    }
    if (bi == FE_BI_F64_FROM_BITS) {
        if (call_dst != arg_base) {
            fe_emit(st, encode_insn(OP_MOV, uint(call_dst), uint(arg_base), 0u, 0));
        }
        return fe_val_make(call_dst, fe_ty_f64(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_WRAPPING_ADD || bi == FE_BI_WRAPPING_SUB || bi == FE_BI_WRAPPING_MUL) {
        uint op = (bi == FE_BI_WRAPPING_ADD) ? OP_ADD : ((bi == FE_BI_WRAPPING_SUB) ? OP_SUB : OP_MUL);
        fe_emit(st, encode_insn(op, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, 0));
        if (arg0_ty.kind == FE_TY_U32) {
            fe_emit(st, encode_insn(OP_AND_MASK, uint(call_dst), uint(call_dst), 0u, 32));
        } else if (arg0_ty.kind == FE_TY_U8) {
            fe_emit(st, encode_insn(OP_AND_MASK, uint(call_dst), uint(call_dst), 0u, 8));
        } else if (arg0_ty.kind == FE_TY_I32) {
            fe_emit(st, encode_insn(OP_SHL_IMM, uint(call_dst), uint(call_dst), 0u, 32));
            fe_emit(st, encode_insn(OP_SHR_IMM, uint(call_dst), uint(call_dst), 0u, 32));
        }
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_ROTL64 || bi == FE_BI_ROTR64) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_cw  = fe_alloc_temp(st);
        uchar r_sh  = fe_alloc_temp(st);
        uchar r_inv = fe_alloc_temp(st);
        uchar r_p1  = fe_alloc_temp(st);
        uchar r_p2  = fe_alloc_temp(st);
        bool is32 = (arg0_ty.kind == FE_TY_U32);
        int bits = is32 ? 32 : 64;
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_cw), 0u, 0u, bits));
        fe_emit(st, encode_insn(OP_AND_MASK, uint(r_sh), uint(arg_base) + 1u, 0u, is32 ? 5 : 6));
        fe_emit(st, encode_insn(OP_SUB, uint(r_inv), uint(r_cw), uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_AND_MASK, uint(r_inv), uint(r_inv), 0u, is32 ? 5 : 6));
        if (is32) {
            fe_emit(st, encode_insn(OP_AND_MASK, uint(arg_base), uint(arg_base), 0u, 32));
        }
        if (bi == FE_BI_ROTL64) {
            fe_emit(st, encode_insn(OP_SHL,  uint(r_p1), uint(arg_base), uint(r_sh), 0));
            fe_emit(st, encode_insn(OP_LSHR, uint(r_p2), uint(arg_base), uint(r_inv), 0));
        } else {
            fe_emit(st, encode_insn(OP_LSHR, uint(r_p1), uint(arg_base), uint(r_sh), 0));
            fe_emit(st, encode_insn(OP_SHL,  uint(r_p2), uint(arg_base), uint(r_inv), 0));
        }
        fe_emit(st, encode_insn(OP_BIT_OR, uint(call_dst), uint(r_p1), uint(r_p2), 0));
        if (is32) {
            fe_emit(st, encode_insn(OP_AND_MASK, uint(call_dst), uint(call_dst), 0u, 32));
        }
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_MIN || bi == FE_BI_MAX) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_cmp = fe_alloc_temp(st);
        uint cmp_op = (bi == FE_BI_MIN) ? fe_typed_bin_op(OP_LT, arg0_ty) : fe_typed_bin_op(OP_GT, arg0_ty);
        fe_emit(st, encode_insn(cmp_op, uint(r_cmp), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, int(r_cmp)));
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_STARTS_WITH || bi == FE_BI_ENDS_WITH || bi == FE_BI_CONTAINS) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar p1 = fe_alloc_temp(st);
        uchar l1 = fe_alloc_temp(st);
        uchar p2 = fe_alloc_temp(st);
        uchar l2 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(p1), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(l1), uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn(OP_LOAD64, uint(p2), uint(arg_base) + 1u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(l2), uint(arg_base) + 1u, 0u, 8));
        uint mode = (bi == FE_BI_STARTS_WITH) ? 0u : ((bi == FE_BI_ENDS_WITH) ? 1u : 2u);
        uchar r_res = fe_emit_seq_pred(st, p1, l1, p2, l2, mode, (trap_code != 0u));
        if (call_dst != r_res) {
            fe_emit(st, encode_insn(OP_MOV, uint(call_dst), uint(r_res), 0u, 0));
        }
        return fe_val_make(call_dst, fe_ty_bool(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_CLAMP) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uchar r_cmp = fe_alloc_temp(st);
        uchar r_mid = fe_alloc_temp(st);
        uint lt_op = fe_typed_bin_op(OP_LT, arg0_ty);
        uint gt_op = fe_typed_bin_op(OP_GT, arg0_ty);
        fe_emit(st, encode_insn(lt_op, uint(r_cmp), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(r_mid), uint(arg_base) + 1u, uint(arg_base), int(r_cmp)));
        fe_emit(st, encode_insn(gt_op, uint(r_cmp), uint(arg_base), uint(arg_base) + 2u, 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(call_dst), uint(arg_base) + 2u, uint(r_mid), int(r_cmp)));
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SAT_ADD || bi == FE_BI_SAT_SUB) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        fe_emit_sat_arith(st, call_dst, arg_base, uchar(uint(arg_base) + 1u), arg0_ty, (bi == FE_BI_SAT_SUB));
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SEQ_SWAP) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uint esz = trap_code >> 1;
        bool is_u8 = (trap_code & 1u) != 0u;
        fe_emit_seq_swap(st, arg_base, uchar(uint(arg_base) + 1u), uchar(uint(arg_base) + 2u), esz, is_u8);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SEQ_FILL) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uint esz = trap_code >> 1;
        bool is_u8 = (trap_code & 1u) != 0u;
        fe_emit_seq_fill(st, arg_base, uchar(uint(arg_base) + 1u), esz, is_u8);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SPLIT_AT) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uint esz = trap_code >> 1;
        bool is_mut = (trap_code & 1u) != 0u;
        fe_emit_split_at(st, call_dst, arg_base, uchar(uint(arg_base) + 1u), esz);
        TypeDesc part_ty = fe_ty_str();
        if (arg0_ty.kind == FE_TY_STR || fe_is_string_struct(st, arg0_ty)) {
            part_ty = fe_ty_str();
        } else if (arg0_ty.kind == FE_TY_STRUCT) {
            part_ty = fe_ty_make_slice(fe_vec_elem_ty(st, arg0_ty), is_mut);
        } else {
            part_ty = fe_ty_make_slice(fe_ty_elem(arg0_ty), is_mut);
        }
        TypeDesc tup = fe_ty_make(FE_TY_TUPLE, 0u, 2u, 0u);
        fe_tuple_set_elem(tup, 0u, part_ty);
        fe_tuple_set_elem(tup, 1u, part_ty);
        return fe_val_make(call_dst, tup, 0xFF, 1, 0, 0);
    }
    if (bi == FE_BI_HASH_KEY) {
        if (st.temp_top < uint(arg_base) + 1u) st.temp_top = uint(arg_base) + 1u;
        fe_emit_hash_key(st, call_dst, arg_base, arg0_ty);
        return fe_val_make(call_dst, fe_ty_make(FE_TY_U64, 0u, 0u, 0u), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SLOT_STORE) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uchar r_sh = fe_alloc_temp(st);
        uchar r_addr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 6));
        fe_emit(st, encode_insn(OP_SHL, uint(r_addr), uint(arg_base) + 1u, uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(arg_base), uint(r_addr), 0));
        uchar r_val = uchar(uint(arg_base) + 2u);
        if (fe_ty_is_aggregate(arg0_ty)) {
            uint sz = fe_type_byte_size(arg0_ty, st.structs, st.enums);
            if (sz > 64u) {
                fe_set_err(st, ERR_STACK_OVERFLOW, tok);
                return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
            }
            fe_emit_memcpy_qwords(st, r_addr, 0u, r_val, 0u, sz);
        } else {
            fe_emit(st, encode_insn(OP_STORE64, uint(r_addr), uint(r_val), 0u, 0));
        }
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SLOT_EQ) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uchar r_sh = fe_alloc_temp(st);
        uchar r_addr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 6));
        fe_emit(st, encode_insn(OP_SHL, uint(r_addr), uint(arg_base) + 1u, uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(arg_base), uint(r_addr), 0));
        uchar r_key = uchar(uint(arg_base) + 2u);
        TypeDesc kd = (arg0_ty.kind == FE_TY_REF) ? fe_ty_deref(arg0_ty) : arg0_ty;
        bool is_str = (kd.kind == FE_TY_STR || fe_is_string_struct(st, arg0_ty));
        TypeDesc vet = (kd.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, kd) : fe_ty_unknown();
        bool is_seq = (is_str || kd.kind == FE_TY_SLICE || kd.kind == FE_TY_ARRAY || vet.kind != FE_TY_UNKNOWN);
        if (is_seq) {
            uchar p1 = 0, l1 = 0, p2 = 0, l2 = 0;
            bool u8_1 = false, u8_2 = false;
            TypeDesc et1 = fe_ty_unknown(), et2 = fe_ty_unknown();
            fe_extract_seq_ptr_len(st, r_addr, kd, p1, l1, u8_1, et1);
            fe_extract_seq_ptr_len(st, r_key, arg0_ty, p2, l2, u8_2, et2);
            uchar r_res = fe_emit_seq_eq(st, p1, l1, p2, l2, u8_1, u8_2, (et1.kind == FE_TY_F64), false);
            fe_emit(st, encode_insn(OP_MOV, uint(call_dst), uint(r_res), 0u, 0));
        } else if (fe_ty_is_aggregate(kd)) {
            uchar r_res = fe_emit_aggregate_eq(st, r_addr, r_key, kd, false, tok);
            fe_emit(st, encode_insn(OP_MOV, uint(call_dst), uint(r_res), 0u, 0));
        } else {
            uchar r_a = fe_alloc_temp(st);
            uchar r_b = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_a), uint(r_addr), 0u, 0));
            if (arg0_ty.kind == FE_TY_REF) {
                uint ld_op = (kd.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
                fe_emit(st, encode_insn(ld_op, uint(r_b), uint(r_key), 0u, 0));
            } else {
                fe_emit(st, encode_insn(OP_MOV, uint(r_b), uint(r_key), 0u, 0));
            }
            fe_emit(st, encode_insn((kd.kind == FE_TY_F64) ? OP_FEQ : OP_EQ, uint(call_dst), uint(r_a), uint(r_b), 0));
        }
        return fe_val_make(call_dst, fe_ty_bool(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_SLOT_CMP) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uchar r_sh = fe_alloc_temp(st);
        uchar r_addr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 6));
        fe_emit(st, encode_insn(OP_SHL, uint(r_addr), uint(arg_base) + 1u, uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(arg_base), uint(r_addr), 0));
        uchar r_key = uchar(uint(arg_base) + 2u);
        TypeDesc kd = (arg0_ty.kind == FE_TY_REF) ? fe_ty_deref(arg0_ty) : arg0_ty;
        bool is_str = (kd.kind == FE_TY_STR || fe_is_string_struct(st, arg0_ty));
        bool is_u8_seq = is_str || ((kd.kind == FE_TY_SLICE || kd.kind == FE_TY_ARRAY) && fe_ty_elem(kd).kind == FE_TY_U8);
        if (is_u8_seq) {
            uchar p1 = 0, l1 = 0, p2 = 0, l2 = 0;
            bool u8_1 = false, u8_2 = false;
            TypeDesc et1 = fe_ty_unknown(), et2 = fe_ty_unknown();
            fe_extract_seq_ptr_len(st, r_addr, kd, p1, l1, u8_1, et1);
            fe_extract_seq_ptr_len(st, r_key, arg0_ty, p2, l2, u8_2, et2);
            uchar r_min = fe_alloc_temp(st);
            uchar r_clt = fe_alloc_temp(st);
            uchar r_i = fe_alloc_temp(st);
            uchar r_b1 = fe_alloc_temp(st);
            uchar r_b2 = fe_alloc_temp(st);
            uchar r_cond = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ULT, uint(r_clt), uint(l1), uint(l2), 0));
            fe_emit(st, encode_insn(OP_SELECT, uint(r_min), uint(l1), uint(l2), int(r_clt)));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
            uint loop_pc = st.pc;
            fe_emit(st, encode_insn(OP_ULT, uint(r_cond), uint(r_i), uint(r_min), 0));
            uint exit_jmp = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cond), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(p1), uint(r_i), 0));
            fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b2), uint(p2), uint(r_i), 0));
            fe_emit(st, encode_insn(OP_NE, uint(r_cond), uint(r_b1), uint(r_b2), 0));
            uint diff_jmp = st.pc;
            fe_emit(st, encode_insn(OP_JNZ, uint(r_cond), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(loop_pc) - int(st.pc)));
            uint eq_pc = st.pc;
            fe_patch_jmp(st, exit_jmp, eq_pc);
            fe_emit(st, encode_insn(OP_UGT, uint(r_b1), uint(l1), uint(l2), 0));
            fe_emit(st, encode_insn(OP_ULT, uint(r_b2), uint(l1), uint(l2), 0));
            fe_emit(st, encode_insn(OP_SUB, uint(call_dst), uint(r_b1), uint(r_b2), 0));
            uint done_jmp = st.pc;
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
            uint diff_pc = st.pc;
            fe_patch_jmp(st, diff_jmp, diff_pc);
            fe_emit(st, encode_insn(OP_UGT, uint(r_cond), uint(r_b1), uint(r_b2), 0));
            fe_emit(st, encode_insn(OP_ULT, uint(r_b2), uint(r_b1), uint(r_b2), 0));
            fe_emit(st, encode_insn(OP_SUB, uint(call_dst), uint(r_cond), uint(r_b2), 0));
            fe_patch_jmp(st, done_jmp, st.pc);
        } else {
            uchar r_a = fe_alloc_temp(st);
            uchar r_b = fe_alloc_temp(st);
            uchar r_gt = fe_alloc_temp(st);
            uchar r_lt = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_a), uint(r_addr), 0u, 0));
            if (arg0_ty.kind == FE_TY_REF) {
                uint ld_op = (kd.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
                fe_emit(st, encode_insn(ld_op, uint(r_b), uint(r_key), 0u, 0));
            } else {
                fe_emit(st, encode_insn(OP_MOV, uint(r_b), uint(r_key), 0u, 0));
            }
            bool is_f = (kd.kind == FE_TY_F64);
            bool is_u = fe_ty_is_unsigned(kd) || kd.kind == FE_TY_BOOL;
            uint gt_op = is_f ? OP_FGT : (is_u ? OP_UGT : OP_GT);
            uint lt_op = is_f ? OP_FLT : (is_u ? OP_ULT : OP_LT);
            fe_emit(st, encode_insn(gt_op, uint(r_gt), uint(r_a), uint(r_b), 0));
            fe_emit(st, encode_insn(lt_op, uint(r_lt), uint(r_a), uint(r_b), 0));
            fe_emit(st, encode_insn(OP_SUB, uint(call_dst), uint(r_gt), uint(r_lt), 0));
        }
        return fe_val_make(call_dst, fe_ty_i64(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_RAW_REF) {
        if (call_dst != arg_base) {
            fe_emit(st, encode_insn(OP_MOV, uint(call_dst), uint(arg_base), 0u, 0));
        }
        return fe_val_make(call_dst, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_OPT_SOME_FROM_SLOT) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        if (st.ret_ty.kind != FE_TY_ENUM) {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        EnumDef ed = st.enums[st.ret_ty.id];
        uint some_idx = 0xFFFFFFFFu;
        for (uint vi = 0u; vi < ed.variant_count; vi++) {
            VariantDef vd = st.variants[ed.variant_start + vi];
            if (vd.name_hash == FE_HASH_SOME && vd.field_count == 1u) {
                some_idx = ed.variant_start + vi;
                break;
            }
        }
        if (some_idx == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        VariantDef sv = st.variants[some_idx];
        TypeDesc vty = sv.field_tys[0];
        uchar r_sh = fe_alloc_temp(st);
        uchar r_addr = fe_alloc_temp(st);
        uchar r_tag = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 6));
        fe_emit(st, encode_insn(OP_SHL, uint(r_addr), uint(arg_base) + 1u, uint(r_sh), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(arg_base), uint(r_addr), 0));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(ed.byte_size)));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(sv.tag)));
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
        if (fe_ty_is_aggregate(vty)) {
            uint vsz = fe_type_byte_size(vty, st.structs, st.enums);
            fe_emit_memcpy_qwords(st, call_dst, sv.field_offsets[0], r_addr, 0u, vsz);
        } else {
            uchar r_v = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_v), uint(r_addr), 0u, 0));
            fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_v), 0u, int(sv.field_offsets[0])));
        }
        return fe_val_make(call_dst, st.ret_ty, 0xFF, 1, 0, 0);
    }
    if (bi == FE_BI_MEM_SWAP || bi == FE_BI_MEM_REPLACE) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        return fe_emit_mem_swap_or_replace(st, call_dst, arg_base, arg0_ty, (bi == FE_BI_MEM_REPLACE), tok);
    }
    if (bi == FE_BI_FMADD) {
        fe_emit(st, encode_insn(OP_FMADD, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, int(uint(arg_base) + 2u)));
        return fe_val_make(call_dst, fe_ty_f64(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_POW) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        fe_emit_int_pow(st, call_dst, arg_base, uchar(uint(arg_base) + 1u), arg0_ty);
        return fe_val_make(call_dst, arg0_ty, 0xFF, 0, 0, 0);
    }
    if (bi >= FE_BI_STR_FIND && bi <= FE_BI_STR_STRIP_SUF) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar p1 = fe_alloc_temp(st);
        uchar l1 = fe_alloc_temp(st);
        uchar p2 = fe_alloc_temp(st);
        uchar l2 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(p1), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(l1), uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn(OP_LOAD64, uint(p2), uint(arg_base) + 1u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(l2), uint(arg_base) + 1u, 0u, 8));
        if (bi == FE_BI_STR_FIND || bi == FE_BI_STR_RFIND) {
            return fe_emit_str_find(st, call_dst, p1, l1, p2, l2, (bi == FE_BI_STR_RFIND), tok);
        }
        return fe_emit_str_strip(st, call_dst, p1, l1, p2, l2, (bi == FE_BI_STR_STRIP_SUF), tok);
    }
    if (bi == FE_BI_FMT_PUSH) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        fe_emit_fmt_push(st, arg_base, uchar(uint(arg_base) + 1u), arg0_ty, tok);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_BINARY_SEARCH) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_ptr = fe_alloc_temp(st);
        uchar r_len = fe_alloc_temp(st);
        uchar r_tgt = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn((arg0_ty.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64, uint(r_tgt), uint(arg_base) + 1u, 0u, 0));
        return fe_emit_binary_search(st, call_dst, r_ptr, r_len, r_tgt, (trap_code & 1u) != 0u, arg0_ty, tok);
    }
    if (bi == FE_BI_STR_REPEAT) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_ptr = fe_alloc_temp(st);
        uchar r_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(arg_base), 0u, 8));
        return fe_emit_str_repeat(st, call_dst, r_ptr, r_len, uchar(uint(arg_base) + 1u), tok);
    }
    if (bi == FE_BI_STR_REPLACE) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        uchar r_ptr = fe_alloc_temp(st);
        uchar r_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(arg_base), 0u, 8));
        return fe_emit_str_replace(st, call_dst, r_ptr, r_len, uchar(uint(arg_base) + 1u), uchar(uint(arg_base) + 2u), tok);
    }
    if (bi == FE_BI_STR_SPLIT_ONCE) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uint hfn = (trap_code == 2u) ? FE_HASH_ERIS_STR_EQ_ICASE
            : (((trap_code & 1u) != 0u) ? FE_HASH_ERIS_STR_RSPLIT_ONCE : FE_HASH_ERIS_STR_SPLIT_ONCE);
        uint pfid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, hfn);
        if (pfid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_FN, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        TypeDesc rty = st.fn_headers[pfid].ret_ty;
        bool has_sret = ((st.fn_headers[pfid].flags & FE_FN_FLAG_HAS_SRET) != 0u);
        uint rsz = has_sret ? fe_type_byte_size(rty, st.structs, st.enums) : 0u;
        uchar r_s0 = fe_alloc_temp(st);
        uchar r_s1 = fe_alloc_temp(st);
        uchar r_p = fe_alloc_temp(st);
        uchar r_l = fe_alloc_temp(st);
        uchar r_a0 = fe_alloc_temp(st);
        uchar r_a1 = fe_alloc_temp(st);
        uchar r_a2 = has_sret ? fe_alloc_temp(st) : 0;
        if (has_sret) fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(rsz)));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_s0), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_p), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_l), uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_s0), uint(r_p), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_s0), uint(r_l), 0u, 8));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_s1), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_p), uint(arg_base) + 1u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_l), uint(arg_base) + 1u, 0u, 8));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_s1), uint(r_p), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_s1), uint(r_l), 0u, 8));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a0), uint(r_s0), 0u, 0));
        fe_emit(st, encode_insn(OP_MOV, uint(r_a1), uint(r_s1), 0u, 0));
        if (has_sret) {
            fe_emit(st, encode_insn(OP_MOV, uint(r_a2), uint(call_dst), 0u, 0));
            fe_emit(st, encode_insn(OP_CALL, uint(call_dst), uint(r_a0), 3u, int(pfid)));
            return fe_val_make(call_dst, rty, 0xFF, 1, 0, 0);
        }
        fe_emit(st, encode_insn(OP_CALL, uint(call_dst), uint(r_a0), 2u, int(pfid)));
        return fe_val_make(call_dst, rty, 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_VEC_STRIDE) {
        TypeDesc vd = (arg0_ty.kind == FE_TY_REF) ? fe_ty_deref(arg0_ty) : arg0_ty;
        TypeDesc ety = fe_vec_elem_ty(st, vd);
        uint esz = (ety.kind != FE_TY_UNKNOWN) ? fe_elem_stride(ety, st.structs, st.enums) : 8u;
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, int(esz)));
        return fe_val_make(call_dst, fe_ty_i64(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_VEC_LOAD) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        TypeDesc vd = (arg0_ty.kind == FE_TY_REF) ? fe_ty_deref(arg0_ty) : arg0_ty;
        TypeDesc ety = fe_vec_elem_ty(st, vd);
        if (ety.kind == FE_TY_UNKNOWN) {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        uint esz = fe_elem_stride(ety, st.structs, st.enums);
        uchar r_ptr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(arg_base), 0u, 0));
        if (ety.kind == FE_TY_U8) {
            fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(call_dst), uint(r_ptr), uint(arg_base) + 1u, 0));
            return fe_val_make(call_dst, ety, 0xFF, 0, 0, 0);
        }
        if (!fe_ty_is_aggregate(ety)) {
            fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(call_dst), uint(r_ptr), uint(arg_base) + 1u, 0));
            return fe_val_make(call_dst, ety, 0xFF, 0, 0, 0);
        }
        uchar r_sz = fe_alloc_temp(st);
        uchar r_off = fe_alloc_temp(st);
        uchar r_src = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
        fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(arg_base) + 1u, uint(r_sz), 0));
        fe_emit(st, encode_insn(OP_ADD, uint(r_src), uint(r_ptr), uint(r_off), 0));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(esz)));
        fe_emit_memcpy_qwords(st, call_dst, 0u, r_src, 0u, esz);
        return fe_val_make(call_dst, ety, 0xFF, 1, 0, 0);
    }
    if (bi == FE_BI_VEC_STORE) {
        if (st.temp_top < uint(arg_base) + 3u) st.temp_top = uint(arg_base) + 3u;
        TypeDesc vd = (arg0_ty.kind == FE_TY_REF) ? fe_ty_deref(arg0_ty) : arg0_ty;
        TypeDesc ety = fe_vec_elem_ty(st, vd);
        if (ety.kind == FE_TY_UNKNOWN) {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        uint esz = fe_elem_stride(ety, st.structs, st.enums);
        uchar r_ptr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(arg_base), 0u, 0));
        if (ety.kind == FE_TY_U8) {
            fe_emit(st, encode_insn(OP_STORE_IDX8, uint(r_ptr), uint(arg_base) + 1u, uint(arg_base) + 2u, 0));
        } else if (!fe_ty_is_aggregate(ety)) {
            fe_emit(st, encode_insn(OP_STORE_IDX64, uint(r_ptr), uint(arg_base) + 1u, uint(arg_base) + 2u, 0));
        } else {
            uchar r_sz = fe_alloc_temp(st);
            uchar r_off = fe_alloc_temp(st);
            uchar r_dst = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
            fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(arg_base) + 1u, uint(r_sz), 0));
            fe_emit(st, encode_insn(OP_ADD, uint(r_dst), uint(r_ptr), uint(r_off), 0));
            fe_emit_memcpy_qwords(st, r_dst, 0u, uchar(uint(arg_base) + 2u), 0u, esz);
        }
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_ENUM_AS_REF) {
        if (st.temp_top < uint(arg_base) + 1u) st.temp_top = uint(arg_base) + 1u;
        TypeDesc src_e = (arg0_ty.kind == FE_TY_REF) ? fe_ty_deref(arg0_ty) : arg0_ty;
        if (src_e.kind != FE_TY_ENUM || src_e.id >= st.params.num_enums) {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        EnumDef sed = st.enums[src_e.id];
        bool is_opt = false;
        bool is_res = false;
        TypeDesc t0 = fe_ty_unknown();
        TypeDesc t1 = fe_ty_unknown();
        for (uint vi = 0u; vi < sed.variant_count; vi++) {
            VariantDef vd = st.variants[sed.variant_start + vi];
            if (vd.name_hash == FE_HASH_SOME && vd.field_count == 1u) { is_opt = true; t0 = vd.field_tys[0]; }
            else if (vd.name_hash == FE_HASH_OK && vd.field_count == 1u) { is_res = true; t0 = vd.field_tys[0]; }
            else if (vd.name_hash == FE_HASH_ERR && vd.field_count == 1u) { t1 = vd.field_tys[0]; }
        }
        bool is_mut_ref = (arg0_ty.kind == FE_TY_REF && fe_ty_is_mut_ref(arg0_ty));
        TypeDesc want_r0 = fe_ty_make_ref(t0, is_mut_ref);
        TypeDesc want_r1 = fe_ty_make_ref(t1, is_mut_ref);
        uint dst_eid = 0xFFFFFFFFu;
        for (uint ei = 0u; ei < st.params.num_enums; ei++) {
            EnumDef ded = st.enums[ei];
            if (ded.variant_count != 2u) continue;
            if (is_opt) {
                bool has_none = false;
                bool has_some = false;
                for (uint vi = 0u; vi < 2u; vi++) {
                    VariantDef vd = st.variants[ded.variant_start + vi];
                    if (vd.name_hash == FE_HASH_NONE && vd.field_count == 0u) has_none = true;
                    if (vd.name_hash == FE_HASH_SOME && vd.field_count == 1u) {
                        bool ok_u = false;
                        fe_unify_types(vd.field_tys[0], want_r0, ok_u);
                        if (ok_u && vd.field_tys[0].kind == FE_TY_REF && fe_ty_is_mut_ref(vd.field_tys[0]) == is_mut_ref) has_some = true;
                    }
                }
                if (has_none && has_some) { dst_eid = ei; break; }
            } else if (is_res) {
                bool has_ok = false;
                bool has_err = false;
                for (uint vi = 0u; vi < 2u; vi++) {
                    VariantDef vd = st.variants[ded.variant_start + vi];
                    if (vd.name_hash == FE_HASH_OK && vd.field_count == 1u) {
                        bool ok_u = false;
                        fe_unify_types(vd.field_tys[0], want_r0, ok_u);
                        if (ok_u && vd.field_tys[0].kind == FE_TY_REF && fe_ty_is_mut_ref(vd.field_tys[0]) == is_mut_ref) has_ok = true;
                    }
                    if (vd.name_hash == FE_HASH_ERR && vd.field_count == 1u) {
                        bool ok_u = false;
                        fe_unify_types(vd.field_tys[0], want_r1, ok_u);
                        if (ok_u && vd.field_tys[0].kind == FE_TY_REF && fe_ty_is_mut_ref(vd.field_tys[0]) == is_mut_ref) has_err = true;
                    }
                }
                if (has_ok && has_err) { dst_eid = ei; break; }
            }
        }
        if (dst_eid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_TYPE, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        uchar r_tag = fe_alloc_temp(st);
        uchar r_ptr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_ptr), uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_tag), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(r_ptr), 0u, 8));
        return fe_val_make(call_dst, fe_ty_make(FE_TY_ENUM, dst_eid, 0u, 0u), 0xFF, 1, 0, 0);
    }
    if (bi == FE_BI_SEQ_ROTATE_LEFT || bi == FE_BI_SEQ_ROTATE_RIGHT) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uint esz = trap_code >> 1;
        bool is_u8 = (trap_code & 1u) != 0u;
        fe_emit_seq_rotate(st, arg_base, uchar(uint(arg_base) + 1u), esz, is_u8, (bi == FE_BI_SEQ_ROTATE_RIGHT));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    TypeDesc a0_deref = (arg0_ty.kind == FE_TY_REF) ? fe_ty_deref(arg0_ty) : arg0_ty;
    bool is_string_struct = (a0_deref.kind == FE_TY_STRUCT && a0_deref.id < st.params.num_structs &&
                             st.structs[a0_deref.id].name_hash == FE_HASH_STRING);
    if (bi == FE_BI_WRITE_I64 && (a0_deref.kind == FE_TY_STR || is_string_struct)) {
        if (uint(arg_base) + 1u >= FE_MAX_REGS) {
            fe_set_err(st, ERR_REG_OVERFLOW, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        if (uint(arg_base) + 2u > st.max_regs) st.max_regs = uint(arg_base) + 2u;
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base) + 1u, uint(arg_base), 0u, 8));
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base), uint(arg_base), 0u, 0));
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), 2u, BUILTIN_WRITE_STR));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_WRITE_I64 && arg0_ty.kind == FE_TY_BOOL) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_buf = fe_alloc_temp(st);
        uchar r_wt = fe_alloc_temp(st);
        uchar r_wf = fe_alloc_temp(st);
        uchar r_w = fe_alloc_temp(st);
        uchar r_l4 = fe_alloc_temp(st);
        uchar r_l5 = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_buf), 0u, 0u, 8));
        fe_emit_const_i64(st, r_wt, 0x65757274u, 0x00000000u);
        fe_emit_const_i64(st, r_wf, 0x736c6166u, 0x00000065u);
        fe_emit(st, encode_insn(OP_SELECT, uint(r_w), uint(r_wt), uint(r_wf), int(arg_base)));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_buf), uint(r_w), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_l4), 0u, 0u, 4));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_l5), 0u, 0u, 5));
        fe_emit(st, encode_insn(OP_SELECT, uint(arg_base) + 1u, uint(r_l4), uint(r_l5), int(arg_base)));
        fe_emit(st, encode_insn(OP_MOV, uint(arg_base), uint(r_buf), 0u, 0));
        if (uint(arg_base) + 2u > st.max_regs) st.max_regs = uint(arg_base) + 2u;
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), 2u, BUILTIN_WRITE_STR));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_WRITE_I64 && fe_ty_is_char(arg0_ty)) {
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_hdr = fe_emit_char_to_str_hdr(st, arg_base);
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base) + 1u, uint(r_hdr), 0u, 8));
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base), uint(r_hdr), 0u, 0));
        if (uint(arg_base) + 2u > st.max_regs) st.max_regs = uint(arg_base) + 2u;
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), 2u, BUILTIN_WRITE_STR));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_WRITE_I64 && arg0_ty.kind == FE_TY_F64) {
        uint fmt_fid = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, FE_HASH_ERIS_FMT_F64);
        if (fmt_fid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_FN, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        if (st.temp_top < uint(arg_base) + 2u) st.temp_top = uint(arg_base) + 2u;
        uchar r_sret = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_sret), 0u, 0u, 24));
        fe_emit(st, encode_insn(OP_MOV, uint(arg_base) + 1u, uint(r_sret), 0u, 0));
        if (uint(arg_base) + 2u > st.max_regs) st.max_regs = uint(arg_base) + 2u;
        fe_emit(st, encode_insn(OP_CALL, uint(r_sret), uint(arg_base), 2u, int(fmt_fid)));
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base) + 1u, uint(r_sret), 0u, 8));
        fe_emit(st, encode_insn(OP_LOAD64, uint(arg_base), uint(r_sret), 0u, 0));
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), 2u, BUILTIN_WRITE_STR));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_WRITE_I64 && fe_ty_is_unsigned(arg0_ty) && !fe_ty_is_untyped_int(arg0_ty)) {
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), 1u, BUILTIN_WRITE_U64));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi <= FE_BI_EXIT) {
        fe_emit(st, encode_insn(OP_EXTERN_CALL, uint(call_dst), uint(arg_base), uint(argc), int(bi)));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_LOAD64) {
        fe_emit(st, encode_insn(OP_ADD, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_LOAD64, uint(call_dst), uint(call_dst), 0u, 0));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_STORE64) {
        fe_emit(st, encode_insn(OP_ADD, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(call_dst), uint(arg_base) + 2u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_LOAD8) {
        fe_emit(st, encode_insn(OP_ADD, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_LOAD8, uint(call_dst), uint(call_dst), 0u, 0));
        return fe_val_make(call_dst, fe_ty_u8_lit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_STORE8) {
        fe_emit(st, encode_insn(OP_ADD, uint(call_dst), uint(arg_base), uint(arg_base) + 1u, 0));
        fe_emit(st, encode_insn(OP_STORE8, uint(call_dst), uint(arg_base) + 2u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    if (bi == FE_BI_TRAP) {
        fe_emit(st, encode_insn(OP_TRAP, 0u, 0u, 0u, int(trap_code)));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(call_dst), 0u, 0u, 0));
        return fe_val_make(call_dst, fe_ty_int_lit(), 0xFF, 0, 0, 0);
    }
    fe_set_err(st, ERR_UNKNOWN_FN, tok);
    return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
}

// Coerce `&[T; N]` / `&mut [T; N]` into a 16-byte slice fat pointer `[ptr, N]` when `expected` is `FE_TY_SLICE`.
__attribute__((noinline))
static FeVal fe_coerce_to_slice(
    thread FeState& st,
    TypeDesc        expected,
    FeVal           actual,
    uint            min_temp_floor
) {
    if (expected.kind == FE_TY_SLICE && actual.ty.kind == FE_TY_REF && (actual.ty.flags & 0xFFu) == FE_TY_ARRAY) {
        uint saved_top = st.temp_top;
        uint floor_r = max(saved_top, min_temp_floor);
        if (uint(actual.reg) + 1u > floor_r) floor_r = uint(actual.reg) + 1u;
        st.temp_top = floor_r;
        uchar r_fat = fe_alloc_temp(st);
        uchar r_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(actual.reg), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(actual.ty.len)));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_len), 0u, 8));
        st.temp_top = max(saved_top, uint(r_fat) + 1u);
        return fe_val_make(r_fat, expected, 0xFF, 1, 0, 0);
    }
    return actual;
}

// Emit postfix `?` try operator on an `Option` / `Result` enum value.
__attribute__((noinline))
static FeVal fe_emit_try_op(
    thread FeState& st,
    FeVal           val,
    uint            floor_r,
    uint            tok
) {
    if (val.ty.kind == FE_TY_REF) {
        val.ty = fe_ty_deref(val.ty);
    }
    if (val.ty.kind != FE_TY_ENUM) {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    if (st.ret_ty.kind != FE_TY_ENUM || st.has_sret == 0u) {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }

    EnumDef edef = st.enums[val.ty.id];
    uint ok_vidx = 0xFFFFFFFFu;
    uint err_vidx = 0xFFFFFFFFu;
    for (uint vi = 0u; vi < edef.variant_count; vi++) {
        uint idx = edef.variant_start + vi;
        uint vh = st.variants[idx].name_hash;
        if (vh == FE_HASH_OK || vh == FE_HASH_SOME) ok_vidx = idx;
        else if (vh == FE_HASH_ERR || vh == FE_HASH_NONE) err_vidx = idx;
    }
    if (ok_vidx == 0xFFFFFFFFu || err_vidx == 0xFFFFFFFFu) {
        fe_set_err(st, ERR_TYPE_MISMATCH, tok);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }

    VariantDef ok_v = st.variants[ok_vidx];
    VariantDef err_v = st.variants[err_vidx];

    uint saved_top = max(st.temp_top, max(floor_r, uint(val.reg) + 1u));
    st.temp_top = saved_top;
    uchar r_tag = fe_alloc_temp(st);
    uchar r_ok_tag = fe_alloc_temp(st);
    uchar r_is_ok = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(val.reg), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_ok_tag), 0u, 0u, int(ok_v.tag)));
    fe_emit(st, encode_insn(OP_EQ, uint(r_is_ok), uint(r_tag), uint(r_ok_tag), 0));
    uint jnz_ok = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_is_ok), 0u, 0u, 0));

    // Failure branch: early return failure enum via `sret`
    if (st.ret_ty.id == val.ty.id) {
        fe_emit_memcpy_qwords(st, st.sret_reg, 0u, val.reg, 0u, st.ret_byte_size);
        fe_emit(st, encode_insn(OP_RET, uint(st.sret_reg), 0u, 0u, 0));
    } else {
        // Cross-enum Result<T1, E> -> Result<T2, E> or Option<T1> -> Option<T2>
        EnumDef ret_edef = st.enums[st.ret_ty.id];
        uint ret_err_idx = 0xFFFFFFFFu;
        for (uint vi = 0u; vi < ret_edef.variant_count; vi++) {
            uint idx = ret_edef.variant_start + vi;
            if (st.variants[idx].name_hash == err_v.name_hash) {
                ret_err_idx = idx;
                break;
            }
        }
        if (ret_err_idx == 0xFFFFFFFFu || st.variants[ret_err_idx].field_count != err_v.field_count) {
            fe_set_err(st, ERR_TYPE_MISMATCH, tok);
            return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
        }
        VariantDef ret_err_v = st.variants[ret_err_idx];
        uchar r_etag = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_etag), 0u, 0u, int(ret_err_v.tag)));
        fe_emit(st, encode_insn(OP_STORE64, uint(st.sret_reg), uint(r_etag), 0u, 0));
        for (uint f = 0u; f < err_v.field_count; f++) {
            TypeDesc merged = ret_err_v.field_tys[f];
            if (!fe_check_assignable(ret_err_v.field_tys[f], err_v.field_tys[f], merged)) {
                fe_set_err(st, ERR_TYPE_MISMATCH, tok);
                return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
            }
            uint fsz = fe_type_byte_size(err_v.field_tys[f], st.structs, st.enums);
            fe_emit_memcpy_qwords(st, st.sret_reg, ret_err_v.field_offsets[f], val.reg, err_v.field_offsets[f], fsz);
        }
        fe_emit(st, encode_insn(OP_RET, uint(st.sret_reg), 0u, 0u, 0));
    }

    // Success branch: unwrap payload field 0
    fe_patch_jmp(st, jnz_ok, st.pc);
    st.temp_top = floor_r;
    uchar dst = (uint(val.reg) >= floor_r) ? val.reg : fe_alloc_temp(st);
    if (ok_v.field_count == 0u) {
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, 0));
        st.temp_top = max(floor_r, uint(dst) + 1u);
        return fe_val_make(dst, fe_ty_unit(), 0xFF, 0, 0, 0);
    }
    TypeDesc pty = ok_v.field_tys[0];
    uint poff = ok_v.field_offsets[0];
    if (fe_ty_is_aggregate(pty)) {
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(dst), uint(val.reg), 0u, int(poff)));
        st.temp_top = max(floor_r, uint(dst) + 1u);
        return fe_val_make(dst, pty, 0xFF, 0, 0, 0);
    }
    fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(val.reg), 0u, int(poff)));
    st.temp_top = max(floor_r, uint(dst) + 1u);
    return fe_val_make(dst, pty, 0xFF, 0, 0, 0);
}

// Validate & place one argument into a pending `FE_OPK_BUILTIN` call frame (shared by `,` and `)`).
__attribute__((noinline))
static bool fe_push_builtin_arg(
    thread FeState&  st,
    thread FeOpItem& top,
    FeVal            arg
) {
    uint bi = top.aux;
    bool bi_is_str_struct = fe_is_string_struct(st, arg.ty);
    bool bi_is_seq_pred = (bi == FE_BI_STARTS_WITH || bi == FE_BI_ENDS_WITH || bi == FE_BI_CONTAINS ||
                           (bi >= FE_BI_STR_FIND && bi <= FE_BI_STR_STRIP_SUF) ||
                           bi == FE_BI_STR_REPLACE || bi == FE_BI_STR_SPLIT_ONCE);
    TypeDesc bi_arg_d = (arg.ty.kind == FE_TY_REF) ? fe_ty_deref(arg.ty) : arg.ty;
    bool bi_seq_ok = bi_is_seq_pred && (bi_arg_d.kind == FE_TY_STR || bi_is_str_struct ||
                                        bi_arg_d.kind == FE_TY_SLICE || bi_arg_d.kind == FE_TY_ARRAY);
    bool bi_char_pat = bi_is_seq_pred && !(bi == FE_BI_STR_REPLACE && top.c == 2) &&
                       (top.ty.kind == FE_TY_STR || fe_is_string_struct(st, top.ty)) &&
                       fe_ty_is_int(arg.ty);
    bool bi_elem_contains = (bi == FE_BI_CONTAINS) &&
                            top.ty.kind != FE_TY_STR &&
                            !fe_is_string_struct(st, top.ty) &&
                            arg.ty.kind == FE_TY_REF &&
                            bi_arg_d.kind != FE_TY_SLICE && bi_arg_d.kind != FE_TY_ARRAY;
    bool bi_any_agg = (bi == FE_BI_HASH_KEY || bi == FE_BI_SLOT_STORE ||
                       bi == FE_BI_SLOT_EQ || bi == FE_BI_SLOT_CMP ||
                       bi == FE_BI_MEM_REPLACE || bi == FE_BI_FMT_PUSH ||
                       bi == FE_BI_VEC_STRIDE || bi == FE_BI_VEC_LOAD ||
                       bi == FE_BI_VEC_STORE || bi == FE_BI_ENUM_AS_REF);
    if (fe_ty_is_aggregate(arg.ty) &&
        !(bi == FE_BI_WRITE_I64 && (arg.ty.kind == FE_TY_STR || bi_is_str_struct)) &&
        !bi_seq_ok && bi != FE_BI_SEQ_FILL && !bi_any_agg) {
        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
    }
    if (bi_char_pat) {
        arg.reg = fe_emit_char_to_str_hdr(st, arg.reg);
    }
    if ((bi == FE_BI_STR_REPEAT || bi == FE_BI_SEQ_ROTATE_LEFT || bi == FE_BI_SEQ_ROTATE_RIGHT) && !fe_ty_is_int(arg.ty)) {
        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
    }
    if (bi == FE_BI_STR_REPLACE && !bi_char_pat && !(bi_arg_d.kind == FE_TY_STR || bi_is_str_struct)) {
        fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
    }
    if (bi_elem_contains) {
        TypeDesc rty = top.ty;
        bool is_vec_c = (rty.kind == FE_TY_STRUCT);
        TypeDesc want_el = is_vec_c ? fe_vec_elem_ty(st, rty) : fe_ty_elem(rty);
        TypeDesc merged = want_el;
        if (!fe_check_assignable(want_el, bi_arg_d, merged)) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
        }
        uchar r_hdr = fe_alloc_temp(st);
        uchar r_one = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_hdr), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_one), 0u, 0u, 1));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(arg.reg), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_one), 0u, 8));
        arg.reg = r_hdr;
    }
    if (bi == FE_BI_SEQ_FILL) {
        TypeDesc want_el = (top.ty.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, top.ty) : fe_ty_elem(top.ty);
        TypeDesc merged = want_el;
        if (!fe_check_assignable(want_el, arg.ty, merged)) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
        }
    }
    if (bi == FE_BI_BINARY_SEARCH) {
        TypeDesc want_el = top.ty;
        TypeDesc merged = want_el;
        if (arg.ty.kind != FE_TY_REF || !fe_check_assignable(want_el, fe_ty_deref(arg.ty), merged)) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
        }
    }
    if ((bi == FE_BI_MIN || bi == FE_BI_MAX) && top.c == 1) {
        if (fe_ty_is_untyped_int(top.ty) && !fe_ty_is_untyped_int(arg.ty) && fe_ty_is_int(arg.ty)) {
            top.ty = arg.ty;
        }
    }
    if (bi == FE_BI_MEM_SWAP && top.c == 1) {
        TypeDesc merged = top.ty;
        if (!fe_check_assignable(top.ty, arg.ty, merged)) {
            fe_set_err(st, fe_is_mut_mismatch(top.ty, arg.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, st.pos);
            return false;
        }
    }
    if (bi == FE_BI_MEM_REPLACE && top.c == 1) {
        TypeDesc want_t = fe_ty_deref(top.ty);
        TypeDesc merged = want_t;
        if (!fe_check_assignable(want_t, arg.ty, merged)) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
        }
    }
    if (bi_seq_ok && bi_arg_d.kind == FE_TY_ARRAY) {
        uchar r_hdr = fe_alloc_temp(st);
        uchar r_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_hdr), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(bi_arg_d.len)));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(arg.reg), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_len), 0u, 8));
        arg.reg = r_hdr;
    }
    if (uint(top.c) >= fe_builtin_arity(bi)) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
    if (top.c == 0) top.ty = arg.ty;
    if ((bi == FE_BI_SLOT_STORE || bi == FE_BI_SLOT_EQ || bi == FE_BI_SLOT_CMP) && top.c == 2) top.ty = arg.ty;
    if (bi == FE_BI_FMT_PUSH && top.c == 1) top.ty = arg.ty;
    uint slot_reg = uint(top.b) + uint(top.c);
    if (slot_reg >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); return false; }
    if (uint(arg.reg) != slot_reg) {
        fe_emit(st, encode_insn(OP_MOV, slot_reg, uint(arg.reg), 0u, 0));
    }
    if (slot_reg + 1u > st.max_regs) st.max_regs = slot_reg + 1u;
    top.c++;
    return true;
}

