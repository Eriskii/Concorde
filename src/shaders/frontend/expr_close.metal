// Expression delimiter-closing handlers (`)`, `]`, `{` for if-expr, and `}` for if/block-expr).

__attribute__((noinline))
static bool fe_parse_expr_close_delim(thread FeState& st, thread FeExprCtx& ex, uint k) {
    if (k == TOK_RPAREN) {
    if (ex.nested_depth == 0u) return false;
    for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u; g++) {
        if (ex.op_stack[ex.op_top - 1u].prec == 0u) break;
        FeOpItem item = ex.op_stack[--ex.op_top];
        fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
    }
    if (st.error_code != ERR_NONE || ex.op_top == 0u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
    FeOpItem top = ex.op_stack[--ex.op_top];
    ex.nested_depth--;
    if (top.kind == FE_OPK_CALL) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal arg = ex.val_stack[--ex.val_top];
        fe_place_call_arg(st, top.aux, top.b, top.c, arg, st.pos);
        if (st.error_code != ERR_NONE) return false;
        top.c++;
        FeVal res = fe_finish_call(st, top.a, top.b, top.c, top.aux, st.pos);
        if (st.error_code != ERR_NONE) return false;
        st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(top.a) + 1u);
        ex.val_stack[ex.val_top++] = res;
    } else if (top.kind == FE_OPK_BUILTIN) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal arg = ex.val_stack[--ex.val_top];
        uint bi = top.aux;
        bool bi_is_str_struct = fe_is_string_struct(st, arg.ty);
        bool bi_is_seq_pred = (bi >= FE_BI_STARTS_WITH && bi <= FE_BI_CONTAINS) ||
                              (bi >= FE_BI_STR_FIND && bi <= FE_BI_STR_STRIP_SUF) ||
                              bi == FE_BI_STR_REPLACE || bi == FE_BI_STR_SPLIT_ONCE;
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
                           bi == FE_BI_MEM_REPLACE || bi == FE_BI_FMT_PUSH);
        if (fe_ty_is_aggregate(arg.ty) &&
            !(bi == FE_BI_WRITE_I64 && (arg.ty.kind == FE_TY_STR || bi_is_str_struct)) &&
            !bi_seq_ok && bi != FE_BI_SEQ_FILL && !bi_any_agg) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
        }
        if (bi_char_pat) {
            arg.reg = fe_emit_char_to_str_hdr(st, arg.reg);
        }
        if (bi == FE_BI_STR_REPEAT && !fe_ty_is_int(arg.ty)) {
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
            uchar r_eptr = arg.reg;
            if (is_vec_c && want_el.kind == FE_TY_U8) {
                uchar r_slot = fe_alloc_temp(st);
                uchar r_b = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_slot), 0u, 0u, 8));
                fe_emit(st, encode_insn(OP_LOAD8, uint(r_b), uint(arg.reg), 0u, 0));
                fe_emit(st, encode_insn(OP_STORE64, uint(r_slot), uint(r_b), 0u, 0));
                r_eptr = r_slot;
            }
            uchar r_hdr = fe_alloc_temp(st);
            uchar r_one = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_hdr), 0u, 0u, 16));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_one), 0u, 0u, 1));
            fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_eptr), 0u, 0));
            fe_emit(st, encode_insn(OP_STORE64, uint(r_hdr), uint(r_one), 0u, 8));
            arg.reg = r_hdr;
        }
        if (bi == FE_BI_SEQ_FILL) {
            TypeDesc want_el = fe_ty_elem(top.ty);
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
        FeVal res = fe_finish_builtin(st, top.a, top.b, top.c, bi, top.aux2, top.ty, st.pos);
        if (st.error_code != ERR_NONE) return false;
        st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(top.a) + 1u);
        ex.val_stack[ex.val_top++] = res;
    } else if (top.kind == FE_OPK_CLOSURE_CALL) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal arg = ex.val_stack[--ex.val_top];
        FeClosureDef cl = st.closures[top.aux];
        uint aidx = uint(top.c);
        if (aidx >= cl.param_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
        TypeDesc expected = cl.param_tys[aidx];
        TypeDesc merged = arg.ty;
        if (expected.kind != FE_TY_UNKNOWN) {
            if (!fe_check_assignable(expected, arg.ty, merged)) {
                fe_set_err(st, fe_is_mut_mismatch(expected, arg.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, st.pos);
                return false;
            }
            merged = expected;
        }
        uint slot_reg = uint(top.b) + aidx;
        arg = fe_coerce_to_slice(st, expected, arg, slot_reg + 1u);
        if (slot_reg >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); return false; }
        if (uint(arg.reg) != slot_reg) {
            fe_emit(st, encode_insn(OP_MOV, slot_reg, uint(arg.reg), 0u, 0));
        }
        if (slot_reg + 1u > st.max_regs) st.max_regs = slot_reg + 1u;
        uchar atv = fe_uf_new(st, merged);
        top.aux2 |= (uint(atv) << (aidx * 8u));
        top.c++;
        if (uint(top.c) != cl.param_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
        if (ex.cl_depth >= FE_MAX_CL_CALL_DEPTH || ex.op_top >= FE_MAX_OP_STACK ||
            st.local_count + cl.param_count > FE_MAX_LOCALS) {
            fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
            return false;
        }
        FeClRetFrame rf;
        rf.saved_pos = st.pos + 1u;
        rf.saved_end_tok = st.end_tok;
        rf.saved_local_count = st.local_count;
        rf.saved_nested_depth = ex.nested_depth;
        rf.saved_stop_at_lbrace = ex.stop_at_lbrace ? 1u : 0u;
        rf.ret_ty = cl.ret_ty;
        ex.cl_stack[ex.cl_depth++] = rf;

        uint body_floor = max(st.temp_top, uint(top.b) + uint(top.c));
        st.temp_top = body_floor;
        for (uint pi = 0u; pi < cl.param_count; pi++) {
            uint li = st.local_count++;
            uchar ptv = uchar((top.aux2 >> (pi * 8u)) & 0xFFu);
            TypeDesc pty = fe_uf_resolve(st, ptv);
            uchar preg = top.b + uchar(pi);
            st.local_hash[li] = cl.param_hashes[pi];
            st.local_mut[li] = cl.param_mut[pi];
            st.local_tv[li] = ptv;
            if (!fe_ty_is_aggregate(pty) && cl.param_hashes[pi] != 0u && fe_is_addr_taken(st, cl.param_hashes[pi])) {
                uchar slot = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(slot), 0u, 0u, 8));
                fe_emit(st, encode_insn(OP_STORE64, uint(slot), uint(preg), 0u, 0));
                st.local_reg[li] = slot;
                st.local_in_mem[li] = 1;
            } else {
                st.local_reg[li] = preg;
                st.local_in_mem[li] = 0;
            }
        }
        if (st.temp_top < st.local_count) st.temp_top = st.local_count;
        if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

        FeOpItem body_op;
        body_op.kind = FE_OPK_CLOSURE_BODY;
        body_op.prec = 0u;
        body_op.a = 0; body_op.b = 0; body_op.c = 0;
        body_op.d = uchar(st.temp_top);
        body_op.aux = 0u; body_op.aux2 = 0u;
        body_op.ty = fe_ty_unknown();
        ex.op_stack[ex.op_top++] = body_op;

        st.pos = cl.body_start;
        st.end_tok = cl.body_end;
        ex.nested_depth = 0u;
        ex.stop_at_lbrace = false;
        ex.expect_operand = true;
        return true;
    } else if (top.kind == FE_OPK_TUPLE) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal ev = ex.val_stack[--ex.val_top];
        uint idx = uint(top.c);
        if (idx >= FE_MAX_TUPLE_ELEMS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        uint byte_off = top.aux;
        uint esz = fe_simple_type_byte_size(ev.ty, st.structs, st.enums);
        if (fe_ty_is_aggregate(ev.ty)) {
            fe_emit_memcpy_qwords(st, top.a, byte_off, ev.reg, 0u, esz);
        } else {
            fe_emit(st, encode_insn(OP_STORE64, uint(top.a), uint(ev.reg), 0u, int(byte_off)));
        }
        fe_tuple_set_elem(top.ty, idx, ev.ty);
        top.c++;
        uint tot = byte_off + esz;
        if (tot < 8u) tot = 8u;
        fe_patch_imm(st, top.aux2, int(tot));
        top.ty.len = uint(top.c);
        st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(top.a) + 1u);
        ex.val_stack[ex.val_top++] = fe_val_make(top.a, top.ty, 0xFF, 1, 0, 0);
    } else if (top.kind == FE_OPK_VARIANT) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal arg = ex.val_stack[--ex.val_top];
        VariantDef vdef = st.variants[top.aux];
        uint fi = uint(top.b);
        if (fi >= vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
        fe_store_typed(st, top.a, vdef.field_offsets[fi], vdef.field_tys[fi], arg, st.pos);
        if (st.error_code != ERR_NONE) return false;
        if (fi + 1u != vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
        st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(top.a) + 1u);
        ex.val_stack[ex.val_top++] = fe_val_make(top.a, top.ty, 0xFF, 1, 0, 0);
    } else if (top.kind == FE_OPK_TUPLE_STRUCT) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal arg = ex.val_stack[--ex.val_top];
        StructDef sdef = st.structs[top.aux];
        uint fi = uint(top.b);
        if (fi >= sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
        FieldDef fd = st.fields[sdef.field_start + fi];
        fe_store_typed(st, top.a, fd.byte_offset, fd.ty, arg, st.pos);
        if (st.error_code != ERR_NONE) return false;
        if (fi + 1u != sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
        st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(top.a) + 1u);
        ex.val_stack[ex.val_top++] = fe_val_make(top.a, top.ty, 0xFF, 1, 0, 0);
    } else if (top.kind != FE_OPK_LPAREN) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }
    st.pos++; // consume `)`
    ex.expect_operand = false;
    } else if (k == TOK_RBRACKET) {
    if (ex.nested_depth == 0u) return false;
    for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u; g++) {
        if (ex.op_stack[ex.op_top - 1u].prec == 0u) break;
        FeOpItem item = ex.op_stack[--ex.op_top];
        fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
    }
    if (st.error_code != ERR_NONE || ex.op_top == 0u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
    FeOpItem top = ex.op_stack[--ex.op_top];
    ex.nested_depth--;

    if (top.kind == FE_OPK_ARRAY_LIT) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal ev = ex.val_stack[--ex.val_top];
        uint idx = uint(top.c);
        if (idx == 0u && top.ty.kind == FE_TY_UNKNOWN) {
            TypeDesc ety = (ev.ty.kind == FE_TY_U8) ? fe_ty_u8() : (fe_ty_is_untyped_int(ev.ty) ? fe_ty_i64() : ev.ty);
            top.ty = ety;
            uint tot = fe_type_byte_size(fe_ty_make_array(ety, top.aux), st.structs, st.enums);
            fe_patch_imm(st, top.aux2, int(tot));
        }
        TypeDesc ety = top.ty;
        if (ety.kind == FE_TY_U8) {
            TypeDesc merged = ety;
            if (!fe_check_assignable(ety, ev.ty, merged)) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false; }
            fe_emit(st, encode_insn(OP_STORE8, uint(top.a), uint(ev.reg), 0u, int(idx)));
        } else {
            uint esz = fe_type_byte_size(ety, st.structs, st.enums);
            fe_store_typed(st, top.a, idx * esz, ety, ev, st.pos);
        }
        if (st.error_code != ERR_NONE) return false;
        st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(top.a) + 1u);
        ex.val_stack[ex.val_top++] = fe_val_make(top.a, fe_ty_make_array(ety, top.aux), 0xFF, 1, 0, 0);
    } else if (top.kind == FE_OPK_SLICE_RANGE) {
        // Sub-slice `&arr[a..b]`, `&s[a..b]`, `&str[a..b]`
        if (ex.val_top < 2u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal end_v = ex.val_stack[--ex.val_top];
        FeVal start_v = ex.val_stack[--ex.val_top];
        if ((!fe_ty_is_int(start_v.ty) && start_v.ty.kind != FE_TY_UNKNOWN) ||
            (!fe_ty_is_int(end_v.ty) && end_v.ty.kind != FE_TY_UNKNOWN)) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
            return false;
        }
        bool want_mut = false;
        if (ex.op_top > 0u && ex.op_stack[ex.op_top - 1u].kind == FE_OPK_REF) {
            FeOpItem rop = ex.op_stack[--ex.op_top];
            want_mut = (rop.a != 0);
            if (want_mut && top.c == 0) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, rop.aux);
                return false;
            }
        }
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
        uint safe_top = max(floor_r, max(uint(top.a) + 1u, max(uint(start_v.reg) + 1u, uint(end_v.reg) + 1u)));
        st.temp_top = safe_top;

        uchar r_end = end_v.reg;
        if (top.aux2 != 0u) {
            r_end = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_end), uint(end_v.reg), 0u, 1));
        }

        uchar r_base_ptr = top.a;
        uchar r_base_len = fe_alloc_temp(st);
        if (top.ty.kind == FE_TY_ARRAY) {
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_base_len), 0u, 0u, int(top.ty.len)));
        } else {
            r_base_ptr = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_base_ptr), uint(top.a), 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_base_len), uint(top.a), 0u, 8));
        }

        fe_emit_slice_range_check(st, start_v.reg, r_end, r_base_len);

        TypeDesc res_ty = fe_ty_str();
        uint esz = 1u;
        if (top.ty.kind == FE_TY_STR || fe_is_string_struct(st, top.ty)) {
            res_ty = fe_ty_str();
            esz = 1u;
        } else if (top.ty.kind == FE_TY_STRUCT) {
            TypeDesc elem_ty = fe_vec_elem_ty(st, top.ty);
            if (elem_ty.kind == FE_TY_UNKNOWN || elem_ty.kind == FE_TY_U8) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                return false;
            }
            esz = 8u;
            res_ty = fe_ty_make_slice(elem_ty, want_mut);
        } else {
            TypeDesc elem_ty = fe_ty_elem(top.ty);
            esz = fe_elem_stride(elem_ty, st.structs, st.enums);
            res_ty = fe_ty_make_slice(elem_ty, want_mut);
        }

        uchar r_new_len = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_SUB, uint(r_new_len), uint(r_end), uint(start_v.reg), 0));
        uchar r_new_ptr = fe_alloc_temp(st);
        if (esz == 1u) {
            fe_emit(st, encode_insn(OP_ADD, uint(r_new_ptr), uint(r_base_ptr), uint(start_v.reg), 0));
        } else {
            uchar r_sz = fe_alloc_temp(st);
            uchar r_off = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
            fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(start_v.reg), uint(r_sz), 0));
            fe_emit(st, encode_insn(OP_ADD, uint(r_new_ptr), uint(r_base_ptr), uint(r_off), 0));
        }

        uchar r_fat = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_new_ptr), 0u, 0));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_new_len), 0u, 8));
        ex.val_stack[ex.val_top++] = fe_val_make(r_fat, res_ty, 0xFF, 1, 0, 0);
        st.temp_top = max(floor_r, uint(r_fat) + 1u);
    } else if (top.kind == FE_OPK_INDEX) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal idx_v = ex.val_stack[--ex.val_top];
        if (!fe_ty_is_int(idx_v.ty) && idx_v.ty.kind != FE_TY_UNKNOWN) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
            return false;
        }

        uint next_after = (st.pos + 1u < st.end_tok) ? st.tokens[st.pos + 1u].kind : TOK_EOF;
        bool take_ref = (ex.op_top > 0u && ex.op_stack[ex.op_top - 1u].kind == FE_OPK_REF &&
                         next_after != TOK_DOT && next_after != TOK_LBRACKET);
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);

        if (top.ty.kind == FE_TY_STR || fe_is_string_struct(st, top.ty)) {
            // Byte indexing `s[i]` on `&str` / `String` (bounds-checked against `[s + 8]`, loads via `OP_LOAD8`)
            st.temp_top = max(floor_r, max(uint(top.a) + 1u, uint(idx_v.reg) + 1u));
            uchar r_ptr = fe_alloc_temp(st);
            uchar r_len = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(top.a), 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(top.a), 0u, 8));
            fe_emit_bounds_check_reg(st, idx_v.reg, r_len);
            uchar dst = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ADD, uint(dst), uint(r_ptr), uint(idx_v.reg), 0));
            fe_emit(st, encode_insn(OP_LOAD8, uint(dst), uint(dst), 0u, 0));
            ex.val_stack[ex.val_top++] = fe_val_make(dst, fe_ty_u8_lit(), 0xFF, 0, 0, 0);
            st.temp_top = max(floor_r, uint(dst) + 1u);
        } else if (top.ty.kind == FE_TY_SLICE || top.ty.kind == FE_TY_STRUCT) {
            // Runtime bounds-checked slice or Vec<T> indexing `s[i]` / `v[i]`
            bool is_vec_idx = (top.ty.kind == FE_TY_STRUCT);
            TypeDesc elem_ty = is_vec_idx ? fe_vec_elem_ty(st, top.ty) : fe_ty_elem(top.ty);
            uint esz = is_vec_idx ? 8u : fe_elem_stride(elem_ty, st.structs, st.enums);
            st.temp_top = max(floor_r, max(uint(top.a) + 1u, uint(idx_v.reg) + 1u));
            uchar r_ptr = fe_alloc_temp(st);
            uchar r_len = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(top.a), 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(top.a), 0u, 8));
            fe_emit_bounds_check_reg(st, idx_v.reg, r_len);

            if (take_ref) {
                FeOpItem rop = ex.op_stack[--ex.op_top];
                bool want_mut = (rop.a != 0);
                if (want_mut && top.c == 0) {
                    fe_set_err(st, ERR_IMMUTABLE_ASSIGN, rop.aux);
                    return false;
                }
                uchar r_addr = fe_alloc_temp(st);
                if (esz == 1u) {
                    fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(r_ptr), uint(idx_v.reg), 0));
                } else {
                    uchar r_sz = fe_alloc_temp(st);
                    uchar r_off = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                    fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(idx_v.reg), uint(r_sz), 0));
                    fe_emit(st, encode_insn(OP_ADD, uint(r_addr), uint(r_ptr), uint(r_off), 0));
                }
                ex.val_stack[ex.val_top++] = fe_val_make(r_addr, fe_ty_make_ref(elem_ty, want_mut), 0xFF, 0, 0, 0);
                st.temp_top = max(floor_r, uint(r_addr) + 1u);
            } else if (!is_vec_idx && elem_ty.kind == FE_TY_U8) {
                uchar dst = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ADD, uint(dst), uint(r_ptr), uint(idx_v.reg), 0));
                fe_emit(st, encode_insn(OP_LOAD8, uint(dst), uint(dst), 0u, 0));
                ex.val_stack[ex.val_top++] = fe_val_make(dst, fe_ty_u8_lit(), 0xFF, 0, top.c, 1);
                st.temp_top = max(floor_r, uint(dst) + 1u);
            } else if (!is_vec_idx && fe_ty_is_aggregate(elem_ty)) {
                uchar r_sz = fe_alloc_temp(st);
                uchar r_off = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(idx_v.reg), uint(r_sz), 0));
                fe_emit(st, encode_insn(OP_ADD, uint(r_sz), uint(r_ptr), uint(r_off), 0));
                ex.val_stack[ex.val_top++] = fe_val_make(r_sz, elem_ty, 0xFF, 0, top.c, 1);
                st.temp_top = max(floor_r, uint(r_sz) + 1u);
            } else {
                uchar dst = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(dst), uint(r_ptr), uint(idx_v.reg), 0));
                ex.val_stack[ex.val_top++] = fe_val_make(dst, elem_ty, 0xFF, 0, top.c, 1);
                st.temp_top = max(floor_r, uint(dst) + 1u);
            }
        } else {
            // Fixed array indexing `arr[i]`
            TypeDesc elem_ty = fe_ty_elem(top.ty);
            uint esz = fe_elem_stride(elem_ty, st.structs, st.enums);
            st.temp_top = max(floor_r, max(uint(top.a) + 1u, uint(idx_v.reg) + 1u));
            fe_emit_bounds_check(st, idx_v.reg, top.ty.len);

            if (take_ref) {
                FeOpItem rop = ex.op_stack[--ex.op_top];
                bool want_mut = (rop.a != 0);
                if (want_mut && top.c == 0) {
                    fe_set_err(st, ERR_IMMUTABLE_ASSIGN, rop.aux);
                    return false;
                }
                uchar r_sz = fe_alloc_temp(st);
                if (esz == 1u) {
                    fe_emit(st, encode_insn(OP_ADD, uint(r_sz), uint(top.a), uint(idx_v.reg), 0));
                } else {
                    uchar r_off = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                    fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(idx_v.reg), uint(r_sz), 0));
                    fe_emit(st, encode_insn(OP_ADD, uint(r_sz), uint(top.a), uint(r_off), 0));
                }
                ex.val_stack[ex.val_top++] = fe_val_make(r_sz, fe_ty_make_ref(elem_ty, want_mut), 0xFF, 0, 0, 0);
                st.temp_top = max(floor_r, uint(r_sz) + 1u);
            } else if (elem_ty.kind == FE_TY_U8) {
                uchar dst = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ADD, uint(dst), uint(top.a), uint(idx_v.reg), 0));
                fe_emit(st, encode_insn(OP_LOAD8, uint(dst), uint(dst), 0u, 0));
                ex.val_stack[ex.val_top++] = fe_val_make(dst, fe_ty_u8_lit(), 0xFF, 0, top.c, 1);
                st.temp_top = max(floor_r, uint(dst) + 1u);
            } else if (fe_ty_is_aggregate(elem_ty)) {
                uchar r_sz = fe_alloc_temp(st);
                uchar r_off = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(idx_v.reg), uint(r_sz), 0));
                fe_emit(st, encode_insn(OP_ADD, uint(r_sz), uint(top.a), uint(r_off), 0));
                ex.val_stack[ex.val_top++] = fe_val_make(r_sz, elem_ty, 0xFF, 0, top.c, 1);
                st.temp_top = max(floor_r, uint(r_sz) + 1u);
            } else {
                uchar dst = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(dst), uint(top.a), uint(idx_v.reg), 0));
                ex.val_stack[ex.val_top++] = fe_val_make(dst, elem_ty, 0xFF, 0, top.c, 1);
                st.temp_top = max(floor_r, uint(dst) + 1u);
            }
        }
    } else {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }
    st.pos++; // consume `]`
    ex.expect_operand = false;
    } else if (k == TOK_LBRACE) {
    if (ex.nested_depth == 0u) return false;
    for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u; g++) {
        if (ex.op_stack[ex.op_top - 1u].prec == 0u) break;
        FeOpItem item = ex.op_stack[--ex.op_top];
        fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
    }
    if (st.error_code != ERR_NONE || ex.op_top == 0u || ex.op_stack[ex.op_top - 1u].kind != FE_OPK_IF_COND) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }
    if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
    FeVal cond = ex.val_stack[--ex.val_top];
    uint jz_pc = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(cond.reg), 0u, 0u, 0));
    ex.op_stack[ex.op_top - 1u].kind = FE_OPK_IF_THEN;
    ex.op_stack[ex.op_top - 1u].aux2 = jz_pc;
    uint blk_floor = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
    if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
    FeOpItem bitem;
    bitem.kind = FE_OPK_BLOCK;
    bitem.prec = 0u;
    bitem.a = uchar(st.pinned_temp_floor);
    bitem.b = uchar(st.local_count);
    bitem.c = 1; // owned by enclosing FE_OPK_IF_THEN
    bitem.d = uchar(blk_floor);
    bitem.aux = 0u; bitem.aux2 = 0u;
    bitem.ty = fe_ty_unknown();
    if (blk_floor > st.pinned_temp_floor) st.pinned_temp_floor = blk_floor;
    st.temp_top = max(blk_floor, st.pinned_temp_floor);
    ex.op_stack[ex.op_top++] = bitem;
    ex.nested_depth++;
    st.pos++; // consume `{`
    ex.expect_operand = true;
    } else {
    if (ex.nested_depth == 0u) return false;
    for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u; g++) {
        if (ex.op_stack[ex.op_top - 1u].prec == 0u) break;
        FeOpItem item = ex.op_stack[--ex.op_top];
        fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
    }
    if (st.error_code != ERR_NONE || ex.op_top == 0u) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }
    uint top_k = ex.op_stack[ex.op_top - 1u].kind;
    if (top_k == FE_OPK_BLOCK) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeOpItem bop = ex.op_stack[--ex.op_top];
        ex.nested_depth--;
        st.local_count = uint(bop.b);
        st.pinned_temp_floor = uint(bop.a);
        if (bop.c == 0) {
            st.pos++; // consume `}`
            st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(ex.val_stack[ex.val_top - 1u].reg) + 1u);
        }
        ex.expect_operand = false;
    } else if (top_k == FE_OPK_IF_THEN) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal tv = ex.val_stack[--ex.val_top];
        FeOpItem iop = ex.op_stack[ex.op_top - 1u];
        if (iop.b == 0) {
            iop.ty = tv.ty;
            iop.b = 1;
        } else {
            TypeDesc merged = iop.ty;
            if (!fe_check_assignable(iop.ty, tv.ty, merged)) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                return false;
            }
            iop.ty = merged;
        }
        if (tv.reg != iop.a) {
            fe_emit(st, encode_insn(OP_MOV, uint(iop.a), uint(tv.reg), 0u, 0));
        }
        uint end_jmp_pc = st.pc;
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, as_type<int>(iop.aux)));
        fe_patch_jmp(st, iop.aux2, st.pc);
        iop.aux = end_jmp_pc + 1u;
        st.pos++; // consume `}`
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_ELSE) {
            st.pos++; // consume `else`
            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_IF) {
                iop.kind = FE_OPK_IF_COND;
                ex.op_stack[ex.op_top - 1u] = iop;
                st.pos++; // consume `if`
                st.temp_top = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
                ex.expect_operand = true;
            } else if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_LBRACE) {
                iop.kind = FE_OPK_IF_ELSE;
                ex.op_stack[ex.op_top - 1u] = iop;
                uint eblk_floor = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
                if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
                FeOpItem eb;
                eb.kind = FE_OPK_BLOCK;
                eb.prec = 0u;
                eb.a = uchar(st.pinned_temp_floor);
                eb.b = uchar(st.local_count);
                eb.c = 1; // owned by enclosing FE_OPK_IF_ELSE
                eb.d = uchar(eblk_floor);
                eb.aux = 0u; eb.aux2 = 0u;
                eb.ty = fe_ty_unknown();
                if (eblk_floor > st.pinned_temp_floor) st.pinned_temp_floor = eblk_floor;
                st.temp_top = max(eblk_floor, st.pinned_temp_floor);
                ex.op_stack[ex.op_top++] = eb;
                ex.nested_depth++;
                st.pos++; // consume `{`
                ex.expect_operand = true;
            } else {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                return false;
            }
        } else {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return false;
        }
    } else if (top_k == FE_OPK_IF_ELSE) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal ev = ex.val_stack[--ex.val_top];
        FeOpItem iop = ex.op_stack[--ex.op_top];
        ex.nested_depth--;
        TypeDesc merged = iop.ty;
        if (!fe_check_assignable(iop.ty, ev.ty, merged)) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
            return false;
        }
        if (ev.reg != iop.a) {
            fe_emit(st, encode_insn(OP_MOV, uint(iop.a), uint(ev.reg), 0u, 0));
        }
        uint cur = iop.aux;
        for (uint jl = 0u; jl < 64u && cur != 0u; jl++) {
            uint jpc = cur - 1u;
            uint next_cur = uint(st.out_code[st.code_base + jpc] >> 32);
            fe_patch_jmp(st, jpc, st.pc);
            cur = next_cur;
        }
        st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(iop.a) + 1u);
        ex.val_stack[ex.val_top++] = fe_val_make(iop.a, merged, 0xFF, fe_ty_is_aggregate(merged) ? 1 : 0, 0, 0);
        st.pos++; // consume `}`
        ex.expect_operand = false;
    } else if (top_k == FE_OPK_STRUCT_LIT) {
        FeOpItem sop = ex.op_stack[--ex.op_top];
        ex.nested_depth--;
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal fv = ex.val_stack[--ex.val_top];
        if (sop.b == 0xFE) {
            // Struct update syntax `..base`: copy every unassigned field from `fv`
            if (fv.ty.kind != FE_TY_STRUCT || fv.ty.id != sop.aux) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
            }
            StructDef sdef = st.structs[sop.aux];
            st.temp_top = max(st.temp_top, max(uint(sop.a) + 1u, uint(fv.reg) + 1u));
            for (uint fi = 0u; fi < sdef.field_count; fi++) {
                if (fi < 32u && (sop.aux2 & (1u << fi)) != 0u) continue;
                FieldDef fd = st.fields[sdef.field_start + fi];
                if (fe_ty_is_aggregate(fd.ty)) {
                    uint fsz = fe_type_byte_size(fd.ty, st.structs, st.enums);
                    fe_emit_memcpy_qwords(st, sop.a, fd.byte_offset, fv.reg, fd.byte_offset, fsz);
                } else {
                    uchar tmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(fv.reg), 0u, int(fd.byte_offset)));
                    fe_emit(st, encode_insn(OP_STORE64, uint(sop.a), uint(tmp), 0u, int(fd.byte_offset)));
                    st.temp_top = uint(tmp);
                }
            }
        } else {
            FieldDef fd = st.fields[st.structs[sop.aux].field_start + uint(sop.b)];
            fe_store_typed(st, sop.a, fd.byte_offset, fd.ty, fv, st.pos);
        }
        if (st.error_code != ERR_NONE) return false;
        st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(sop.a) + 1u);
        ex.val_stack[ex.val_top++] = fe_val_make(sop.a, sop.ty, 0xFF, 1, 0, 0);
        st.pos++; // consume `}`
        ex.expect_operand = false;
    } else {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }
    }
    return true;
}
