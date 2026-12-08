// Expression `;` (repeat array lit / block statement) and `,` (call/builtin/tuple/array/struct arg) handlers.

__attribute__((noinline))
static bool fe_parse_expr_semi_comma(thread FeState& st, thread FeExprCtx& ex, uint k) {
    if (k == TOK_SEMI) {
    // Valid inside `[val; N]` array repeat literal, `FE_OPK_LET_INIT`, or `FE_OPK_BLOCK`!
    if (ex.nested_depth == 0u) return false;
    for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u; g++) {
        if (ex.op_stack[ex.op_top - 1u].prec == 0u) break;
        FeOpItem item = ex.op_stack[--ex.op_top];
        fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
    }
    if (st.error_code != ERR_NONE || ex.op_top == 0u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
    uint semi_k = ex.op_stack[ex.op_top - 1u].kind;
    if (semi_k == FE_OPK_LET_INIT) {
        FeOpItem lop = ex.op_stack[--ex.op_top];
        ex.nested_depth--;
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal rhs = ex.val_stack[--ex.val_top];
        TypeDesc final_ty = rhs.ty;
        if (lop.ty.kind != FE_TY_UNKNOWN) {
            if (!fe_check_assignable(lop.ty, rhs.ty, final_ty)) {
                fe_set_err(st, fe_is_mut_mismatch(lop.ty, rhs.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, lop.aux2);
                return false;
            }
            rhs = fe_coerce_to_slice(st, lop.ty, rhs, st.temp_top);
            final_ty = lop.ty;
        }
        if (lop.b == 0) {
            if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
            uint li = st.local_count++;
            uchar lreg = uchar(floor_r);
            uchar ltv = fe_uf_new(st, final_ty);
            if (rhs.tv != 0xFF && lop.ty.kind == FE_TY_UNKNOWN) {
                fe_uf_union(st, ltv, rhs.tv, lop.aux2);
            }
            st.local_hash[li] = lop.aux;
            st.local_mut[li] = lop.a;
            st.local_in_mem[li] = 0;
            st.local_tv[li] = ltv;
            if (fe_ty_is_aggregate(final_ty)) {
                if (rhs.is_fresh == 0) {
                    uint sz = fe_type_byte_size(final_ty, st.structs, st.enums);
                    uint safe_r = max(floor_r, uint(rhs.reg) + 1u);
                    if (safe_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); return false; }
                    lreg = uchar(safe_r);
                    if (safe_r + 1u > st.temp_top) st.temp_top = safe_r + 1u;
                    if (safe_r + 1u > st.max_regs) st.max_regs = safe_r + 1u;
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(sz)));
                    fe_emit_memcpy_qwords(st, lreg, 0u, rhs.reg, 0u, sz);
                } else if (uint(rhs.reg) >= floor_r) {
                    lreg = rhs.reg;
                } else {
                    if (floor_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); return false; }
                    lreg = uchar(floor_r);
                    fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs.reg), 0u, 0));
                }
            } else if (fe_is_addr_taken(st, lop.aux)) {
                uint safe_r = max(floor_r, uint(rhs.reg) + 1u);
                if (safe_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); return false; }
                lreg = uchar(safe_r);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(rhs.reg), 0u, 0));
                st.local_in_mem[li] = 1;
            } else if (uint(rhs.reg) >= floor_r) {
                lreg = rhs.reg;
            } else {
                if (floor_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); return false; }
                lreg = uchar(floor_r);
                fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs.reg), 0u, 0));
            }
            st.local_reg[li] = lreg;
            if (uint(lreg) + 1u > st.pinned_temp_floor) st.pinned_temp_floor = uint(lreg) + 1u;
            if (uint(lreg) + 1u > st.max_regs) st.max_regs = uint(lreg) + 1u;
        }
        st.temp_top = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
        st.pos++; // consume `;`
        ex.expect_operand = true;
        return true;
    }
    if (semi_k == FE_OPK_BLOCK) {
        if (ex.val_top > 0u) ex.val_top--;
        st.temp_top = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
        st.pos++; // consume `;`
        ex.expect_operand = true;
        return true;
    }
    if (semi_k != FE_OPK_ARRAY_LIT || ex.op_stack[ex.op_top - 1u].b == 0) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }
    FeOpItem arr = ex.op_stack[--ex.op_top];
    ex.nested_depth--;
    if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
    FeVal init_v = ex.val_stack[--ex.val_top];
    TypeDesc elem_ty = init_v.ty;
    if (arr.ty.kind != FE_TY_UNKNOWN) {
        TypeDesc merged = arr.ty;
        if (!fe_check_assignable(arr.ty, init_v.ty, merged)) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
            return false;
        }
        elem_ty = arr.ty;
    } else if (fe_ty_is_untyped_int(elem_ty) && elem_ty.kind != FE_TY_U8) {
        elem_ty = fe_ty_i64();
    } else if (elem_ty.kind == FE_TY_U8) {
        elem_ty = fe_ty_u8();
    }
    uint arr_len = arr.aux;
    uint esz = fe_elem_stride(elem_ty, st.structs, st.enums);
    uint total_bytes = fe_type_byte_size(fe_ty_make_array(elem_ty, arr_len), st.structs, st.enums);
    fe_patch_imm(st, arr.aux2, int(total_bytes));

    if (elem_ty.kind == FE_TY_U8) {
        // Broadcast byte `b` to 8 bytes `b * 0x0101_0101_0101_0101` and fill 8 bytes/iter!
        uint qwords = (arr_len + 7u) >> 3;
        uchar r_w = fe_alloc_temp(st);
        uchar r_mul = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_AND_MASK, uint(r_w), uint(init_v.reg), 0u, 8));
        fe_emit_const_i64(st, r_mul, 0x01010101u, 0x01010101u);
        fe_emit(st, encode_insn(OP_MUL, uint(r_w), uint(r_w), uint(r_mul), 0));
        if (qwords <= 8u) {
            for (uint qi = 0u; qi < qwords; qi++) {
                fe_emit(st, encode_insn(OP_STORE64, uint(arr.a), uint(r_w), 0u, int(qi * 8u)));
            }
        } else {
            uchar r_i = fe_alloc_temp(st);
            uchar r_n = fe_alloc_temp(st);
            uchar r_c = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_n), 0u, 0u, int(qwords)));
            uint lpc = st.pc;
            fe_emit(st, encode_insn(OP_LT, uint(r_c), uint(r_i), uint(r_n), 0));
            uint exit_pc = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_c), 0u, 0u, 0));
            fe_emit(st, encode_insn(OP_STORE_IDX64, uint(arr.a), uint(r_i), uint(r_w), 0));
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lpc) - int(st.pc)));
            fe_patch_jmp(st, exit_pc, st.pc);
        }
    } else if (!fe_ty_is_aggregate(elem_ty) && arr_len <= 8u) {
        for (uint i = 0u; i < arr_len; i++) {
            fe_emit(st, encode_insn(OP_STORE64, uint(arr.a), uint(init_v.reg), 0u, int(i * 8u)));
        }
    } else if (!fe_ty_is_aggregate(elem_ty)) {
        // Runtime init loop for large `[val; N]` (6 instructions!)
        uchar r_i = fe_alloc_temp(st);
        uchar r_n = fe_alloc_temp(st);
        uchar r_c = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_i), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_n), 0u, 0u, int(arr_len)));
        uint lpc = st.pc;
        fe_emit(st, encode_insn(OP_LT, uint(r_c), uint(r_i), uint(r_n), 0));
        uint exit_pc = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_c), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_STORE_IDX64, uint(arr.a), uint(r_i), uint(init_v.reg), 0));
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_i), uint(r_i), 0u, 1));
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(lpc) - int(st.pc)));
        fe_patch_jmp(st, exit_pc, st.pc);
    } else {
        for (uint i = 0u; i < arr_len; i++) {
            fe_emit_memcpy_qwords(st, arr.a, i * esz, init_v.reg, 0u, esz);
        }
    }

    // Skip `; len ]`
    st.pos++; // consume `;`
    if (st.pos < st.end_tok && (st.tokens[st.pos].kind == TOK_INT || st.tokens[st.pos].kind == TOK_IDENT)) {
        st.pos++;
    }
    if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RBRACKET) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }
    st.pos++; // consume `]`
    uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
    st.temp_top = max(floor_r, uint(arr.a) + 1u);
    if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
    ex.val_stack[ex.val_top++] = fe_val_make(arr.a, fe_ty_make_array(elem_ty, arr_len), 0xFF, 1, 0, 0);
    ex.expect_operand = false;
    } else {
    if (ex.nested_depth == 0u) return false;
    for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u; g++) {
        if (ex.op_stack[ex.op_top - 1u].prec == 0u) break;
        FeOpItem item = ex.op_stack[--ex.op_top];
        fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
    }
    if (st.error_code != ERR_NONE || ex.op_top == 0u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
    uint top_idx = ex.op_top - 1u;
    uint tk = ex.op_stack[top_idx].kind;

    if (tk == FE_OPK_CALL) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal arg = ex.val_stack[--ex.val_top];
        fe_place_call_arg(st, ex.op_stack[top_idx].aux, ex.op_stack[top_idx].b, ex.op_stack[top_idx].c, arg, st.pos);
        if (st.error_code != ERR_NONE) return false;
        ex.op_stack[top_idx].c++;
        ex.op_stack[top_idx].d = ex.op_stack[top_idx].b + ex.op_stack[top_idx].c;
        st.temp_top = uint(ex.op_stack[top_idx].d);
        st.pos++; // consume `,`
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
            FeOpItem call = ex.op_stack[--ex.op_top];
            ex.nested_depth--;
            FeVal res = fe_finish_call(st, call.a, call.b, call.c, call.aux, st.pos);
            if (st.error_code != ERR_NONE) return false;
            st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(call.a) + 1u);
            ex.val_stack[ex.val_top++] = res;
            st.pos++;
            ex.expect_operand = false;
        } else {
            ex.expect_operand = true;
        }
    } else if (tk == FE_OPK_BUILTIN) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal arg = ex.val_stack[--ex.val_top];
        uint bi = ex.op_stack[top_idx].aux;
        bool bi_is_str_struct = fe_is_string_struct(st, arg.ty);
        bool bi_is_seq_pred = (bi >= FE_BI_STARTS_WITH && bi <= FE_BI_CONTAINS) ||
                              (bi >= FE_BI_STR_FIND && bi <= FE_BI_STR_STRIP_SUF) ||
                              bi == FE_BI_STR_REPLACE || bi == FE_BI_STR_SPLIT_ONCE;
        TypeDesc bi_arg_d = (arg.ty.kind == FE_TY_REF) ? fe_ty_deref(arg.ty) : arg.ty;
        bool bi_seq_ok = bi_is_seq_pred && (bi_arg_d.kind == FE_TY_STR || bi_is_str_struct ||
                                            bi_arg_d.kind == FE_TY_SLICE || bi_arg_d.kind == FE_TY_ARRAY);
        bool bi_char_pat = bi_is_seq_pred && !(bi == FE_BI_STR_REPLACE && ex.op_stack[top_idx].c == 2) &&
                           (ex.op_stack[top_idx].ty.kind == FE_TY_STR || fe_is_string_struct(st, ex.op_stack[top_idx].ty)) &&
                           fe_ty_is_int(arg.ty);
        bool bi_elem_contains = (bi == FE_BI_CONTAINS) &&
                                ex.op_stack[top_idx].ty.kind != FE_TY_STR &&
                                !fe_is_string_struct(st, ex.op_stack[top_idx].ty) &&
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
            TypeDesc rty = ex.op_stack[top_idx].ty;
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
            TypeDesc want_el = fe_ty_elem(ex.op_stack[top_idx].ty);
            TypeDesc merged = want_el;
            if (!fe_check_assignable(want_el, arg.ty, merged)) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
            }
        }
        if (bi == FE_BI_BINARY_SEARCH) {
            TypeDesc want_el = ex.op_stack[top_idx].ty;
            TypeDesc merged = want_el;
            if (arg.ty.kind != FE_TY_REF || !fe_check_assignable(want_el, fe_ty_deref(arg.ty), merged)) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false;
            }
        }
        if ((bi == FE_BI_MIN || bi == FE_BI_MAX) && ex.op_stack[top_idx].c == 1) {
            if (fe_ty_is_untyped_int(ex.op_stack[top_idx].ty) && !fe_ty_is_untyped_int(arg.ty) && fe_ty_is_int(arg.ty)) {
                ex.op_stack[top_idx].ty = arg.ty;
            }
        }
        if (bi == FE_BI_MEM_SWAP && ex.op_stack[top_idx].c == 1) {
            TypeDesc merged = ex.op_stack[top_idx].ty;
            if (!fe_check_assignable(ex.op_stack[top_idx].ty, arg.ty, merged)) {
                fe_set_err(st, fe_is_mut_mismatch(ex.op_stack[top_idx].ty, arg.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, st.pos);
                return false;
            }
        }
        if (bi == FE_BI_MEM_REPLACE && ex.op_stack[top_idx].c == 1) {
            TypeDesc want_t = fe_ty_deref(ex.op_stack[top_idx].ty);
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
        if (uint(ex.op_stack[top_idx].c) >= fe_builtin_arity(bi)) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
        if (ex.op_stack[top_idx].c == 0) ex.op_stack[top_idx].ty = arg.ty;
        if ((bi == FE_BI_SLOT_STORE || bi == FE_BI_SLOT_EQ || bi == FE_BI_SLOT_CMP) && ex.op_stack[top_idx].c == 2) ex.op_stack[top_idx].ty = arg.ty;
        if (bi == FE_BI_FMT_PUSH && ex.op_stack[top_idx].c == 1) ex.op_stack[top_idx].ty = arg.ty;
        uint slot_reg = uint(ex.op_stack[top_idx].b) + uint(ex.op_stack[top_idx].c);
        if (slot_reg >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); return false; }
        if (uint(arg.reg) != slot_reg) {
            fe_emit(st, encode_insn(OP_MOV, slot_reg, uint(arg.reg), 0u, 0));
        }
        if (slot_reg + 1u > st.max_regs) st.max_regs = slot_reg + 1u;
        ex.op_stack[top_idx].c++;
        ex.op_stack[top_idx].d = ex.op_stack[top_idx].b + ex.op_stack[top_idx].c;
        st.temp_top = uint(ex.op_stack[top_idx].d);
        st.pos++; // consume `,`
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
            FeOpItem bop_it = ex.op_stack[--ex.op_top];
            ex.nested_depth--;
            FeVal res = fe_finish_builtin(st, bop_it.a, bop_it.b, bop_it.c, bop_it.aux, bop_it.aux2, bop_it.ty, st.pos);
            if (st.error_code != ERR_NONE) return false;
            st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(bop_it.a) + 1u);
            ex.val_stack[ex.val_top++] = res;
            st.pos++;
            ex.expect_operand = false;
        } else {
            ex.expect_operand = true;
        }
    } else if (tk == FE_OPK_CLOSURE_CALL) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal arg = ex.val_stack[--ex.val_top];
        FeClosureDef cl = st.closures[ex.op_stack[top_idx].aux];
        uint aidx = uint(ex.op_stack[top_idx].c);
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
        uint slot_reg = uint(ex.op_stack[top_idx].b) + aidx;
        arg = fe_coerce_to_slice(st, expected, arg, slot_reg + 1u);
        if (slot_reg >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, st.pos); return false; }
        if (uint(arg.reg) != slot_reg) {
            fe_emit(st, encode_insn(OP_MOV, slot_reg, uint(arg.reg), 0u, 0));
        }
        if (slot_reg + 1u > st.max_regs) st.max_regs = slot_reg + 1u;
        uchar atv = fe_uf_new(st, merged);
        ex.op_stack[top_idx].aux2 |= (uint(atv) << (aidx * 8u));
        ex.op_stack[top_idx].c++;
        ex.op_stack[top_idx].d = ex.op_stack[top_idx].b + ex.op_stack[top_idx].c;
        st.temp_top = uint(ex.op_stack[top_idx].d);
        st.pos++; // consume `,`
        ex.expect_operand = true;
    } else if (tk == FE_OPK_LPAREN || tk == FE_OPK_TUPLE) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal ev = ex.val_stack[--ex.val_top];
        if (tk == FE_OPK_LPAREN) {
            // Promote `(e0, ...)` from parenthesized expression to tuple!
            uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
            st.temp_top = max(floor_r, uint(ev.reg) + 1u);
            uchar r_tup = fe_alloc_temp(st);
            uint alloca_pc = st.pc;
            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_tup), 0u, 0u, 32));
            uint esz = fe_simple_type_byte_size(ev.ty, st.structs, st.enums);
            if (fe_ty_is_aggregate(ev.ty)) {
                fe_emit_memcpy_qwords(st, r_tup, 0u, ev.reg, 0u, esz);
            } else {
                fe_emit(st, encode_insn(OP_STORE64, uint(r_tup), uint(ev.reg), 0u, 0));
            }
            TypeDesc tty = fe_ty_make(FE_TY_TUPLE, 0u, 1u, 0u);
            fe_tuple_set_elem(tty, 0u, ev.ty);
            ex.op_stack[top_idx].kind = FE_OPK_TUPLE;
            ex.op_stack[top_idx].a = r_tup;
            ex.op_stack[top_idx].c = 1;
            ex.op_stack[top_idx].d = uchar(uint(r_tup) + 1u);
            ex.op_stack[top_idx].aux = esz;
            ex.op_stack[top_idx].aux2 = alloca_pc;
            ex.op_stack[top_idx].ty = tty;
            st.temp_top = uint(r_tup) + 1u;
        } else {
            uint idx = uint(ex.op_stack[top_idx].c);
            if (idx >= FE_MAX_TUPLE_ELEMS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            uint byte_off = ex.op_stack[top_idx].aux;
            uint esz = fe_simple_type_byte_size(ev.ty, st.structs, st.enums);
            if (fe_ty_is_aggregate(ev.ty)) {
                fe_emit_memcpy_qwords(st, ex.op_stack[top_idx].a, byte_off, ev.reg, 0u, esz);
            } else {
                fe_emit(st, encode_insn(OP_STORE64, uint(ex.op_stack[top_idx].a), uint(ev.reg), 0u, int(byte_off)));
            }
            fe_tuple_set_elem(ex.op_stack[top_idx].ty, idx, ev.ty);
            ex.op_stack[top_idx].c++;
            ex.op_stack[top_idx].aux = byte_off + esz;
            ex.op_stack[top_idx].ty.len = uint(ex.op_stack[top_idx].c);
            st.temp_top = uint(ex.op_stack[top_idx].d);
        }
        st.pos++; // consume `,`
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
            FeOpItem top_t = ex.op_stack[--ex.op_top];
            ex.nested_depth--;
            uint tot = (top_t.aux >= 8u) ? top_t.aux : 8u;
            fe_patch_imm(st, top_t.aux2, int(tot));
            top_t.ty.len = uint(top_t.c);
            st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(top_t.a) + 1u);
            ex.val_stack[ex.val_top++] = fe_val_make(top_t.a, top_t.ty, 0xFF, 1, 0, 0);
            st.pos++; // consume `)`
            ex.expect_operand = false;
        } else {
            ex.expect_operand = true;
        }
    } else if (tk == FE_OPK_VARIANT) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal arg = ex.val_stack[--ex.val_top];
        VariantDef vdef = st.variants[ex.op_stack[top_idx].aux];
        uint fi = uint(ex.op_stack[top_idx].b);
        if (fi >= vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
        fe_store_typed(st, ex.op_stack[top_idx].a, vdef.field_offsets[fi], vdef.field_tys[fi], arg, st.pos);
        if (st.error_code != ERR_NONE) return false;
        ex.op_stack[top_idx].b++;
        st.temp_top = uint(ex.op_stack[top_idx].d);
        st.pos++; // consume `,`
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
            FeOpItem vop = ex.op_stack[--ex.op_top];
            ex.nested_depth--;
            if (uint(vop.b) != vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
            st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(vop.a) + 1u);
            ex.val_stack[ex.val_top++] = fe_val_make(vop.a, vop.ty, 0xFF, 1, 0, 0);
            st.pos++;
            ex.expect_operand = false;
        } else {
            ex.expect_operand = true;
        }
    } else if (tk == FE_OPK_TUPLE_STRUCT) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal arg = ex.val_stack[--ex.val_top];
        StructDef sdef = st.structs[ex.op_stack[top_idx].aux];
        uint fi = uint(ex.op_stack[top_idx].b);
        if (fi >= sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
        FieldDef fd = st.fields[sdef.field_start + fi];
        fe_store_typed(st, ex.op_stack[top_idx].a, fd.byte_offset, fd.ty, arg, st.pos);
        if (st.error_code != ERR_NONE) return false;
        ex.op_stack[top_idx].b++;
        st.temp_top = uint(ex.op_stack[top_idx].d);
        st.pos++; // consume `,`
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
            FeOpItem sop = ex.op_stack[--ex.op_top];
            ex.nested_depth--;
            if (uint(sop.b) != sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return false; }
            st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(sop.a) + 1u);
            ex.val_stack[ex.val_top++] = fe_val_make(sop.a, sop.ty, 0xFF, 1, 0, 0);
            st.pos++;
            ex.expect_operand = false;
        } else {
            ex.expect_operand = true;
        }
    } else if (tk == FE_OPK_STRUCT_LIT) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal fv = ex.val_stack[--ex.val_top];
        uint sid = ex.op_stack[top_idx].aux;
        uchar r_struct = ex.op_stack[top_idx].a;
        if (ex.op_stack[top_idx].b == 0xFE) {
            fe_set_err(st, ERR_SYNTAX, st.pos); return false;
        }
        FieldDef fd = st.fields[st.structs[sid].field_start + uint(ex.op_stack[top_idx].b)];
        fe_store_typed(st, r_struct, fd.byte_offset, fd.ty, fv, st.pos);
        if (st.error_code != ERR_NONE) return false;
        if (uint(ex.op_stack[top_idx].b) < 32u) {
            ex.op_stack[top_idx].aux2 |= (1u << uint(ex.op_stack[top_idx].b));
        }
        st.temp_top = uint(ex.op_stack[top_idx].d);
        st.pos++; // consume `,`

        // Handle trailing comma, subsequent shorthand fields, or `..base` struct update
        bool closed = false;
        for (uint sh = 0u; sh < FE_MAX_STRUCT_FIELDS + 1u && st.error_code == ERR_NONE; sh++) {
            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACE) {
                FeOpItem sop = ex.op_stack[--ex.op_top];
                ex.nested_depth--;
                st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(sop.a) + 1u);
                ex.val_stack[ex.val_top++] = fe_val_make(sop.a, sop.ty, 0xFF, 1, 0, 0);
                st.pos++; // consume `}`
                closed = true;
                break;
            }
            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_DOT_DOT) {
                st.pos++; // consume `..`
                ex.op_stack[top_idx].b = 0xFE;
                ex.expect_operand = true;
                break;
            }
            bool did_short = false;
            int next_fi = fe_struct_lit_next_field(st, sid, r_struct, did_short);
            if (st.error_code != ERR_NONE) break;
            if (next_fi >= 0 && uint(next_fi) < 32u) {
                ex.op_stack[top_idx].aux2 |= (1u << uint(next_fi));
            }
            if (did_short) {
                st.temp_top = uint(ex.op_stack[top_idx].d);
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_COMMA) st.pos++;
                continue;
            }
            ex.op_stack[top_idx].b = uchar(next_fi);
            ex.expect_operand = true;
            break;
        }
        if (closed) ex.expect_operand = false;
    } else if (tk == FE_OPK_ARRAY_LIT) {
        if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); return false; }
        FeVal ev = ex.val_stack[--ex.val_top];
        uint idx = uint(ex.op_stack[top_idx].c);
        if (idx == 0u && ex.op_stack[top_idx].ty.kind == FE_TY_UNKNOWN) {
            TypeDesc ety = (ev.ty.kind == FE_TY_U8) ? fe_ty_u8() : (fe_ty_is_untyped_int(ev.ty) ? fe_ty_i64() : ev.ty);
            ex.op_stack[top_idx].ty = ety;
            uint tot = fe_type_byte_size(fe_ty_make_array(ety, ex.op_stack[top_idx].aux), st.structs, st.enums);
            fe_patch_imm(st, ex.op_stack[top_idx].aux2, int(tot));
        }
        TypeDesc ety = ex.op_stack[top_idx].ty;
        if (ety.kind == FE_TY_U8) {
            TypeDesc merged = ety;
            if (!fe_check_assignable(ety, ev.ty, merged)) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return false; }
            fe_emit(st, encode_insn(OP_STORE8, uint(ex.op_stack[top_idx].a), uint(ev.reg), 0u, int(idx)));
        } else {
            uint esz = fe_type_byte_size(ety, st.structs, st.enums);
            fe_store_typed(st, ex.op_stack[top_idx].a, idx * esz, ety, ev, st.pos);
        }
        if (st.error_code != ERR_NONE) return false;
        ex.op_stack[top_idx].c++;
        st.temp_top = uint(ex.op_stack[top_idx].d);
        st.pos++; // consume `,`
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACKET) {
            FeOpItem aop = ex.op_stack[--ex.op_top];
            ex.nested_depth--;
            st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(aop.a) + 1u);
            ex.val_stack[ex.val_top++] = fe_val_make(aop.a, fe_ty_make_array(aop.ty, aop.aux), 0xFF, 1, 0, 0);
            st.pos++;
            ex.expect_operand = false;
        } else {
            ex.expect_operand = true;
        }
    } else {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }
    }
    return true;
}
