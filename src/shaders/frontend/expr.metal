// Pratt / operator-precedence expression compiler driver (iterative, zero recursion, AGX-safe).

__attribute__((noinline))
static FeVal fe_parse_expr(thread FeState& st, bool stop_at_lbrace) {
    uint saved_pin = st.pinned_temp_floor;
    if (st.temp_top > st.pinned_temp_floor) st.pinned_temp_floor = st.temp_top;
    FeExprCtx ex;
    ex.op_top = 0u;
    ex.val_top = 0u;
    ex.cl_depth = 0u;
    ex.nested_depth = 0u;
    ex.expect_operand = true;
    ex.stop_at_lbrace = stop_at_lbrace;

    while (st.error_code == ERR_NONE) {
        bool hit_term = false;
        if (st.pos >= st.end_tok) {
            hit_term = true;
        } else if (ex.nested_depth == 0u) {
            uint tk0 = st.tokens[st.pos].kind;
            if (tk0 == TOK_SEMI || tk0 == TOK_RBRACE || tk0 == TOK_COMMA ||
                tk0 == TOK_RPAREN || tk0 == TOK_RBRACKET ||
                tk0 == TOK_DOT_DOT || tk0 == TOK_DOT_DOT_EQ || tk0 == TOK_FAT_ARROW ||
                (ex.stop_at_lbrace && tk0 == TOK_LBRACE)) {
                hit_term = true;
            }
        }
        if (hit_term) {
            if (ex.cl_depth == 0u) break;
            if (ex.nested_depth != 0u || ex.expect_operand) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u && st.error_code == ERR_NONE; g++) {
                if (ex.op_stack[ex.op_top - 1u].kind == FE_OPK_CLOSURE_BODY) break;
                FeOpItem item = ex.op_stack[--ex.op_top];
                fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
            }
            if (st.error_code != ERR_NONE) break;
            if (ex.op_top == 0u || ex.op_stack[ex.op_top - 1u].kind != FE_OPK_CLOSURE_BODY) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            ex.op_top--; // pop FE_OPK_CLOSURE_BODY
            FeClRetFrame rf = ex.cl_stack[--ex.cl_depth];
            st.pos = rf.saved_pos;
            st.end_tok = rf.saved_end_tok;
            st.local_count = rf.saved_local_count;
            ex.nested_depth = rf.saved_nested_depth;
            ex.stop_at_lbrace = (rf.saved_stop_at_lbrace != 0u);
            if (ex.val_top >= 1u && rf.ret_ty.kind != FE_TY_UNKNOWN && rf.ret_ty.kind != FE_TY_UNIT) {
                TypeDesc merged = rf.ret_ty;
                if (!fe_check_assignable(rf.ret_ty, ex.val_stack[ex.val_top - 1u].ty, merged)) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                    break;
                }
            }
            st.temp_top = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
            ex.expect_operand = false;
            continue;
        }

        Token tok = st.tokens[st.pos];
        uint k = tok.kind;


        if (ex.expect_operand) {
            if (!fe_parse_expr_operand(st, ex, tok)) break;
        } else {
            if (k == TOK_DOT) {
                if (!fe_parse_expr_dot(st, ex)) break;
            } else if (k == TOK_SEMI || k == TOK_COMMA) {
                if (!fe_parse_expr_semi_comma(st, ex, k)) break;
            } else if (k == TOK_RPAREN || k == TOK_RBRACKET || k == TOK_LBRACE || k == TOK_RBRACE) {
                if (!fe_parse_expr_close_delim(st, ex, k)) break;
            } else if (k == TOK_LBRACKET) {
                // Postfix indexing / sub-slicing: `arr[idx]`, `s[idx]`, `str[idx]`, `&arr[a..b]`, `&s[a..b]`
                if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                FeVal base = ex.val_stack[--ex.val_top];
                TypeDesc aty = fe_ty_deref(base.ty);
                uchar base_mut = 0;
                if (aty.kind == FE_TY_ARRAY) {
                    base_mut = (base.ty.kind == FE_TY_REF) ? (fe_ty_is_mut_ref(base.ty) ? 1 : 0) : base.is_mut;
                } else if (aty.kind == FE_TY_SLICE) {
                    base_mut = fe_ty_is_mut_slice(aty) ? 1 : 0;
                } else if (aty.kind == FE_TY_STR || fe_is_string_struct(st, aty)) {
                    base_mut = 0;
                } else if (aty.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, aty).kind != FE_TY_UNKNOWN) {
                    base_mut = (base.ty.kind == FE_TY_REF) ? (fe_ty_is_mut_ref(base.ty) ? 1 : 0) : base.is_mut;
                } else {
                    fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                    break;
                }
                if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FeOpItem item;
                item.kind = FE_OPK_INDEX;
                item.prec = 0u;
                item.a = base.reg;
                item.b = base.is_lval;
                item.c = base_mut;
                item.d = uchar(max(st.temp_top, (uint(base.reg) >= st.local_count) ? (uint(base.reg) + 1u) : st.local_count));
                item.aux = st.pos;
                item.aux2 = 0u;
                item.ty = aty;
                ex.op_stack[ex.op_top++] = item;
                ex.nested_depth++;
                st.pos++; // consume `[`
                ex.expect_operand = true;
            } else if (k == TOK_QUESTION) {
                // Postfix `?` try operator on `Option` / `Result` enum
                if (ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                FeVal ev = ex.val_stack[ex.val_top - 1u];
                uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
                FeVal unwrapped = fe_emit_try_op(st, ev, floor_r, st.pos);
                if (st.error_code != ERR_NONE) break;
                ex.val_stack[ex.val_top - 1u] = unwrapped;
                st.pos++; // consume `?`
                ex.expect_operand = false;
            } else if (k == TOK_KW_AS) {
                // Cast `expr as Type` (prec 12: flush unary ops >= 12 first)
                for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u; g++) {
                    if (ex.op_stack[ex.op_top - 1u].prec < 12u) break;
                    FeOpItem item = ex.op_stack[--ex.op_top];
                    fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
                }
                if (st.error_code != ERR_NONE || ex.val_top < 1u) break;
                st.pos++; // consume `as`
                uint cerr = ERR_NONE;
                TypeDesc target_ty = fe_parse_type(
                    st.tokens, st.pos, st.end_tok,
                    st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask,
                    st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask,
                    st.consts, st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask,
                    st.self_ty, cerr
                );
                if (cerr != ERR_NONE) { fe_set_err(st, cerr, st.pos); break; }
                FeVal v = ex.val_stack[ex.val_top - 1u];
                uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
                uchar dst = (uint(v.reg) >= floor_r) ? v.reg : fe_alloc_temp(st);
                uchar src_r = v.reg;
                if (v.ty.kind == FE_TY_ENUM) {
                    // C-like enum -> integer cast extracts the discriminant tag at offset 0.
                    fe_emit(st, encode_insn(OP_LOAD64, uint(dst), uint(v.reg), 0u, 0));
                    src_r = dst;
                }
                if (v.ty.kind == FE_TY_F64) {
                    if (target_ty.kind == FE_TY_F64) {
                        if (dst != src_r) {
                            fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(src_r), 0u, 0));
                        }
                    } else if (fe_ty_is_unsigned(target_ty)) {
                        fe_emit(st, encode_insn(OP_F64_TO_U64, uint(dst), uint(src_r), 0u, 0));
                        if (target_ty.kind == FE_TY_U8) {
                            uchar r_mask = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_mask), 0u, 0u, 0xFF));
                            fe_emit(st, encode_insn(OP_BIT_AND, uint(dst), uint(dst), uint(r_mask), 0));
                        } else if (target_ty.kind == FE_TY_U32) {
                            uchar r_mask = fe_alloc_temp(st);
                            fe_emit_const_i64(st, r_mask, 0xFFFFFFFFu, 0u);
                            fe_emit(st, encode_insn(OP_BIT_AND, uint(dst), uint(dst), uint(r_mask), 0));
                        }
                    } else {
                        fe_emit(st, encode_insn(OP_F64_TO_I64, uint(dst), uint(src_r), 0u, 0));
                        if (target_ty.kind == FE_TY_I32) {
                            uchar r_sh = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 32));
                            fe_emit(st, encode_insn(OP_SHL, uint(dst), uint(dst), uint(r_sh), 0));
                            fe_emit(st, encode_insn(OP_SHR, uint(dst), uint(dst), uint(r_sh), 0));
                        }
                    }
                } else if (target_ty.kind == FE_TY_F64) {
                    uint cvt = (fe_ty_is_unsigned(v.ty) && !fe_ty_is_untyped_int(v.ty)) ? OP_U64_TO_F64 : OP_I64_TO_F64;
                    fe_emit(st, encode_insn(cvt, uint(dst), uint(src_r), 0u, 0));
                } else if (target_ty.kind == FE_TY_BOOL) {
                    fe_emit(st, encode_insn(OP_BOOL_NORM, uint(dst), uint(src_r), 0u, 0));
                } else if (target_ty.kind == FE_TY_U8) {
                    uchar r_mask = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_mask), 0u, 0u, 0xFF));
                    fe_emit(st, encode_insn(OP_BIT_AND, uint(dst), uint(src_r), uint(r_mask), 0));
                } else if (target_ty.kind == FE_TY_U32) {
                    uchar r_mask = fe_alloc_temp(st);
                    fe_emit_const_i64(st, r_mask, 0xFFFFFFFFu, 0u);
                    fe_emit(st, encode_insn(OP_BIT_AND, uint(dst), uint(src_r), uint(r_mask), 0));
                } else if (target_ty.kind == FE_TY_I32) {
                    uchar r_sh = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sh), 0u, 0u, 32));
                    fe_emit(st, encode_insn(OP_SHL, uint(dst), uint(src_r), uint(r_sh), 0));
                    fe_emit(st, encode_insn(OP_SHR, uint(dst), uint(dst), uint(r_sh), 0));
                } else {
                    if (dst != src_r) {
                        fe_emit(st, encode_insn(OP_MOV, uint(dst), uint(src_r), 0u, 0));
                    }
                }
                ex.val_stack[ex.val_top - 1u] = fe_val_make(dst, target_ty, 0xFF, 0, 0, 0);
                st.temp_top = max(floor_r, uint(dst) + 1u);
                ex.expect_operand = false;
            } else if (k == TOK_DOT_DOT || k == TOK_DOT_DOT_EQ) {
                // Infix range inside sub-slice `&arr[a..b]` / `&arr[a..=b]` / `&arr[a..]`
                if (ex.nested_depth == 0u) break;
                for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u; g++) {
                    if (ex.op_stack[ex.op_top - 1u].prec == 0u) break;
                    FeOpItem item = ex.op_stack[--ex.op_top];
                    fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
                }
                if (st.error_code != ERR_NONE || ex.op_top == 0u || ex.op_stack[ex.op_top - 1u].kind != FE_OPK_INDEX) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                uint top_idx = ex.op_top - 1u;
                ex.op_stack[top_idx].kind = FE_OPK_SLICE_RANGE;
                ex.op_stack[top_idx].aux2 = (k == TOK_DOT_DOT_EQ) ? 1u : 0u;
                st.pos++; // consume `..` or `..=`
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACKET) {
                    uchar r_end = fe_alloc_temp(st);
                    TypeDesc bty = ex.op_stack[top_idx].ty;
                    if (bty.kind == FE_TY_ARRAY) {
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_end), 0u, 0u, int(bty.len)));
                    } else {
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_end), uint(ex.op_stack[top_idx].a), 0u, 8));
                    }
                    ex.op_stack[top_idx].aux2 = 0u;
                    if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    ex.val_stack[ex.val_top++] = fe_val_make(r_end, fe_ty_int_lit(), 0xFF, 0, 0, 0);
                    ex.expect_operand = false;
                } else {
                    ex.expect_operand = true;
                }
            } else if (k == TOK_AMP_AMP || k == TOK_PIPE_PIPE) {
                uint prec = (k == TOK_AMP_AMP) ? 4u : 3u;
                for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u; g++) {
                    if (ex.op_stack[ex.op_top - 1u].prec < prec) break;
                    FeOpItem item = ex.op_stack[--ex.op_top];
                    fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
                }
                if (st.error_code != ERR_NONE || ex.val_top < 1u) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                FeVal lhs = ex.val_stack[ex.val_top - 1u];
                uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top - 1u);
                uchar r_res = (uint(lhs.reg) >= floor_r) ? lhs.reg : fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_BOOL_NORM, uint(r_res), uint(lhs.reg), 0u, 0));
                ex.val_stack[ex.val_top - 1u] = fe_val_make(r_res, fe_ty_bool(), 0xFF, 0, 0, 0);
                uint jmp_pc = st.pc;
                uint jmp_op = (k == TOK_AMP_AMP) ? OP_JZ : OP_JNZ;
                fe_emit(st, encode_insn(jmp_op, uint(r_res), 0u, 0u, 0));
                if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FeOpItem item;
                item.kind = (k == TOK_AMP_AMP) ? FE_OPK_AND : FE_OPK_OR;
                item.prec = prec;
                item.a = r_res; item.b = 0; item.c = 0;
                item.d = uchar(max(floor_r, uint(r_res) + 1u));
                item.aux = jmp_pc;
                item.aux2 = 0u;
                item.ty = fe_ty_bool();
                ex.op_stack[ex.op_top++] = item;
                st.temp_top = uint(item.d);
                st.pos++;
                ex.expect_operand = true;
            } else {
                uchar bop = 0;
                uint bprec = 0u;
                if (fe_map_binary_op(k, bop, bprec)) {
                    for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u; g++) {
                        if (ex.op_stack[ex.op_top - 1u].prec < bprec) break;
                        FeOpItem item = ex.op_stack[--ex.op_top];
                        fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
                    }
                    if (st.error_code != ERR_NONE) break;
                    if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    FeOpItem item;
                    item.kind = FE_OPK_BIN;
                    item.prec = bprec;
                    item.a = bop; item.b = 0; item.c = 0;
                    item.d = uchar(st.temp_top);
                    item.aux = 0u; item.aux2 = 0u;
                    item.ty = fe_ty_unknown();
                    ex.op_stack[ex.op_top++] = item;
                    st.pos++;
                    ex.expect_operand = true;
                } else {
                    break;
                }
            }
        }
    }


    if (st.error_code != ERR_NONE) { st.pinned_temp_floor = saved_pin; return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0); }
    if (ex.nested_depth != 0u || ex.expect_operand) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        st.pinned_temp_floor = saved_pin;
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }

    for (uint g = 0u; g < FE_MAX_OP_STACK && ex.op_top > 0u && st.error_code == ERR_NONE; g++) {
        FeOpItem item = ex.op_stack[--ex.op_top];
        fe_apply_op(st, item, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
    }

    st.pinned_temp_floor = saved_pin;
    if (st.error_code != ERR_NONE) return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    if (ex.val_top != 1u) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return fe_val_make(0, fe_ty_unknown(), 0xFF, 0, 0, 0);
    }
    return ex.val_stack[0];
}
