// Expression operand handlers for `Ident`, `Self`, `self`, qualified paths, struct/enum lits, and calls.

__attribute__((noinline))
static bool fe_parse_expr_operand_ident(
    thread FeState&   st,
    thread FeExprCtx& ex,
    Token             tok,
    thread bool&      handled
) {
    uint k = tok.kind;
    handled = true;
    if ((k == TOK_IDENT || fe_is_self_ty(tok)) &&
               (st.pos + 2u < st.end_tok) &&
               (st.tokens[st.pos + 1u].kind == TOK_COLON_COLON)) {
        // Path expression: `Enum::Variant(...)`, `Enum::UnitVariant`, `Type::assoc_fn(...)`, `Self::new(...)`
        uint prefix_tok = st.pos;
        uint prefix_hash = 0u;
        if (fe_is_self_ty(tok)) {
            if (st.self_ty.kind == FE_TY_STRUCT) prefix_hash = st.structs[st.self_ty.id].name_hash;
            else if (st.self_ty.kind == FE_TY_ENUM) prefix_hash = st.enums[st.self_ty.id].name_hash;
            else { fe_set_err(st, ERR_UNKNOWN_TYPE, prefix_tok); { handled = true; return false; } }
        } else {
            prefix_hash = tok.data;
        }
        if (st.tokens[st.pos + 2u].kind != TOK_IDENT) {
            fe_set_err(st, ERR_SYNTAX, st.pos + 2u);
            { handled = true; return false; }
        }
        uint member_hash = st.tokens[st.pos + 2u].data;
        uint mangled = fnv1a_combine(prefix_hash, member_hash);
        bool has_lparen = (st.pos + 3u < st.end_tok) && (st.tokens[st.pos + 3u].kind == TOK_LPAREN);

        uint vidx = fe_sym_lookup(st.variant_sym_hashes, st.variant_sym_ids, st.params.variant_sym_mask, mangled);
        if (prefix_hash == FE_HASH_F64 && member_hash == FE_HASH_FROM_BITS && has_lparen) {
            uchar call_dst = fe_alloc_temp(st);
            uchar arg_base = uchar(st.temp_top);
            st.pos += 4u; // consume `f64 :: from_bits (`
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
            FeOpItem item;
            item.kind = FE_OPK_BUILTIN;
            item.prec = 0u;
            item.a = call_dst;
            item.b = arg_base;
            item.c = 0;
            item.d = arg_base;
            item.aux = FE_BI_F64_FROM_BITS;
            item.aux2 = 0u;
            item.ty = fe_ty_unknown();
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            ex.expect_operand = true;
        } else if (vidx != 0xFFFFFFFFu) {
            VariantDef vdef = st.variants[vidx];
            EnumDef edef = st.enums[vdef.enum_id];
            uchar r_enum = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_enum), 0u, 0u, int(edef.byte_size)));
            uchar r_tag = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tag), 0u, 0u, int(vdef.tag)));
            fe_emit(st, encode_insn(OP_STORE64, uint(r_enum), uint(r_tag), 0u, 0));
            st.temp_top = uint(r_enum) + 1u;

            if (!has_lparen) {
                if (vdef.field_count != 0u) {
                    fe_set_err(st, ERR_ARITY_MISMATCH, prefix_tok);
                    { handled = true; return false; }
                }
                st.pos += 3u;
                if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                ex.val_stack[ex.val_top++] = fe_val_make(r_enum, fe_ty_make(FE_TY_ENUM, vdef.enum_id, 0u, 0u), 0xFF, 1, 0, 0);
                ex.expect_operand = false;
            } else {
                st.pos += 4u; // consume `Enum :: Variant (`
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                    if (vdef.field_count != 0u) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); { handled = true; return false; } }
                    st.pos++;
                    if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                    ex.val_stack[ex.val_top++] = fe_val_make(r_enum, fe_ty_make(FE_TY_ENUM, vdef.enum_id, 0u, 0u), 0xFF, 1, 0, 0);
                    ex.expect_operand = false;
                } else {
                    if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                    FeOpItem item;
                    item.kind = FE_OPK_VARIANT;
                    item.prec = 0u;
                    item.a = r_enum;
                    item.b = 0; // cur field index
                    item.c = 0;
                    item.d = uchar(uint(r_enum) + 1u);
                    item.aux = vidx;
                    item.aux2 = 0u;
                    item.ty = fe_ty_make(FE_TY_ENUM, vdef.enum_id, 0u, 0u);
                    ex.op_stack[ex.op_top++] = item;
                    ex.nested_depth++;
                    ex.expect_operand = true;
                }
            }
        } else if (has_lparen) {
            uint callee_id = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, mangled);
            if (callee_id == 0xFFFFFFFFu) {
                // Distinguish unknown enum variant vs unknown associated function
                uint eid = fe_sym_lookup(st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask, prefix_hash);
                fe_set_err(st, (eid != 0xFFFFFFFFu) ? ERR_UNKNOWN_VARIANT : ERR_UNKNOWN_FN, st.pos + 2u);
                { handled = true; return false; }
            }
            FeFnHeader chdr = st.fn_headers[callee_id];
            uchar call_dst = fe_alloc_temp(st);
            if ((chdr.flags & FE_FN_FLAG_HAS_SRET) != 0u) {
                fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(chdr.ret_byte_size)));
            }
            uchar arg_base = uchar(st.temp_top);
            st.pos += 4u; // consume `Type :: fn (`
            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                FeVal res = fe_finish_call(st, call_dst, arg_base, 0, callee_id, st.pos);
                if (st.error_code != ERR_NONE) { handled = true; return false; }
                st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(call_dst) + 1u);
                if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                ex.val_stack[ex.val_top++] = res;
                st.pos++; // consume `)`
                ex.expect_operand = false;
            } else {
                if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                FeOpItem item;
                item.kind = FE_OPK_CALL;
                item.prec = 0u;
                item.a = call_dst;
                item.b = arg_base;
                item.c = 0;
                item.d = arg_base;
                item.aux = callee_id;
                item.aux2 = 0u;
                item.ty = chdr.ret_ty;
                ex.op_stack[ex.op_top++] = item;
                ex.nested_depth++;
                ex.expect_operand = true;
            }
        } else if (!has_lparen &&
                   (prefix_hash == FE_HASH_I64 || prefix_hash == FE_HASH_ISIZE ||
                    prefix_hash == FE_HASH_U64 || prefix_hash == FE_HASH_USIZE ||
                    prefix_hash == FE_HASH_I32 || prefix_hash == FE_HASH_U32 ||
                    prefix_hash == FE_HASH_U8  || prefix_hash == FE_HASH_F64 ||
                    prefix_hash == FE_HASH_CHAR) &&
                   (member_hash == FE_HASH_UPPER_MIN || member_hash == FE_HASH_UPPER_MAX ||
                    member_hash == FE_HASH_UPPER_BITS || member_hash == FE_HASH_INFINITY ||
                    member_hash == FE_HASH_NEG_INFINITY || member_hash == FE_HASH_NAN ||
                    member_hash == FE_HASH_MIN_POSITIVE || member_hash == FE_HASH_EPSILON ||
                    member_hash == FE_HASH_REPLACEMENT_CHARACTER)) {
            uint clo = 0u, chi = 0u;
            TypeDesc cty = fe_ty_unknown();
            if (member_hash == FE_HASH_UPPER_BITS && prefix_hash != FE_HASH_F64) {
                clo = (prefix_hash == FE_HASH_U8) ? 8u : ((prefix_hash == FE_HASH_I32 || prefix_hash == FE_HASH_U32) ? 32u : 64u);
                cty = fe_ty_make(FE_TY_U32, 0u, 0u, 0u);
            } else if (prefix_hash == FE_HASH_I64 || prefix_hash == FE_HASH_ISIZE) {
                if (member_hash == FE_HASH_UPPER_MIN) { clo = 0u; chi = 0x80000000u; cty = fe_ty_make(FE_TY_I64, 0u, 0u, 0u); }
                else if (member_hash == FE_HASH_UPPER_MAX) { clo = 0xFFFFFFFFu; chi = 0x7FFFFFFFu; cty = fe_ty_make(FE_TY_I64, 0u, 0u, 0u); }
            } else if (prefix_hash == FE_HASH_U64 || prefix_hash == FE_HASH_USIZE) {
                if (member_hash == FE_HASH_UPPER_MIN) { clo = 0u; chi = 0u; cty = fe_ty_make(FE_TY_U64, 0u, 0u, 0u); }
                else if (member_hash == FE_HASH_UPPER_MAX) { clo = 0xFFFFFFFFu; chi = 0xFFFFFFFFu; cty = fe_ty_make(FE_TY_U64, 0u, 0u, 0u); }
            } else if (prefix_hash == FE_HASH_I32) {
                if (member_hash == FE_HASH_UPPER_MIN) { clo = 0x80000000u; chi = 0xFFFFFFFFu; cty = fe_ty_make(FE_TY_I32, 0u, 0u, 0u); }
                else if (member_hash == FE_HASH_UPPER_MAX) { clo = 0x7FFFFFFFu; chi = 0u; cty = fe_ty_make(FE_TY_I32, 0u, 0u, 0u); }
            } else if (prefix_hash == FE_HASH_U32) {
                if (member_hash == FE_HASH_UPPER_MIN) { clo = 0u; chi = 0u; cty = fe_ty_make(FE_TY_U32, 0u, 0u, 0u); }
                else if (member_hash == FE_HASH_UPPER_MAX) { clo = 0xFFFFFFFFu; chi = 0u; cty = fe_ty_make(FE_TY_U32, 0u, 0u, 0u); }
            } else if (prefix_hash == FE_HASH_U8) {
                if (member_hash == FE_HASH_UPPER_MIN) { clo = 0u; chi = 0u; cty = fe_ty_u8(); }
                else if (member_hash == FE_HASH_UPPER_MAX) { clo = 255u; chi = 0u; cty = fe_ty_u8(); }
            } else if (prefix_hash == FE_HASH_F64) {
                if (member_hash == FE_HASH_INFINITY) { clo = 0u; chi = 0x7FF00000u; cty = fe_ty_f64(); }
                else if (member_hash == FE_HASH_NEG_INFINITY) { clo = 0u; chi = 0xFFF00000u; cty = fe_ty_f64(); }
                else if (member_hash == FE_HASH_NAN) { clo = 0u; chi = 0x7FF80000u; cty = fe_ty_f64(); }
                else if (member_hash == FE_HASH_UPPER_MAX) { clo = 0xFFFFFFFFu; chi = 0x7FEFFFFFu; cty = fe_ty_f64(); }
                else if (member_hash == FE_HASH_UPPER_MIN) { clo = 0xFFFFFFFFu; chi = 0xFFEFFFFFu; cty = fe_ty_f64(); }
                else if (member_hash == FE_HASH_MIN_POSITIVE) { clo = 0u; chi = 0x00100000u; cty = fe_ty_f64(); }
                else if (member_hash == FE_HASH_EPSILON) { clo = 0u; chi = 0x3CB00000u; cty = fe_ty_f64(); }
            } else if (prefix_hash == FE_HASH_CHAR) {
                if (member_hash == FE_HASH_UPPER_MAX) { clo = 0x10FFFFu; chi = 0u; cty = fe_ty_char(); }
                else if (member_hash == FE_HASH_REPLACEMENT_CHARACTER) { clo = 0xFFFDu; chi = 0u; cty = fe_ty_char(); }
            }
            if (cty.kind == FE_TY_UNKNOWN) {
                fe_set_err(st, ERR_UNKNOWN_VARIANT, st.pos + 2u);
                { handled = true; return false; }
            }
            uchar dst = fe_alloc_temp(st);
            fe_emit_const_i64(st, dst, clo, chi);
            st.pos += 3u;
            if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
            ex.val_stack[ex.val_top++] = fe_val_make(dst, cty, 0xFF, 0, 0, 0);
            ex.expect_operand = false;
        } else {
            fe_set_err(st, ERR_UNKNOWN_VARIANT, st.pos + 2u);
            { handled = true; return false; }
        }
    } else if ((k == TOK_IDENT || fe_is_self_ty(tok)) &&
               (!ex.stop_at_lbrace || ex.nested_depth > 0u) &&
               !fe_in_if_cond(ex.op_stack, ex.op_top) &&
               (st.pos + 1u < st.end_tok) &&
               (st.tokens[st.pos + 1u].kind == TOK_LBRACE)) {
        // Struct literal `Point { x: 1, y: 2 }` or `Self { x, y }`
        uint sid = 0xFFFFFFFFu;
        if (fe_is_self_ty(tok)) {
            if (st.self_ty.kind == FE_TY_STRUCT) sid = st.self_ty.id;
        } else {
            sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, tok.data);
        }
        if (sid == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_TYPE, st.pos);
            { handled = true; return false; }
        }
        StructDef sdef = st.structs[sid];
        uchar r_struct = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_struct), 0u, 0u, int(sdef.byte_size)));
        st.pos += 2u; // consume `Name {`

        // Loop over any leading shorthand fields `Point { x, y, z: 3 }` or struct update `Point { ..base }`
        bool closed = false;
        uint assigned_mask = 0u;
        for (uint sh = 0u; sh < FE_MAX_STRUCT_FIELDS + 1u && st.error_code == ERR_NONE; sh++) {
            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACE) {
                st.pos++; // consume `}`
                closed = true;
                break;
            }
            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_DOT_DOT) {
                st.pos++; // consume `..`
                if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                FeOpItem item;
                item.kind = FE_OPK_STRUCT_LIT;
                item.prec = 0u;
                item.a = r_struct;
                item.b = 0xFE; // struct update `..base`
                item.c = 0;
                item.d = uchar(uint(r_struct) + 1u);
                item.aux = sid;
                item.aux2 = assigned_mask;
                item.ty = fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u);
                ex.op_stack[ex.op_top++] = item;
                ex.nested_depth++;
                ex.expect_operand = true;
                break;
            }
            bool did_short = false;
            int fi = fe_struct_lit_next_field(st, sid, r_struct, did_short);
            if (st.error_code != ERR_NONE) break;
            if (fi >= 0 && uint(fi) < 32u) assigned_mask |= (1u << uint(fi));
            if (did_short) {
                st.temp_top = uint(r_struct) + 1u;
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_COMMA) st.pos++;
                continue;
            }
            // Normal `field: expr` — push FE_OPK_STRUCT_LIT onto ex.op_stack
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            FeOpItem item;
            item.kind = FE_OPK_STRUCT_LIT;
            item.prec = 0u;
            item.a = r_struct;
            item.b = uchar(fi);
            item.c = 0;
            item.d = uchar(uint(r_struct) + 1u);
            item.aux = sid;
            item.aux2 = assigned_mask;
            item.ty = fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u);
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            ex.expect_operand = true;
            break;
        }
        if (closed && st.error_code == ERR_NONE) {
            if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
            ex.val_stack[ex.val_top++] = fe_val_make(r_struct, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
            ex.expect_operand = false;
        }
    } else if (fe_is_self_ty(tok) && (st.pos + 1u < st.end_tok) &&
               (st.tokens[st.pos + 1u].kind == TOK_LPAREN)) {
        // Tuple struct constructor via `Self(a, b, ...)` inside `impl TupleStruct`
        if (st.self_ty.kind != FE_TY_STRUCT) {
            fe_set_err(st, ERR_UNKNOWN_TYPE, st.pos);
            { handled = true; return false; }
        }
        uint sid = st.self_ty.id;
        StructDef sdef = st.structs[sid];
        uchar r_struct = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_struct), 0u, 0u, int(sdef.byte_size)));
        st.pos += 2u; // consume `Self (`
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
            if (sdef.field_count != 0u) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); { handled = true; return false; } }
            st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(r_struct) + 1u);
            if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
            ex.val_stack[ex.val_top++] = fe_val_make(r_struct, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
            st.pos++; // consume `)`
            ex.expect_operand = false;
        } else {
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
            FeOpItem item;
            item.kind = FE_OPK_TUPLE_STRUCT;
            item.prec = 0u;
            item.a = r_struct;
            item.b = 0; // field index
            item.c = 0;
            item.d = uchar(uint(r_struct) + 1u);
            item.aux = sid;
            item.aux2 = 0u;
            item.ty = fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u);
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            ex.expect_operand = true;
        }
    } else if (fe_is_self_ty(tok)) {
        // Unit struct literal `Self` inside `impl UnitStruct`
        if (st.self_ty.kind != FE_TY_STRUCT || st.structs[st.self_ty.id].field_count != 0u) {
            fe_set_err(st, ERR_UNKNOWN_TYPE, st.pos);
            { handled = true; return false; }
        }
        uint sid = st.self_ty.id;
        uchar r_unit = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_unit), 0u, 0u, int(st.structs[sid].byte_size)));
        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
        ex.val_stack[ex.val_top++] = fe_val_make(r_unit, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
        st.pos++;
        ex.expect_operand = false;
    } else if (fe_is_self_val(tok)) {
        int idx = fe_find_local(st, FE_HASH_SELF);
        if (idx < 0) { fe_set_err(st, ERR_UNKNOWN_VAR, st.pos); { handled = true; return false; } }
        TypeDesc lty = fe_uf_resolve(st, st.local_tv[idx]);
        uchar reg = st.local_reg[idx];
        if (st.local_in_mem[idx] != 0) {
            uchar tmp = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(reg), 0u, 0));
            reg = tmp;
        }
        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
        ex.val_stack[ex.val_top++] = fe_val_make(reg, lty, st.local_tv[idx], 0, st.local_mut[idx], 1);
        st.pos++;
        ex.expect_operand = false;
    } else if (k == TOK_IDENT) {
        bool is_call = (st.pos + 1u < st.end_tok) && (st.tokens[st.pos + 1u].kind == TOK_LPAREN);
        if (is_call) {
            // 1. Check local closures first (shadowing global fns of the same name)
            int cl_idx = fe_find_closure(st, tok.data);
            if (cl_idx >= 0) {
                FeClosureDef cl = st.closures[cl_idx];
                if (cl.is_block != 0u) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    { handled = true; return false; }
                }
                uchar arg_base = uchar(st.temp_top);
                st.pos += 2u; // consume `cl (`
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                    if (cl.param_count != 0u) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); { handled = true; return false; } }
                    if (ex.cl_depth >= FE_MAX_CL_CALL_DEPTH || ex.op_top >= FE_MAX_OP_STACK) {
                        fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                        { handled = true; return false; }
                    }
                    FeClRetFrame rf;
                    rf.saved_pos = st.pos + 1u;
                    rf.saved_end_tok = st.end_tok;
                    rf.saved_local_count = st.local_count;
                    rf.saved_nested_depth = ex.nested_depth;
                    rf.saved_stop_at_lbrace = ex.stop_at_lbrace ? 1u : 0u;
                    rf.ret_ty = cl.ret_ty;
                    ex.cl_stack[ex.cl_depth++] = rf;

                    FeOpItem body_op;
                    body_op.kind = FE_OPK_CLOSURE_BODY;
                    body_op.prec = 0u;
                    body_op.a = 0; body_op.b = 0; body_op.c = 0;
                    body_op.d = arg_base;
                    body_op.aux = 0u; body_op.aux2 = 0u;
                    body_op.ty = fe_ty_unknown();
                    ex.op_stack[ex.op_top++] = body_op;

                    st.pos = cl.body_start;
                    st.end_tok = cl.body_end;
                    ex.nested_depth = 0u;
                    ex.stop_at_lbrace = false;
                    ex.expect_operand = true;
                    { handled = true; return true; }
                } else {
                    if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                    FeOpItem item;
                    item.kind = FE_OPK_CLOSURE_CALL;
                    item.prec = 0u;
                    item.a = 0;
                    item.b = arg_base;
                    item.c = 0;
                    item.d = arg_base;
                    item.aux = uint(cl_idx);
                    item.aux2 = 0u; // packed 4x8-bit UF tv ids for args
                    item.ty = cl.ret_ty;
                    ex.op_stack[ex.op_top++] = item;
                    ex.nested_depth++;
                    ex.expect_operand = true;
                    { handled = true; return true; }
                }
            }

            // 2. Check runtime builtin intrinsics (`__eris_*`)
            uint bi = fe_lookup_builtin(tok.data);
            if (bi != 0xFFFFFFFFu) {
                uchar call_dst = fe_alloc_temp(st);
                uchar arg_base = uchar(st.temp_top);
                uint trap_imm = uint(TRAP_UNREACHABLE);
                if (bi == FE_BI_TRAP && st.pos + 2u < st.end_tok && st.tokens[st.pos + 2u].kind == TOK_INT) {
                    trap_imm = st.tokens[st.pos + 2u].data;
                }
                st.pos += 2u; // consume `__eris_* (`
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                    FeVal res = fe_finish_builtin(st, call_dst, arg_base, 0, bi, trap_imm, fe_ty_unknown(), st.pos);
                    if (st.error_code != ERR_NONE) { handled = true; return false; }
                    st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(call_dst) + 1u);
                    if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                    ex.val_stack[ex.val_top++] = res;
                    st.pos++; // consume `)`
                    ex.expect_operand = false;
                } else {
                    if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                    FeOpItem item;
                    item.kind = FE_OPK_BUILTIN;
                    item.prec = 0u;
                    item.a = call_dst;
                    item.b = arg_base;
                    item.c = 0;
                    item.d = arg_base;
                    item.aux = bi;
                    item.aux2 = trap_imm;
                    item.ty = fe_ty_unknown();
                    ex.op_stack[ex.op_top++] = item;
                    ex.nested_depth++;
                    ex.expect_operand = true;
                }
                { handled = true; return true; }
            }

            // 3. Regular user function lookup in `fn_sym`, else tuple-struct constructor `Color(r, g, b)`
            uint callee_id = fe_sym_lookup(st.fn_sym_hashes, st.fn_sym_ids, st.params.fn_sym_mask, tok.data);
            if (callee_id == 0xFFFFFFFFu) {
                uint sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, tok.data);
                if (sid != 0xFFFFFFFFu) {
                    StructDef sdef = st.structs[sid];
                    uchar r_struct = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(r_struct), 0u, 0u, int(sdef.byte_size)));
                    st.pos += 2u; // consume `Name (`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                        if (sdef.field_count != 0u) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); { handled = true; return false; } }
                        st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(r_struct) + 1u);
                        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                        ex.val_stack[ex.val_top++] = fe_val_make(r_struct, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
                        st.pos++; // consume `)`
                        ex.expect_operand = false;
                    } else {
                        if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                        FeOpItem item;
                        item.kind = FE_OPK_TUPLE_STRUCT;
                        item.prec = 0u;
                        item.a = r_struct;
                        item.b = 0; // field index
                        item.c = 0;
                        item.d = uchar(uint(r_struct) + 1u);
                        item.aux = sid;
                        item.aux2 = 0u;
                        item.ty = fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u);
                        ex.op_stack[ex.op_top++] = item;
                        ex.nested_depth++;
                        ex.expect_operand = true;
                    }
                    { handled = true; return true; }
                }
                fe_set_err(st, ERR_UNKNOWN_FN, st.pos);
                { handled = true; return false; }
            }
            FeFnHeader chdr = st.fn_headers[callee_id];
            uchar call_dst = fe_alloc_temp(st);
            if ((chdr.flags & FE_FN_FLAG_HAS_SRET) != 0u) {
                fe_emit(st, encode_insn(OP_ALLOCA, uint(call_dst), 0u, 0u, int(chdr.ret_byte_size)));
            }
            uchar arg_base = uchar(st.temp_top);
            st.pos += 2u; // consume `ident (`
            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                FeVal res = fe_finish_call(st, call_dst, arg_base, 0, callee_id, st.pos);
                if (st.error_code != ERR_NONE) { handled = true; return false; }
                st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(call_dst) + 1u);
                if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                ex.val_stack[ex.val_top++] = res;
                st.pos++;
                ex.expect_operand = false;
            } else {
                if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                FeOpItem item;
                item.kind = FE_OPK_CALL;
                item.prec = 0u;
                item.a = call_dst;
                item.b = arg_base;
                item.c = 0;
                item.d = arg_base;
                item.aux = callee_id;
                item.aux2 = 0u;
                item.ty = chdr.ret_ty;
                ex.op_stack[ex.op_top++] = item;
                ex.nested_depth++;
                ex.expect_operand = true;
            }
        } else {
            int idx = fe_find_local(st, tok.data);
            if (idx >= 0) {
                TypeDesc lty = fe_uf_resolve(st, st.local_tv[idx]);
                uchar reg = st.local_reg[idx];
                if (st.local_in_mem[idx] != 0) {
                    uchar tmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(reg), 0u, 0));
                    reg = tmp;
                }
                if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                ex.val_stack[ex.val_top++] = fe_val_make(reg, lty, st.local_tv[idx], 0, st.local_mut[idx], 1);
                st.pos++;
                ex.expect_operand = false;
            } else {
                // Look up top-level `const`/`static`, else unit struct literal `struct Unit;`
                uint cid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, tok.data);
                if (cid != 0xFFFFFFFFu && st.consts[cid].ty_kind != FE_TY_TYPE_ALIAS) {
                    ConstDef cdef = st.consts[cid];
                    if (cdef.ty_kind == FE_TY_ARRAY) {
                        uchar dst = fe_alloc_temp(st);
                        uint ro_off = (st.params.has_rodata != 0u) ? st.tok_rodata_off[cdef.name_tok] : 0u;
                        fe_emit(st, encode_insn(OP_RODATA_ADDR, uint(dst), 0u, 0u, int(ro_off)));
                        TypeDesc cty = fe_ty_make_array(fe_ty_make(cdef.val_lo, 0u, 0u, 0u), cdef.val_hi);
                        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                        ex.val_stack[ex.val_top++] = fe_val_make(dst, cty, 0xFF, 0, 0, 1);
                    } else if (cdef.ty_kind == FE_TY_STR || cdef.ty_kind == FE_TY_SLICE) {
                        uchar r_fat = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_fat), 0u, 0u, 16));
                        uchar r_tmp = fe_alloc_temp(st);
                        uint ro_off = (st.params.has_rodata != 0u) ? st.tok_rodata_off[cdef.val_lo] : 0u;
                        uint ro_len = (st.params.has_rodata != 0u) ? st.tok_rodata_len[cdef.val_lo] : 0u;
                        fe_emit(st, encode_insn(OP_RODATA_ADDR, uint(r_tmp), 0u, 0u, int(ro_off)));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_tmp), 0u, 0));
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tmp), 0u, 0u, int(ro_len)));
                        fe_emit(st, encode_insn(OP_STORE64, uint(r_fat), uint(r_tmp), 0u, 8));
                        st.temp_top = uint(r_fat) + 1u;
                        TypeDesc sty = (cdef.ty_kind == FE_TY_SLICE) ? fe_ty_make_slice(fe_ty_u8(), false) : fe_ty_str();
                        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                        ex.val_stack[ex.val_top++] = fe_val_make(r_fat, sty, 0xFF, 1, 0, 0);
                    } else {
                        uchar dst = fe_alloc_temp(st);
                        fe_emit_const_i64(st, dst, cdef.val_lo, cdef.val_hi);
                        TypeDesc cty = fe_ty_make(cdef.ty_kind, 0u, 0u, (cdef.ty_kind == FE_TY_I64) ? FE_TY_FLAG_UNTYPED_INT : 0u);
                        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                        ex.val_stack[ex.val_top++] = fe_val_make(dst, cty, 0xFF, 0, 0, 0);
                    }
                    st.pos++;
                    ex.expect_operand = false;
                } else {
                    uint sid = fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, tok.data);
                    if (sid != 0xFFFFFFFFu && st.structs[sid].field_count == 0u) {
                        uchar r_unit = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_unit), 0u, 0u, int(st.structs[sid].byte_size)));
                        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                        ex.val_stack[ex.val_top++] = fe_val_make(r_unit, fe_ty_make(FE_TY_STRUCT, sid, 0u, 0u), 0xFF, 1, 0, 0);
                        st.pos++;
                        ex.expect_operand = false;
                    } else if (tok.data == FE_HASH_NONE) {
                        // Polymorphic bare `None` for `opt == None` / `opt != None` on any `Option<T>`
                        uchar r_none = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_none), 0u, 0u, 0));
                        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); { handled = true; return false; } }
                        ex.val_stack[ex.val_top++] = fe_val_make(r_none, fe_ty_make(FE_TY_ENUM, 0xFFFFFFFFu, 0u, 0u), 0xFF, 0, 0, 0);
                        st.pos++;
                        ex.expect_operand = false;
                    } else {
                        fe_set_err(st, ERR_UNKNOWN_VAR, st.pos);
                        { handled = true; return false; }
                    }
                }
            }
        }
    } else {
        handled = false;
    }

    return true;
}
