// Expression operand parser (literals, borrows, arrays, parens, unary ops, if/block, plus ident dispatch).

__attribute__((noinline))
static bool fe_parse_expr_operand(thread FeState& st, thread FeExprCtx& ex, Token tok) {
    uint k = tok.kind;
    if (fe_is_int_tok(k)) {
        uchar dst = fe_alloc_temp(st);
        fe_emit_const_i64(st, dst, tok.data, st.tok_hi32[st.pos]);
        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        ex.val_stack[ex.val_top++] = fe_val_make(dst, fe_int_tok_ty(k), 0xFF, 0, 0, 0);
        st.pos++;
        ex.expect_operand = false;
    } else if (k == TOK_FLOAT) {
        uchar dst = fe_alloc_temp(st);
        fe_emit_const_i64(st, dst, tok.data, st.tok_hi32[st.pos]);
        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        ex.val_stack[ex.val_top++] = fe_val_make(dst, fe_ty_f64(), 0xFF, 0, 0, 0);
        st.pos++;
        ex.expect_operand = false;
    } else if (k == TOK_CHAR) {
        uchar dst = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, int(tok.data)));
        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        TypeDesc cty = (st.tok_hi32[st.pos] != 0u) ? fe_ty_u8() : fe_ty_make(FE_TY_U32, 0u, 0u, FE_TY_FLAG_UNTYPED_INT | FE_TY_FLAG_CHAR);
        ex.val_stack[ex.val_top++] = fe_val_make(dst, cty, 0xFF, 0, 0, 0);
        st.pos++;
        ex.expect_operand = false;
    } else if (k == TOK_STRING) {
        uint ro_off = (st.params.has_rodata != 0u) ? st.tok_rodata_off[st.pos] : 0u;
        uint ro_len = (st.params.has_rodata != 0u) ? st.tok_rodata_len[st.pos] : 0u;
        uchar r_str = fe_alloc_temp(st);
        uchar r_tmp = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_str), 0u, 0u, 16));
        fe_emit(st, encode_insn(OP_RODATA_ADDR, uint(r_tmp), 0u, 0u, int(ro_off)));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_str), uint(r_tmp), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_tmp), 0u, 0u, int(ro_len)));
        fe_emit(st, encode_insn(OP_STORE64, uint(r_str), uint(r_tmp), 0u, 8));
        st.temp_top = uint(r_str) + 1u;
        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        TypeDesc sty = (st.tok_hi32[st.pos] != 0u) ? fe_ty_make_slice(fe_ty_u8(), false) : fe_ty_str();
        ex.val_stack[ex.val_top++] = fe_val_make(r_str, sty, 0xFF, 1, 0, 0);
        st.pos++;
        ex.expect_operand = false;
    } else if (k == TOK_KW_TRUE || k == TOK_KW_FALSE) {
        uchar dst = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, (k == TOK_KW_TRUE) ? 1 : 0));
        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        ex.val_stack[ex.val_top++] = fe_val_make(dst, fe_ty_bool(), 0xFF, 0, 0, 0);
        st.pos++;
        ex.expect_operand = false;
    } else if ((k == TOK_DOT_DOT || k == TOK_DOT_DOT_EQ) &&
               ex.op_top > 0u && ex.op_stack[ex.op_top - 1u].kind == FE_OPK_INDEX) {
        // Prefix range inside slice: `&arr[..b]` or `&arr[..=b]` or `&arr[..]`
        uchar r_start = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_start), 0u, 0u, 0));
        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        ex.val_stack[ex.val_top++] = fe_val_make(r_start, fe_ty_int_lit(), 0xFF, 0, 0, 0);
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
            if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            ex.val_stack[ex.val_top++] = fe_val_make(r_end, fe_ty_int_lit(), 0xFF, 0, 0, 0);
            ex.expect_operand = false;
        } else {
            ex.expect_operand = true;
        }
    } else if (k == TOK_AMP) {
        // Reference expression: `&expr`, `&mut expr`, `&x`, `&mut x`, `&p.x`, `&t.0`, `&mut arr[i]`, `&arr[a..b]`
        uint amp_tok = st.pos;
        st.pos++; // consume `&`
        bool want_mut = false;
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_MUT) {
            want_mut = true;
            st.pos++;
        }

        // Fast path for `&[mut] local` and `&[mut] local.field1.field2` / `&[mut] tup.0` (no indexing)
        bool handled_lval = false;
        if (st.pos < st.end_tok && (st.tokens[st.pos].kind == TOK_IDENT || fe_is_self_val(st.tokens[st.pos]))) {
            uint next_k = (st.pos + 1u < st.end_tok) ? st.tokens[st.pos + 1u].kind : TOK_EOF;
            bool is_call_or_path = (next_k == TOK_LPAREN || next_k == TOK_COLON_COLON || next_k == TOK_LBRACKET);
            bool is_struct_lit = (next_k == TOK_LBRACE && (!ex.stop_at_lbrace || ex.nested_depth > 0u) &&
                st.tokens[st.pos].kind == TOK_IDENT &&
                fe_sym_lookup(st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask, st.tokens[st.pos].data) != 0xFFFFFFFFu);

            if (!is_call_or_path && !is_struct_lit) {
                uint lhash = fe_is_self_val(st.tokens[st.pos]) ? FE_HASH_SELF : st.tokens[st.pos].data;
                int li = fe_find_local(st, lhash);
                if (li >= 0) {
                    TypeDesc cur_ty = fe_uf_resolve(st, st.local_tv[li]);
                    bool cur_mut = (st.local_mut[li] != 0);
                    uchar cur_reg = st.local_reg[li];
                    bool is_mem = (st.local_in_mem[li] != 0) || fe_ty_is_aggregate(cur_ty);
                    uint scan_p = st.pos + 1u;

                    // Check if this is purely a `.field`/`.0` chain (not `.method(` and not `[idx]`)
                    bool has_fields = false;
                    bool pure_fields = true;
                    while (scan_p < st.end_tok && st.tokens[scan_p].kind == TOK_DOT) {
                        if (scan_p + 2u < st.end_tok && st.tokens[scan_p + 2u].kind == TOK_LPAREN) {
                            pure_fields = false;
                            break;
                        }
                        has_fields = true;
                        scan_p += 2u;
                    }
                    if (scan_p < st.end_tok && st.tokens[scan_p].kind == TOK_LBRACKET) {
                        pure_fields = false;
                    }

                    if (pure_fields && (is_mem || has_fields)) {
                        st.pos++; // consume local ident
                        if (st.local_in_mem[li] != 0 && (fe_ty_is_aggregate(cur_ty) || cur_ty.kind == FE_TY_REF)) {
                            uchar tmp_p = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_LOAD64, uint(tmp_p), uint(cur_reg), 0u, 0));
                            cur_reg = tmp_p;
                        }
                        if (has_fields) {
                            // Walk `.field` / `.0` chain accumulating byte offset
                            uint total_off = 0u;
                            while (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_DOT) {
                                st.pos++; // consume `.`
                                if (cur_ty.kind == FE_TY_REF) {
                                    cur_mut = fe_ty_is_mut_ref(cur_ty);
                                    cur_ty = fe_ty_deref(cur_ty);
                                }
                                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_INT && cur_ty.kind == FE_TY_TUPLE) {
                                    uint tidx = st.tokens[st.pos].data;
                                    if (tidx >= cur_ty.len) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                                    total_off += fe_tuple_elem_offset(cur_ty, tidx, st.structs, st.enums);
                                    cur_ty = fe_tuple_elem_ty(cur_ty, tidx);
                                    st.pos++;
                                    continue;
                                }
                                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_INT && cur_ty.kind == FE_TY_STRUCT) {
                                    uint tidx = st.tokens[st.pos].data;
                                    StructDef sdef = st.structs[cur_ty.id];
                                    if (tidx >= sdef.field_count) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                                    FieldDef fd = st.fields[sdef.field_start + tidx];
                                    total_off += fd.byte_offset;
                                    cur_ty = fd.ty;
                                    st.pos++;
                                    continue;
                                }
                                if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_IDENT) {
                                    fe_set_err(st, ERR_SYNTAX, st.pos);
                                    break;
                                }
                                if (cur_ty.kind != FE_TY_STRUCT) {
                                    fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                                    break;
                                }
                                int fi = fe_find_field(st, cur_ty.id, st.tokens[st.pos].data);
                                if (fi < 0) {
                                    fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos);
                                    break;
                                }
                                FieldDef fd = st.fields[st.structs[cur_ty.id].field_start + uint(fi)];
                                total_off += fd.byte_offset;
                                cur_ty = fd.ty;
                                st.pos++;
                            }
                            if (st.error_code != ERR_NONE) return false;
                            if (want_mut && !cur_mut) {
                                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, amp_tok);
                                return false;
                            }
                            uchar addr_reg = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ADD_IMM, uint(addr_reg), uint(cur_reg), 0u, int(total_off)));
                            if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, amp_tok); return false; }
                            ex.val_stack[ex.val_top++] = fe_val_make(addr_reg, fe_ty_make_ref(cur_ty, want_mut), 0xFF, 0, 0, 0);
                        } else {
                            if (want_mut && !cur_mut) {
                                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, amp_tok);
                                return false;
                            }
                            if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, amp_tok); return false; }
                            ex.val_stack[ex.val_top++] = fe_val_make(cur_reg, fe_ty_make_ref(cur_ty, want_mut), 0xFF, 0, 0, 0);
                        }
                        ex.expect_operand = false;
                        handled_lval = true;
                    }
                }
            }
        }
        if (!handled_lval && st.error_code == ERR_NONE) {
            // Push FE_OPK_REF (also intercepts `&[mut] arr[idx]` and `&[mut] arr[a..b]`!)
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, amp_tok); return false; }
            FeOpItem item;
            item.kind = FE_OPK_REF;
            item.prec = 13u;
            item.a = want_mut ? 1 : 0;
            item.b = 0;
            item.c = 0;
            item.d = uchar(st.temp_top);
            item.aux = amp_tok;
            item.aux2 = 0u;
            item.ty = fe_ty_unknown();
            ex.op_stack[ex.op_top++] = item;
            ex.expect_operand = true;
        }
    } else if (k == TOK_LBRACKET) {
        // Array literal `[e0, e1, ...]` or `[val; N]`
        uint lbrack_pos = st.pos;
        uint is_rep = 0u;
        uint arr_len = 0u;
        uint scan_err = ERR_NONE;
        fe_scan_array_lit(st, lbrack_pos, is_rep, arr_len, scan_err);
        if (scan_err != ERR_NONE) { fe_set_err(st, scan_err, lbrack_pos); return false; }

        uchar r_arr = fe_alloc_temp(st);
        uint alloca_pc = st.pc;
        uint prelim_bytes = (arr_len > 0u) ? (arr_len * 8u) : 8u;
        fe_emit(st, encode_insn(OP_ALLOCA, uint(r_arr), 0u, 0u, int(prelim_bytes)));
        st.pos++; // consume `[`

        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RBRACKET) {
            st.pos++; // empty `[]`
            if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            TypeDesc empty_elem = fe_ty_unknown();
            if (ex.nested_depth == 0u && st.hint_ty.kind == FE_TY_ARRAY) {
                empty_elem = fe_ty_elem(st.hint_ty);
                st.hint_ty = fe_ty_unknown();
            }
            ex.val_stack[ex.val_top++] = fe_val_make(r_arr, fe_ty_make_array(empty_elem, 0u), 0xFF, 1, 0, 0);
            ex.expect_operand = false;
        } else {
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            FeOpItem item;
            item.kind = FE_OPK_ARRAY_LIT;
            item.prec = 0u;
            item.a = r_arr;
            item.b = uchar(is_rep);
            item.c = 0; // cur_elem_idx
            item.d = uchar(uint(r_arr) + 1u);
            item.aux = arr_len;
            item.aux2 = alloca_pc;
            if (ex.nested_depth == 0u && st.hint_ty.kind == FE_TY_ARRAY) {
                item.ty = fe_ty_elem(st.hint_ty);
                st.hint_ty = fe_ty_unknown();
                uint tot = fe_type_byte_size(fe_ty_make_array(item.ty, arr_len), st.structs, st.enums);
                fe_patch_imm(st, alloca_pc, int(tot));
            } else {
                item.ty = fe_ty_unknown(); // element type inferred from elem 0
            }
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            ex.expect_operand = true;
        }
    } else if (k == TOK_IDENT || fe_is_self_ty(tok) || fe_is_self_val(tok)) {
        bool id_handled = false;
        bool id_ok = fe_parse_expr_operand_ident(st, ex, tok, id_handled);
        if (id_handled) return id_ok;
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    } else if (k == TOK_LPAREN) {
        if (st.pos + 1u < st.end_tok && st.tokens[st.pos + 1u].kind == TOK_RPAREN) {
            // Unit literal `()`
            uchar dst = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, 0));
            if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            ex.val_stack[ex.val_top++] = fe_val_make(dst, fe_ty_unit(), 0xFF, 0, 0, 0);
            st.pos += 2u;
            ex.expect_operand = false;
        } else {
            if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
            FeOpItem item;
            item.kind = FE_OPK_LPAREN;
            item.prec = 0u;
            item.a = 0; item.b = 0; item.c = 0;
            item.d = uchar(st.temp_top);
            item.aux = 0u; item.aux2 = 0u;
            item.ty = fe_ty_unknown();
            ex.op_stack[ex.op_top++] = item;
            ex.nested_depth++;
            st.pos++;
            ex.expect_operand = true;
        }
    } else if (k == TOK_MINUS || k == TOK_BANG || k == TOK_TILDE) {
        if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        uchar uop = (k == TOK_MINUS) ? uchar(OP_NEG) : ((k == TOK_TILDE) ? uchar(OP_BIT_NOT) : uchar(OP_NOT));
        FeOpItem item;
        item.kind = FE_OPK_UNARY;
        item.prec = 13u;
        item.a = uop; item.b = 0; item.c = 0;
        item.d = uchar(st.temp_top);
        item.aux = 0u; item.aux2 = 0u;
        item.ty = fe_ty_unknown();
        ex.op_stack[ex.op_top++] = item;
        st.pos++;
        ex.expect_operand = true;
    } else if (k == TOK_STAR) {
        if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        FeOpItem item;
        item.kind = FE_OPK_DEREF;
        item.prec = 13u;
        item.a = 0; item.b = 0; item.c = 0;
        item.d = uchar(st.temp_top);
        item.aux = 0u; item.aux2 = 0u;
        item.ty = fe_ty_unknown();
        ex.op_stack[ex.op_top++] = item;
        st.pos++;
        ex.expect_operand = true;
    } else if (k == TOK_PLUS) {
        st.pos++;
        ex.expect_operand = true;
    } else if (k == TOK_KW_IF) {
        // Inline expression `if cond { a } else [if c2 { b } else] { c }`
        if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        uchar r_dst = fe_alloc_temp(st);
        FeOpItem item;
        item.kind = FE_OPK_IF_COND;
        item.prec = 0u;
        item.a = r_dst;
        item.b = 0; // has_ty
        item.c = 0;
        item.d = uchar(uint(r_dst) + 1u);
        item.aux = 0u;  // linked-list head of end-jump PCs (+1; 0 = empty)
        item.aux2 = 0u; // jz_pc for current branch
        item.ty = fe_ty_unknown();
        ex.op_stack[ex.op_top++] = item;
        ex.nested_depth++;
        st.pos++; // consume `if`
        ex.expect_operand = true;
    } else if (k == TOK_LBRACE) {
        // Inline block expression `{ stmt; ...; tail_expr }`
        if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
        FeOpItem item;
        item.kind = FE_OPK_BLOCK;
        item.prec = 0u;
        item.a = uchar(st.pinned_temp_floor);
        item.b = uchar(st.local_count);
        item.c = 0; // standalone block expression
        item.d = uchar(floor_r);
        item.aux = 0u; item.aux2 = 0u;
        item.ty = fe_ty_unknown();
        if (floor_r > st.pinned_temp_floor) st.pinned_temp_floor = floor_r;
        if (st.temp_top < st.pinned_temp_floor) st.temp_top = st.pinned_temp_floor;
        ex.op_stack[ex.op_top++] = item;
        ex.nested_depth++;
        st.pos++; // consume `{`
        ex.expect_operand = true;
    } else if (k == TOK_KW_LET && ex.op_top > 0u && ex.op_stack[ex.op_top - 1u].kind == FE_OPK_BLOCK) {
        // Local binding `let [mut] x [: T] = expr;` inside inline block / inline if-branch
        st.pos++; // consume `let`
        uchar is_mut = 0;
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_MUT) { is_mut = 1; st.pos++; }
        uchar is_discard = 0;
        uint vhash = 0u;
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_UNDERSCORE) {
            is_discard = 1;
            st.pos++;
        } else if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_IDENT) {
            vhash = st.tokens[st.pos].data;
            st.pos++;
        } else {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return false;
        }
        TypeDesc annot_ty = fe_ty_unknown();
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_COLON) {
            st.pos++;
            uint cerr = ERR_NONE;
            annot_ty = fe_parse_type(
                st.tokens, st.pos, st.end_tok,
                st.struct_sym_hashes, st.struct_sym_ids, st.params.struct_sym_mask,
                st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask,
                st.consts, st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask,
                st.self_ty, cerr
            );
            if (cerr != ERR_NONE) { fe_set_err(st, cerr, st.pos); return false; }
        }
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_EQ) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return false;
        }
        st.pos++; // consume `=`
        if (ex.op_top >= FE_MAX_OP_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        uint floor_r = fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top);
        FeOpItem item;
        item.kind = FE_OPK_LET_INIT;
        item.prec = 0u;
        item.a = is_mut;
        item.b = is_discard;
        item.c = 0;
        item.d = uchar(floor_r);
        item.aux = vhash;
        item.aux2 = st.pos;
        item.ty = annot_ty;
        ex.op_stack[ex.op_top++] = item;
        ex.nested_depth++;
        ex.expect_operand = true;
    } else if (k == TOK_RBRACE && ex.op_top > 0u && ex.op_stack[ex.op_top - 1u].kind == FE_OPK_BLOCK) {
        // Empty `{}` or `{ stmt; }` block yields unit `()`
        FeOpItem bop = ex.op_stack[--ex.op_top];
        ex.nested_depth--;
        st.local_count = uint(bop.b);
        st.pinned_temp_floor = uint(bop.a);
        uchar r_u = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_u), 0u, 0u, 0));
        if (ex.val_top >= FE_MAX_VAL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return false; }
        ex.val_stack[ex.val_top++] = fe_val_make(r_u, fe_ty_unit(), 0xFF, 0, 0, 0);
        if (bop.c == 0) {
            st.pos++; // consume `}`
            st.temp_top = max(fe_safe_temp_floor(st, ex.op_stack, ex.op_top, ex.val_stack, ex.val_top), uint(r_u) + 1u);
        }
        ex.expect_operand = false;
    } else {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return false;
    }

    return true;
}
