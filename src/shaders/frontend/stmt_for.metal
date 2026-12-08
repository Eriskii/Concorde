// `for` loop compiler (ranges, slices, arrays, Vec<T>, UTF-8 chars/bytes/lines/split/chunks/windows).

__attribute__((noinline))
static void fe_stmt_for(thread FeState& st, thread FeCtrlCtx& ctx, uint pending_loop_lbl) {
    device const Token*      tokens             = st.tokens;
    device const uint*       tok_hi32           = st.tok_hi32;
    device const StructDef*  structs            = st.structs;
    device const FieldDef*   fields             = st.fields;
    device const uint*       struct_sym_hashes  = st.struct_sym_hashes;
    device const uint*       struct_sym_ids     = st.struct_sym_ids;
    device const EnumDef*    enums              = st.enums;
    device const VariantDef* variants           = st.variants;
    device const uint*       enum_sym_hashes    = st.enum_sym_hashes;
    device const uint*       enum_sym_ids       = st.enum_sym_ids;
    device const uint*       variant_sym_hashes = st.variant_sym_hashes;
    device const uint*       variant_sym_ids    = st.variant_sym_ids;
    device const ConstDef*   consts             = st.consts;
    device const uint*       const_sym_hashes   = st.const_sym_hashes;
    device const uint*       const_sym_ids      = st.const_sym_ids;
    device const uint*       tok_rodata_off     = st.tok_rodata_off;
    device const uint*       tok_rodata_len     = st.tok_rodata_len;
    FeParams                 params             = st.params;
    (void)tok_hi32; (void)structs; (void)fields; (void)struct_sym_hashes; (void)struct_sym_ids;
    (void)enums; (void)variants; (void)enum_sym_hashes; (void)enum_sym_ids;
    (void)variant_sym_hashes; (void)variant_sym_ids; (void)consts;
    (void)const_sym_hashes; (void)const_sym_ids; (void)tok_rodata_off; (void)tok_rodata_len; (void)params;

    uint for_tok = st.pos;
    st.pos++;
    bool has_tuple_pat = false;
    uint idx_hash = 0u;
    uchar idx_mut = 0;
    bool ref_pat = false;
    uchar vmut = 0;
    uint vhash = 0u;

    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LPAREN) {
        has_tuple_pat = true;
        st.pos++; // consume `(`
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { idx_mut = 1; st.pos++; }
        if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
            idx_hash = 0u;
            st.pos++;
        } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
            idx_hash = tokens[st.pos].data;
            st.pos++;
        } else {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_COMMA) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        st.pos++; // consume `,`
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_AMP) {
            ref_pat = true;
            st.pos++;
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) st.pos++;
        }
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { vmut = 1; st.pos++; }
        if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
            vhash = 0u;
            st.pos++;
        } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
            vhash = tokens[st.pos].data;
            st.pos++;
        } else {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        st.pos++; // consume `)`
    } else {
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_AMP) {
            ref_pat = true;
            st.pos++;
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) st.pos++;
        }
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { vmut = 1; st.pos++; }
        if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
            vhash = 0u;
            st.pos++;
        } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
            vhash = tokens[st.pos].data;
            st.pos++;
        } else {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
    }
    if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_KW_IN) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return;
    }
    st.pos++; // consume `in`

    // Scan forward to find the loop body's opening `{` at nesting depth 0, and peel
    // optional `.iter()`, `.iter_mut()`, `.bytes()`, and `.enumerate()` adapters.
    uint iter_start = st.pos;
    uint iter_lbrace = iter_start;
    uint scan_d = 0u;
    while (iter_lbrace < st.end_tok) {
        uint tk = tokens[iter_lbrace].kind;
        if (tk == TOK_LPAREN || tk == TOK_LBRACKET) {
            scan_d++;
        } else if (tk == TOK_RPAREN || tk == TOK_RBRACKET) {
            if (scan_d > 0u) scan_d--;
        } else if (tk == TOK_LBRACE && scan_d == 0u) {
            break;
        }
        iter_lbrace++;
    }
    uint iter_end = iter_lbrace;
    bool has_enumerate = false;
    bool is_rev = false;
    // 0 = direct, 1 = .iter(), 2 = .iter_mut(), 3 = .bytes(), 4 = .lines(),
    // 5 = .split_whitespace(), 6 = .windows(k), 7 = .chunks(k), 8 = .chunks_mut(k),
    // 9 = .chars(), 10 = .split(pat)
    uint iter_mode = 0u;
    uint iter_arg_start = 0u;
    uint iter_arg_end = 0u;
    if (iter_end >= iter_start + 4u &&
        tokens[iter_end - 4u].kind == TOK_DOT &&
        tokens[iter_end - 3u].kind == TOK_IDENT &&
        tokens[iter_end - 3u].data == FE_HASH_ENUMERATE &&
        tokens[iter_end - 2u].kind == TOK_LPAREN &&
        tokens[iter_end - 1u].kind == TOK_RPAREN) {
        has_enumerate = true;
        iter_end -= 4u;
    }
    if (iter_end >= iter_start + 4u &&
        tokens[iter_end - 4u].kind == TOK_DOT &&
        tokens[iter_end - 3u].kind == TOK_IDENT &&
        tokens[iter_end - 3u].data == FE_HASH_REV &&
        tokens[iter_end - 2u].kind == TOK_LPAREN &&
        tokens[iter_end - 1u].kind == TOK_RPAREN) {
        is_rev = true;
        iter_end -= 4u;
    }
    if (iter_end >= iter_start + 4u &&
        tokens[iter_end - 4u].kind == TOK_DOT &&
        tokens[iter_end - 3u].kind == TOK_IDENT &&
        tokens[iter_end - 2u].kind == TOK_LPAREN &&
        tokens[iter_end - 1u].kind == TOK_RPAREN) {
        uint mh = tokens[iter_end - 3u].data;
        if (mh == FE_HASH_ITER) {
            iter_mode = 1u;
            iter_end -= 4u;
        } else if (mh == FE_HASH_ITER_MUT) {
            iter_mode = 2u;
            iter_end -= 4u;
        } else if (mh == FE_HASH_BYTES) {
            iter_mode = 3u;
            iter_end -= 4u;
        } else if (mh == FE_HASH_LINES) {
            iter_mode = 4u;
            iter_end -= 4u;
        } else if (mh == FE_HASH_SPLIT_WHITESPACE) {
            iter_mode = 5u;
            iter_end -= 4u;
        } else if (mh == FE_HASH_CHARS) {
            iter_mode = 9u;
            iter_end -= 4u;
        }
    }
    bool chunks_exact = false;
    if (iter_mode == 0u && iter_end >= iter_start + 5u && tokens[iter_end - 1u].kind == TOK_RPAREN) {
        uint ad_dot = 0xFFFFFFFFu;
        uint ad_d = 0u;
        for (uint q = iter_start; q < iter_end; q++) {
            uint qk = tokens[q].kind;
            if (qk == TOK_LPAREN || qk == TOK_LBRACKET) {
                ad_d++;
            } else if (qk == TOK_RPAREN || qk == TOK_RBRACKET) {
                if (ad_d > 0u) ad_d--;
            } else if (ad_d == 0u && qk == TOK_DOT && q + 2u < iter_end &&
                       tokens[q + 1u].kind == TOK_IDENT && tokens[q + 2u].kind == TOK_LPAREN) {
                uint mh = tokens[q + 1u].data;
                if (mh == FE_HASH_WINDOWS || mh == FE_HASH_CHUNKS || mh == FE_HASH_CHUNKS_MUT ||
                    mh == FE_HASH_CHUNKS_EXACT || mh == FE_HASH_CHUNKS_EXACT_MUT || mh == FE_HASH_SPLIT) {
                    ad_dot = q;
                }
            }
        }
        if (ad_dot != 0xFFFFFFFFu) {
            uint cd = 1u;
            bool closes_at_end = true;
            for (uint q = ad_dot + 3u; q + 1u < iter_end; q++) {
                uint qk = tokens[q].kind;
                if (qk == TOK_LPAREN || qk == TOK_LBRACKET) cd++;
                else if (qk == TOK_RPAREN || qk == TOK_RBRACKET) {
                    if (cd > 0u) cd--;
                    if (cd == 0u) { closes_at_end = false; break; }
                }
            }
            if (closes_at_end && cd == 1u) {
                uint mh = tokens[ad_dot + 1u].data;
                if (mh == FE_HASH_CHUNKS_EXACT) {
                    iter_mode = 7u;
                    chunks_exact = true;
                } else if (mh == FE_HASH_CHUNKS_EXACT_MUT) {
                    iter_mode = 8u;
                    chunks_exact = true;
                } else {
                    iter_mode = (mh == FE_HASH_WINDOWS) ? 6u : ((mh == FE_HASH_CHUNKS) ? 7u : ((mh == FE_HASH_CHUNKS_MUT) ? 8u : 10u));
                }
                iter_arg_start = ad_dot + 3u;
                iter_arg_end = iter_end - 1u;
                iter_end = ad_dot;
            }
        }
    }
    if (has_tuple_pat && !has_enumerate) {
        fe_set_err(st, ERR_TYPE_MISMATCH, for_tok);
        return;
    }
    // Strip outer parens on `(a..b).enumerate()` so the range parser handles it directly
    if (iter_mode == 0u && iter_end >= iter_start + 2u &&
        tokens[iter_start].kind == TOK_LPAREN && tokens[iter_end - 1u].kind == TOK_RPAREN) {
        uint inner_d = 0u;
        bool has_range_op = false;
        bool closes_early = false;
        for (uint q = iter_start + 1u; q + 1u < iter_end; q++) {
            uint qk = tokens[q].kind;
            if (qk == TOK_LPAREN || qk == TOK_LBRACKET) inner_d++;
            else if (qk == TOK_RPAREN || qk == TOK_RBRACKET) {
                if (inner_d == 0u) { closes_early = true; break; }
                inner_d--;
            } else if (inner_d == 0u && (qk == TOK_DOT_DOT || qk == TOK_DOT_DOT_EQ)) {
                has_range_op = true;
            }
        }
        if (!closes_early && has_range_op) {
            iter_start++;
            iter_end--;
        }
    }

    uint saved_for_end = st.end_tok;
    st.pos = iter_start;
    st.end_tok = iter_end;
    FeVal start_v = fe_parse_expr(st, true);
    st.end_tok = saved_for_end;
    if (st.error_code != ERR_NONE) return;

    if (st.pos == iter_end && iter_lbrace < st.end_tok && tokens[iter_lbrace].kind == TOK_LBRACE) {
        st.pos = iter_lbrace;
        // Collection iteration: `[T; N]`, `&[T; N]`, `&mut [T; N]`, `&[T]`, `&mut [T]`,
        // `Vec<T>`, `&Vec<T>`, `&mut Vec<T>`, plus `.iter()` / `.iter_mut()` / `.bytes()`
        TypeDesc col_ty = start_v.ty;
        bool is_fat = false;
        bool by_ref = false;
        bool ref_mut = false;
        uint static_len = 0u;
        TypeDesc elem_ty = fe_ty_unknown();

        if (iter_mode == 3u || iter_mode == 4u || iter_mode == 5u || iter_mode == 9u || iter_mode == 10u) {
            // `.bytes()`, `.lines()`, `.split_whitespace()`, `.chars()`, `.split(pat)` on `&str`, `String`, `&String`
            TypeDesc d = (col_ty.kind == FE_TY_REF) ? fe_ty_deref(col_ty) : col_ty;
            if (d.kind == FE_TY_STR || fe_is_string_struct(st, col_ty)) {
                is_fat = true;
                by_ref = false;
                ref_mut = false;
                elem_ty = (iter_mode == 3u) ? fe_ty_u8() : ((iter_mode == 9u) ? fe_ty_char() : fe_ty_str());
            } else {
                fe_set_err(st, ERR_TYPE_MISMATCH, for_tok);
                return;
            }
        } else if (col_ty.kind == FE_TY_ARRAY) {
            is_fat = false;
            by_ref = (iter_mode == 1u || iter_mode == 2u) ? !ref_pat : false;
            ref_mut = (iter_mode == 2u || iter_mode == 8u);
            if (iter_mode == 8u && start_v.is_mut == 0 && start_v.is_fresh == 0) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                return;
            }
            static_len = col_ty.len;
            elem_ty = fe_ty_elem(col_ty);
        } else if (col_ty.kind == FE_TY_REF && fe_ty_deref(col_ty).kind == FE_TY_ARRAY) {
            TypeDesc aty = fe_ty_deref(col_ty);
            is_fat = false;
            by_ref = !ref_pat;
            ref_mut = (iter_mode == 1u) ? false : ((iter_mode == 2u || iter_mode == 8u) ? true : fe_ty_is_mut_ref(col_ty));
            if (iter_mode == 8u && !fe_ty_is_mut_ref(col_ty)) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                return;
            }
            static_len = aty.len;
            elem_ty = fe_ty_elem(aty);
        } else if (col_ty.kind == FE_TY_SLICE) {
            is_fat = true;
            by_ref = !ref_pat;
            ref_mut = (iter_mode == 1u) ? false : ((iter_mode == 2u || iter_mode == 8u) ? true : fe_ty_is_mut_slice(col_ty));
            if (iter_mode == 8u && !fe_ty_is_mut_slice(col_ty)) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                return;
            }
            elem_ty = fe_ty_elem(col_ty);
        } else if (col_ty.kind == FE_TY_REF && fe_ty_deref(col_ty).kind == FE_TY_SLICE) {
            TypeDesc sty = fe_ty_deref(col_ty);
            is_fat = true;
            by_ref = !ref_pat;
            ref_mut = (iter_mode == 1u) ? false : ((iter_mode == 2u || iter_mode == 8u) ? true : fe_ty_is_mut_slice(sty));
            if (iter_mode == 8u && !fe_ty_is_mut_slice(sty)) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                return;
            }
            elem_ty = fe_ty_elem(sty);
        } else if (col_ty.kind == FE_TY_STRUCT && fe_vec_elem_ty(st, col_ty).kind != FE_TY_UNKNOWN) {
            is_fat = true;
            by_ref = (iter_mode == 1u || iter_mode == 2u) ? !ref_pat : false;
            ref_mut = (iter_mode == 2u || iter_mode == 8u);
            if (iter_mode == 8u && start_v.is_mut == 0 && start_v.is_fresh == 0) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                return;
            }
            elem_ty = fe_vec_elem_ty(st, col_ty);
        } else if (col_ty.kind == FE_TY_REF && fe_ty_deref(col_ty).kind == FE_TY_STRUCT &&
                   fe_vec_elem_ty(st, fe_ty_deref(col_ty)).kind != FE_TY_UNKNOWN) {
            is_fat = true;
            by_ref = !ref_pat;
            ref_mut = (iter_mode == 1u) ? false : ((iter_mode == 2u || iter_mode == 8u) ? true : fe_ty_is_mut_ref(col_ty));
            if (iter_mode == 8u && !fe_ty_is_mut_ref(col_ty)) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, for_tok);
                return;
            }
            elem_ty = fe_vec_elem_ty(st, fe_ty_deref(col_ty));
        } else {
            fe_set_err(st, ERR_TYPE_MISMATCH, for_tok);
            return;
        }
        if (is_rev && iter_mode >= 4u && iter_mode != 9u) {
            fe_set_err(st, ERR_TYPE_MISMATCH, for_tok);
            return;
        }

        st.pos++; // consume `{`
        if (st.local_count + 7u >= FE_MAX_LOCALS || ctx.ctrl_top >= FE_MAX_CTRL_STACK) {
            fe_set_err(st, ERR_STACK_OVERFLOW, for_tok);
            return;
        }
        uchar saved_locals = uchar(st.local_count);

        uint li_ptr = st.local_count++;
        uchar r_ptr = uchar(li_ptr);
        uint li_len = st.local_count++;
        uchar r_len = uchar(li_len);
        uint li_idx = st.local_count++;
        uchar r_idx = uchar(li_idx);
        st.local_hash[li_ptr] = 0u; st.local_reg[li_ptr] = r_ptr; st.local_mut[li_ptr] = 0; st.local_in_mem[li_ptr] = 0; st.local_tv[li_ptr] = 0xFF;
        st.local_hash[li_len] = 0u; st.local_reg[li_len] = r_len; st.local_mut[li_len] = 0; st.local_in_mem[li_len] = 0; st.local_tv[li_len] = 0xFF;
        bool separate_ecnt = (has_enumerate && (is_rev || iter_mode == 4u || iter_mode == 5u || iter_mode == 7u || iter_mode == 8u || iter_mode == 9u || iter_mode == 10u));
        bool enum_copy_idx = (has_enumerate && idx_hash != 0u && (idx_mut != 0 || fe_is_addr_taken(st, idx_hash)));
        st.local_hash[li_idx] = (has_enumerate && !separate_ecnt && idx_hash != 0u && !enum_copy_idx) ? idx_hash : 0u;
        st.local_reg[li_idx] = r_idx;
        st.local_mut[li_idx] = 0;
        st.local_in_mem[li_idx] = 0;
        st.local_tv[li_idx] = (has_enumerate && !separate_ecnt && idx_hash != 0u && !enum_copy_idx) ? fe_uf_new(st, fe_ty_make(FE_TY_U64, 0u, 0u, 0u)) : 0xFF;

        // Load the non-aliasing half first so neither `r_ptr == start_v.reg` nor `r_len == start_v.reg` clobbers the fat pointer!
        if (is_fat) {
            if (r_len == start_v.reg) {
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(start_v.reg), 0u, 0));
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(start_v.reg), 0u, 8));
            } else {
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(start_v.reg), 0u, 8));
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(start_v.reg), 0u, 0));
            }
        } else {
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_len), 0u, 0u, int(static_len)));
            if (start_v.reg != r_ptr) {
                fe_emit(st, encode_insn(OP_MOV, uint(r_ptr), uint(start_v.reg), 0u, 0));
            }
        }
        if (is_rev) {
            fe_emit(st, encode_insn(OP_MOV, uint(r_idx), uint(r_len), 0u, 0));
        } else {
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_idx), 0u, 0u, 0));
        }

        uchar r_step = 0xFF;
        if ((iter_mode >= 6u && iter_mode <= 8u) || iter_mode == 10u) {
            uint li_step = st.local_count++;
            r_step = uchar(li_step);
            st.local_hash[li_step] = 0u; st.local_reg[li_step] = r_step; st.local_mut[li_step] = 0; st.local_in_mem[li_step] = 0; st.local_tv[li_step] = 0xFF;
            if (st.local_count > st.max_regs) st.max_regs = st.local_count;
            st.temp_top = st.local_count;
            uint body_pos_save = st.pos;
            uint end_tok_save = st.end_tok;
            st.pos = iter_arg_start;
            st.end_tok = iter_arg_end;
            FeVal kv = fe_parse_expr(st, true);
            st.pos = body_pos_save;
            st.end_tok = end_tok_save;
            if (st.error_code != ERR_NONE) return;
            if (iter_mode == 10u) {
                TypeDesc kvd = (kv.ty.kind == FE_TY_REF) ? fe_ty_deref(kv.ty) : kv.ty;
                if (fe_ty_is_int(kv.ty)) {
                    uchar r_hdr = fe_emit_char_to_str_hdr(st, kv.reg);
                    fe_emit(st, encode_insn(OP_MOV, uint(r_step), uint(r_hdr), 0u, 0));
                } else if (kvd.kind == FE_TY_STR || fe_is_string_struct(st, kv.ty)) {
                    fe_emit(st, encode_insn(OP_MOV, uint(r_step), uint(kv.reg), 0u, 0));
                } else {
                    fe_set_err(st, ERR_TYPE_MISMATCH, iter_arg_start);
                    return;
                }
            } else {
                if (!fe_ty_is_int(kv.ty)) {
                    fe_set_err(st, ERR_TYPE_MISMATCH, iter_arg_start);
                    return;
                }
                fe_emit(st, encode_insn(OP_MOV, uint(r_step), uint(kv.reg), 0u, 0));
                // Rust panics on zero window/chunk size (`size == 0`)
                fe_emit(st, encode_insn(OP_JNZ, uint(r_step), 0u, 0u, 2));
                fe_emit(st, encode_insn(OP_TRAP, 0u, 0u, 0u, TRAP_BOUNDS));
                if (iter_mode == 6u) {
                    // windows(k): limit = if len >= k { len - k + 1 } else { 0 }
                    uchar r_has = fe_alloc_temp(st);
                    uchar r_cnt = fe_alloc_temp(st);
                    uchar r_z = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_UGE, uint(r_has), uint(r_len), uint(r_step), 0));
                    fe_emit(st, encode_insn(OP_SUB, uint(r_cnt), uint(r_len), uint(r_step), 0));
                    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_cnt), uint(r_cnt), 0u, 1));
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
                    fe_emit(st, encode_insn(OP_SELECT, uint(r_len), uint(r_cnt), uint(r_z), int(r_has)));
                } else if (chunks_exact) {
                    // chunks_exact(k): limit = (len / k) * k (drop trailing remainder < k!)
                    uchar r_q = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_UDIV, uint(r_q), uint(r_len), uint(r_step), 0));
                    fe_emit(st, encode_insn(OP_MUL, uint(r_len), uint(r_q), uint(r_step), 0));
                }
            }
            st.temp_top = st.local_count;
        }

        uchar r_ecnt = r_idx;
        if (separate_ecnt) {
            uint li_ec = st.local_count++;
            r_ecnt = uchar(li_ec);
            st.local_hash[li_ec] = (idx_hash != 0u && !enum_copy_idx) ? idx_hash : 0u;
            st.local_reg[li_ec] = r_ecnt;
            st.local_mut[li_ec] = 0;
            st.local_in_mem[li_ec] = 0;
            st.local_tv[li_ec] = (idx_hash != 0u && !enum_copy_idx) ? fe_uf_new(st, fe_ty_make(FE_TY_U64, 0u, 0u, 0u)) : 0xFF;
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_ecnt), 0u, 0u, 0));
        }

        uchar r_enum_idx = 0xFF;
        bool spill_enum_idx = false;
        if (enum_copy_idx) {
            uint li_ei = st.local_count++;
            r_enum_idx = uchar(li_ei);
            spill_enum_idx = fe_is_addr_taken(st, idx_hash);
            st.local_hash[li_ei] = idx_hash;
            st.local_reg[li_ei] = r_enum_idx;
            st.local_mut[li_ei] = idx_mut;
            st.local_in_mem[li_ei] = spill_enum_idx ? 1 : 0;
            st.local_tv[li_ei] = fe_uf_new(st, fe_ty_make(FE_TY_U64, 0u, 0u, 0u));
            if (spill_enum_idx) {
                fe_emit(st, encode_insn(OP_ALLOCA, uint(r_enum_idx), 0u, 0u, 8));
            }
        }

        uint li_var = st.local_count++;
        uchar r_var = uchar(li_var);
        TypeDesc var_ty = (iter_mode == 4u || iter_mode == 5u || iter_mode == 10u)
            ? fe_ty_str()
            : ((iter_mode == 9u)
                ? fe_ty_char()
                : ((iter_mode >= 6u && iter_mode <= 8u)
                    ? fe_ty_make_slice(elem_ty, iter_mode == 8u)
                    : (by_ref ? fe_ty_make_ref(elem_ty, ref_mut) : elem_ty)));
        uint esz = (iter_mode >= 6u && iter_mode <= 8u)
            ? fe_elem_stride(elem_ty, structs, enums)
            : ((iter_mode >= 4u) ? 1u : fe_elem_stride(elem_ty, structs, enums));
        bool spill_scalar = ((iter_mode < 4u || iter_mode == 9u) && !by_ref && !fe_ty_is_aggregate(elem_ty) && vhash != 0u && fe_is_addr_taken(st, vhash));
        bool copy_agg = (iter_mode < 4u && !by_ref && fe_ty_is_aggregate(elem_ty) && vhash != 0u);
        st.local_hash[li_var] = vhash;
        st.local_reg[li_var] = r_var;
        st.local_mut[li_var] = vmut;
        st.local_in_mem[li_var] = spill_scalar ? 1 : 0;
        st.local_tv[li_var] = fe_uf_new(st, var_ty);
        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
        st.temp_top = st.local_count;

        // Hoist any per-loop-var stack slot BEFORE the loop header (zero stack growth per iter!).
        if (iter_mode == 4u || iter_mode == 5u || (iter_mode >= 6u && iter_mode <= 8u) || iter_mode == 10u) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_var), 0u, 0u, 16));
        } else if (copy_agg) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_var), 0u, 0u, int(esz)));
        } else if (spill_scalar) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(r_var), 0u, 0u, 8));
        }

        uint loop_cond_pc = st.pc;
        uint exit_jmp = 0u;
        if (iter_mode == 4u) {
            exit_jmp = fe_emit_str_lines_step(st, r_ptr, r_len, r_idx, r_var);
            st.temp_top = st.local_count;
        } else if (iter_mode == 5u) {
            exit_jmp = fe_emit_str_ws_step(st, r_ptr, r_len, r_idx, r_var);
            st.temp_top = st.local_count;
        } else if (iter_mode == 9u) {
            exit_jmp = is_rev
                ? fe_emit_str_chars_rev_step(st, r_ptr, r_idx, r_var, spill_scalar)
                : fe_emit_str_chars_step(st, r_ptr, r_len, r_idx, r_var, spill_scalar);
            st.temp_top = st.local_count;
        } else if (iter_mode == 10u) {
            exit_jmp = fe_emit_str_split_step(st, r_ptr, r_len, r_idx, r_step, r_var);
            st.temp_top = st.local_count;
        } else if (is_rev) {
            exit_jmp = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_idx), 0u, 0u, 0));
            st.temp_top = st.local_count;
        } else {
            uchar r_cmp = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_idx), uint(r_len), 0));
            exit_jmp = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
            st.temp_top = st.local_count;
        }

        if (enum_copy_idx) {
            if (spill_enum_idx) {
                fe_emit(st, encode_insn(OP_STORE64, uint(r_enum_idx), uint(r_ecnt), 0u, 0));
            } else {
                fe_emit(st, encode_insn(OP_MOV, uint(r_enum_idx), uint(r_ecnt), 0u, 0));
            }
        }

        if (iter_mode >= 6u && iter_mode <= 8u && vhash != 0u) {
            uchar r_sp = fe_alloc_temp(st);
            if (esz == 1u) {
                fe_emit(st, encode_insn(OP_ADD, uint(r_sp), uint(r_ptr), uint(r_idx), 0));
            } else {
                uchar r_sz = fe_alloc_temp(st);
                uchar r_off = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(r_idx), uint(r_sz), 0));
                fe_emit(st, encode_insn(OP_ADD, uint(r_sp), uint(r_ptr), uint(r_off), 0));
            }
            fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_sp), 0u, 0));
            if (iter_mode == 6u || chunks_exact) {
                fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_step), 0u, 8));
            } else {
                uchar r_rem = fe_alloc_temp(st);
                uchar r_lt = fe_alloc_temp(st);
                uchar r_clen = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_SUB, uint(r_rem), uint(r_len), uint(r_idx), 0));
                fe_emit(st, encode_insn(OP_ULT, uint(r_lt), uint(r_rem), uint(r_step), 0));
                fe_emit(st, encode_insn(OP_SELECT, uint(r_clen), uint(r_rem), uint(r_step), int(r_lt)));
                fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_clen), 0u, 8));
            }
            st.temp_top = st.local_count;
        } else if (iter_mode < 4u && vhash != 0u) {
            uchar r_eidx = r_idx;
            if (is_rev) {
                r_eidx = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_eidx), uint(r_idx), 0u, -1));
            }
            if (by_ref) {
                if (esz == 1u) {
                    fe_emit(st, encode_insn(OP_ADD, uint(r_var), uint(r_ptr), uint(r_eidx), 0));
                } else {
                    uchar r_sz = fe_alloc_temp(st);
                    uchar r_off = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                    fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(r_eidx), uint(r_sz), 0));
                    fe_emit(st, encode_insn(OP_ADD, uint(r_var), uint(r_ptr), uint(r_off), 0));
                }
            } else if (copy_agg) {
                uchar r_sz = fe_alloc_temp(st);
                uchar r_off = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(r_eidx), uint(r_sz), 0));
                fe_emit(st, encode_insn(OP_ADD, uint(r_off), uint(r_ptr), uint(r_off), 0));
                fe_emit_memcpy_qwords(st, r_var, 0u, r_off, 0u, esz);
            } else if (elem_ty.kind == FE_TY_U8) {
                uchar r_p = fe_alloc_temp(st);
                uchar r_v = spill_scalar ? fe_alloc_temp(st) : r_var;
                fe_emit(st, encode_insn(OP_ADD, uint(r_p), uint(r_ptr), uint(r_eidx), 0));
                fe_emit(st, encode_insn(OP_LOAD8, uint(r_v), uint(r_p), 0u, 0));
                if (spill_scalar) fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_v), 0u, 0));
            } else {
                uchar r_v = spill_scalar ? fe_alloc_temp(st) : r_var;
                fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(r_v), uint(r_ptr), uint(r_eidx), 0));
                if (spill_scalar) fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_v), 0u, 0));
            }
            st.temp_top = st.local_count;
        }

        FeCtrlFrame ff;
        ff.kind = FE_CTRL_FOR;
        ff.saved_locals = saved_locals;
        ff.is_tail = 0;
        ff.target_reg = 0xFF;
        ff.target_tv = 0xFF;
        ff.expect_semi = 0;
        if (iter_mode == 4u || iter_mode == 5u || iter_mode == 9u || iter_mode == 10u) {
            ff.aux_reg = has_enumerate ? r_ecnt : 0xFF;
            ff.aux_reg2 = 0xFF;
            ff.slot_reg = 0xFF;
            ff.flags = 0;
        } else if (iter_mode == 7u || iter_mode == 8u) {
            ff.aux_reg = r_idx;
            ff.aux_reg2 = r_step;
            ff.slot_reg = has_enumerate ? r_ecnt : 0xFF;
            ff.flags = has_enumerate ? (8 | 16) : 8;
        } else if (is_rev) {
            ff.aux_reg = r_idx;
            ff.aux_reg2 = 0xFF;
            ff.slot_reg = has_enumerate ? r_ecnt : 0xFF;
            ff.flags = has_enumerate ? (32 | 16) : 32;
        } else {
            ff.aux_reg = r_idx;
            ff.aux_reg2 = r_len;
            ff.slot_reg = 0xFF;
            ff.flags = 0;
        }
        ff.loop_start_pc = loop_cond_pc;
        ff.false_jmp_pc = exit_jmp;
        ff.aux_u32 = 0u;
        ff.aux_u32_2 = 0u;
        ff.covered_mask = pending_loop_lbl;
        ctx.ctrl_stack[ctx.ctrl_top++] = ff;
        return;
    }

    bool inclusive = false;
    if (st.pos < iter_end && tokens[st.pos].kind == TOK_DOT_DOT) {
        inclusive = false;
        st.pos++;
    } else if (st.pos < iter_end && tokens[st.pos].kind == TOK_DOT_DOT_EQ) {
        inclusive = true;
        st.pos++;
    } else {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return;
    }

    if (st.local_count + 5u >= FE_MAX_LOCALS || ctx.ctrl_top >= FE_MAX_CTRL_STACK) {
        fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
        return;
    }
    uchar saved_locals = uchar(st.local_count);

    // Bind loop counter BEFORE evaluating end_expr so start_v register isn't clobbered!
    uint li_var = st.local_count++;
    uchar r_var = uchar(li_var);
    TypeDesc iter_ty = fe_ty_is_int(start_v.ty) ? start_v.ty : fe_ty_i64();
    st.local_hash[li_var] = vhash;
    st.local_reg[li_var] = r_var;
    st.local_mut[li_var] = vmut;
    st.local_in_mem[li_var] = 0;
    st.local_tv[li_var] = fe_uf_new(st, iter_ty);
    if (start_v.reg != r_var) {
        fe_emit(st, encode_insn(OP_MOV, uint(r_var), uint(start_v.reg), 0u, 0));
    }
    uchar r_start_save = 0xFF;
    if ((has_enumerate && idx_hash != 0u) || is_rev) {
        uint li_st = st.local_count++;
        r_start_save = uchar(li_st);
        st.local_hash[li_st] = 0u; st.local_reg[li_st] = r_start_save; st.local_mut[li_st] = 0; st.local_in_mem[li_st] = 0; st.local_tv[li_st] = 0xFF;
        fe_emit(st, encode_insn(OP_MOV, uint(r_start_save), uint(r_var), 0u, 0));
    }
    st.temp_top = st.local_count;

    st.end_tok = iter_end;
    FeVal end_v = fe_parse_expr(st, true);
    st.end_tok = saved_for_end;
    if (st.error_code != ERR_NONE) return;
    st.pos = iter_lbrace;
    if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return;
    }
    st.pos++; // consume `{`

    uint li_end = st.local_count++;
    uchar r_end = uchar(li_end);
    st.local_hash[li_end] = 0u;
    st.local_reg[li_end] = r_end;
    st.local_mut[li_end] = 0;
    st.local_in_mem[li_end] = 0;
    st.local_tv[li_end] = 0xFF;
    if (end_v.reg != r_end) {
        fe_emit(st, encode_insn(OP_MOV, uint(r_end), uint(end_v.reg), 0u, 0));
    }
    uchar r_enum_rng = 0xFF;
    if (has_enumerate && idx_hash != 0u) {
        uint li_er = st.local_count++;
        r_enum_rng = uchar(li_er);
        st.local_hash[li_er] = idx_hash;
        st.local_reg[li_er] = r_enum_rng;
        st.local_mut[li_er] = idx_mut;
        st.local_in_mem[li_er] = 0;
        st.local_tv[li_er] = fe_uf_new(st, fe_ty_make(FE_TY_U64, 0u, 0u, 0u));
    }
    if (st.local_count > st.max_regs) st.max_regs = st.local_count;
    st.temp_top = st.local_count;

    bool is_u_range = (fe_ty_is_unsigned(iter_ty) && !fe_ty_is_untyped_int(iter_ty)) ||
                      (fe_ty_is_unsigned(end_v.ty) && !fe_ty_is_untyped_int(end_v.ty));
    uint cmp_op = inclusive ? (is_u_range ? OP_ULE : OP_LE) : (is_u_range ? OP_ULT : OP_LT);
    uint loop_cond_pc = st.pc;
    uint exit_jmp = 0u;
    if (is_rev) {
        // Overflow-proof countdown `r_end` (= remaining iterations), `r_var = r_start_save + (r_end - 1)`
        uchar r_has = fe_alloc_temp(st);
        uchar r_cnt = fe_alloc_temp(st);
        uchar r_z = fe_alloc_temp(st);
        fe_emit(st, encode_insn(cmp_op, uint(r_has), uint(r_start_save), uint(r_end), 0));
        fe_emit(st, encode_insn(OP_SUB, uint(r_cnt), uint(r_end), uint(r_start_save), 0));
        if (inclusive) {
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_cnt), uint(r_cnt), 0u, 1));
        }
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_z), 0u, 0u, 0));
        fe_emit(st, encode_insn(OP_SELECT, uint(r_end), uint(r_cnt), uint(r_z), int(r_has)));
        if (has_enumerate && idx_hash != 0u) {
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_enum_rng), 0u, 0u, 0));
        }
        st.temp_top = st.local_count;
        loop_cond_pc = st.pc;
        exit_jmp = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_end), 0u, 0u, 0));
        uchar r_d = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_d), uint(r_end), 0u, -1));
        fe_emit(st, encode_insn(OP_ADD, uint(r_var), uint(r_start_save), uint(r_d), 0));
        st.temp_top = st.local_count;
    } else {
        uchar r_cmp = fe_alloc_temp(st);
        fe_emit(st, encode_insn(cmp_op, uint(r_cmp), uint(r_var), uint(r_end), 0));
        exit_jmp = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        if (has_enumerate && idx_hash != 0u) {
            fe_emit(st, encode_insn(OP_SUB, uint(r_enum_rng), uint(r_var), uint(r_start_save), 0));
        }
        st.temp_top = st.local_count;
    }

    FeCtrlFrame ff;
    ff.kind = FE_CTRL_FOR;
    ff.saved_locals = saved_locals;
    ff.is_tail = 0;
    ff.target_reg = 0xFF;
    ff.target_tv = 0xFF;
    ff.expect_semi = 0;
    if (is_rev) {
        ff.aux_reg = r_end;
        ff.aux_reg2 = 0xFF;
        ff.slot_reg = (has_enumerate && idx_hash != 0u) ? r_enum_rng : 0xFF;
        ff.flags = (has_enumerate && idx_hash != 0u) ? (32 | 16) : 32;
    } else {
        ff.aux_reg = r_var;
        ff.aux_reg2 = r_end;
        ff.slot_reg = 0xFF;
        ff.flags = 0;
    }
    ff.loop_start_pc = loop_cond_pc;
    ff.false_jmp_pc = exit_jmp;
    ff.aux_u32 = 0u;
    ff.aux_u32_2 = 0u;
    ff.covered_mask = pending_loop_lbl;
    ctx.ctrl_stack[ctx.ctrl_top++] = ff;
    return;
}
