// `let` statement compiler (tuple/struct/simple destructuring, closures, and control-flow initializers).

__attribute__((noinline))
static void fe_stmt_let(thread FeState& st, thread FeCtrlCtx& ctx) {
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

    uint let_tok = st.pos;
    st.pos++;

    // Tuple destructuring: `let (x, y) = expr;` / `let (mut x, mut y, _) [: Type] = expr;`
    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LPAREN) {
        st.pos++; // consume `(`
        uint  b_hash[FE_MAX_TUPLE_ELEMS];
        uchar b_mut[FE_MAX_TUPLE_ELEMS];
        uchar b_disc[FE_MAX_TUPLE_ELEMS];
        uint  b_count = 0u;
        while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
            if (b_count >= FE_MAX_TUPLE_ELEMS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            uchar bm = 0;
            if (tokens[st.pos].kind == TOK_KW_MUT) { bm = 1; st.pos++; }
            if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                b_hash[b_count] = 0u;
                b_mut[b_count] = 0;
                b_disc[b_count] = 1;
                b_count++;
                st.pos++;
            } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                b_hash[b_count] = tokens[st.pos].data;
                b_mut[b_count] = bm;
                b_disc[b_count] = 0;
                b_count++;
                st.pos++;
            } else {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
        }
        if (st.error_code != ERR_NONE) return;
        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        st.pos++; // consume `)`

        TypeDesc annot_ty = fe_ty_unknown();
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
            st.pos++;
            uint terr = ERR_NONE;
            annot_ty = fe_parse_type(
                tokens, st.pos, st.end_tok,
                struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                st.self_ty, terr
            );
            if (terr != ERR_NONE) { fe_set_err(st, terr, st.pos); return; }
        }
        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_EQ) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        st.pos++; // consume `=`

        FeVal rhs = fe_parse_expr(st, false);
        if (st.error_code != ERR_NONE) return;
        TypeDesc final_ty = rhs.ty;
        if (annot_ty.kind != FE_TY_UNKNOWN) {
            if (!fe_check_assignable(annot_ty, rhs.ty, final_ty)) {
                fe_set_err(st, ERR_TYPE_MISMATCH, let_tok);
                return;
            }
            final_ty = annot_ty;
        }
        if (final_ty.kind != FE_TY_TUPLE || final_ty.len != b_count) {
            fe_set_err(st, (final_ty.kind == FE_TY_TUPLE) ? ERR_ARITY_MISMATCH : ERR_TYPE_MISMATCH, let_tok);
            return;
        }

        // Keep tuple pointer safely above all newly bound locals!
        uint safe_tup_slot = max(st.temp_top, st.local_count + b_count);
        if (safe_tup_slot >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, let_tok); return; }
        uchar r_tup = uchar(safe_tup_slot);
        if (rhs.reg != r_tup) {
            fe_emit(st, encode_insn(OP_MOV, uint(r_tup), uint(rhs.reg), 0u, 0));
        }
        st.temp_top = safe_tup_slot + 1u;
        if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

        for (uint bi = 0u; bi < b_count && st.error_code == ERR_NONE; bi++) {
            if (b_disc[bi] != 0) continue;
            if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, let_tok); break; }
            uint li = st.local_count++;
            uchar lreg = uchar(li);
            TypeDesc ety = fe_tuple_elem_ty(final_ty, bi);
            uint eoff = fe_tuple_elem_offset(final_ty, bi, structs, enums);
            st.local_hash[li] = b_hash[bi];
            st.local_reg[li] = lreg;
            st.local_mut[li] = b_mut[bi];
            st.local_in_mem[li] = 0;
            st.local_tv[li] = fe_uf_new(st, ety);
            if (st.local_count > st.max_regs) st.max_regs = st.local_count;

            if (fe_ty_is_aggregate(ety)) {
                uint esz = fe_type_byte_size(ety, structs, enums);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(esz)));
                fe_emit_memcpy_qwords(st, lreg, 0u, r_tup, eoff, esz);
            } else if (fe_is_addr_taken(st, b_hash[bi])) {
                uchar tmp = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(r_tup), 0u, int(eoff)));
                fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(tmp), 0u, 0));
                st.local_in_mem[li] = 1;
                st.temp_top = safe_tup_slot + 1u;
            } else {
                fe_emit(st, encode_insn(OP_LOAD64, uint(lreg), uint(r_tup), 0u, int(eoff)));
            }
        }
        st.temp_top = st.local_count;
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
        return;
    }

    // Struct & tuple-struct destructuring: `let Point { x, y: mut py, .. } = expr;` / `let Color(r, g, b) = expr;`
    if (st.pos + 1u < st.end_tok &&
        (tokens[st.pos].kind == TOK_IDENT || tokens[st.pos].kind == TOK_KW_SELF_TY) &&
        (tokens[st.pos + 1u].kind == TOK_LBRACE || tokens[st.pos + 1u].kind == TOK_LPAREN)) {
        uint pat_tok = st.pos;
        uint psid = (tokens[st.pos].kind == TOK_KW_SELF_TY)
            ? ((st.self_ty.kind == FE_TY_STRUCT) ? st.self_ty.id : 0xFFFFFFFFu)
            : fe_sym_lookup(struct_sym_hashes, struct_sym_ids, params.struct_sym_mask, tokens[st.pos].data);
        if (psid == 0xFFFFFFFFu) { fe_set_err(st, ERR_UNKNOWN_TYPE, pat_tok); return; }
        StructDef sdef = structs[psid];
        uint delim = tokens[st.pos + 1u].kind;
        st.pos += 2u; // consume `Name` + `{` or `(`

        uint  b_hash[16];
        uchar b_mut[16];
        uint  b_off[16];
        TypeDesc b_ty[16];
        uint  b_count = 0u;

        if (delim == TOK_LBRACE) {
            while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RBRACE && st.error_code == ERR_NONE) {
                if (tokens[st.pos].kind == TOK_DOT_DOT) {
                    st.pos++;
                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                    break;
                }
                uchar sh_mut = 0;
                if (tokens[st.pos].kind == TOK_KW_MUT) { sh_mut = 1; st.pos++; }
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_IDENT) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                uint fhash = tokens[st.pos].data;
                uint fidx = 0xFFFFFFFFu;
                for (uint fi = 0u; fi < sdef.field_count; fi++) {
                    if (fields[sdef.field_start + fi].name_hash == fhash) {
                        fidx = sdef.field_start + fi;
                        break;
                    }
                }
                if (fidx == 0xFFFFFFFFu) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                FieldDef fdef = fields[fidx];
                st.pos++;
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
                    st.pos++; // consume `:`
                    uchar bm = 0;
                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) { bm = 1; st.pos++; }
                    if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                        st.pos++;
                    } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                        if (b_count >= 16u) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        b_hash[b_count] = tokens[st.pos].data;
                        b_mut[b_count] = bm;
                        b_off[b_count] = fdef.byte_offset;
                        b_ty[b_count] = fdef.ty;
                        b_count++;
                        st.pos++;
                    } else {
                        fe_set_err(st, ERR_SYNTAX, st.pos);
                        break;
                    }
                } else {
                    if (b_count >= 16u) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    b_hash[b_count] = fhash;
                    b_mut[b_count] = sh_mut;
                    b_off[b_count] = fdef.byte_offset;
                    b_ty[b_count] = fdef.ty;
                    b_count++;
                }
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
            }
            if (st.error_code != ERR_NONE) return;
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RBRACE) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
            st.pos++; // consume `}`
        } else {
            uint fpos = 0u;
            bool saw_rest = false;
            while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                if (tokens[st.pos].kind == TOK_DOT_DOT) {
                    saw_rest = true;
                    st.pos++;
                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                    break;
                }
                if (fpos >= sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                FieldDef fdef = fields[sdef.field_start + fpos];
                uchar bm = 0;
                if (tokens[st.pos].kind == TOK_KW_MUT) { bm = 1; st.pos++; }
                if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                    st.pos++;
                } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                    if (b_count >= 16u) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    b_hash[b_count] = tokens[st.pos].data;
                    b_mut[b_count] = bm;
                    b_off[b_count] = fdef.byte_offset;
                    b_ty[b_count] = fdef.ty;
                    b_count++;
                    st.pos++;
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                fpos++;
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
            }
            if (st.error_code != ERR_NONE) return;
            if (!saw_rest && fpos != sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, pat_tok); return; }
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
            st.pos++; // consume `)`
        }

        TypeDesc annot_ty = fe_ty_unknown();
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
            st.pos++;
            uint terr = ERR_NONE;
            annot_ty = fe_parse_type(
                tokens, st.pos, st.end_tok,
                struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                st.self_ty, terr
            );
            if (terr != ERR_NONE) { fe_set_err(st, terr, st.pos); return; }
        }
        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_EQ) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        st.pos++; // consume `=`

        FeVal rhs = fe_parse_expr(st, false);
        if (st.error_code != ERR_NONE) return;
        TypeDesc final_ty = rhs.ty;
        if (final_ty.kind == FE_TY_REF) final_ty = fe_ty_deref(final_ty);
        if (annot_ty.kind != FE_TY_UNKNOWN) {
            TypeDesc at = (annot_ty.kind == FE_TY_REF) ? fe_ty_deref(annot_ty) : annot_ty;
            if (at.kind != FE_TY_STRUCT || at.id != psid) { fe_set_err(st, ERR_TYPE_MISMATCH, let_tok); return; }
        }
        if (final_ty.kind != FE_TY_STRUCT || final_ty.id != psid) {
            fe_set_err(st, ERR_TYPE_MISMATCH, let_tok);
            return;
        }

        uint safe_src_slot = max(st.temp_top, st.local_count + b_count);
        if (safe_src_slot >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, let_tok); return; }
        uchar r_src = uchar(safe_src_slot);
        if (rhs.reg != r_src) {
            fe_emit(st, encode_insn(OP_MOV, uint(r_src), uint(rhs.reg), 0u, 0));
        }
        st.temp_top = safe_src_slot + 1u;
        if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

        for (uint bi = 0u; bi < b_count && st.error_code == ERR_NONE; bi++) {
            if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, let_tok); break; }
            uint li = st.local_count++;
            uchar lreg = uchar(li);
            TypeDesc fty = b_ty[bi];
            st.local_hash[li] = b_hash[bi];
            st.local_reg[li] = lreg;
            st.local_mut[li] = b_mut[bi];
            st.local_in_mem[li] = 0;
            st.local_tv[li] = fe_uf_new(st, fty);
            if (st.local_count > st.max_regs) st.max_regs = st.local_count;

            if (fe_ty_is_aggregate(fty)) {
                uint fsz = fe_type_byte_size(fty, structs, enums);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(fsz)));
                fe_emit_memcpy_qwords(st, lreg, 0u, r_src, b_off[bi], fsz);
            } else if (fe_is_addr_taken(st, b_hash[bi])) {
                uchar tmp = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(r_src), 0u, int(b_off[bi])));
                fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(tmp), 0u, 0));
                st.local_in_mem[li] = 1;
                st.temp_top = safe_src_slot + 1u;
            } else {
                fe_emit(st, encode_insn(OP_LOAD64, uint(lreg), uint(r_src), 0u, int(b_off[bi])));
            }
        }
        st.temp_top = st.local_count;
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
        return;
    }

    uchar is_mut = 0;
    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) {
        is_mut = 1;
        st.pos++;
    }
    bool is_discard = false;
    uint var_hash = 0u;
    if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
        is_discard = true;
        st.pos++;
    } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
        var_hash = tokens[st.pos].data;
        st.pos++;
    } else {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return;
    }

    TypeDesc annot_ty = fe_ty_unknown();
    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
        st.pos++;
        uint terr = ERR_NONE;
        annot_ty = fe_parse_type(
            tokens, st.pos, st.end_tok,
            struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
            enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
            consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
            st.self_ty, terr
        );
        if (terr != ERR_NONE) { fe_set_err(st, terr, st.pos); return; }
    }

    if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_EQ) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return;
    }
    st.pos++; // consume `=`

    // Closure definition: `let f = |x: i64| expr;` / `let f = |a: i64, b: i64| { ... };` / `let f = || expr;`
    if (st.pos < st.end_tok && (tokens[st.pos].kind == TOK_PIPE || tokens[st.pos].kind == TOK_PIPE_PIPE)) {
        if (st.closure_count >= FE_MAX_CLOSURES) {
            fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
            return;
        }
        FeClosureDef cl;
        cl.name_hash = is_discard ? 0u : var_hash;
        cl.param_count = 0u;
        for (uint pi = 0u; pi < FE_MAX_CLOSURE_PARAMS; pi++) {
            cl.param_hashes[pi] = 0u;
            cl.param_mut[pi] = 0;
            cl.param_tys[pi] = fe_ty_unknown();
        }
        cl.ret_ty = fe_ty_unknown();

        if (tokens[st.pos].kind == TOK_PIPE_PIPE) {
            st.pos++; // consume `||`
        } else {
            st.pos++; // consume `|`
            while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_PIPE && st.error_code == ERR_NONE) {
                if (cl.param_count >= FE_MAX_CLOSURE_PARAMS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                uchar pmut = 0;
                if (tokens[st.pos].kind == TOK_KW_MUT) { pmut = 1; st.pos++; }
                uint phash = 0u;
                if (st.pos < st.end_tok && fe_is_underscore(tokens[st.pos])) {
                    phash = 0u;
                    st.pos++;
                } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_IDENT) {
                    phash = tokens[st.pos].data;
                    st.pos++;
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                TypeDesc pty = fe_ty_unknown();
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
                    st.pos++;
                    uint perr = ERR_NONE;
                    pty = fe_parse_type(
                        tokens, st.pos, st.end_tok,
                        struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                        enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                        consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                        st.self_ty, perr
                    );
                    if (perr != ERR_NONE) { fe_set_err(st, perr, st.pos); break; }
                }
                uint ci = cl.param_count++;
                cl.param_hashes[ci] = phash;
                cl.param_mut[ci] = pmut;
                cl.param_tys[ci] = pty;
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
            }
            if (st.error_code != ERR_NONE) return;
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_PIPE) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                return;
            }
            st.pos++; // consume `|`
        }

        // Optional explicit closure return type `-> Type`
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_ARROW) {
            st.pos++;
            uint rerr = ERR_NONE;
            cl.ret_ty = fe_parse_type(
                tokens, st.pos, st.end_tok,
                struct_sym_hashes, struct_sym_ids, params.struct_sym_mask,
                enum_sym_hashes, enum_sym_ids, params.enum_sym_mask,
                consts, const_sym_hashes, const_sym_ids, params.const_sym_mask,
                st.self_ty, rerr
            );
            if (rerr != ERR_NONE) { fe_set_err(st, rerr, st.pos); return; }
        }

        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LBRACE) {
            uint lb = st.pos;
            uint q = lb + 1u;
            uint bdepth = 1u;
            bool has_stmt = false;
            while (q < st.end_tok && bdepth > 0u) {
                uint qk = tokens[q].kind;
                if (qk == TOK_LBRACE) { bdepth++; has_stmt = true; }
                else if (qk == TOK_RBRACE) { bdepth--; if (bdepth == 0u) break; }
                else if (bdepth == 1u &&
                         (qk == TOK_SEMI || qk == TOK_KW_LET || qk == TOK_KW_IF || qk == TOK_KW_WHILE ||
                          qk == TOK_KW_LOOP || qk == TOK_KW_FOR || qk == TOK_KW_MATCH || qk == TOK_KW_RETURN ||
                          (qk >= TOK_EQ && qk <= TOK_SHR_EQ))) {
                    has_stmt = true;
                }
                q++;
            }
            if (bdepth != 0u || q >= st.end_tok) {
                fe_set_err(st, ERR_SYNTAX, lb);
                return;
            }
            if (!has_stmt && (q > lb + 1u)) {
                // Single-expression block `|x| { x * 2 }`: treat as inline expression closure!
                cl.is_block = 0u;
                cl.body_start = lb + 1u;
                cl.body_end = q;
            } else {
                cl.is_block = 1u;
                cl.body_start = lb + 1u;
                cl.body_end = q + 1u; // include closing `}`
            }
            st.pos = q + 1u;
        } else {
            // Single-expression closure body `|x| expr`
            cl.is_block = 0u;
            cl.body_start = st.pos;
            uint q = st.pos;
            uint pdepth = 0u;
            while (q < st.end_tok) {
                uint qk = tokens[q].kind;
                if (qk == TOK_LPAREN || qk == TOK_LBRACKET || qk == TOK_LBRACE) pdepth++;
                else if (qk == TOK_RPAREN || qk == TOK_RBRACKET || qk == TOK_RBRACE) {
                    if (pdepth == 0u) break;
                    pdepth--;
                } else if (pdepth == 0u && qk == TOK_SEMI) {
                    break;
                }
                q++;
            }
            cl.body_end = q;
            st.pos = q;
        }
        if (!is_discard) {
            st.closures[st.closure_count++] = cl;
        }
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
        return;
    }

    // `let x = if [let] ... { ... } else { ... };`
    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_IF) {
        if (st.local_count >= FE_MAX_LOCALS || ctx.ctrl_top >= FE_MAX_CTRL_STACK) {
            fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
            return;
        }
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        uchar ltv = fe_uf_new(st, annot_ty);
        st.local_hash[li] = is_discard ? 0u : var_hash;
        st.local_reg[li] = lreg;
        st.local_mut[li] = is_mut;
        st.local_in_mem[li] = 0;
        st.local_tv[li] = ltv;

        uchar target_r = lreg;
        uchar slot_r = 0xFF;
        uchar cflags = 0;
        if (!is_discard && fe_is_addr_taken(st, var_hash) && !fe_ty_is_aggregate(annot_ty)) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            st.local_in_mem[li] = 1;
            if (st.local_count < FE_MAX_LOCALS) {
                uint ti = st.local_count++;
                st.local_hash[ti] = 0u;
                st.local_reg[ti] = uchar(ti);
                st.local_mut[ti] = 0;
                st.local_in_mem[ti] = 0;
                st.local_tv[ti] = 0xFF;
                target_r = uchar(ti);
                slot_r = lreg;
                cflags = 2;
            }
        }
        uchar pre_if_locals = uchar(st.local_count);
        st.temp_top = st.local_count;
        if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

        uint if_tok = st.pos;
        st.pos++; // consume `if`
        uint false_jmp = fe_parse_cond_or_let(st, if_tok);
        if (st.error_code != ERR_NONE) return;

        FeCtrlFrame cf;
        cf.kind = FE_CTRL_IF;
        cf.saved_locals = pre_if_locals;
        cf.is_tail = 0;
        cf.target_reg = target_r;
        cf.target_tv = ltv;
        cf.expect_semi = 1;
        cf.aux_reg = 0;
        cf.aux_reg2 = 0xFF;
        cf.slot_reg = slot_r;
        cf.flags = cflags;
        cf.loop_start_pc = 0u;
        cf.false_jmp_pc = false_jmp;
        cf.aux_u32 = 0u;
        cf.aux_u32_2 = 0u;
        cf.covered_mask = 0u;
        ctx.ctrl_stack[ctx.ctrl_top++] = cf;
        return;
    }

    // `let x = match scrut { ... };`
    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MATCH) {
        if (st.local_count + 3u >= FE_MAX_LOCALS || ctx.ctrl_top >= FE_MAX_CTRL_STACK) {
            fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
            return;
        }
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        uchar ltv = fe_uf_new(st, annot_ty);
        st.local_hash[li] = is_discard ? 0u : var_hash;
        st.local_reg[li] = lreg;
        st.local_mut[li] = is_mut;
        st.local_in_mem[li] = 0;
        st.local_tv[li] = ltv;

        uchar target_r = lreg;
        uchar slot_r = 0xFF;
        uchar cflags = 0;
        if (!is_discard && fe_is_addr_taken(st, var_hash) && !fe_ty_is_aggregate(annot_ty)) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            st.local_in_mem[li] = 1;
            uint ti = st.local_count++;
            st.local_hash[ti] = 0u;
            st.local_reg[ti] = uchar(ti);
            st.local_mut[ti] = 0;
            st.local_in_mem[ti] = 0;
            st.local_tv[ti] = 0xFF;
            target_r = uchar(ti);
            slot_r = lreg;
            cflags = 2;
        }
        uchar saved_after_let = uchar(st.local_count);
        st.temp_top = st.local_count;
        if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

        st.pos++; // consume `match`
        FeVal scrut = fe_parse_expr(st, true);
        if (st.error_code != ERR_NONE) return;
        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        st.pos++; // consume `{`

        // Auto-deref reference scrutinee (`match self` inside `impl Enum`!)
        TypeDesc scrut_ty = scrut.ty;
        uchar scrut_val_reg = scrut.reg;
        if (scrut_ty.kind == FE_TY_REF) {
            TypeDesc inner = fe_ty_deref(scrut_ty);
            if (!fe_ty_is_aggregate(inner)) {
                uchar tmp = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(scrut_val_reg), 0u, 0));
                scrut_val_reg = tmp;
            }
            scrut_ty = inner;
        }

        // Store scrutinee (+ tag if enum) in hidden local slots
        uint si = st.local_count++;
        uchar r_scrut = uchar(si);
        st.local_hash[si] = 0u;
        st.local_reg[si] = r_scrut;
        st.local_mut[si] = 0;
        st.local_in_mem[si] = 0;
        st.local_tv[si] = fe_uf_new(st, scrut_ty);
        if (scrut_val_reg != r_scrut) {
            fe_emit(st, encode_insn(OP_MOV, uint(r_scrut), uint(scrut_val_reg), 0u, 0));
        }

        uchar r_tag = r_scrut;
        if (scrut_ty.kind == FE_TY_ENUM) {
            uint ti = st.local_count++;
            r_tag = uchar(ti);
            st.local_hash[ti] = 0u;
            st.local_reg[ti] = r_tag;
            st.local_mut[ti] = 0;
            st.local_in_mem[ti] = 0;
            st.local_tv[ti] = 0xFF;
            fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(r_scrut), 0u, 0));
        }
        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
        st.temp_top = st.local_count;

        FeCtrlFrame mf;
        mf.kind = FE_CTRL_MATCH;
        mf.saved_locals = saved_after_let;
        mf.is_tail = 0;
        mf.target_reg = target_r;
        mf.target_tv = ltv;
        mf.expect_semi = 1;
        mf.aux_reg = r_scrut;
        mf.aux_reg2 = r_tag;
        mf.slot_reg = slot_r;
        mf.flags = cflags;
        mf.loop_start_pc = 0u;
        mf.false_jmp_pc = 0xFFFFFFFFu;
        mf.aux_u32 = scrut_ty.kind;
        mf.aux_u32_2 = scrut_ty.id;
        mf.covered_mask = 0u;
        ctx.ctrl_stack[ctx.ctrl_top++] = mf;
        return;
    }

    // `let x = block_closure(args...);`
    if (st.pos + 1u < st.end_tok && tokens[st.pos].kind == TOK_IDENT &&
        tokens[st.pos + 1u].kind == TOK_LPAREN &&
        fe_find_closure(st, tokens[st.pos].data) >= 0 &&
        st.closures[fe_find_closure(st, tokens[st.pos].data)].is_block != 0u) {
        if (st.local_count + 2u >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        uint saved_lc = st.local_count;
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        uchar ltv = fe_uf_new(st, annot_ty);
        st.local_hash[li] = is_discard ? 0u : var_hash;
        st.local_reg[li] = lreg;
        st.local_mut[li] = is_mut;
        st.local_in_mem[li] = 0;
        st.local_tv[li] = ltv;
        uchar target_r = lreg;
        uchar slot_r = 0xFF;
        uchar cflags = 0;
        if (!is_discard && fe_is_addr_taken(st, var_hash) && !fe_ty_is_aggregate(annot_ty)) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            st.local_in_mem[li] = 1;
            uint ti = st.local_count++;
            st.local_hash[ti] = 0u; st.local_reg[ti] = uchar(ti);
            st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
            target_r = uchar(ti); slot_r = lreg; cflags = 2;
        }
        if (fe_try_enter_block_closure(st, ctx.ctrl_stack, ctx.ctrl_top, target_r, ltv, 0, 1, slot_r, cflags)) {
            return;
        }
        st.local_count = saved_lc;
    }

    // `let [mut] x [: T] = { ...; tail_expr };` (block expression, e.g. `vec![...]`, `dbg!(...)`)
    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LBRACE) {
        if (st.local_count + 2u >= FE_MAX_LOCALS || ctx.ctrl_top >= FE_MAX_CTRL_STACK) {
            fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
            return;
        }
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        uchar ltv = fe_uf_new(st, annot_ty);
        st.local_hash[li] = is_discard ? 0u : var_hash;
        st.local_reg[li] = lreg;
        st.local_mut[li] = is_mut;
        st.local_in_mem[li] = 0;
        st.local_tv[li] = ltv;
        uchar target_r = lreg;
        uchar slot_r = 0xFF;
        uchar cflags = 0;
        if (!is_discard && fe_is_addr_taken(st, var_hash) && !fe_ty_is_aggregate(annot_ty)) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            st.local_in_mem[li] = 1;
            uint ti = st.local_count++;
            st.local_hash[ti] = 0u; st.local_reg[ti] = uchar(ti);
            st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
            target_r = uchar(ti); slot_r = lreg; cflags = 2;
        }
        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
        st.temp_top = st.local_count;
        st.pos++; // consume `{`
        FeCtrlFrame bf;
        bf.kind = FE_CTRL_BLOCK;
        bf.saved_locals = uchar(st.local_count);
        bf.is_tail = 0;
        bf.target_reg = target_r;
        bf.target_tv = ltv;
        bf.expect_semi = 1;
        bf.aux_reg = 0; bf.aux_reg2 = 0xFF; bf.slot_reg = slot_r; bf.flags = cflags;
        bf.loop_start_pc = 0u; bf.false_jmp_pc = 0u;
        bf.aux_u32 = 0u; bf.aux_u32_2 = 0u; bf.covered_mask = 0u;
        ctx.ctrl_stack[ctx.ctrl_top++] = bf;
        return;
    }

    // `let [mut] x [: T] = ['lbl:] loop { ... break val; };`
    bool is_labeled_let_loop = (st.pos + 3u < st.end_tok &&
        tokens[st.pos].kind == TOK_APOSTROPHE &&
        tokens[st.pos + 1u].kind == TOK_IDENT &&
        tokens[st.pos + 2u].kind == TOK_COLON &&
        tokens[st.pos + 3u].kind == TOK_KW_LOOP);
    if (is_labeled_let_loop || (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_LOOP)) {
        uint let_loop_lbl = 0u;
        if (is_labeled_let_loop) {
            let_loop_lbl = tokens[st.pos + 1u].data;
            st.pos += 3u;
        }
        if (st.local_count + 2u >= FE_MAX_LOCALS || ctx.ctrl_top >= FE_MAX_CTRL_STACK) {
            fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
            return;
        }
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        uchar ltv = fe_uf_new(st, annot_ty);
        st.local_hash[li] = is_discard ? 0u : var_hash;
        st.local_reg[li] = lreg;
        st.local_mut[li] = is_mut;
        st.local_in_mem[li] = 0;
        st.local_tv[li] = ltv;
        uchar target_r = lreg;
        uchar slot_r = 0xFF;
        uchar cflags = 0;
        if (!is_discard && fe_is_addr_taken(st, var_hash) && !fe_ty_is_aggregate(annot_ty)) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            st.local_in_mem[li] = 1;
            uint ti = st.local_count++;
            st.local_hash[ti] = 0u; st.local_reg[ti] = uchar(ti);
            st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
            target_r = uchar(ti); slot_r = lreg; cflags = 2;
        }
        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
        st.temp_top = st.local_count;
        st.pos++; // consume `loop`
        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        st.pos++; // consume `{`
        FeCtrlFrame lf;
        lf.kind = FE_CTRL_LOOP;
        lf.saved_locals = uchar(st.local_count);
        lf.is_tail = 0;
        lf.target_reg = target_r;
        lf.target_tv = ltv;
        lf.expect_semi = 1;
        lf.aux_reg = 0; lf.aux_reg2 = 0xFF; lf.slot_reg = slot_r; lf.flags = cflags;
        lf.loop_start_pc = st.pc; lf.false_jmp_pc = 0u;
        lf.aux_u32 = 0u; lf.aux_u32_2 = 0u; lf.covered_mask = let_loop_lbl;
        ctx.ctrl_stack[ctx.ctrl_top++] = lf;
        return;
    }

    // Standard `let [mut] x [: T] = expr;`
    st.hint_ty = annot_ty;
    FeVal rhs = fe_parse_expr(st, false);
    st.hint_ty = fe_ty_unknown();
    if (st.error_code != ERR_NONE) return;

    TypeDesc final_ty = rhs.ty;
    if (annot_ty.kind != FE_TY_UNKNOWN) {
        if (!fe_check_assignable(annot_ty, rhs.ty, final_ty)) {
            if (fe_is_mut_mismatch(annot_ty, rhs.ty)) {
                fe_set_err(st, ERR_IMMUTABLE_ASSIGN, let_tok);
            } else {
                fe_set_err(st, ERR_TYPE_MISMATCH, let_tok);
            }
            return;
        }
        rhs = fe_coerce_to_slice(st, annot_ty, rhs, st.temp_top);
        final_ty = annot_ty;
    }

    if (!is_discard) {
        if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        uchar ltv = fe_uf_new(st, final_ty);
        if (rhs.tv != 0xFF && annot_ty.kind == FE_TY_UNKNOWN) {
            fe_uf_union(st, ltv, rhs.tv, let_tok);
        }
        st.local_hash[li] = var_hash;
        st.local_reg[li] = lreg;
        st.local_mut[li] = is_mut;
        st.local_in_mem[li] = 0;
        st.local_tv[li] = ltv;
        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
        if (st.temp_top < st.local_count) st.temp_top = st.local_count;

        if (fe_ty_is_aggregate(final_ty)) {
            if (rhs.is_fresh == 0) {
                uint sz = fe_type_byte_size(final_ty, structs, enums);
                uchar src_r = rhs.reg;
                if (src_r == lreg) {
                    src_r = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_MOV, uint(src_r), uint(lreg), 0u, 0));
                }
                fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(sz)));
                fe_emit_memcpy_qwords(st, lreg, 0u, src_r, 0u, sz);
            } else if (rhs.reg != lreg) {
                fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs.reg), 0u, 0));
            }
        } else if (fe_is_addr_taken(st, var_hash)) {
            // Spill scalar local to stack slot so `&x` / `&mut x` returns a real pointer!
            uchar val_copy = rhs.reg;
            if (val_copy == lreg) {
                val_copy = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_MOV, uint(val_copy), uint(lreg), 0u, 0));
            }
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(val_copy), 0u, 0));
            st.local_in_mem[li] = 1;
        } else {
            if (rhs.reg != lreg) {
                fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs.reg), 0u, 0));
            }
        }
    }

    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
    return;
}
