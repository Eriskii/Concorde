// `match` arm pattern compiler & exhaustiveness checker (uses shared `fe_bind_variant_payload_pat`).

__attribute__((noinline))
static void fe_stmt_match_arm(thread FeState& st, thread FeCtrlCtx& ctx) {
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

    uint top_ctrl_idx = ctx.ctrl_top - 1u;
    Token mtok = tokens[st.pos];
    if (mtok.kind == TOK_RBRACE) {
        st.pos++; // consume `}`
        FeCtrlFrame mf = ctx.ctrl_stack[top_ctrl_idx];
        bool has_wild = (mf.flags & 1) != 0;

        // Exhaustiveness check
        if (!has_wild) {
            if (mf.aux_u32 == FE_TY_ENUM) {
                uint vc = enums[mf.aux_u32_2].variant_count;
                uint full_mask = (vc >= 32u) ? 0xFFFFFFFFu : ((1u << vc) - 1u);
                if ((mf.covered_mask & full_mask) != full_mask) {
                    fe_set_err(st, ERR_NON_EXHAUSTIVE, st.pos - 1u);
                    return;
                }
            } else if (mf.aux_u32 == FE_TY_BOOL) {
                if ((mf.covered_mask & 3u) != 3u) {
                    fe_set_err(st, ERR_NON_EXHAUSTIVE, st.pos - 1u);
                    return;
                }
            } else {
                fe_set_err(st, ERR_NON_EXHAUSTIVE, st.pos - 1u);
                return;
            }
        }

        // Safety trap for unreachable fallthrough before arm-end merge
        fe_emit(st, encode_insn(OP_TRAP, 0u, 0u, 0u, TRAP_UNREACHABLE));

        // Patch all arm-end jumps targeting `top_ctrl_idx`
        uint wi = 0u;
        for (uint ei = 0u; ei < ctx.if_end_top; ei++) {
            if (ctx.if_end_patches[ei].ctrl_idx == top_ctrl_idx) {
                fe_patch_jmp(st, ctx.if_end_patches[ei].jmp_pc, st.pc);
            } else {
                ctx.if_end_patches[wi++] = ctx.if_end_patches[ei];
            }
        }
        ctx.if_end_top = wi;

        // If `let x = match ...` and `x` is address-taken scalar, store result to its stack slot
        if ((mf.flags & 2) != 0 && mf.target_reg != 0xFF && mf.slot_reg != 0xFF) {
            fe_emit(st, encode_insn(OP_STORE64, uint(mf.slot_reg), uint(mf.target_reg), 0u, 0));
        }

        st.local_count = uint(mf.saved_locals);
        st.temp_top = st.local_count;
        fe_reclaim_uf(st, ctx.ctrl_stack, ctx.ctrl_top);
        ctx.ctrl_top--;
        if (mf.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
            st.pos++;
        }
        return;
    }

    // Parse one match arm: `[|] pat [| pat ...] [if guard] => ( { block } | expr ) [,]`
    uchar arm_saved_locals = uchar(st.local_count);
    uchar r_scrut = ctx.ctrl_stack[top_ctrl_idx].aux_reg;
    uchar r_tag   = ctx.ctrl_stack[top_ctrl_idx].aux_reg2;
    uint  scrut_k = ctx.ctrl_stack[top_ctrl_idx].aux_u32;
    uint  scrut_eid = ctx.ctrl_stack[top_ctrl_idx].aux_u32_2;
    TypeDesc scrut_full_ty = (st.local_tv[uint(r_scrut)] != 0xFF)
        ? fe_uf_resolve(st, st.local_tv[uint(r_scrut)])
        : fe_ty_make(scrut_k, scrut_eid, 0u, 0u);
    uint  saved_cov = ctx.ctrl_stack[top_ctrl_idx].covered_mask;
    uchar saved_flags = ctx.ctrl_stack[top_ctrl_idx].flags;
    uint  arm_miss_jmp = 0xFFFFFFFFu;
    uint  guard_miss_jmp = 0xFFFFFFFFu;
    uint  arm_hit_head = 0u; // linked list of OP_JNZ PCs (+1) from earlier `|` sub-patterns
    uint  arm_at_hash = 0u;
    uchar arm_at_mut  = 0;

    if (tokens[st.pos].kind == TOK_PIPE) st.pos++; // optional leading `|`

    for (uint or_iter = 0u; or_iter < 64u && st.error_code == ERR_NONE; or_iter++) {
        if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
        Token ptok = tokens[st.pos];
        if (ptok.kind == TOK_KW_MUT && st.pos + 2u < st.end_tok &&
            tokens[st.pos + 1u].kind == TOK_IDENT && tokens[st.pos + 2u].kind == TOK_AT) {
            arm_at_hash = tokens[st.pos + 1u].data;
            arm_at_mut = 1;
            st.pos += 3u;
            if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
            ptok = tokens[st.pos];
        } else if (ptok.kind == TOK_IDENT && st.pos + 1u < st.end_tok && tokens[st.pos + 1u].kind == TOK_AT) {
            arm_at_hash = ptok.data;
            arm_at_mut = 0;
            st.pos += 2u;
            if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
            ptok = tokens[st.pos];
        }
        bool has_test = false;
        uchar r_cmp = 0;
        bool emitted_miss_early = false;

        if (fe_is_underscore(ptok)) {
            ctx.ctrl_stack[top_ctrl_idx].flags |= 1; // has_wildcard
            st.pos++;
        } else if (ptok.kind == TOK_KW_MUT && st.pos + 1u < st.end_tok && tokens[st.pos + 1u].kind == TOK_IDENT) {
            // Catch-all mutable variable binding `mut x => ...`
            st.pos++;
            uint bhash = tokens[st.pos].data;
            ctx.ctrl_stack[top_ctrl_idx].flags |= 1;
            if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            uint li = st.local_count++;
            uchar lreg = uchar(li);
            st.local_hash[li] = bhash;
            st.local_reg[li] = lreg;
            st.local_mut[li] = 1;
            st.local_in_mem[li] = 0;
            TypeDesc sty = scrut_full_ty;
            st.local_tv[li] = fe_uf_new(st, sty);
            if (st.local_count > st.max_regs) st.max_regs = st.local_count;
            st.temp_top = st.local_count;
            if (!fe_ty_is_aggregate(sty) && fe_is_addr_taken(st, bhash)) {
                fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
                fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(r_scrut), 0u, 0));
                st.local_in_mem[li] = 1;
            } else {
                fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(r_scrut), 0u, 0));
            }
            st.pos++;
        } else if (ptok.kind == TOK_LPAREN) {
            // Tuple destructuring pattern: `(p0, p1, ...)`
            if (scrut_full_ty.kind != FE_TY_TUPLE) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
            uint pat_tok = st.pos;
            st.pos++; // consume `(`
            uint bind_hashes[16];
            uchar bind_mut[16];
            uint bind_offs[16];
            TypeDesc bind_tys[16];
            uint bind_count = 0u;
            bool all_irrefutable = true;
            uint elem_idx = 0u;
            while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                if (elem_idx >= scrut_full_ty.len) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); break; }
                TypeDesc ety = fe_tuple_elem_ty(scrut_full_ty, elem_idx);
                uint eoff = fe_tuple_elem_offset(scrut_full_ty, elem_idx, structs, enums);
                fe_match_subpat(st, r_scrut, eoff, ety, has_test, r_cmp, all_irrefutable,
                                bind_hashes, bind_mut, bind_offs, bind_tys, bind_count);
                elem_idx++;
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
            }
            if (st.error_code != ERR_NONE) break;
            if (elem_idx != scrut_full_ty.len) { fe_set_err(st, ERR_ARITY_MISMATCH, pat_tok); break; }
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
            st.pos++; // consume `)`
            if (all_irrefutable) ctx.ctrl_stack[top_ctrl_idx].flags |= 1;
            if (bind_count > 0u) {
                if (has_test) {
                    arm_miss_jmp = st.pc;
                    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                    st.temp_top = st.local_count;
                    has_test = false;
                    emitted_miss_early = true;
                }
                fe_emit_pat_binds(st, r_scrut, bind_hashes, bind_mut, bind_offs, bind_tys, bind_count, pat_tok);
            }
        } else if (scrut_k == FE_TY_STRUCT && (ptok.kind == TOK_IDENT || ptok.kind == TOK_KW_SELF_TY) &&
                   st.pos + 1u < st.end_tok &&
                   (tokens[st.pos + 1u].kind == TOK_LBRACE || tokens[st.pos + 1u].kind == TOK_LPAREN)) {
            // Named struct pattern `Point { x: 0, y, .. }` OR tuple-struct pattern `Color(255, g, b)`
            uint pat_tok = st.pos;
            uint psid = (ptok.kind == TOK_KW_SELF_TY)
                ? ((st.self_ty.kind == FE_TY_STRUCT) ? st.self_ty.id : 0xFFFFFFFFu)
                : fe_sym_lookup(struct_sym_hashes, struct_sym_ids, params.struct_sym_mask, ptok.data);
            if (psid != scrut_eid) { fe_set_err(st, ERR_TYPE_MISMATCH, pat_tok); break; }
            StructDef sdef = structs[psid];
            uint delim = tokens[st.pos + 1u].kind;
            st.pos += 2u; // consume `Name` + `{` or `(`
            uint bind_hashes[16];
            uchar bind_mut[16];
            uint bind_offs[16];
            TypeDesc bind_tys[16];
            uint bind_count = 0u;
            bool all_irrefutable = true;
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
                    st.pos++; // consume field name
                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
                        st.pos++; // consume `:`
                        fe_match_subpat(st, r_scrut, fdef.byte_offset, fdef.ty, has_test, r_cmp, all_irrefutable,
                                        bind_hashes, bind_mut, bind_offs, bind_tys, bind_count);
                    } else {
                        if (bind_count >= 16u) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                        bind_hashes[bind_count] = fhash;
                        bind_mut[bind_count] = sh_mut;
                        bind_offs[bind_count] = fdef.byte_offset;
                        bind_tys[bind_count] = fdef.ty;
                        bind_count++;
                    }
                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                }
                if (st.error_code != ERR_NONE) break;
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RBRACE) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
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
                    fe_match_subpat(st, r_scrut, fdef.byte_offset, fdef.ty, has_test, r_cmp, all_irrefutable,
                                    bind_hashes, bind_mut, bind_offs, bind_tys, bind_count);
                    fpos++;
                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
                }
                if (st.error_code != ERR_NONE) break;
                if (!saw_rest && fpos != sdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, pat_tok); break; }
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_RPAREN) { fe_set_err(st, ERR_SYNTAX, st.pos); break; }
                st.pos++; // consume `)`
            }
            if (all_irrefutable) ctx.ctrl_stack[top_ctrl_idx].flags |= 1;
            if (bind_count > 0u) {
                if (has_test) {
                    arm_miss_jmp = st.pc;
                    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                    st.temp_top = st.local_count;
                    has_test = false;
                    emitted_miss_early = true;
                }
                fe_emit_pat_binds(st, r_scrut, bind_hashes, bind_mut, bind_offs, bind_tys, bind_count, pat_tok);
            }
        } else if (ptok.kind == TOK_IDENT && st.pos + 2u < st.end_tok &&
                   tokens[st.pos + 1u].kind == TOK_COLON_COLON) {
            // Qualified enum variant pattern: `Enum::Variant` or `Enum::Variant(a, b)`
            if (scrut_k != FE_TY_ENUM) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
            if (tokens[st.pos + 2u].kind != TOK_IDENT) { fe_set_err(st, ERR_SYNTAX, st.pos + 2u); break; }
            uint mangled = fnv1a_combine(ptok.data, tokens[st.pos + 2u].data);
            uint vidx = fe_sym_lookup(variant_sym_hashes, variant_sym_ids, params.variant_sym_mask, mangled);
            if (vidx == 0xFFFFFFFFu) { fe_set_err(st, ERR_UNKNOWN_VARIANT, st.pos + 2u); break; }
            VariantDef vdef = variants[vidx];
            if (vdef.enum_id != scrut_eid) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
            uint v_local = vidx - enums[scrut_eid].variant_start;
            if (v_local < 32u) {
                ctx.ctrl_stack[top_ctrl_idx].covered_mask |= (1u << v_local);
            }
            uchar r_exp = fe_alloc_temp(st);
            r_cmp = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(vdef.tag)));
            fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_tag), uint(r_exp), 0));
            has_test = true;
            st.pos += 3u; // consume `Enum :: Variant`

            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LPAREN) {
                // Peek whether any binding inside `(...)` (including nested tuples) is a named identifier (not `_`).
                bool has_named_bind = false;
                uint qd = 1u;
                for (uint qp = st.pos + 1u; qp < st.end_tok && qd > 0u; qp++) {
                    uint qk = tokens[qp].kind;
                    if (qk == TOK_LPAREN) qd++;
                    else if (qk == TOK_RPAREN) qd--;
                    else if (qk == TOK_IDENT && !fe_is_underscore(tokens[qp])) {
                        has_named_bind = true;
                        break;
                    }
                }
                if (has_named_bind) {
                    arm_miss_jmp = st.pc;
                    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                    st.temp_top = st.local_count;
                    has_test = false;
                    emitted_miss_early = true;
                }
                st.pos++; // consume `(`
                fe_bind_variant_payload_pat(st, st.pos, st.end_tok, r_scrut, vdef, st.local_count);
                if (st.error_code != ERR_NONE) return;
            } else if (vdef.field_count != 0u) {
                fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                return;
            }
        } else if (fe_is_int_tok(ptok.kind) || ptok.kind == TOK_MINUS || ptok.kind == TOK_CHAR ||
                   ptok.kind == TOK_KW_TRUE || ptok.kind == TOK_KW_FALSE) {
            if (scrut_k == FE_TY_ENUM) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return; }
            uchar r_lo = fe_alloc_temp(st);
            bool is_bool_lit = false;
            if (ptok.kind == TOK_MINUS) {
                st.pos++;
                if (st.pos >= st.end_tok || !fe_is_int_tok(tokens[st.pos].kind)) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    return;
                }
                fe_emit_const_i64(st, r_lo, tokens[st.pos].data, tok_hi32[st.pos]);
                fe_emit(st, encode_insn(OP_NEG, uint(r_lo), uint(r_lo), 0u, 0));
                st.pos++;
            } else if (fe_is_int_tok(ptok.kind)) {
                fe_emit_const_i64(st, r_lo, ptok.data, tok_hi32[st.pos]);
                st.pos++;
            } else if (ptok.kind == TOK_CHAR) {
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, int(ptok.data)));
                st.pos++;
            } else {
                is_bool_lit = true;
                int bval = (ptok.kind == TOK_KW_TRUE) ? 1 : 0;
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, bval));
                ctx.ctrl_stack[top_ctrl_idx].covered_mask |= (bval != 0) ? 2u : 1u;
                st.pos++;
            }
            if (!is_bool_lit && st.pos < st.end_tok &&
                (tokens[st.pos].kind == TOK_DOT_DOT_EQ || tokens[st.pos].kind == TOK_DOT_DOT)) {
                bool is_incl = (tokens[st.pos].kind == TOK_DOT_DOT_EQ);
                st.pos++; // consume `..=` or `..`
                if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
                Token htok = tokens[st.pos];
                uchar r_hi = fe_alloc_temp(st);
                if (htok.kind == TOK_MINUS) {
                    st.pos++;
                    if (st.pos >= st.end_tok || !fe_is_int_tok(tokens[st.pos].kind)) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
                    fe_emit_const_i64(st, r_hi, tokens[st.pos].data, tok_hi32[st.pos]);
                    fe_emit(st, encode_insn(OP_NEG, uint(r_hi), uint(r_hi), 0u, 0));
                    st.pos++;
                } else if (fe_is_int_tok(htok.kind)) {
                    fe_emit_const_i64(st, r_hi, htok.data, tok_hi32[st.pos]);
                    st.pos++;
                } else if (htok.kind == TOK_CHAR) {
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_hi), 0u, 0u, int(htok.data)));
                    st.pos++;
                } else if (htok.kind == TOK_IDENT) {
                    uint hcid = fe_sym_lookup(const_sym_hashes, const_sym_ids, params.const_sym_mask, htok.data);
                    if (hcid == 0xFFFFFFFFu || consts[hcid].ty_kind == FE_TY_TYPE_ALIAS) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
                    fe_emit_const_i64(st, r_hi, consts[hcid].val_lo, consts[hcid].val_hi);
                    st.pos++;
                } else {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    return;
                }
                bool is_u = (scrut_k == FE_TY_U64 || scrut_k == FE_TY_U32 || scrut_k == FE_TY_U8);
                uint op_ge = is_u ? OP_UGE : OP_GE;
                uint op_hi = is_incl ? (is_u ? OP_ULE : OP_LE) : (is_u ? OP_ULT : OP_LT);
                uchar r_c1 = fe_alloc_temp(st);
                uchar r_c2 = fe_alloc_temp(st);
                r_cmp = fe_alloc_temp(st);
                fe_emit(st, encode_insn(op_ge, uint(r_c1), uint(r_scrut), uint(r_lo), 0));
                fe_emit(st, encode_insn(op_hi, uint(r_c2), uint(r_scrut), uint(r_hi), 0));
                fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cmp), uint(r_c1), uint(r_c2), 0));
            } else {
                r_cmp = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_scrut), uint(r_lo), 0));
            }
            has_test = true;
        } else if (ptok.kind == TOK_STRING) {
            bool pat_is_bytes = (tok_hi32[st.pos] != 0u);
            TypeDesc sd = (scrut_full_ty.kind == FE_TY_REF) ? fe_ty_deref(scrut_full_ty) : scrut_full_ty;
            bool scrut_ok = pat_is_bytes
                ? ((sd.kind == FE_TY_SLICE || sd.kind == FE_TY_ARRAY) && fe_ty_elem(sd).kind == FE_TY_U8)
                : (sd.kind == FE_TY_STR || fe_is_string_struct(st, scrut_full_ty));
            if (!scrut_ok) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return; }
            uchar p1 = 0, l1 = 0;
            bool u8_1 = true;
            TypeDesc et1 = fe_ty_u8();
            fe_extract_seq_ptr_len(st, r_scrut, scrut_full_ty, p1, l1, u8_1, et1);
            uint ro_off = (params.has_rodata != 0u) ? tok_rodata_off[st.pos] : 0u;
            uint ro_len = (params.has_rodata != 0u) ? tok_rodata_len[st.pos] : 0u;
            uchar p2 = fe_alloc_temp(st);
            uchar l2 = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_RODATA_ADDR, uint(p2), 0u, 0u, int(ro_off)));
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(l2), 0u, 0u, int(ro_len)));
            r_cmp = fe_emit_seq_eq(st, p1, l1, p2, l2, u8_1, true, false, false);
            has_test = true;
            st.pos++;
        } else if (ptok.kind == TOK_IDENT) {
            // 1. Check unqualified enum variant pattern (`Some(x)`, `None`, `Ok(v)`, `Err(e)`)
            uint unq_vidx = 0xFFFFFFFFu;
            if (scrut_k == FE_TY_ENUM) {
                EnumDef edef = enums[scrut_eid];
                for (uint vi = 0u; vi < edef.variant_count; vi++) {
                    if (variants[edef.variant_start + vi].name_hash == ptok.data) {
                        unq_vidx = edef.variant_start + vi;
                        break;
                    }
                }
            }
            if (unq_vidx != 0xFFFFFFFFu) {
                VariantDef vdef = variants[unq_vidx];
                uint v_local = unq_vidx - enums[scrut_eid].variant_start;
                if (v_local < 32u) {
                    ctx.ctrl_stack[top_ctrl_idx].covered_mask |= (1u << v_local);
                }
                uchar r_exp = fe_alloc_temp(st);
                r_cmp = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(vdef.tag)));
                fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_tag), uint(r_exp), 0));
                has_test = true;
                st.pos++; // consume `Variant`
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LPAREN) {
                    bool has_named_bind = false;
                    uint qd = 1u;
                    for (uint qp = st.pos + 1u; qp < st.end_tok && qd > 0u; qp++) {
                        uint qk = tokens[qp].kind;
                        if (qk == TOK_LPAREN) qd++;
                        else if (qk == TOK_RPAREN) qd--;
                        else if (qk == TOK_IDENT && !fe_is_underscore(tokens[qp])) {
                            has_named_bind = true;
                            break;
                        }
                    }
                    if (has_named_bind) {
                        arm_miss_jmp = st.pc;
                        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
                        st.temp_top = st.local_count;
                        has_test = false;
                        emitted_miss_early = true;
                    }
                    st.pos++; // consume `(`
                    fe_bind_variant_payload_pat(st, st.pos, st.end_tok, r_scrut, vdef, st.local_count);
                    if (st.error_code != ERR_NONE) return;
                } else if (vdef.field_count != 0u) {
                    fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
                    return;
                }
            } else {
                // 2. Check `const` pattern (including `CONST_A..=CONST_B` and `&str`/`&[u8]` consts); otherwise catch-all variable binding!
                uint cid = fe_sym_lookup(const_sym_hashes, const_sym_ids, params.const_sym_mask, ptok.data);
                if (cid != 0xFFFFFFFFu && consts[cid].ty_kind != FE_TY_TYPE_ALIAS &&
                    consts[cid].ty_kind != FE_TY_ARRAY) {
                    ConstDef cdef = consts[cid];
                    if (cdef.ty_kind == FE_TY_STR || cdef.ty_kind == FE_TY_SLICE) {
                        TypeDesc sd = (scrut_full_ty.kind == FE_TY_REF) ? fe_ty_deref(scrut_full_ty) : scrut_full_ty;
                        bool scrut_ok = (cdef.ty_kind == FE_TY_SLICE)
                            ? ((sd.kind == FE_TY_SLICE || sd.kind == FE_TY_ARRAY) && fe_ty_elem(sd).kind == FE_TY_U8)
                            : (sd.kind == FE_TY_STR || fe_is_string_struct(st, scrut_full_ty));
                        if (!scrut_ok) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return; }
                        uchar p1 = 0, l1 = 0;
                        bool u8_1 = true;
                        TypeDesc et1 = fe_ty_u8();
                        fe_extract_seq_ptr_len(st, r_scrut, scrut_full_ty, p1, l1, u8_1, et1);
                        uint ro_off = (params.has_rodata != 0u) ? tok_rodata_off[cdef.val_lo] : 0u;
                        uint ro_len = (params.has_rodata != 0u) ? tok_rodata_len[cdef.val_lo] : 0u;
                        uchar p2 = fe_alloc_temp(st);
                        uchar l2 = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_RODATA_ADDR, uint(p2), 0u, 0u, int(ro_off)));
                        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(l2), 0u, 0u, int(ro_len)));
                        r_cmp = fe_emit_seq_eq(st, p1, l1, p2, l2, u8_1, true, false, false);
                        has_test = true;
                        st.pos++;
                    } else {
                    uchar r_lo = fe_alloc_temp(st);
                    fe_emit_const_i64(st, r_lo, cdef.val_lo, cdef.val_hi);
                    st.pos++;
                    if (st.pos < st.end_tok &&
                        (tokens[st.pos].kind == TOK_DOT_DOT_EQ || tokens[st.pos].kind == TOK_DOT_DOT)) {
                        bool is_incl = (tokens[st.pos].kind == TOK_DOT_DOT_EQ);
                        st.pos++;
                        if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
                        Token htok = tokens[st.pos];
                        uchar r_hi = fe_alloc_temp(st);
                        if (htok.kind == TOK_MINUS) {
                            st.pos++;
                            if (st.pos >= st.end_tok || !fe_is_int_tok(tokens[st.pos].kind)) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
                            fe_emit_const_i64(st, r_hi, tokens[st.pos].data, tok_hi32[st.pos]);
                            fe_emit(st, encode_insn(OP_NEG, uint(r_hi), uint(r_hi), 0u, 0));
                            st.pos++;
                        } else if (fe_is_int_tok(htok.kind)) {
                            fe_emit_const_i64(st, r_hi, htok.data, tok_hi32[st.pos]);
                            st.pos++;
                        } else if (htok.kind == TOK_CHAR) {
                            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_hi), 0u, 0u, int(htok.data)));
                            st.pos++;
                        } else if (htok.kind == TOK_IDENT) {
                            uint hcid = fe_sym_lookup(const_sym_hashes, const_sym_ids, params.const_sym_mask, htok.data);
                            if (hcid == 0xFFFFFFFFu || consts[hcid].ty_kind == FE_TY_TYPE_ALIAS) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
                            fe_emit_const_i64(st, r_hi, consts[hcid].val_lo, consts[hcid].val_hi);
                            st.pos++;
                        } else {
                            fe_set_err(st, ERR_SYNTAX, st.pos);
                            return;
                        }
                        bool is_u = (scrut_k == FE_TY_U64 || scrut_k == FE_TY_U32 || scrut_k == FE_TY_U8);
                        uint op_ge = is_u ? OP_UGE : OP_GE;
                        uint op_hi = is_incl ? (is_u ? OP_ULE : OP_LE) : (is_u ? OP_ULT : OP_LT);
                        uchar r_c1 = fe_alloc_temp(st);
                        uchar r_c2 = fe_alloc_temp(st);
                        r_cmp = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(op_ge, uint(r_c1), uint(r_scrut), uint(r_lo), 0));
                        fe_emit(st, encode_insn(op_hi, uint(r_c2), uint(r_scrut), uint(r_hi), 0));
                        fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cmp), uint(r_c1), uint(r_c2), 0));
                    } else {
                        r_cmp = fe_alloc_temp(st);
                        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_scrut), uint(r_lo), 0));
                    }
                    has_test = true;
                    }
                } else {
                    // Catch-all variable binding `other => ...`
                    ctx.ctrl_stack[top_ctrl_idx].flags |= 1; // has_wildcard
                    if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
                    uint li = st.local_count++;
                    uchar lreg = uchar(li);
                    st.local_hash[li] = ptok.data;
                    st.local_reg[li] = lreg;
                    st.local_mut[li] = 0;
                    st.local_in_mem[li] = 0;
                    TypeDesc sty = scrut_full_ty;
                    st.local_tv[li] = fe_uf_new(st, sty);
                    if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                    st.temp_top = st.local_count;
                    fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(r_scrut), 0u, 0));
                    st.pos++;
                }
            }
        } else {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }

        if (st.error_code != ERR_NONE) return;

        if (!emitted_miss_early && st.pos < st.end_tok && tokens[st.pos].kind == TOK_PIPE) {
            if (has_test) {
                uint hpc = st.pc;
                fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, int(arm_hit_head)));
                arm_hit_head = hpc + 1u;
            }
            st.temp_top = st.local_count;
            st.pos++; // consume `|`
            continue;
        }

        if (has_test) {
            arm_miss_jmp = st.pc;
            fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        }
        st.temp_top = st.local_count;
        for (uint hp = 0u; hp < 64u && arm_hit_head != 0u; hp++) {
            uint jpc = arm_hit_head - 1u;
            uint prev_enc = uint(st.out_code[st.code_base + jpc] >> 32);
            fe_patch_jmp(st, jpc, st.pc);
            arm_hit_head = prev_enc;
        }
        break;
    }

    if (st.error_code != ERR_NONE) return;

    // Bind outer `@` pattern variable (`n @ pat => ...`) before evaluating guard / arm body
    if (arm_at_hash != 0u) {
        if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        st.local_hash[li] = arm_at_hash;
        st.local_reg[li] = lreg;
        st.local_mut[li] = arm_at_mut;
        st.local_in_mem[li] = 0;
        st.local_tv[li] = fe_uf_new(st, scrut_full_ty);
        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
        st.temp_top = st.local_count;
        if (!fe_ty_is_aggregate(scrut_full_ty) && fe_is_addr_taken(st, arm_at_hash)) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(r_scrut), 0u, 0));
            st.local_in_mem[li] = 1;
        } else {
            fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(r_scrut), 0u, 0));
        }
    }

    // Optional match guard: `if guard_expr` (cannot contribute to exhaustiveness!)
    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_IF) {
        ctx.ctrl_stack[top_ctrl_idx].covered_mask = saved_cov;
        ctx.ctrl_stack[top_ctrl_idx].flags = saved_flags;
        st.pos++; // consume `if`
        FeVal gv = fe_parse_expr(st, false);
        if (st.error_code != ERR_NONE) return;
        if (gv.ty.kind != FE_TY_BOOL && gv.ty.kind != FE_TY_UNKNOWN) {
            fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
            return;
        }
        guard_miss_jmp = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(gv.reg), 0u, 0u, 0));
        st.temp_top = st.local_count;
    }

    if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_FAT_ARROW) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return;
    }
    st.pos++; // consume `=>`

    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_LBRACE) {
        st.pos++; // consume `{`
        if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        FeCtrlFrame mf = ctx.ctrl_stack[top_ctrl_idx];
        FeCtrlFrame arm_f;
        arm_f.kind = FE_CTRL_MATCH_ARM;
        arm_f.saved_locals = arm_saved_locals;
        arm_f.is_tail = mf.is_tail;
        arm_f.target_reg = mf.target_reg;
        arm_f.target_tv = mf.target_tv;
        arm_f.expect_semi = 0;
        arm_f.aux_reg = 0;
        arm_f.aux_reg2 = 0xFF;
        arm_f.slot_reg = 0xFF;
        arm_f.flags = 0;
        arm_f.loop_start_pc = 0u;
        arm_f.false_jmp_pc = arm_miss_jmp;
        arm_f.aux_u32 = top_ctrl_idx; // parent match ctrl index
        arm_f.aux_u32_2 = guard_miss_jmp;
        arm_f.covered_mask = 0u;
        ctx.ctrl_stack[ctx.ctrl_top++] = arm_f;
        return;
    } else {
        // Single-expression arm body (`pat => expr,`)
        FeCtrlFrame mf = ctx.ctrl_stack[top_ctrl_idx];
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_RETURN) {
            st.pos++;
            if (st.pos < st.end_tok && (tokens[st.pos].kind == TOK_COMMA || tokens[st.pos].kind == TOK_RBRACE)) {
                fe_emit(st, encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0));
            } else {
                FeVal rv = fe_parse_expr(st, false);
                if (st.error_code != ERR_NONE) return;
                fe_emit_return(st, rv, st.pos);
            }
        } else if (st.pos < st.end_tok && (tokens[st.pos].kind == TOK_KW_BREAK || tokens[st.pos].kind == TOK_KW_CONTINUE)) {
            uint bk = tokens[st.pos].kind;
            uint btok = st.pos;
            st.pos++; // consume `break` / `continue`
            uint want_lbl = 0u;
            if (st.pos + 1u < st.end_tok && tokens[st.pos].kind == TOK_APOSTROPHE && tokens[st.pos + 1u].kind == TOK_IDENT) {
                want_lbl = tokens[st.pos + 1u].data;
                st.pos += 2u;
            }
            int loop_idx = -1;
            for (uint ci = 0u; ci < ctx.ctrl_top; ci++) {
                uint ck = ctx.ctrl_stack[ci].kind;
                if (ck == FE_CTRL_WHILE || ck == FE_CTRL_LOOP || ck == FE_CTRL_FOR) {
                    if (want_lbl == 0u || ctx.ctrl_stack[ci].covered_mask == want_lbl) {
                        loop_idx = int(ci);
                    }
                }
            }
            if (loop_idx < 0) {
                fe_set_err(st, ERR_BREAK_OUTSIDE_LOOP, btok);
                return;
            }
            if (bk == TOK_KW_BREAK) {
                bool emitted_ret = false;
                if (st.pos < st.end_tok && tokens[st.pos].kind != TOK_COMMA &&
                    tokens[st.pos].kind != TOK_RBRACE && tokens[st.pos].kind != TOK_SEMI) {
                    FeVal bv = fe_parse_expr(st, false);
                    if (st.error_code != ERR_NONE) return;
                    FeCtrlFrame lf = ctx.ctrl_stack[loop_idx];
                    if (lf.target_reg != 0xFF) {
                        if (lf.target_tv != 0xFF) {
                            fe_uf_unify_desc(st, lf.target_tv, bv.ty, btok);
                            if (st.error_code != ERR_NONE) return;
                            bv = fe_coerce_to_slice(st, fe_uf_resolve(st, lf.target_tv), bv, st.temp_top);
                        }
                        if (fe_ty_is_aggregate(bv.ty) && bv.is_fresh == 0) {
                            uint sz = fe_type_byte_size(bv.ty, structs, enums);
                            uchar tmp = fe_alloc_temp(st);
                            fe_emit(st, encode_insn(OP_ALLOCA, uint(tmp), 0u, 0u, int(sz)));
                            fe_emit_memcpy_qwords(st, tmp, 0u, bv.reg, 0u, sz);
                            fe_emit(st, encode_insn(OP_MOV, uint(lf.target_reg), uint(tmp), 0u, 0));
                        } else if (bv.reg != lf.target_reg) {
                            fe_emit(st, encode_insn(OP_MOV, uint(lf.target_reg), uint(bv.reg), 0u, 0));
                        }
                    } else if (lf.is_tail != 0) {
                        fe_emit_return(st, bv, btok);
                        emitted_ret = true;
                    }
                }
                if (!emitted_ret) {
                    if (ctx.break_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, btok); return; }
                    FePatchItem bp;
                    bp.ctrl_idx = uint(loop_idx);
                    bp.jmp_pc = st.pc;
                    ctx.break_patches[ctx.break_top++] = bp;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                }
            } else if (ctx.ctrl_stack[loop_idx].kind == FE_CTRL_FOR) {
                if (ctx.cont_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, btok); return; }
                FePatchItem cp;
                cp.ctrl_idx = uint(loop_idx);
                cp.jmp_pc = st.pc;
                ctx.cont_patches[ctx.cont_top++] = cp;
                fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
            } else {
                int rel = int(ctx.ctrl_stack[loop_idx].loop_start_pc) - int(st.pc);
                fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, rel));
            }
        } else if (st.pos + 1u < st.end_tok && tokens[st.pos].kind == TOK_IDENT &&
                   (tokens[st.pos + 1u].kind >= TOK_EQ && tokens[st.pos + 1u].kind <= TOK_SHR_EQ)) {
            uint arm_alu = 0u;
            fe_is_assign_op(tokens[st.pos + 1u].kind, arm_alu);
            uint lhs_t = st.pos;
            int li = fe_find_local(st, tokens[st.pos].data);
            if (li < 0) { fe_set_err(st, ERR_UNKNOWN_VAR, lhs_t); return; }
            if (st.local_mut[li] == 0) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_t); return; }
            uchar lreg = st.local_reg[li];
            st.pos += 2u;
            FeVal rhs = fe_parse_expr(st, false);
            if (st.error_code != ERR_NONE) return;
            fe_uf_unify_desc(st, st.local_tv[li], rhs.ty, lhs_t);
            if (st.error_code != ERR_NONE) return;
            if (st.local_in_mem[li] != 0) {
                if (arm_alu == 0u) {
                    fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(rhs.reg), 0u, 0));
                } else {
                    uchar old_v = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD64, uint(old_v), uint(lreg), 0u, 0));
                    fe_emit(st, encode_insn(arm_alu, uint(old_v), uint(old_v), uint(rhs.reg), 0));
                    fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(old_v), 0u, 0));
                }
            } else if (arm_alu == 0u) {
                if (rhs.reg != lreg) fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs.reg), 0u, 0));
            } else {
                fe_emit(st, encode_insn(arm_alu, uint(lreg), uint(lreg), uint(rhs.reg), 0));
            }
        } else {
            FeVal av = fe_parse_expr(st, false);
            if (st.error_code != ERR_NONE) return;
            if (mf.target_reg != 0xFF) {
                if (mf.target_tv != 0xFF) {
                    fe_uf_unify_desc(st, mf.target_tv, av.ty, st.pos);
                }
                if (fe_ty_is_aggregate(av.ty) && av.is_fresh == 0) {
                    uint sz = fe_type_byte_size(av.ty, structs, enums);
                    uchar tmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(tmp), 0u, 0u, int(sz)));
                    fe_emit_memcpy_qwords(st, tmp, 0u, av.reg, 0u, sz);
                    fe_emit(st, encode_insn(OP_MOV, uint(mf.target_reg), uint(tmp), 0u, 0));
                } else if (av.reg != mf.target_reg) {
                    fe_emit(st, encode_insn(OP_MOV, uint(mf.target_reg), uint(av.reg), 0u, 0));
                }
            } else if (mf.is_tail != 0) {
                fe_emit_return(st, av, st.pos);
            }
        }
        if (st.error_code != ERR_NONE) return;

        if (ctx.if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        FePatchItem ep;
        ep.ctrl_idx = top_ctrl_idx;
        ep.jmp_pc = st.pc;
        ctx.if_end_patches[ctx.if_end_top++] = ep;
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

        if (arm_miss_jmp != 0xFFFFFFFFu) {
            fe_patch_jmp(st, arm_miss_jmp, st.pc);
        }
        if (guard_miss_jmp != 0xFFFFFFFFu) {
            fe_patch_jmp(st, guard_miss_jmp, st.pc);
        }
        st.local_count = uint(arm_saved_locals);
        st.temp_top = st.local_count;
        fe_reclaim_uf(st, ctx.ctrl_stack, ctx.ctrl_top);
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
        return;
    }
}
