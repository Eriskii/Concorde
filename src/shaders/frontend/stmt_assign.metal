// General assignment & compound-assignment statement compiler (`x`, `*r`, `s.f`, `arr[i]`, `vec[i]`).

__attribute__((noinline))
static void fe_stmt_assign(thread FeState& st, thread FeCtrlCtx& ctx, uint assign_pos, uint alu_op) {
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

    uint lhs_tok = st.pos;
    bool is_deref_root = false;
    if (tokens[st.pos].kind == TOK_STAR) {
        is_deref_root = true;
        st.pos++;
    } else if (tokens[st.pos].kind == TOK_LPAREN && st.pos + 3u < assign_pos &&
               tokens[st.pos + 1u].kind == TOK_STAR && tokens[st.pos + 3u].kind == TOK_RPAREN) {
        is_deref_root = true;
        st.pos += 2u; // consume `(*`
    }

    if (st.pos >= assign_pos || (tokens[st.pos].kind != TOK_IDENT && !fe_is_self_val(tokens[st.pos]))) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return;
    }
    uint root_hash = fe_is_self_val(tokens[st.pos]) ? FE_HASH_SELF : tokens[st.pos].data;
    int li = fe_find_local(st, root_hash);
    if (li < 0) { fe_set_err(st, ERR_UNKNOWN_VAR, st.pos); return; }
    st.pos++;
    if (st.pos < assign_pos && tokens[st.pos].kind == TOK_RPAREN) st.pos++;

    TypeDesc cur_ty = fe_uf_resolve(st, st.local_tv[li]);
    uchar cur_reg = st.local_reg[li];
    bool cur_mut = (st.local_mut[li] != 0);

    if (is_deref_root) {
        if (cur_ty.kind != FE_TY_REF) { fe_set_err(st, ERR_TYPE_MISMATCH, lhs_tok); return; }
        if (!fe_ty_is_mut_ref(cur_ty)) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); return; }
        if (st.local_in_mem[li] != 0) {
            uchar tmp = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(cur_reg), 0u, 0));
            cur_reg = tmp;
        }
        cur_ty = fe_ty_deref(cur_ty);
        cur_mut = true;
    }

    // Simple direct local variable assignment (`x = rhs` or `x += rhs`)
    if (st.pos == assign_pos && !is_deref_root) {
        if (!cur_mut) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); return; }
        st.pos = assign_pos + 1u;
        if (alu_op == 0u && !fe_ty_is_aggregate(cur_ty) && st.local_in_mem[li] == 0 &&
            fe_try_enter_block_closure(st, ctx.ctrl_stack, ctx.ctrl_top, cur_reg, st.local_tv[li], 0, 1, 0xFF, 0)) {
            return;
        }
        // Control-flow reassignment: `x = if ...`, `x = match ...`, `x = ['lbl:] loop ...`, `x = { ... };`
        if (alu_op == 0u && (st.local_in_mem[li] == 0 || !fe_ty_is_aggregate(cur_ty)) && st.pos < st.end_tok) {
            uint rk = tokens[st.pos].kind;
            bool is_lbl_loop = (st.pos + 3u < st.end_tok &&
                rk == TOK_APOSTROPHE && tokens[st.pos + 1u].kind == TOK_IDENT &&
                tokens[st.pos + 2u].kind == TOK_COLON && tokens[st.pos + 3u].kind == TOK_KW_LOOP);
            bool enter_blk = false;
            if (rk == TOK_LBRACE) {
                uint bq = st.pos + 1u;
                uint bd = 1u;
                while (bq < st.end_tok && bd > 0u) {
                    uint bk = tokens[bq].kind;
                    if (bk == TOK_LBRACE) bd++;
                    else if (bk == TOK_RBRACE) bd--;
                    bq++;
                }
                enter_blk = (bd == 0u && (bq >= st.end_tok || tokens[bq].kind == TOK_SEMI || tokens[bq].kind == TOK_RBRACE));
            }
            bool enter_if = false;
            if (rk == TOK_KW_IF) {
                // Enter full FE_CTRL_IF when the whole `if ... else ...` ends cleanly at `;` or `}`
                uint q = st.pos + 1u;
                bool ok_if = true;
                for (uint chain = 0u; chain < 32u && ok_if; chain++) {
                    uint pd = 0u;
                    while (q < st.end_tok) {
                        uint qk = tokens[q].kind;
                        if (qk == TOK_LPAREN || qk == TOK_LBRACKET) pd++;
                        else if (qk == TOK_RPAREN || qk == TOK_RBRACKET) { if (pd > 0u) pd--; }
                        else if (qk == TOK_LBRACE && pd == 0u) break;
                        q++;
                    }
                    if (q >= st.end_tok || tokens[q].kind != TOK_LBRACE) { ok_if = false; break; }
                    q++;
                    uint bd = 1u;
                    while (q < st.end_tok && bd > 0u) {
                        uint qk = tokens[q].kind;
                        if (qk == TOK_LBRACE) bd++;
                        else if (qk == TOK_RBRACE) bd--;
                        q++;
                    }
                    if (bd != 0u) { ok_if = false; break; }
                    if (q < st.end_tok && tokens[q].kind == TOK_KW_ELSE) {
                        q++;
                        if (q < st.end_tok && tokens[q].kind == TOK_KW_IF) {
                            q++;
                            continue;
                        }
                        if (q >= st.end_tok || tokens[q].kind != TOK_LBRACE) { ok_if = false; break; }
                        q++;
                        bd = 1u;
                        while (q < st.end_tok && bd > 0u) {
                            uint qk = tokens[q].kind;
                            if (qk == TOK_LBRACE) bd++;
                            else if (qk == TOK_RBRACE) bd--;
                            q++;
                        }
                        if (bd != 0u) ok_if = false;
                    }
                    break;
                }
                enter_if = ok_if && (q >= st.end_tok || tokens[q].kind == TOK_SEMI || tokens[q].kind == TOK_RBRACE);
            }

            if (enter_if || rk == TOK_KW_MATCH || rk == TOK_KW_LOOP || is_lbl_loop || enter_blk) {
                if (st.local_count + 3u >= FE_MAX_LOCALS || ctx.ctrl_top >= FE_MAX_CTRL_STACK) {
                    fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                    return;
                }
                uchar saved_lc = uchar(st.local_count);
                uchar target_r = cur_reg;
                uchar slot_r = 0xFF;
                uchar cflags = 0;
                if (st.local_in_mem[li] != 0) {
                    uint ti = st.local_count++;
                    st.local_hash[ti] = 0u; st.local_reg[ti] = uchar(ti);
                    st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
                    target_r = uchar(ti); slot_r = cur_reg; cflags = 2;
                }
                if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                st.temp_top = st.local_count;

                if (enter_if) {
                    uint if_tok = st.pos;
                    st.pos++; // consume `if`
                    uint false_jmp = fe_parse_cond_or_let(st, if_tok);
                    if (st.error_code != ERR_NONE) return;
                    FeCtrlFrame cf;
                    cf.kind = FE_CTRL_IF;
                    cf.saved_locals = saved_lc;
                    cf.is_tail = 0;
                    cf.target_reg = target_r;
                    cf.target_tv = st.local_tv[li];
                    cf.expect_semi = 1;
                    cf.aux_reg = 0; cf.aux_reg2 = 0xFF; cf.slot_reg = slot_r; cf.flags = cflags;
                    cf.loop_start_pc = 0u; cf.false_jmp_pc = false_jmp;
                    cf.aux_u32 = 0u; cf.aux_u32_2 = 0u; cf.covered_mask = 0u;
                    ctx.ctrl_stack[ctx.ctrl_top++] = cf;
                    return;
                } else if (rk == TOK_KW_MATCH) {
                    st.pos++; // consume `match`
                    FeVal scrut = fe_parse_expr(st, true);
                    if (st.error_code != ERR_NONE) return;
                    if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                        fe_set_err(st, ERR_SYNTAX, st.pos);
                        return;
                    }
                    st.pos++; // consume `{`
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
                    uint si = st.local_count++;
                    uchar r_scrut = uchar(si);
                    st.local_hash[si] = 0u; st.local_reg[si] = r_scrut;
                    st.local_mut[si] = 0; st.local_in_mem[si] = 0; st.local_tv[si] = fe_uf_new(st, scrut_ty);
                    if (scrut_val_reg != r_scrut) {
                        fe_emit(st, encode_insn(OP_MOV, uint(r_scrut), uint(scrut_val_reg), 0u, 0));
                    }
                    uchar r_tag = r_scrut;
                    if (scrut_ty.kind == FE_TY_ENUM) {
                        uint ti = st.local_count++;
                        r_tag = uchar(ti);
                        st.local_hash[ti] = 0u; st.local_reg[ti] = r_tag;
                        st.local_mut[ti] = 0; st.local_in_mem[ti] = 0; st.local_tv[ti] = 0xFF;
                        fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(r_scrut), 0u, 0));
                    }
                    if (st.local_count > st.max_regs) st.max_regs = st.local_count;
                    st.temp_top = st.local_count;
                    FeCtrlFrame mf;
                    mf.kind = FE_CTRL_MATCH;
                    mf.saved_locals = saved_lc;
                    mf.is_tail = 0;
                    mf.target_reg = target_r;
                    mf.target_tv = st.local_tv[li];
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
                } else if (rk == TOK_KW_LOOP || is_lbl_loop) {
                    uint loop_lbl = 0u;
                    if (is_lbl_loop) {
                        loop_lbl = tokens[st.pos + 1u].data;
                        st.pos += 3u;
                    }
                    st.pos++; // consume `loop`
                    if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                        fe_set_err(st, ERR_SYNTAX, st.pos);
                        return;
                    }
                    st.pos++; // consume `{`
                    FeCtrlFrame lf;
                    lf.kind = FE_CTRL_LOOP;
                    lf.saved_locals = saved_lc;
                    lf.is_tail = 0;
                    lf.target_reg = target_r;
                    lf.target_tv = st.local_tv[li];
                    lf.expect_semi = 1;
                    lf.aux_reg = 0; lf.aux_reg2 = 0xFF; lf.slot_reg = slot_r; lf.flags = cflags;
                    lf.loop_start_pc = st.pc; lf.false_jmp_pc = 0u;
                    lf.aux_u32 = 0u; lf.aux_u32_2 = 0u; lf.covered_mask = loop_lbl;
                    ctx.ctrl_stack[ctx.ctrl_top++] = lf;
                    return;
                } else {
                    // `x = { ... };`
                    st.pos++; // consume `{`
                    FeCtrlFrame bf;
                    bf.kind = FE_CTRL_BLOCK;
                    bf.saved_locals = saved_lc;
                    bf.is_tail = 0;
                    bf.target_reg = target_r;
                    bf.target_tv = st.local_tv[li];
                    bf.expect_semi = 1;
                    bf.aux_reg = 0; bf.aux_reg2 = 0xFF; bf.slot_reg = slot_r; bf.flags = cflags;
                    bf.loop_start_pc = 0u; bf.false_jmp_pc = 0u;
                    bf.aux_u32 = 0u; bf.aux_u32_2 = 0u; bf.covered_mask = 0u;
                    ctx.ctrl_stack[ctx.ctrl_top++] = bf;
                    return;
                }
            }
        }
        FeVal rhs = fe_parse_expr(st, false);
        if (st.error_code != ERR_NONE) return;

        if (alu_op == OP_SHL || alu_op == OP_SHR) {
            if ((!fe_ty_is_int(cur_ty) && cur_ty.kind != FE_TY_UNKNOWN) ||
                (!fe_ty_is_int(rhs.ty) && rhs.ty.kind != FE_TY_UNKNOWN)) {
                fe_set_err(st, ERR_TYPE_MISMATCH, lhs_tok);
                return;
            }
        } else {
            fe_uf_unify_desc(st, st.local_tv[li], rhs.ty, lhs_tok);
            if (st.error_code != ERR_NONE) return;
        }
        TypeDesc final_ty = fe_uf_resolve(st, st.local_tv[li]);
        rhs = fe_coerce_to_slice(st, final_ty, rhs, st.temp_top);
        uint eff_alu = (alu_op != 0u) ? fe_typed_bin_op(alu_op, final_ty) : 0u;

        if (fe_ty_is_aggregate(final_ty)) {
            if (eff_alu != 0u) { fe_set_err(st, ERR_TYPE_MISMATCH, assign_pos); return; }
            uint sz = fe_type_byte_size(final_ty, structs, enums);
            uchar dst_p = cur_reg;
            if (st.local_in_mem[li] != 0) {
                uchar tmp_p = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(tmp_p), uint(cur_reg), 0u, 0));
                dst_p = tmp_p;
            }
            fe_emit_memcpy_qwords(st, dst_p, 0u, rhs.reg, 0u, sz);
        } else if (st.local_in_mem[li] != 0) {
            if (eff_alu == 0u) {
                fe_emit(st, encode_insn(OP_STORE64, uint(cur_reg), uint(rhs.reg), 0u, 0));
            } else {
                uchar old_v = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(old_v), uint(cur_reg), 0u, 0));
                fe_emit(st, encode_insn(eff_alu, uint(old_v), uint(old_v), uint(rhs.reg), 0));
                fe_emit_int_narrow(st, old_v, final_ty);
                fe_emit(st, encode_insn(OP_STORE64, uint(cur_reg), uint(old_v), 0u, 0));
            }
        } else {
            if (eff_alu == 0u) {
                if (rhs.reg != cur_reg) fe_emit(st, encode_insn(OP_MOV, uint(cur_reg), uint(rhs.reg), 0u, 0));
            } else {
                fe_emit(st, encode_insn(eff_alu, uint(cur_reg), uint(cur_reg), uint(rhs.reg), 0));
                fe_emit_int_narrow(st, cur_reg, final_ty);
            }
        }
        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
        return;
    }

    // Memory-targeted LHS: `*r = rhs`, `p.x = rhs`, `t.0 = rhs`, `arr[i] = rhs`, `s[i] = rhs`, `pts[i].x = rhs`
    uchar addr_reg = cur_reg;
    if (!is_deref_root && st.local_in_mem[li] != 0 && (fe_ty_is_aggregate(cur_ty) || cur_ty.kind == FE_TY_REF)) {
        uchar tmp_p = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(tmp_p), uint(cur_reg), 0u, 0));
        addr_reg = tmp_p;
    }
    uint  pending_off = 0u;
    bool  use_idx_store = false;
    bool  use_byte_store = (is_deref_root && cur_ty.kind == FE_TY_U8);
    uchar idx_reg = 0;

    while (st.pos < assign_pos && st.error_code == ERR_NONE) {
        uint pk = tokens[st.pos].kind;
        if (pk == TOK_DOT) {
            st.pos++; // consume `.`
            if (cur_ty.kind == FE_TY_REF) {
                if (!fe_ty_is_mut_ref(cur_ty)) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, st.pos); break; }
                cur_ty = fe_ty_deref(cur_ty);
                cur_mut = true;
            }
            if (!cur_mut) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }
            if (st.pos < assign_pos && tokens[st.pos].kind == TOK_INT && cur_ty.kind == FE_TY_TUPLE) {
                uint tidx = tokens[st.pos].data;
                if (tidx >= cur_ty.len) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                pending_off += fe_tuple_elem_offset(cur_ty, tidx, structs, enums);
                cur_ty = fe_tuple_elem_ty(cur_ty, tidx);
                st.pos++;
                continue;
            }
            if (st.pos < assign_pos && tokens[st.pos].kind == TOK_INT && cur_ty.kind == FE_TY_STRUCT) {
                uint tidx = tokens[st.pos].data;
                StructDef sdef = structs[cur_ty.id];
                if (tidx >= sdef.field_count) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
                FieldDef fd = fields[sdef.field_start + tidx];
                pending_off += fd.byte_offset;
                cur_ty = fd.ty;
                st.pos++;
                continue;
            }
            if (st.pos >= assign_pos || tokens[st.pos].kind != TOK_IDENT) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            if (cur_ty.kind != FE_TY_STRUCT) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
            int fi = fe_find_field(st, cur_ty.id, tokens[st.pos].data);
            if (fi < 0) { fe_set_err(st, ERR_UNKNOWN_FIELD, st.pos); break; }
            FieldDef fd = fields[structs[cur_ty.id].field_start + uint(fi)];
            pending_off += fd.byte_offset;
            cur_ty = fd.ty;
            st.pos++;
        } else if (pk == TOK_LBRACKET) {
            st.pos++; // consume `[`
            if (cur_ty.kind == FE_TY_REF) {
                if (!fe_ty_is_mut_ref(cur_ty)) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, st.pos); break; }
                cur_ty = fe_ty_deref(cur_ty);
                cur_mut = true;
            }
            bool is_slice_lhs = (cur_ty.kind == FE_TY_SLICE);
            TypeDesc vec_elem_lhs = (cur_ty.kind == FE_TY_STRUCT) ? fe_vec_elem_ty(st, cur_ty) : fe_ty_unknown();
            bool is_vec_lhs = (vec_elem_lhs.kind != FE_TY_UNKNOWN);
            if (is_slice_lhs) {
                if (!fe_ty_is_mut_slice(cur_ty)) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }
                cur_mut = true;
            } else if (is_vec_lhs) {
                if (!cur_mut) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }
            } else {
                if (!cur_mut) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); break; }
                if (cur_ty.kind != FE_TY_ARRAY) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); break; }
            }

            // Flush any accumulated struct/tuple offset before indexing!
            if (pending_off != 0u) {
                uchar next_addr = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ADD_IMM, uint(next_addr), uint(addr_reg), 0u, int(pending_off)));
                addr_reg = next_addr;
                pending_off = 0u;
            }

            // Protect `addr_reg` while evaluating index expression!
            if (uint(addr_reg) >= st.temp_top) st.temp_top = uint(addr_reg) + 1u;
            FeVal iv = fe_parse_expr(st, false);
            if (st.error_code != ERR_NONE) break;
            if (st.pos >= assign_pos || tokens[st.pos].kind != TOK_RBRACKET) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `]`
            if (!fe_ty_is_int(iv.ty) && iv.ty.kind != FE_TY_UNKNOWN) {
                fe_set_err(st, ERR_TYPE_MISMATCH, st.pos);
                break;
            }

            st.temp_top = max(st.temp_top, max(uint(addr_reg) + 1u, uint(iv.reg) + 1u));
            uchar data_ptr = addr_reg;
            if (is_slice_lhs || is_vec_lhs) {
                uchar r_ptr = fe_alloc_temp(st);
                uchar r_len = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(addr_reg), 0u, 0));
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_len), uint(addr_reg), 0u, 8));
                fe_emit_bounds_check_reg(st, iv.reg, r_len);
                data_ptr = r_ptr;
            } else {
                fe_emit_bounds_check(st, iv.reg, cur_ty.len);
            }

            TypeDesc elem_ty = is_vec_lhs ? vec_elem_lhs : fe_ty_elem(cur_ty);
            uint esz = is_vec_lhs ? 8u : fe_elem_stride(elem_ty, structs, enums);

            if (!is_vec_lhs && elem_ty.kind == FE_TY_U8 && st.pos == assign_pos) {
                uchar next_addr = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ADD, uint(next_addr), uint(data_ptr), uint(iv.reg), 0));
                addr_reg = next_addr;
                use_byte_store = true;
                cur_ty = elem_ty;
                st.temp_top = uint(addr_reg) + 1u;
            } else if (st.pos == assign_pos && !fe_ty_is_aggregate(elem_ty)) {
                // Fast path: final step is 8B scalar array/slice element -> `OP_STORE_IDX64`!
                uchar protected_idx = fe_alloc_temp(st);
                if (iv.reg != protected_idx) {
                    fe_emit(st, encode_insn(OP_MOV, uint(protected_idx), uint(iv.reg), 0u, 0));
                }
                addr_reg = data_ptr;
                idx_reg = protected_idx;
                use_idx_store = true;
                cur_ty = elem_ty;
            } else {
                uchar next_addr = fe_alloc_temp(st);
                if (esz == 1u) {
                    fe_emit(st, encode_insn(OP_ADD, uint(next_addr), uint(data_ptr), uint(iv.reg), 0));
                } else {
                    uchar r_sz = fe_alloc_temp(st);
                    uchar r_off = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sz), 0u, 0u, int(esz)));
                    fe_emit(st, encode_insn(OP_MUL, uint(r_off), uint(iv.reg), uint(r_sz), 0));
                    fe_emit(st, encode_insn(OP_ADD, uint(next_addr), uint(data_ptr), uint(r_off), 0));
                }
                addr_reg = next_addr;
                cur_ty = elem_ty;
                st.temp_top = uint(addr_reg) + 1u;
            }
        } else {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            break;
        }
    }
    if (st.error_code != ERR_NONE) return;
    if (!cur_mut) { fe_set_err(st, ERR_IMMUTABLE_ASSIGN, lhs_tok); return; }

    // Protect `addr_reg` (and `idx_reg`) from being overwritten while evaluating RHS!
    uint rhs_floor = st.local_count;
    if (uint(addr_reg) >= rhs_floor) rhs_floor = uint(addr_reg) + 1u;
    if (use_idx_store && uint(idx_reg) >= rhs_floor) rhs_floor = uint(idx_reg) + 1u;
    st.temp_top = rhs_floor;

    st.pos = assign_pos + 1u; // consume assignment operator
    FeVal rhs = fe_parse_expr(st, false);
    if (st.error_code != ERR_NONE) return;

    TypeDesc merged = cur_ty;
    if (alu_op == OP_SHL || alu_op == OP_SHR) {
        if ((!fe_ty_is_int(cur_ty) && cur_ty.kind != FE_TY_UNKNOWN) ||
            (!fe_ty_is_int(rhs.ty) && rhs.ty.kind != FE_TY_UNKNOWN)) {
            fe_set_err(st, ERR_TYPE_MISMATCH, assign_pos);
            return;
        }
    } else if (!fe_check_assignable(cur_ty, rhs.ty, merged)) {
        fe_set_err(st, fe_is_mut_mismatch(cur_ty, rhs.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, assign_pos);
        return;
    }
    rhs = fe_coerce_to_slice(st, cur_ty, rhs, max(st.temp_top, rhs_floor));
    uint eff_alu = (alu_op != 0u) ? fe_typed_bin_op(alu_op, cur_ty) : 0u;

    if (use_byte_store) {
        if (eff_alu == 0u) {
            fe_emit(st, encode_insn(OP_STORE8, uint(addr_reg), uint(rhs.reg), 0u, int(pending_off)));
        } else {
            uchar old_v = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD8, uint(old_v), uint(addr_reg), 0u, int(pending_off)));
            fe_emit(st, encode_insn(eff_alu, uint(old_v), uint(old_v), uint(rhs.reg), 0));
            fe_emit_int_narrow(st, old_v, cur_ty);
            fe_emit(st, encode_insn(OP_STORE8, uint(addr_reg), uint(old_v), 0u, int(pending_off)));
        }
    } else if (use_idx_store) {
        if (eff_alu == 0u) {
            fe_emit(st, encode_insn(OP_STORE_IDX64, uint(addr_reg), uint(idx_reg), uint(rhs.reg), 0));
        } else {
            uchar old_v = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD_IDX64, uint(old_v), uint(addr_reg), uint(idx_reg), 0));
            fe_emit(st, encode_insn(eff_alu, uint(old_v), uint(old_v), uint(rhs.reg), 0));
            fe_emit_int_narrow(st, old_v, cur_ty);
            fe_emit(st, encode_insn(OP_STORE_IDX64, uint(addr_reg), uint(idx_reg), uint(old_v), 0));
        }
    } else if (fe_ty_is_aggregate(cur_ty)) {
        if (eff_alu != 0u) { fe_set_err(st, ERR_TYPE_MISMATCH, assign_pos); return; }
        uint sz = fe_type_byte_size(cur_ty, structs, enums);
        fe_emit_memcpy_qwords(st, addr_reg, pending_off, rhs.reg, 0u, sz);
    } else {
        if (eff_alu == 0u) {
            fe_emit(st, encode_insn(OP_STORE64, uint(addr_reg), uint(rhs.reg), 0u, int(pending_off)));
        } else {
            uchar old_v = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(old_v), uint(addr_reg), 0u, int(pending_off)));
            fe_emit(st, encode_insn(eff_alu, uint(old_v), uint(old_v), uint(rhs.reg), 0));
            fe_emit_int_narrow(st, old_v, cur_ty);
            fe_emit(st, encode_insn(OP_STORE64, uint(addr_reg), uint(old_v), 0u, int(pending_off)));
        }
    }

    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
    return;
}
