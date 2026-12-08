// Look ahead at statement start to find a depth-0 assignment operator (`=`, `+=`, etc.).
// Returns token index of the assignment op, or `0xFFFFFFFFu` if this is not an assignment statement.
inline uint fe_find_stmt_assign(thread const FeState& st, thread uint& out_alu_op) {
    uint p = st.pos;
    uint depth = 0u;
    while (p < st.end_tok) {
        uint k = st.tokens[p].kind;
        if (k == TOK_LPAREN || k == TOK_LBRACKET) {
            depth++;
        } else if (k == TOK_RPAREN || k == TOK_RBRACKET) {
            if (depth == 0u) return 0xFFFFFFFFu;
            depth--;
        } else if (depth == 0u) {
            if (k == TOK_SEMI || k == TOK_LBRACE || k == TOK_RBRACE || k == TOK_FAT_ARROW) {
                return 0xFFFFFFFFu;
            }
            if (fe_is_assign_op(k, out_alu_op)) {
                return p;
            }
        }
        p++;
    }
    return 0xFFFFFFFFu;
}

// Bind a single enum variant payload field (supporting both `x` and `&x` / `&mut x` patterns).
inline void fe_bind_variant_field(
    thread FeState& st,
    uchar           r_scrut,
    uint            field_off,
    TypeDesc        fty,
    uint            bhash,
    uchar           bmut,
    bool            deref_pat,
    uint            temp_reset,
    uint            tok
) {
    if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, tok); return; }
    if (deref_pat) {
        if (fty.kind != FE_TY_REF) { fe_set_err(st, ERR_TYPE_MISMATCH, tok); return; }
        TypeDesc inner = fe_ty_deref(fty);
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        st.local_hash[li] = bhash;
        st.local_reg[li] = lreg;
        st.local_mut[li] = bmut;
        st.local_in_mem[li] = 0;
        st.local_tv[li] = fe_uf_new(st, inner);
        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
        uint safe_top = max(st.local_count, temp_reset);
        st.temp_top = safe_top;
        uchar r_ptr = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_ptr), uint(r_scrut), 0u, int(field_off)));
        if (fe_ty_is_aggregate(inner)) {
            uint sz = fe_type_byte_size(inner, st.structs, st.enums);
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(sz)));
            fe_emit_memcpy_qwords(st, lreg, 0u, r_ptr, 0u, sz);
        } else if (fe_is_addr_taken(st, bhash)) {
            uchar tmp = fe_alloc_temp(st);
            uint ld_op = (inner.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
            fe_emit(st, encode_insn(ld_op, uint(tmp), uint(r_ptr), 0u, 0));
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(tmp), 0u, 0));
            st.local_in_mem[li] = 1;
        } else {
            uint ld_op = (inner.kind == FE_TY_U8) ? OP_LOAD8 : OP_LOAD64;
            fe_emit(st, encode_insn(ld_op, uint(lreg), uint(r_ptr), 0u, 0));
        }
        st.temp_top = safe_top;
        return;
    }
    uint li = st.local_count++;
    uchar lreg = uchar(li);
    st.local_hash[li] = bhash;
    st.local_reg[li] = lreg;
    st.local_mut[li] = bmut;
    st.local_in_mem[li] = 0;
    st.local_tv[li] = fe_uf_new(st, fty);
    if (st.local_count > st.max_regs) st.max_regs = st.local_count;
    uint safe_top = max(st.local_count, temp_reset);
    st.temp_top = safe_top;
    if (fe_ty_is_aggregate(fty)) {
        fe_emit(st, encode_insn(OP_ADD_IMM, uint(lreg), uint(r_scrut), 0u, int(field_off)));
    } else if (fe_is_addr_taken(st, bhash)) {
        uchar tmp = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(r_scrut), 0u, int(field_off)));
        fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
        fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(tmp), 0u, 0));
        st.local_in_mem[li] = 1;
    } else {
        fe_emit(st, encode_insn(OP_LOAD64, uint(lreg), uint(r_scrut), 0u, int(field_off)));
    }
    st.temp_top = safe_top;
}

// Parse `cond {` OR `let Enum::Variant(a, b) = expr {` for `if`, `else if`, `let = if`, `return if`, and `while`.

// Unified enum-variant payload pattern binder: supports `x`, `&x`, `mut x`, `_`, and
// nested tuple patterns `(a, b)` / `&(a, b)` / `(mut a, _)` (shared by `if let`, `while let`,
// qualified `Enum::Var(...)`, and unqualified `Some(...)` match arms).
__attribute__((noinline))
static void fe_bind_variant_payload_pat(
    thread FeState& st,
    thread uint&    pp,
    uint            limit,
    uchar           r_scrut,
    VariantDef      vdef,
    uint            base_temp_floor
) {
    uint bidx = 0u;
    while (pp < limit && st.tokens[pp].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
        if (bidx >= vdef.field_count) { fe_set_err(st, ERR_ARITY_MISMATCH, pp); return; }
        bool deref_pat = false;
        if (st.tokens[pp].kind == TOK_AMP) {
            deref_pat = true;
            pp++;
            if (pp < limit && st.tokens[pp].kind == TOK_KW_MUT) pp++;
        }
        uchar bmut = 0;
        if (pp < limit && st.tokens[pp].kind == TOK_KW_MUT) { bmut = 1; pp++; }
        if (pp < limit && fe_is_underscore(st.tokens[pp])) {
            pp++;
        } else if (pp < limit && st.tokens[pp].kind == TOK_IDENT) {
            fe_bind_variant_field(st, r_scrut, vdef.field_offsets[bidx], vdef.field_tys[bidx],
                                  st.tokens[pp].data, bmut, deref_pat, max(base_temp_floor, st.local_count), pp);
            if (st.error_code != ERR_NONE) return;
            pp++;
        } else if (pp < limit && st.tokens[pp].kind == TOK_LPAREN) {
            TypeDesc ft = vdef.field_tys[bidx];
            uint base_off = vdef.field_offsets[bidx];
            uchar tup_base_reg = r_scrut;
            uint tup_temp_floor = max(base_temp_floor, st.local_count);
            if (ft.kind == FE_TY_REF && fe_ty_deref(ft).kind == FE_TY_TUPLE) {
                ft = fe_ty_deref(ft);
                uint safe_r = max(max(st.temp_top, tup_temp_floor), st.local_count + ft.len);
                if (safe_r >= FE_MAX_REGS) { fe_set_err(st, ERR_REG_OVERFLOW, pp); return; }
                uchar r_tref = uchar(safe_r);
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_tref), uint(r_scrut), 0u, int(base_off)));
                tup_base_reg = r_tref;
                base_off = 0u;
                tup_temp_floor = safe_r + 1u;
                st.temp_top = tup_temp_floor;
                if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
            }
            if (ft.kind != FE_TY_TUPLE) { fe_set_err(st, ERR_TYPE_MISMATCH, pp); return; }
            pp++; // consume `(`
            uint tidx = 0u;
            while (pp < limit && st.tokens[pp].kind != TOK_RPAREN && st.error_code == ERR_NONE) {
                if (tidx >= ft.len) { fe_set_err(st, ERR_ARITY_MISMATCH, pp); return; }
                bool t_deref = false;
                if (st.tokens[pp].kind == TOK_AMP) {
                    t_deref = true;
                    pp++;
                    if (pp < limit && st.tokens[pp].kind == TOK_KW_MUT) pp++;
                }
                uchar tmut = 0;
                if (pp < limit && st.tokens[pp].kind == TOK_KW_MUT) { tmut = 1; pp++; }
                if (pp < limit && fe_is_underscore(st.tokens[pp])) {
                    pp++;
                } else if (pp < limit && st.tokens[pp].kind == TOK_IDENT) {
                    TypeDesc ety = fe_tuple_elem_ty(ft, tidx);
                    uint eoff = base_off + fe_tuple_elem_offset(ft, tidx, st.structs, st.enums);
                    fe_bind_variant_field(st, tup_base_reg, eoff, ety, st.tokens[pp].data, tmut, t_deref,
                                          max(tup_temp_floor, st.local_count), pp);
                    if (st.error_code != ERR_NONE) return;
                    pp++;
                } else {
                    fe_set_err(st, ERR_SYNTAX, pp);
                    return;
                }
                tidx++;
                if (pp < limit && st.tokens[pp].kind == TOK_COMMA) pp++;
            }
            if (st.error_code != ERR_NONE) return;
            if (tidx != ft.len || pp >= limit || st.tokens[pp].kind != TOK_RPAREN) {
                fe_set_err(st, ERR_SYNTAX, pp);
                return;
            }
            pp++; // consume `)`
            st.temp_top = max(base_temp_floor, st.local_count);
        } else {
            fe_set_err(st, ERR_SYNTAX, pp);
            return;
        }
        bidx++;
        if (pp < limit && st.tokens[pp].kind == TOK_COMMA) pp++;
    }
    if (st.error_code != ERR_NONE) return;
    if (bidx != vdef.field_count || pp >= limit || st.tokens[pp].kind != TOK_RPAREN) {
        fe_set_err(st, (bidx != vdef.field_count) ? ERR_ARITY_MISMATCH : ERR_SYNTAX, pp);
        return;
    }
    pp++; // consume `)`
}

// Caller MUST save `saved_locals = uchar(st.local_count)` BEFORE calling this helper!
// Consumes the opening `{` and returns `false_jmp_pc` (OP_JZ to jump past the body on mismatch/false).
__attribute__((noinline))
static uint fe_parse_cond_or_let(thread FeState& st, uint kw_tok) {
    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_LET) {
        st.pos++; // consume `let`
        uint pat_start = st.pos;
        uint p = pat_start;
        uint pdepth = 0u;
        uint eq_pos = 0xFFFFFFFFu;
        while (p < st.end_tok) {
            uint pk = st.tokens[p].kind;
            if (pk == TOK_LPAREN || pk == TOK_LBRACKET) pdepth++;
            else if (pk == TOK_RPAREN || pk == TOK_RBRACKET) {
                if (pdepth == 0u) break;
                pdepth--;
            } else if (pdepth == 0u) {
                if (pk == TOK_EQ) { eq_pos = p; break; }
                if (pk == TOK_LBRACE || pk == TOK_SEMI) break;
            }
            p++;
        }
        if (eq_pos == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_SYNTAX, pat_start);
            return 0u;
        }

        // Evaluate scrutinee expression first (stops at `{`)
        st.pos = eq_pos + 1u;
        FeVal scrut = fe_parse_expr(st, true);
        if (st.error_code != ERR_NONE) return 0u;
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_LBRACE) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return 0u;
        }
        uint body_start = st.pos + 1u;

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
        if (scrut_ty.kind != FE_TY_ENUM) {
            fe_set_err(st, ERR_TYPE_MISMATCH, pat_start);
            return 0u;
        }

        // Resolve pattern variant (`Enum::Variant` or unqualified `Variant` in `scrut_ty`)
        uint pp = pat_start;
        uint vidx = 0xFFFFFFFFu;
        if (pp + 2u < eq_pos && st.tokens[pp].kind == TOK_IDENT &&
            st.tokens[pp + 1u].kind == TOK_COLON_COLON && st.tokens[pp + 2u].kind == TOK_IDENT) {
            uint mangled = fnv1a_combine(st.tokens[pp].data, st.tokens[pp + 2u].data);
            vidx = fe_sym_lookup(st.variant_sym_hashes, st.variant_sym_ids, st.params.variant_sym_mask, mangled);
            pp += 3u;
        } else if (pp < eq_pos && st.tokens[pp].kind == TOK_IDENT) {
            EnumDef edef = st.enums[scrut_ty.id];
            uint vh = st.tokens[pp].data;
            for (uint vi = 0u; vi < edef.variant_count; vi++) {
                if (st.variants[edef.variant_start + vi].name_hash == vh) {
                    vidx = edef.variant_start + vi;
                    break;
                }
            }
            pp++;
        } else {
            fe_set_err(st, ERR_SYNTAX, pat_start);
            return 0u;
        }

        if (vidx == 0xFFFFFFFFu) {
            fe_set_err(st, ERR_UNKNOWN_VARIANT, pat_start);
            return 0u;
        }
        VariantDef vdef = st.variants[vidx];
        if (vdef.enum_id != scrut_ty.id) {
            fe_set_err(st, ERR_TYPE_MISMATCH, pat_start);
            return 0u;
        }

        // Preserve scrutinee pointer above all newly bound pattern locals (including nested tuples)!
        uint safe_scrut_slot = max(st.temp_top, st.local_count + max(vdef.field_count, 8u));
        if (safe_scrut_slot >= FE_MAX_REGS) {
            fe_set_err(st, ERR_REG_OVERFLOW, pat_start);
            return 0u;
        }
        uchar r_scrut = uchar(safe_scrut_slot);
        if (scrut_val_reg != r_scrut) {
            fe_emit(st, encode_insn(OP_MOV, uint(r_scrut), uint(scrut_val_reg), 0u, 0));
        }
        st.temp_top = safe_scrut_slot + 1u;
        if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

        uchar r_tag = fe_alloc_temp(st);
        uchar r_exp = fe_alloc_temp(st);
        uchar r_cmp = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_tag), uint(r_scrut), 0u, 0));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(vdef.tag)));
        fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_tag), uint(r_exp), 0));
        uint false_jmp = st.pc;
        fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
        st.temp_top = safe_scrut_slot + 1u;

        // Bind destructured payload fields in `then` / `while` body scope
        if (pp < eq_pos && st.tokens[pp].kind == TOK_LPAREN) {
            pp++; // consume `(`
            fe_bind_variant_payload_pat(st, pp, eq_pos, r_scrut, vdef, safe_scrut_slot + 1u);
            if (st.error_code != ERR_NONE) return 0u;
        } else if (vdef.field_count != 0u) {
            fe_set_err(st, ERR_ARITY_MISMATCH, pat_start);
            return 0u;
        }
        st.pos = body_start;
        return false_jmp;
    }

    // Regular boolean condition `cond {`
    FeVal cond = fe_parse_expr(st, true);
    if (st.error_code != ERR_NONE) return 0u;
    if (fe_ty_is_aggregate(cond.ty)) {
        fe_set_err(st, ERR_TYPE_MISMATCH, kw_tok);
        return 0u;
    }
    uint false_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(cond.reg), 0u, 0u, 0));
    if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_LBRACE) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return 0u;
    }
    st.pos++; // consume `{`
    return false_jmp;
}

// Check if `st.pos` is a standalone call `cl(args...)` to a block-body closure (`is_block != 0`)
// followed by `;` or `}`; if so, evaluate args, bind params, push `FE_CTRL_CLOSURE_INLINE`, and return true!
__attribute__((noinline))
static bool fe_try_enter_block_closure(
    thread FeState&     st,
    thread FeCtrlFrame* ctrl_stack,
    thread uint&        ctrl_top,
    uchar               target_reg,
    uchar               target_tv,
    uchar               is_tail,
    uchar               expect_semi,
    uchar               slot_reg,
    uchar               flags
) {
    if (st.pos + 1u >= st.end_tok || st.tokens[st.pos].kind != TOK_IDENT ||
        st.tokens[st.pos + 1u].kind != TOK_LPAREN) {
        return false;
    }
    int cl_idx = fe_find_closure(st, st.tokens[st.pos].data);
    if (cl_idx < 0) return false;
    FeClosureDef cl = st.closures[cl_idx];
    if (cl.is_block == 0u) return false;

    // Scan matching `)` to confirm this is a complete call statement/RHS (followed by `;` or `}`)
    uint p = st.pos + 2u;
    uint depth = 1u;
    while (p < st.end_tok && depth > 0u) {
        uint pk = st.tokens[p].kind;
        if (pk == TOK_LPAREN || pk == TOK_LBRACKET || pk == TOK_LBRACE) depth++;
        else if (pk == TOK_RPAREN || pk == TOK_RBRACKET || pk == TOK_RBRACE) depth--;
        p++;
    }
    if (depth != 0u) return false;
    uint after_call = p;
    if (after_call < st.end_tok && st.tokens[after_call].kind != TOK_SEMI && st.tokens[after_call].kind != TOK_RBRACE) {
        return false;
    }

    if (ctrl_top >= FE_MAX_CTRL_STACK || st.local_count + cl.param_count > FE_MAX_LOCALS) {
        fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
        return true;
    }

    // Evaluate arguments starting above `st.local_count + cl.param_count` so no arg register overlaps param slots!
    uchar saved_locals = uchar(st.local_count);
    uint arg_floor = st.local_count + cl.param_count;
    st.temp_top = arg_floor;
    if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

    FeVal cargs[FE_MAX_CLOSURE_PARAMS];
    uint argc = 0u;
    st.pos += 2u; // consume `cl (`
    if (st.pos < st.end_tok && st.tokens[st.pos].kind != TOK_RPAREN) {
        while (st.pos < st.end_tok && st.error_code == ERR_NONE) {
            if (argc >= cl.param_count) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos); return true; }
            FeVal av = fe_parse_expr(st, false);
            if (st.error_code != ERR_NONE) return true;
            TypeDesc expected = cl.param_tys[argc];
            if (expected.kind != FE_TY_UNKNOWN) {
                TypeDesc merged = expected;
                if (!fe_check_assignable(expected, av.ty, merged)) {
                    fe_set_err(st, fe_is_mut_mismatch(expected, av.ty) ? ERR_IMMUTABLE_ASSIGN : ERR_TYPE_MISMATCH, st.pos);
                    return true;
                }
                av = fe_coerce_to_slice(st, expected, av, max(st.temp_top, arg_floor));
                av.ty = expected;
            }
            if (uint(av.reg) < arg_floor) {
                uchar copy_r = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_MOV, uint(copy_r), uint(av.reg), 0u, 0));
                av.reg = copy_r;
            }
            cargs[argc++] = av;
            arg_floor = max(arg_floor, uint(av.reg) + 1u);
            st.temp_top = arg_floor;
            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_COMMA) {
                st.pos++;
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) break;
            } else {
                break;
            }
        }
    }
    if (st.error_code != ERR_NONE) return true;
    if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_RPAREN) {
        fe_set_err(st, ERR_SYNTAX, st.pos);
        return true;
    }
    st.pos++; // consume `)`
    if (argc != cl.param_count) {
        fe_set_err(st, ERR_ARITY_MISMATCH, st.pos);
        return true;
    }

    // Bind closure params into fresh local slots `saved_locals..saved_locals + argc`
    for (uint pi = 0u; pi < argc; pi++) {
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        FeVal av = cargs[pi];
        st.local_hash[li] = cl.param_hashes[pi];
        st.local_reg[li] = lreg;
        st.local_mut[li] = cl.param_mut[pi];
        st.local_in_mem[li] = 0;
        st.local_tv[li] = fe_uf_new(st, av.ty);
        if (fe_ty_is_aggregate(av.ty) && cl.param_mut[pi] != 0) {
            uint sz = fe_type_byte_size(av.ty, st.structs, st.enums);
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, int(sz)));
            fe_emit_memcpy_qwords(st, lreg, 0u, av.reg, 0u, sz);
        } else if (!fe_ty_is_aggregate(av.ty) && cl.param_hashes[pi] != 0u && fe_is_addr_taken(st, cl.param_hashes[pi])) {
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(av.reg), 0u, 0));
            st.local_in_mem[li] = 1;
        } else {
            fe_emit(st, encode_insn(OP_MOV, uint(lreg), uint(av.reg), 0u, 0));
        }
    }
    if (st.local_count > st.max_regs) st.max_regs = st.local_count;
    st.temp_top = st.local_count;

    FeCtrlFrame cf;
    cf.kind = FE_CTRL_CLOSURE_INLINE;
    cf.saved_locals = saved_locals;
    cf.is_tail = is_tail;
    cf.target_reg = target_reg;
    cf.target_tv = target_tv;
    cf.expect_semi = expect_semi;
    cf.aux_reg = 0;
    cf.aux_reg2 = 0xFF;
    cf.slot_reg = slot_reg;
    cf.flags = flags;
    cf.loop_start_pc = 0u;
    cf.false_jmp_pc = 0xFFFFFFFFu;
    cf.aux_u32 = after_call;
    cf.aux_u32_2 = st.end_tok;
    cf.covered_mask = 0u;
    ctrl_stack[ctrl_top++] = cf;

    st.pos = cl.body_start;
    st.end_tok = cl.body_end;
    return true;
}

// Parse & emit equality/range test (or record local binding) for one scalar/aggregate field
// sub-pattern inside a `match` tuple, named-struct, or tuple-struct pattern.
__attribute__((noinline))
static void fe_match_subpat(
    thread FeState&  st,
    uchar            r_scrut,
    uint             field_off,
    TypeDesc         fty,
    thread bool&     has_test,
    thread uchar&    r_cmp,
    thread bool&     all_irrefutable,
    thread uint*     bind_hashes,
    thread uchar*    bind_mut,
    thread uint*     bind_offs,
    thread TypeDesc* bind_tys,
    thread uint&     bind_count
) {
    if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
    Token t = st.tokens[st.pos];
    // Optional `@` subpattern binding: `[mut] ident @ <subpat>`
    if (t.kind == TOK_KW_MUT && st.pos + 2u < st.end_tok &&
        st.tokens[st.pos + 1u].kind == TOK_IDENT && st.tokens[st.pos + 2u].kind == TOK_AT) {
        if (bind_count < 16u) {
            bind_hashes[bind_count] = st.tokens[st.pos + 1u].data;
            bind_mut[bind_count] = 1;
            bind_offs[bind_count] = field_off;
            bind_tys[bind_count] = fty;
            bind_count++;
        }
        st.pos += 3u;
        if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        t = st.tokens[st.pos];
    } else if (t.kind == TOK_IDENT && st.pos + 1u < st.end_tok && st.tokens[st.pos + 1u].kind == TOK_AT) {
        if (bind_count < 16u) {
            bind_hashes[bind_count] = t.data;
            bind_mut[bind_count] = 0;
            bind_offs[bind_count] = field_off;
            bind_tys[bind_count] = fty;
            bind_count++;
        }
        st.pos += 2u;
        if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        t = st.tokens[st.pos];
    }
    if (fe_is_underscore(t)) {
        st.pos++;
        return;
    }

    // Literal / range / negative int / char / bool sub-pattern
    if (fe_is_int_tok(t.kind) || t.kind == TOK_MINUS || t.kind == TOK_CHAR ||
        t.kind == TOK_KW_TRUE || t.kind == TOK_KW_FALSE) {
        all_irrefutable = false;
        uchar r_val = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_val), uint(r_scrut), 0u, int(field_off)));
        uchar r_lo = fe_alloc_temp(st);
        bool is_bool_lit = false;
        if (t.kind == TOK_MINUS) {
            st.pos++;
            if (st.pos >= st.end_tok || !fe_is_int_tok(st.tokens[st.pos].kind)) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
            fe_emit_const_i64(st, r_lo, st.tokens[st.pos].data, st.tok_hi32[st.pos]);
            fe_emit(st, encode_insn(OP_NEG, uint(r_lo), uint(r_lo), 0u, 0));
            st.pos++;
        } else if (fe_is_int_tok(t.kind)) {
            fe_emit_const_i64(st, r_lo, t.data, st.tok_hi32[st.pos]);
            st.pos++;
        } else if (t.kind == TOK_CHAR) {
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, int(t.data)));
            st.pos++;
        } else {
            is_bool_lit = true;
            fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_lo), 0u, 0u, (t.kind == TOK_KW_TRUE) ? 1 : 0));
            st.pos++;
        }
        uchar r_sub = fe_alloc_temp(st);
        if (!is_bool_lit && st.pos < st.end_tok &&
            (st.tokens[st.pos].kind == TOK_DOT_DOT_EQ || st.tokens[st.pos].kind == TOK_DOT_DOT)) {
            bool is_incl = (st.tokens[st.pos].kind == TOK_DOT_DOT_EQ);
            st.pos++;
            if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
            Token ht = st.tokens[st.pos];
            uchar r_hi = fe_alloc_temp(st);
            if (ht.kind == TOK_MINUS) {
                st.pos++;
                if (st.pos >= st.end_tok || !fe_is_int_tok(st.tokens[st.pos].kind)) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
                fe_emit_const_i64(st, r_hi, st.tokens[st.pos].data, st.tok_hi32[st.pos]);
                fe_emit(st, encode_insn(OP_NEG, uint(r_hi), uint(r_hi), 0u, 0));
                st.pos++;
            } else if (fe_is_int_tok(ht.kind)) {
                fe_emit_const_i64(st, r_hi, ht.data, st.tok_hi32[st.pos]);
                st.pos++;
            } else if (ht.kind == TOK_CHAR) {
                fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_hi), 0u, 0u, int(ht.data)));
                st.pos++;
            } else if (ht.kind == TOK_IDENT) {
                uint hcid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, ht.data);
                if (hcid == 0xFFFFFFFFu || st.consts[hcid].ty_kind == FE_TY_TYPE_ALIAS ||
                    st.consts[hcid].ty_kind == FE_TY_ARRAY || st.consts[hcid].ty_kind == FE_TY_STR ||
                    st.consts[hcid].ty_kind == FE_TY_SLICE) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    return;
                }
                fe_emit_const_i64(st, r_hi, st.consts[hcid].val_lo, st.consts[hcid].val_hi);
                st.pos++;
            } else {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                return;
            }
            bool is_u = (fty.kind == FE_TY_U64 || fty.kind == FE_TY_U32 || fty.kind == FE_TY_U8);
            uint op_ge = is_u ? OP_UGE : OP_GE;
            uint op_hi = is_incl ? (is_u ? OP_ULE : OP_LE) : (is_u ? OP_ULT : OP_LT);
            uchar r_c1 = fe_alloc_temp(st);
            uchar r_c2 = fe_alloc_temp(st);
            fe_emit(st, encode_insn(op_ge, uint(r_c1), uint(r_val), uint(r_lo), 0));
            fe_emit(st, encode_insn(op_hi, uint(r_c2), uint(r_val), uint(r_hi), 0));
            fe_emit(st, encode_insn(OP_BIT_AND, uint(r_sub), uint(r_c1), uint(r_c2), 0));
        } else {
            fe_emit(st, encode_insn(OP_EQ, uint(r_sub), uint(r_val), uint(r_lo), 0));
        }
        if (!has_test) {
            r_cmp = r_sub;
            has_test = true;
        } else {
            fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cmp), uint(r_cmp), uint(r_sub), 0));
        }
        return;
    }

    // Unit enum variant `Enum::Variant` sub-pattern inside struct/tuple
    if (fty.kind == FE_TY_ENUM && (t.kind == TOK_IDENT || t.kind == TOK_KW_SELF_TY) &&
        st.pos + 2u < st.end_tok && st.tokens[st.pos + 1u].kind == TOK_COLON_COLON &&
        st.tokens[st.pos + 2u].kind == TOK_IDENT) {
        uint eid = (t.kind == TOK_KW_SELF_TY)
            ? ((st.self_ty.kind == FE_TY_ENUM) ? st.self_ty.id : 0xFFFFFFFFu)
            : fe_sym_lookup(st.enum_sym_hashes, st.enum_sym_ids, st.params.enum_sym_mask, t.data);
        if (eid != fty.id) { fe_set_err(st, ERR_TYPE_MISMATCH, st.pos); return; }
        uint vhash = st.tokens[st.pos + 2u].data;
        uint vkey = fnv1a_combine(st.enums[eid].name_hash, vhash);
        uint vidx = fe_sym_lookup(st.variant_sym_hashes, st.variant_sym_ids, st.params.variant_sym_mask, vkey);
        if (vidx == 0xFFFFFFFFu) { fe_set_err(st, ERR_UNKNOWN_VARIANT, st.pos + 2u); return; }
        VariantDef vd = st.variants[vidx];
        if (vd.field_count != 0u) { fe_set_err(st, ERR_ARITY_MISMATCH, st.pos + 2u); return; }
        all_irrefutable = false;
        uchar r_val = fe_alloc_temp(st);
        uchar r_exp = fe_alloc_temp(st);
        uchar r_sub = fe_alloc_temp(st);
        fe_emit(st, encode_insn(OP_LOAD64, uint(r_val), uint(r_scrut), 0u, int(field_off)));
        fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_exp), 0u, 0u, int(vd.tag)));
        fe_emit(st, encode_insn(OP_EQ, uint(r_sub), uint(r_val), uint(r_exp), 0));
        if (!has_test) { r_cmp = r_sub; has_test = true; }
        else { fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cmp), uint(r_cmp), uint(r_sub), 0)); }
        st.pos += 3u;
        return;
    }

    // Scalar `const` (or `CONST..=HI`) sub-pattern vs `[mut] ident` variable binding
    uchar bmut = 0;
    if (t.kind == TOK_KW_MUT) {
        bmut = 1;
        st.pos++;
        if (st.pos >= st.end_tok) { fe_set_err(st, ERR_SYNTAX, st.pos); return; }
        t = st.tokens[st.pos];
    }
    if (t.kind == TOK_IDENT) {
        if (bmut == 0) {
            uint cid = fe_sym_lookup(st.const_sym_hashes, st.const_sym_ids, st.params.const_sym_mask, t.data);
            if (cid != 0xFFFFFFFFu && st.consts[cid].ty_kind != FE_TY_TYPE_ALIAS &&
                st.consts[cid].ty_kind != FE_TY_ARRAY && st.consts[cid].ty_kind != FE_TY_STR &&
                st.consts[cid].ty_kind != FE_TY_SLICE) {
                all_irrefutable = false;
                ConstDef cd = st.consts[cid];
                uchar r_val = fe_alloc_temp(st);
                uchar r_lo = fe_alloc_temp(st);
                uchar r_sub = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_LOAD64, uint(r_val), uint(r_scrut), 0u, int(field_off)));
                fe_emit_const_i64(st, r_lo, cd.val_lo, cd.val_hi);
                fe_emit(st, encode_insn(OP_EQ, uint(r_sub), uint(r_val), uint(r_lo), 0));
                if (!has_test) { r_cmp = r_sub; has_test = true; }
                else { fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cmp), uint(r_cmp), uint(r_sub), 0)); }
                st.pos++;
                return;
            }
        }
        if (bind_count >= 16u) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        bind_hashes[bind_count] = t.data;
        bind_mut[bind_count] = bmut;
        bind_offs[bind_count] = field_off;
        bind_tys[bind_count] = fty;
        bind_count++;
        st.pos++;
        return;
    }
    fe_set_err(st, ERR_SYNTAX, st.pos);
}

// Emit local variable bindings recorded by a `match` tuple/struct pattern.
__attribute__((noinline))
static void fe_emit_pat_binds(
    thread FeState&       st,
    uchar                 r_scrut,
    thread const uint*    bind_hashes,
    thread const uchar*   bind_mut,
    thread const uint*    bind_offs,
    thread const TypeDesc* bind_tys,
    uint                  bind_count,
    uint                  err_tok
) {
    for (uint bi = 0u; bi < bind_count && st.error_code == ERR_NONE; bi++) {
        if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, err_tok); return; }
        uint li = st.local_count++;
        uchar lreg = uchar(li);
        TypeDesc fty = bind_tys[bi];
        st.local_hash[li] = bind_hashes[bi];
        st.local_reg[li] = lreg;
        st.local_mut[li] = bind_mut[bi];
        st.local_in_mem[li] = 0;
        st.local_tv[li] = fe_uf_new(st, fty);
        if (st.local_count > st.max_regs) st.max_regs = st.local_count;
        st.temp_top = st.local_count;
        if (fe_ty_is_aggregate(fty)) {
            fe_emit(st, encode_insn(OP_ADD_IMM, uint(lreg), uint(r_scrut), 0u, int(bind_offs[bi])));
        } else if (fe_is_addr_taken(st, bind_hashes[bi])) {
            uchar tmp = fe_alloc_temp(st);
            fe_emit(st, encode_insn(OP_LOAD64, uint(tmp), uint(r_scrut), 0u, int(bind_offs[bi])));
            fe_emit(st, encode_insn(OP_ALLOCA, uint(lreg), 0u, 0u, 8));
            fe_emit(st, encode_insn(OP_STORE64, uint(lreg), uint(tmp), 0u, 0));
            st.local_in_mem[li] = 1;
            st.temp_top = st.local_count;
        } else {
            fe_emit(st, encode_insn(OP_LOAD64, uint(lreg), uint(r_scrut), 0u, int(bind_offs[bi])));
        }
    }
}

