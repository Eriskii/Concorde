// ============================================================================
// Frontend Statement Helpers: `}` Frame Terminator & `return` Statement
// ============================================================================

__attribute__((noinline)) static void fe_stmt_rbrace(
    thread FeState& st,
    thread FeCtrlCtx& ctx
) {
    st.pos++;
    uint cur_idx = ctx.ctrl_top - 1u;
    FeCtrlFrame frame = ctx.ctrl_stack[cur_idx];
    st.local_count = uint(frame.saved_locals);
    st.temp_top = st.local_count;
    fe_reclaim_uf(st, ctx.ctrl_stack, ctx.ctrl_top);

    if (frame.kind == FE_CTRL_FN) {
        ctx.ctrl_top--;
        bool ends_with_ret = (st.pc > 0u) && (
            ((st.out_code[st.code_base + st.pc - 1u] & 0xFFUL) == OP_RET) ||
            ((st.out_code[st.code_base + st.pc - 1u] & 0xFFUL) == OP_RET_VOID)
        );
        if (!ends_with_ret) {
            fe_emit(st, encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0));
        }
    } else if (frame.kind == FE_CTRL_BLOCK) {
        if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
            fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
        }
        ctx.ctrl_top--;
        if (frame.expect_semi != 0 && st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_SEMI) {
            st.pos++;
        }
    } else if (frame.kind == FE_CTRL_CLOSURE_INLINE) {
        uint wi = 0u;
        for (uint ei = 0u; ei < ctx.if_end_top; ei++) {
            if (ctx.if_end_patches[ei].ctrl_idx == cur_idx) {
                fe_patch_jmp(st, ctx.if_end_patches[ei].jmp_pc, st.pc);
            } else {
                ctx.if_end_patches[wi++] = ctx.if_end_patches[ei];
            }
        }
        ctx.if_end_top = wi;
        if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
            fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
        }
        st.pos = frame.aux_u32;
        st.end_tok = frame.aux_u32_2;
        ctx.ctrl_top--;
        if (frame.expect_semi != 0 && st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_SEMI) {
            st.pos++;
        }
    } else if (frame.kind == FE_CTRL_MATCH_ARM) {
        uint parent_match = frame.aux_u32;
        if (ctx.if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        FePatchItem ep;
        ep.ctrl_idx = parent_match;
        ep.jmp_pc = st.pc;
        ctx.if_end_patches[ctx.if_end_top++] = ep;
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
        if (frame.false_jmp_pc != 0xFFFFFFFFu) {
            fe_patch_jmp(st, frame.false_jmp_pc, st.pc);
        }
        if (frame.aux_u32_2 != 0xFFFFFFFFu) {
            fe_patch_jmp(st, frame.aux_u32_2, st.pc);
        }
        ctx.ctrl_top--;
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_COMMA) st.pos++;
    } else if (frame.kind == FE_CTRL_WHILE || frame.kind == FE_CTRL_LOOP || frame.kind == FE_CTRL_FOR) {
        if (frame.kind == FE_CTRL_FOR) {
            // Patch all `continue` jumps to step_pc (increment `i += 1`)!
            uint step_pc = st.pc;
            uint cwi = 0u;
            for (uint ci = 0u; ci < ctx.cont_top; ci++) {
                if (ctx.cont_patches[ci].ctrl_idx == cur_idx) {
                    fe_patch_jmp(st, ctx.cont_patches[ci].jmp_pc, step_pc);
                } else {
                    ctx.cont_patches[cwi++] = ctx.cont_patches[ci];
                }
            }
            ctx.cont_top = cwi;
            if (frame.aux_reg != 0xFF) {
                if ((frame.flags & 8) != 0) {
                    fe_emit(st, encode_insn(OP_ADD, uint(frame.aux_reg), uint(frame.aux_reg), uint(frame.aux_reg2), 0));
                } else if ((frame.flags & 32) != 0) {
                    fe_emit(st, encode_insn(OP_ADD_IMM, uint(frame.aux_reg), uint(frame.aux_reg), 0u, -1));
                } else {
                    fe_emit(st, encode_insn(OP_ADD_IMM, uint(frame.aux_reg), uint(frame.aux_reg), 0u, 1));
                }
            }
            if ((frame.flags & 16) != 0 && frame.slot_reg != 0xFF) {
                fe_emit(st, encode_insn(OP_ADD_IMM, uint(frame.slot_reg), uint(frame.slot_reg), 0u, 1));
            }
        }

        int back_rel = int(frame.loop_start_pc) - int(st.pc);
        fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, back_rel));
        if (frame.kind == FE_CTRL_WHILE || frame.kind == FE_CTRL_FOR) {
            fe_patch_jmp(st, frame.false_jmp_pc, st.pc);
        }

        uint wi = 0u;
        for (uint bi = 0u; bi < ctx.break_top; bi++) {
            if (ctx.break_patches[bi].ctrl_idx == cur_idx) {
                fe_patch_jmp(st, ctx.break_patches[bi].jmp_pc, st.pc);
            } else {
                ctx.break_patches[wi++] = ctx.break_patches[bi];
            }
        }
        ctx.break_top = wi;
        if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
            fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
        }
        ctx.ctrl_top--;
        if (frame.expect_semi != 0 && st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_SEMI) {
            st.pos++;
        }
    } else if (frame.kind == FE_CTRL_IF) {
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_ELSE) {
            if (ctx.if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
            FePatchItem ep;
            ep.ctrl_idx = cur_idx;
            ep.jmp_pc = st.pc;
            ctx.if_end_patches[ctx.if_end_top++] = ep;
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
            fe_patch_jmp(st, frame.false_jmp_pc, st.pc);
            st.pos++; // consume `else`

            if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_IF) {
                uint eif_tok = st.pos;
                st.pos++; // consume `if`
                uchar pre_if_locals = uchar(st.local_count);
                uint new_false = fe_parse_cond_or_let(st, eif_tok);
                if (st.error_code != ERR_NONE) return;
                ctx.ctrl_stack[cur_idx].false_jmp_pc = new_false;
                ctx.ctrl_stack[cur_idx].saved_locals = pre_if_locals;
            } else {
                if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_LBRACE) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    return;
                }
                st.pos++; // consume `{`
                ctx.ctrl_stack[cur_idx].kind = FE_CTRL_ELSE;
                ctx.ctrl_stack[cur_idx].saved_locals = uchar(st.local_count);
            }
        } else {
            fe_patch_jmp(st, frame.false_jmp_pc, st.pc);
            uint wi = 0u;
            for (uint ei = 0u; ei < ctx.if_end_top; ei++) {
                if (ctx.if_end_patches[ei].ctrl_idx == cur_idx) {
                    fe_patch_jmp(st, ctx.if_end_patches[ei].jmp_pc, st.pc);
                } else {
                    ctx.if_end_patches[wi++] = ctx.if_end_patches[ei];
                }
            }
            ctx.if_end_top = wi;
            if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
                fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
            }
            ctx.ctrl_top--;
            if (frame.expect_semi != 0 && st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_SEMI) {
                st.pos++;
            }
        }
    } else if (frame.kind == FE_CTRL_ELSE) {
        uint wi = 0u;
        for (uint ei = 0u; ei < ctx.if_end_top; ei++) {
            if (ctx.if_end_patches[ei].ctrl_idx == cur_idx) {
                fe_patch_jmp(st, ctx.if_end_patches[ei].jmp_pc, st.pc);
            } else {
                ctx.if_end_patches[wi++] = ctx.if_end_patches[ei];
            }
        }
        ctx.if_end_top = wi;
        if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
            fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
        }
        ctx.ctrl_top--;
        if (frame.expect_semi != 0 && st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_SEMI) {
            st.pos++;
        }
    }

}

__attribute__((noinline)) static void fe_stmt_return(
    thread FeState& st,
    thread FeCtrlCtx& ctx
) {
    uint ret_tok = st.pos;
    st.pos++;

    // Check if returning from inside an inline block-body closure!
    int cl_ctrl_idx = -1;
    for (uint ci = 0u; ci < ctx.ctrl_top; ci++) {
        if (ctx.ctrl_stack[ci].kind == FE_CTRL_CLOSURE_INLINE) cl_ctrl_idx = int(ci);
    }

    if (st.pos < st.end_tok && (st.tokens[st.pos].kind == TOK_SEMI || st.tokens[st.pos].kind == TOK_RBRACE)) {
        if (cl_ctrl_idx >= 0) {
            if (ctx.if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, ret_tok); return; }
            FePatchItem ep;
            ep.ctrl_idx = uint(cl_ctrl_idx);
            ep.jmp_pc = st.pc;
            ctx.if_end_patches[ctx.if_end_top++] = ep;
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
        } else {
            fe_emit(st, encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0));
        }
        if (st.tokens[st.pos].kind == TOK_SEMI) st.pos++;
    } else if (cl_ctrl_idx < 0 && st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_IF) {
        uint if_tok = st.pos;
        st.pos++; // consume `if`
        uchar pre_if_locals = uchar(st.local_count);
        uint false_jmp = fe_parse_cond_or_let(st, if_tok);
        if (st.error_code != ERR_NONE) return;
        if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        FeCtrlFrame cf;
        cf.kind = FE_CTRL_IF;
        cf.saved_locals = pre_if_locals;
        cf.is_tail = 1;
        cf.target_reg = 0xFF;
        cf.target_tv = 0xFF;
        cf.expect_semi = 1;
        cf.aux_reg = 0; cf.aux_reg2 = 0xFF; cf.slot_reg = 0xFF; cf.flags = 0;
        cf.loop_start_pc = 0u; cf.false_jmp_pc = false_jmp;
        cf.aux_u32 = 0u; cf.aux_u32_2 = 0u; cf.covered_mask = 0u;
        ctx.ctrl_stack[ctx.ctrl_top++] = cf;
    } else if (cl_ctrl_idx < 0 && st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_MATCH) {
        st.pos++; // consume `match`
        FeVal scrut = fe_parse_expr(st, true);
        if (st.error_code != ERR_NONE) return;
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_LBRACE) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        st.pos++; // consume `{`
        if (st.local_count + 2u >= FE_MAX_LOCALS || ctx.ctrl_top >= FE_MAX_CTRL_STACK) {
            fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
            return;
        }
        uchar saved_locals = uchar(st.local_count);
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
        mf.saved_locals = saved_locals;
        mf.is_tail = 1;
        mf.target_reg = 0xFF;
        mf.target_tv = 0xFF;
        mf.expect_semi = 1;
        mf.aux_reg = r_scrut;
        mf.aux_reg2 = r_tag;
        mf.slot_reg = 0xFF;
        mf.flags = 0;
        mf.loop_start_pc = 0u;
        mf.false_jmp_pc = 0xFFFFFFFFu;
        mf.aux_u32 = scrut_ty.kind;
        mf.aux_u32_2 = scrut_ty.id;
        mf.covered_mask = 0u;
        ctx.ctrl_stack[ctx.ctrl_top++] = mf;
    } else if (cl_ctrl_idx < 0 &&
               ((st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_KW_LOOP) ||
                (st.pos + 3u < st.end_tok && st.tokens[st.pos].kind == TOK_APOSTROPHE &&
                 st.tokens[st.pos + 1u].kind == TOK_IDENT && st.tokens[st.pos + 2u].kind == TOK_COLON &&
                 st.tokens[st.pos + 3u].kind == TOK_KW_LOOP))) {
        if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        uint ret_loop_lbl = 0u;
        if (st.tokens[st.pos].kind == TOK_APOSTROPHE) {
            ret_loop_lbl = st.tokens[st.pos + 1u].data;
            st.pos += 3u;
        }
        st.pos++; // consume `loop`
        if (st.pos >= st.end_tok || st.tokens[st.pos].kind != TOK_LBRACE) {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            return;
        }
        st.pos++; // consume `{`
        FeCtrlFrame lf;
        lf.kind = FE_CTRL_LOOP;
        lf.saved_locals = uchar(st.local_count);
        lf.is_tail = 1;
        lf.target_reg = 0xFF;
        lf.target_tv = 0xFF;
        lf.expect_semi = 1;
        lf.aux_reg = 0; lf.aux_reg2 = 0xFF; lf.slot_reg = 0xFF; lf.flags = 0;
        lf.loop_start_pc = st.pc; lf.false_jmp_pc = 0u;
        lf.aux_u32 = 0u; lf.aux_u32_2 = 0u; lf.covered_mask = ret_loop_lbl;
        ctx.ctrl_stack[ctx.ctrl_top++] = lf;
        return;
    } else if (cl_ctrl_idx < 0 && st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_LBRACE) {
        if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); return; }
        st.pos++; // consume `{`
        FeCtrlFrame bf;
        bf.kind = FE_CTRL_BLOCK;
        bf.saved_locals = uchar(st.local_count);
        bf.is_tail = 1;
        bf.target_reg = 0xFF;
        bf.target_tv = 0xFF;
        bf.expect_semi = 1;
        bf.aux_reg = 0; bf.aux_reg2 = 0xFF; bf.slot_reg = 0xFF; bf.flags = 0;
        bf.loop_start_pc = 0u; bf.false_jmp_pc = 0u;
        bf.aux_u32 = 0u; bf.aux_u32_2 = 0u; bf.covered_mask = 0u;
        ctx.ctrl_stack[ctx.ctrl_top++] = bf;
        return;
    } else if (cl_ctrl_idx < 0 &&
               fe_try_enter_block_closure(st, ctx.ctrl_stack, ctx.ctrl_top, 0xFF, 0xFF, 1, 1, 0xFF, 0)) {
        return;
    } else {
        FeVal rv = fe_parse_expr(st, false);
        if (st.error_code != ERR_NONE) return;
        if (cl_ctrl_idx >= 0) {
            FeCtrlFrame clf = ctx.ctrl_stack[cl_ctrl_idx];
            if (clf.target_reg != 0xFF) {
                if (clf.target_tv != 0xFF) {
                    fe_uf_unify_desc(st, clf.target_tv, rv.ty, ret_tok);
                    if (st.error_code != ERR_NONE) return;
                    rv = fe_coerce_to_slice(st, fe_uf_resolve(st, clf.target_tv), rv, st.temp_top);
                }
                if (fe_ty_is_aggregate(rv.ty) && rv.is_fresh == 0) {
                    uint sz = fe_type_byte_size(rv.ty, st.structs, st.enums);
                    uchar tmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(tmp), 0u, 0u, int(sz)));
                    fe_emit_memcpy_qwords(st, tmp, 0u, rv.reg, 0u, sz);
                    fe_emit(st, encode_insn(OP_MOV, uint(clf.target_reg), uint(tmp), 0u, 0));
                } else if (rv.reg != clf.target_reg) {
                    fe_emit(st, encode_insn(OP_MOV, uint(clf.target_reg), uint(rv.reg), 0u, 0));
                }
            } else if (clf.is_tail != 0) {
                fe_emit_return(st, rv, ret_tok);
            }
            if (ctx.if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, ret_tok); return; }
            FePatchItem ep;
            ep.ctrl_idx = uint(cl_ctrl_idx);
            ep.jmp_pc = st.pc;
            ctx.if_end_patches[ctx.if_end_top++] = ep;
            fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
        } else {
            fe_emit_return(st, rv, ret_tok);
        }
        if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_SEMI) st.pos++;
    }

}
