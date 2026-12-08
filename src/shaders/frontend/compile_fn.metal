kernel void fe_compile_functions(
    device const Token*      tokens             [[buffer(0)]],
    device const uint*       tok_hi32           [[buffer(1)]],
    device const FeFnHeader* fn_headers         [[buffer(2)]],
    device const TypeDesc*   fn_param_tys       [[buffer(3)]],
    device const uint*       scratch_offsets    [[buffer(4)]],
    device const uint*       fn_sym_hashes      [[buffer(5)]],
    device const uint*       fn_sym_ids         [[buffer(6)]],
    device const StructDef*  structs            [[buffer(7)]],
    device const FieldDef*   fields             [[buffer(8)]],
    device const uint*       struct_sym_hashes  [[buffer(9)]],
    device const uint*       struct_sym_ids     [[buffer(10)]],
    device const EnumDef*    enums              [[buffer(11)]],
    device const VariantDef* variants           [[buffer(12)]],
    device const uint*       enum_sym_hashes    [[buffer(13)]],
    device const uint*       enum_sym_ids       [[buffer(14)]],
    device const uint*       variant_sym_hashes [[buffer(15)]],
    device const uint*       variant_sym_ids    [[buffer(16)]],
    device const ConstDef*   consts             [[buffer(17)]],
    device const uint*       const_sym_hashes   [[buffer(18)]],
    device const uint*       const_sym_ids      [[buffer(19)]],
    device const ImplHeader* impls              [[buffer(20)]],
    device ulong*            scratch_code       [[buffer(21)]],
    device FnCompileResult*  results            [[buffer(22)]],
    device const uint*       tok_rodata_off     [[buffer(23)]],
    device const uint*       tok_rodata_len     [[buffer(24)]],
    constant FeParams&       params             [[buffer(25)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= params.num_fns) return;

    FeFnHeader hdr = fn_headers[fid];

    FeState st;
    st.tokens = tokens;
    st.tok_hi32 = tok_hi32;
    st.fn_headers = fn_headers;
    st.fn_param_tys = fn_param_tys;
    st.fn_sym_hashes = fn_sym_hashes;
    st.fn_sym_ids = fn_sym_ids;
    st.structs = structs;
    st.fields = fields;
    st.struct_sym_hashes = struct_sym_hashes;
    st.struct_sym_ids = struct_sym_ids;
    st.enums = enums;
    st.variants = variants;
    st.enum_sym_hashes = enum_sym_hashes;
    st.enum_sym_ids = enum_sym_ids;
    st.variant_sym_hashes = variant_sym_hashes;
    st.variant_sym_ids = variant_sym_ids;
    st.consts = consts;
    st.const_sym_hashes = const_sym_hashes;
    st.const_sym_ids = const_sym_ids;
    st.impls = impls;
    st.tok_rodata_off = tok_rodata_off;
    st.tok_rodata_len = tok_rodata_len;
    st.out_code = scratch_code;
    st.params = params;

    st.self_ty = fe_ty_unknown();
    if (hdr.impl_id != 0xFFFFFFFFu) {
        ImplHeader ih = impls[hdr.impl_id];
        if (ih.target_kind != FE_TY_UNKNOWN) {
            uint tid_id = (ih.target_kind == FE_TY_STRUCT || ih.target_kind == FE_TY_ENUM) ? ih.target_id : 0u;
            st.self_ty = fe_ty_make(ih.target_kind, tid_id, 0u, 0u);
        }
    }
    st.ret_ty = hdr.ret_ty;
    st.hint_ty = fe_ty_unknown();
    st.has_sret = ((hdr.flags & FE_FN_FLAG_HAS_SRET) != 0u) ? 1u : 0u;
    st.ret_byte_size = hdr.ret_byte_size;
    st.sret_reg = uchar(hdr.param_count);

    st.end_tok = hdr.end_tok;
    st.code_base = scratch_offsets[fid];
    st.code_cap = hdr.scratch_cap;
    st.pc = 0u;
    st.pos = hdr.start_tok;
    st.error_code = ERR_NONE;
    st.error_tok = 0u;
    st.local_count = 0u;
    st.temp_top = 0u;
    st.pinned_temp_floor = 0u;
    st.max_regs = 0u;
    st.uf_count = 0u;
    st.addr_taken_count = 0u;
    st.closure_count = 0u;

    uint sig_err = (hdr.flags >> 24) & 0xFFu;
    if (sig_err != ERR_NONE) {
        fe_set_err(st, sig_err, hdr.name_tok);
    }
    if (hdr.body_tok >= hdr.end_tok) {
        fe_set_err(st, ERR_SYNTAX, hdr.start_tok);
    }

    // Mini forward pre-scan of function body to discover address-taken scalar locals (`&x` / `&mut x`),
    // skipping binary bitwise-AND (`expr & y`) where the previous token ends an expression.
    if (st.error_code == ERR_NONE) {
        for (uint q = hdr.body_tok + 1u; q + 1u < hdr.end_tok; q++) {
            if (tokens[q].kind == TOK_AMP) {
                uint pk = tokens[q - 1u].kind;
                bool after_expr = (pk == TOK_IDENT || pk == TOK_INT || pk == TOK_INT_U64 ||
                                   pk == TOK_INT_U32 || pk == TOK_INT_U8 || pk == TOK_INT_I32 ||
                                   pk == TOK_FLOAT || pk == TOK_CHAR || pk == TOK_STRING ||
                                   pk == TOK_KW_TRUE || pk == TOK_KW_FALSE || pk == TOK_KW_SELF_VAL ||
                                   pk == TOK_RPAREN || pk == TOK_RBRACKET);
                if (after_expr) continue;
                uint r = q + 1u;
                if (r < hdr.end_tok && tokens[r].kind == TOK_KW_MUT) r++;
                if (r < hdr.end_tok && (tokens[r].kind == TOK_IDENT || fe_is_self_val(tokens[r]))) {
                    uint h = fe_is_self_val(tokens[r]) ? FE_HASH_SELF : tokens[r].data;
                    if (!fe_is_addr_taken(st, h) && st.addr_taken_count < FE_MAX_ADDR_TAKEN) {
                        st.addr_taken_hashes[st.addr_taken_count++] = h;
                    }
                }
            }
        }
    }

    // Bind function parameters into registers r0..r(param_count-1) (+ hidden sret slot if HAS_SRET).
    if (st.error_code == ERR_NONE) {
        uint p = hdr.name_tok + 1u;
        uint pbase = fid * FE_MAX_FN_PARAMS;
        uint pi = 0u;
        if (p < hdr.body_tok && tokens[p].kind == TOK_LPAREN) {
            p++;
            while (p < hdr.body_tok && tokens[p].kind != TOK_RPAREN) {
                if (st.local_count >= FE_MAX_LOCALS) { fe_set_err(st, ERR_STACK_OVERFLOW, p); break; }

                // Receiver forms: `&self`, `&mut self`, `self`, `mut self`
                bool bound = false;
                if (tokens[p].kind == TOK_AMP && p + 1u < hdr.body_tok) {
                    uint q = p + 1u;
                    bool rmut = false;
                    if (tokens[q].kind == TOK_APOSTROPHE) {
                        q++;
                        if (q < hdr.body_tok && tokens[q].kind == TOK_IDENT) q++;
                    }
                    if (q < hdr.body_tok && tokens[q].kind == TOK_KW_MUT) { rmut = true; q++; }
                    if (q < hdr.body_tok && fe_is_self_val(tokens[q])) {
                        uint li = st.local_count++;
                        st.local_hash[li] = FE_HASH_SELF;
                        st.local_reg[li] = uchar(li);
                        st.local_mut[li] = rmut ? 1 : 0;
                        st.local_in_mem[li] = 0;
                        st.local_tv[li] = fe_uf_new(st, fn_param_tys[pbase + pi]);
                        pi++;
                        p = q + 1u;
                        bound = true;
                    }
                }
                if (!bound && (fe_is_self_val(tokens[p]) ||
                    (tokens[p].kind == TOK_KW_MUT && p + 1u < hdr.body_tok && fe_is_self_val(tokens[p + 1u])))) {
                    uchar is_mut = 0;
                    if (tokens[p].kind == TOK_KW_MUT) { is_mut = 1; p++; }
                    uint li = st.local_count++;
                    st.local_hash[li] = FE_HASH_SELF;
                    st.local_reg[li] = uchar(li);
                    st.local_mut[li] = is_mut;
                    st.local_in_mem[li] = 0;
                    st.local_tv[li] = fe_uf_new(st, fn_param_tys[pbase + pi]);
                    pi++;
                    p++;
                    bound = true;
                }
                if (!bound) {
                    uchar is_mut = 0;
                    if (tokens[p].kind == TOK_KW_MUT) { is_mut = 1; p++; }
                    if (p < hdr.body_tok && (tokens[p].kind == TOK_IDENT || fe_is_underscore(tokens[p]))) {
                        uint li = st.local_count++;
                        st.local_hash[li] = fe_is_underscore(tokens[p]) ? 0u : tokens[p].data;
                        st.local_reg[li] = uchar(li);
                        st.local_mut[li] = is_mut;
                        st.local_in_mem[li] = 0;
                        st.local_tv[li] = fe_uf_new(st, fn_param_tys[pbase + pi]);
                        pi++;
                        p++;
                    }
                    uint pdepth = 0u;
                    while (p < hdr.body_tok) {
                        uint pk = tokens[p].kind;
                        if (pk == TOK_LPAREN || pk == TOK_LBRACKET) pdepth++;
                        else if (pk == TOK_RPAREN || pk == TOK_RBRACKET) {
                            if (pdepth == 0u) break;
                            pdepth--;
                        } else if (pk == TOK_COMMA && pdepth == 0u) {
                            break;
                        }
                        p++;
                    }
                }
                if (p < hdr.body_tok && tokens[p].kind == TOK_COMMA) p++;
                else if (p < hdr.body_tok && tokens[p].kind != TOK_RPAREN) p++;
            }
        }

        // Reserve hidden `sret` parameter slot as an unnamed local so temps never clobber it!
        if (st.has_sret != 0u) {
            if (st.local_count >= FE_MAX_LOCALS) {
                fe_set_err(st, ERR_STACK_OVERFLOW, hdr.start_tok);
            } else {
                uint si = st.local_count++;
                st.sret_reg = uchar(si);
                st.local_hash[si] = 0u;
                st.local_reg[si] = uchar(si);
                st.local_mut[si] = 0;
                st.local_in_mem[si] = 0;
                st.local_tv[si] = 0xFF;
            }
        }

        st.temp_top = st.local_count;
        st.max_regs = st.local_count;

        // Spill address-taken scalar params & copy `mut` by-value aggregate params in prologue!
        uint n_vis_params = hdr.param_count;
        for (uint li = 0u; li < n_vis_params && st.error_code == ERR_NONE; li++) {
            TypeDesc pty = fe_uf_resolve(st, st.local_tv[li]);
            if (!fe_ty_is_aggregate(pty) && st.local_hash[li] != 0u && fe_is_addr_taken(st, st.local_hash[li])) {
                uchar slot = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(slot), 0u, 0u, 8));
                fe_emit(st, encode_insn(OP_STORE64, uint(slot), uint(st.local_reg[li]), 0u, 0));
                fe_emit(st, encode_insn(OP_MOV, uint(st.local_reg[li]), uint(slot), 0u, 0));
                st.local_in_mem[li] = 1;
                st.temp_top = st.local_count;
            } else if (fe_ty_is_aggregate(pty) && st.local_mut[li] != 0) {
                uint sz = fe_type_byte_size(pty, structs, enums);
                uchar copy_buf = fe_alloc_temp(st);
                fe_emit(st, encode_insn(OP_ALLOCA, uint(copy_buf), 0u, 0u, int(sz)));
                fe_emit_memcpy_qwords(st, copy_buf, 0u, st.local_reg[li], 0u, sz);
                fe_emit(st, encode_insn(OP_MOV, uint(st.local_reg[li]), uint(copy_buf), 0u, 0));
                st.temp_top = st.local_count;
            }
        }

        st.pos = hdr.body_tok + 1u;
    }

    FeCtrlCtx ctx;
    ctx.ctrl_top = 0u;
    ctx.break_top = 0u;
    ctx.cont_top = 0u;
    ctx.if_end_top = 0u;

    if (st.error_code == ERR_NONE) {
        FeCtrlFrame fn_frame;
        fn_frame.kind = FE_CTRL_FN;
        fn_frame.saved_locals = uchar(st.local_count);
        fn_frame.is_tail = 1;
        fn_frame.target_reg = 0xFF;
        fn_frame.target_tv = 0xFF;
        fn_frame.expect_semi = 0;
        fn_frame.aux_reg = 0;
        fn_frame.aux_reg2 = 0xFF;
        fn_frame.slot_reg = 0xFF;
        fn_frame.flags = 0;
        fn_frame.loop_start_pc = 0u;
        fn_frame.false_jmp_pc = 0u;
        fn_frame.aux_u32 = 0u;
        fn_frame.aux_u32_2 = 0u;
        fn_frame.covered_mask = 0u;
        ctx.ctrl_stack[ctx.ctrl_top++] = fn_frame;
    }

    // Main iterative statement / control-flow loop
    while (ctx.ctrl_top > 0u && st.pos < st.end_tok && st.error_code == ERR_NONE) {
        st.temp_top = st.local_count;
        uint top_ctrl_idx = ctx.ctrl_top - 1u;


        // --- Special state: positioned inside a `match { ... }` arm dispatcher ---
        if (ctx.ctrl_stack[top_ctrl_idx].kind == FE_CTRL_MATCH) {
            fe_stmt_match_arm(st, ctx);
            continue;
        }

        Token tok = tokens[st.pos];
        uint k = tok.kind;

        if (k == TOK_SEMI) {
            st.pos++;
            continue;
        }

        // --- Closing brace `}`: finish top control-flow frame ---
        if (k == TOK_RBRACE) {
            st.pos++;
            uint cur_idx = ctx.ctrl_top - 1u;
            FeCtrlFrame frame = ctx.ctrl_stack[cur_idx];
            st.local_count = uint(frame.saved_locals);
            st.temp_top = st.local_count;
            fe_reclaim_uf(st, ctx.ctrl_stack, ctx.ctrl_top);

            if (frame.kind == FE_CTRL_FN) {
                ctx.ctrl_top--;
                bool ends_with_ret = (st.pc > 0u) && (
                    ((scratch_code[st.code_base + st.pc - 1u] & 0xFFUL) == OP_RET) ||
                    ((scratch_code[st.code_base + st.pc - 1u] & 0xFFUL) == OP_RET_VOID)
                );
                if (!ends_with_ret) {
                    fe_emit(st, encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0));
                }
            } else if (frame.kind == FE_CTRL_BLOCK) {
                if ((frame.flags & 2) != 0 && frame.target_reg != 0xFF && frame.slot_reg != 0xFF) {
                    fe_emit(st, encode_insn(OP_STORE64, uint(frame.slot_reg), uint(frame.target_reg), 0u, 0));
                }
                ctx.ctrl_top--;
                if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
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
                if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                    st.pos++;
                }
            } else if (frame.kind == FE_CTRL_MATCH_ARM) {
                uint parent_match = frame.aux_u32;
                if (ctx.if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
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
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COMMA) st.pos++;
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
                if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                    st.pos++;
                }
            } else if (frame.kind == FE_CTRL_IF) {
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_ELSE) {
                    if (ctx.if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    FePatchItem ep;
                    ep.ctrl_idx = cur_idx;
                    ep.jmp_pc = st.pc;
                    ctx.if_end_patches[ctx.if_end_top++] = ep;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                    fe_patch_jmp(st, frame.false_jmp_pc, st.pc);
                    st.pos++; // consume `else`

                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_IF) {
                        uint eif_tok = st.pos;
                        st.pos++; // consume `if`
                        uchar pre_if_locals = uchar(st.local_count);
                        uint new_false = fe_parse_cond_or_let(st, eif_tok);
                        if (st.error_code != ERR_NONE) break;
                        ctx.ctrl_stack[cur_idx].false_jmp_pc = new_false;
                        ctx.ctrl_stack[cur_idx].saved_locals = pre_if_locals;
                    } else {
                        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                            fe_set_err(st, ERR_SYNTAX, st.pos);
                            break;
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
                    if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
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
                if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                    st.pos++;
                }
            }
            continue;
        }


        // --- `let [mut] (name | _ | (a, b, ...) | Struct { ... }) [: T] = rhs;` ---
        if (k == TOK_KW_LET) {
            fe_stmt_let(st, ctx);
            continue;
        }

        // --- `return [expr];` ---
        if (k == TOK_KW_RETURN) {
            uint ret_tok = st.pos;
            st.pos++;

            // Check if returning from inside an inline block-body closure!
            int cl_ctrl_idx = -1;
            for (uint ci = 0u; ci < ctx.ctrl_top; ci++) {
                if (ctx.ctrl_stack[ci].kind == FE_CTRL_CLOSURE_INLINE) cl_ctrl_idx = int(ci);
            }

            if (st.pos < st.end_tok && (tokens[st.pos].kind == TOK_SEMI || tokens[st.pos].kind == TOK_RBRACE)) {
                if (cl_ctrl_idx >= 0) {
                    if (ctx.if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, ret_tok); break; }
                    FePatchItem ep;
                    ep.ctrl_idx = uint(cl_ctrl_idx);
                    ep.jmp_pc = st.pc;
                    ctx.if_end_patches[ctx.if_end_top++] = ep;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                } else {
                    fe_emit(st, encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0));
                }
                if (tokens[st.pos].kind == TOK_SEMI) st.pos++;
            } else if (cl_ctrl_idx < 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_IF) {
                uint if_tok = st.pos;
                st.pos++; // consume `if`
                uchar pre_if_locals = uchar(st.local_count);
                uint false_jmp = fe_parse_cond_or_let(st, if_tok);
                if (st.error_code != ERR_NONE) break;
                if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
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
            } else if (cl_ctrl_idx < 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MATCH) {
                st.pos++; // consume `match`
                FeVal scrut = fe_parse_expr(st, true);
                if (st.error_code != ERR_NONE) break;
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `{`
                if (st.local_count + 2u >= FE_MAX_LOCALS || ctx.ctrl_top >= FE_MAX_CTRL_STACK) {
                    fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                    break;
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
                       ((st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_LOOP) ||
                        (st.pos + 3u < st.end_tok && tokens[st.pos].kind == TOK_APOSTROPHE &&
                         tokens[st.pos + 1u].kind == TOK_IDENT && tokens[st.pos + 2u].kind == TOK_COLON &&
                         tokens[st.pos + 3u].kind == TOK_KW_LOOP))) {
                if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                uint ret_loop_lbl = 0u;
                if (tokens[st.pos].kind == TOK_APOSTROPHE) {
                    ret_loop_lbl = tokens[st.pos + 1u].data;
                    st.pos += 3u;
                }
                st.pos++; // consume `loop`
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                    fe_set_err(st, ERR_SYNTAX, st.pos);
                    break;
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
                continue;
            } else if (cl_ctrl_idx < 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_LBRACE) {
                if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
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
                continue;
            } else if (cl_ctrl_idx < 0 &&
                       fe_try_enter_block_closure(st, ctx.ctrl_stack, ctx.ctrl_top, 0xFF, 0xFF, 1, 1, 0xFF, 0)) {
                continue;
            } else {
                FeVal rv = fe_parse_expr(st, false);
                if (st.error_code != ERR_NONE) break;
                if (cl_ctrl_idx >= 0) {
                    FeCtrlFrame clf = ctx.ctrl_stack[cl_ctrl_idx];
                    if (clf.target_reg != 0xFF) {
                        if (clf.target_tv != 0xFF) {
                            fe_uf_unify_desc(st, clf.target_tv, rv.ty, ret_tok);
                            if (st.error_code != ERR_NONE) break;
                            rv = fe_coerce_to_slice(st, fe_uf_resolve(st, clf.target_tv), rv, st.temp_top);
                        }
                        if (fe_ty_is_aggregate(rv.ty) && rv.is_fresh == 0) {
                            uint sz = fe_type_byte_size(rv.ty, structs, enums);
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
                    if (ctx.if_end_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, ret_tok); break; }
                    FePatchItem ep;
                    ep.ctrl_idx = uint(cl_ctrl_idx);
                    ep.jmp_pc = st.pc;
                    ctx.if_end_patches[ctx.if_end_top++] = ep;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                } else {
                    fe_emit_return(st, rv, ret_tok);
                }
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
            }
            continue;
        }

        // --- `if [let] ... { ... }` ---
        if (k == TOK_KW_IF) {
            uint if_tok = st.pos;
            st.pos++;
            uchar pre_if_locals = uchar(st.local_count);
            uint false_jmp = fe_parse_cond_or_let(st, if_tok);
            if (st.error_code != ERR_NONE) break;
            if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            FeCtrlFrame parent = ctx.ctrl_stack[ctx.ctrl_top - 1u];
            FeCtrlFrame cf;
            cf.kind = FE_CTRL_IF;
            cf.saved_locals = pre_if_locals;
            cf.is_tail = parent.is_tail;
            cf.target_reg = parent.target_reg;
            cf.target_tv = parent.target_tv;
            cf.expect_semi = 0;
            cf.aux_reg = 0;
            cf.aux_reg2 = 0xFF;
            cf.slot_reg = 0xFF;
            cf.flags = 0;
            cf.loop_start_pc = 0u;
            cf.false_jmp_pc = false_jmp;
            cf.aux_u32 = 0u;
            cf.aux_u32_2 = 0u;
            cf.covered_mask = 0u;
            ctx.ctrl_stack[ctx.ctrl_top++] = cf;
            continue;
        }

        // --- `match scrut { ... }` (statement or tail expression) ---
        if (k == TOK_KW_MATCH) {
            st.pos++;
            FeVal scrut = fe_parse_expr(st, true);
            if (st.error_code != ERR_NONE) break;
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `{`

            if (st.local_count + 2u >= FE_MAX_LOCALS || ctx.ctrl_top >= FE_MAX_CTRL_STACK) {
                fe_set_err(st, ERR_STACK_OVERFLOW, st.pos);
                break;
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

            FeCtrlFrame parent = ctx.ctrl_stack[ctx.ctrl_top - 1u];
            FeCtrlFrame mf;
            mf.kind = FE_CTRL_MATCH;
            mf.saved_locals = saved_locals;
            mf.is_tail = parent.is_tail;
            mf.target_reg = parent.target_reg;
            mf.target_tv = parent.target_tv;
            mf.expect_semi = 0;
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
            continue;
        }

        // --- Optional loop label `'lbl: (while | loop | for)` ---
        uint pending_loop_lbl = 0u;
        if (k == TOK_APOSTROPHE && st.pos + 3u < st.end_tok &&
            tokens[st.pos + 1u].kind == TOK_IDENT && tokens[st.pos + 2u].kind == TOK_COLON &&
            (tokens[st.pos + 3u].kind == TOK_KW_WHILE || tokens[st.pos + 3u].kind == TOK_KW_LOOP || tokens[st.pos + 3u].kind == TOK_KW_FOR)) {
            pending_loop_lbl = tokens[st.pos + 1u].data;
            st.pos += 3u;
            k = tokens[st.pos].kind;
        }

        // --- `while [let] ... { ... }` ---
        if (k == TOK_KW_WHILE) {
            uint while_tok = st.pos;
            st.pos++;
            uint loop_start = st.pc;
            uchar pre_while_locals = uchar(st.local_count);
            uint exit_jmp = fe_parse_cond_or_let(st, while_tok);
            if (st.error_code != ERR_NONE) break;
            if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            FeCtrlFrame wf;
            wf.kind = FE_CTRL_WHILE;
            wf.saved_locals = pre_while_locals;
            wf.is_tail = 0;
            wf.target_reg = 0xFF;
            wf.target_tv = 0xFF;
            wf.expect_semi = 0;
            wf.aux_reg = 0; wf.aux_reg2 = 0xFF; wf.slot_reg = 0xFF; wf.flags = 0;
            wf.loop_start_pc = loop_start;
            wf.false_jmp_pc = exit_jmp;
            wf.aux_u32 = 0u; wf.aux_u32_2 = 0u; wf.covered_mask = pending_loop_lbl;
            ctx.ctrl_stack[ctx.ctrl_top++] = wf;
            continue;
        }

        // --- `loop { ... }` (statement or tail expression) ---
        if (k == TOK_KW_LOOP) {
            st.pos++;
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                fe_set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            // Check whether this `loop { ... }` is the tail expression of its enclosing frame.
            uint lq = st.pos + 1u;
            uint ld = 1u;
            while (lq < st.end_tok && ld > 0u) {
                uint lqk = tokens[lq].kind;
                if (lqk == TOK_LBRACE) ld++;
                else if (lqk == TOK_RBRACE) ld--;
                lq++;
            }
            bool is_tail_loop = (ld == 0u && lq < st.end_tok && tokens[lq].kind == TOK_RBRACE);
            FeCtrlFrame parent_f = ctx.ctrl_stack[ctx.ctrl_top - 1u];
            st.pos++; // consume `{`
            if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            FeCtrlFrame lf;
            lf.kind = FE_CTRL_LOOP;
            lf.saved_locals = uchar(st.local_count);
            lf.is_tail = is_tail_loop ? parent_f.is_tail : 0;
            lf.target_reg = is_tail_loop ? parent_f.target_reg : 0xFF;
            lf.target_tv = is_tail_loop ? parent_f.target_tv : 0xFF;
            lf.expect_semi = 0;
            lf.aux_reg = 0; lf.aux_reg2 = 0xFF; lf.slot_reg = 0xFF; lf.flags = 0;
            lf.loop_start_pc = st.pc;
            lf.false_jmp_pc = 0u;
            lf.aux_u32 = 0u; lf.aux_u32_2 = 0u; lf.covered_mask = pending_loop_lbl;
            ctx.ctrl_stack[ctx.ctrl_top++] = lf;
            continue;
        }


        // --- `for (pat) in (range | col | col.iter() | ...) { ... }` ---
        if (k == TOK_KW_FOR) {
            fe_stmt_for(st, ctx, pending_loop_lbl);
            continue;
        }

        // --- `break ['lbl] [expr];` / `continue ['lbl];` (strictly forward-striding search!) ---
        if (k == TOK_KW_BREAK || k == TOK_KW_CONTINUE) {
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
                break;
            }
            if (k == TOK_KW_BREAK) {
                bool emitted_ret = false;
                if (st.pos < st.end_tok && tokens[st.pos].kind != TOK_SEMI &&
                    tokens[st.pos].kind != TOK_RBRACE && tokens[st.pos].kind != TOK_COMMA) {
                    FeVal bv = fe_parse_expr(st, false);
                    if (st.error_code != ERR_NONE) break;
                    FeCtrlFrame lf = ctx.ctrl_stack[loop_idx];
                    if (lf.target_reg != 0xFF) {
                        if (lf.target_tv != 0xFF) {
                            fe_uf_unify_desc(st, lf.target_tv, bv.ty, btok);
                            if (st.error_code != ERR_NONE) break;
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
                    if (ctx.break_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, btok); break; }
                    FePatchItem bp;
                    bp.ctrl_idx = uint(loop_idx);
                    bp.jmp_pc = st.pc;
                    ctx.break_patches[ctx.break_top++] = bp;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                }
            } else {
                if (ctx.ctrl_stack[loop_idx].kind == FE_CTRL_FOR) {
                    if (ctx.cont_top >= FE_MAX_PATCHES) { fe_set_err(st, ERR_STACK_OVERFLOW, btok); break; }
                    FePatchItem cp;
                    cp.ctrl_idx = uint(loop_idx);
                    cp.jmp_pc = st.pc;
                    ctx.cont_patches[ctx.cont_top++] = cp;
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                } else {
                    int rel = int(ctx.ctrl_stack[loop_idx].loop_start_pc) - int(st.pc);
                    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, rel));
                }
            }
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
            continue;
        }

        // --- Bare nested block `{ ... }` (supports tail-value blocks like `dbg!(x)` or `vec![...]`) ---
        if (k == TOK_LBRACE) {
            // Check whether this block is the tail expression of its enclosing frame (next token after `}` is `}`).
            uint bq = st.pos + 1u;
            uint bd = 1u;
            while (bq < st.end_tok && bd > 0u) {
                uint bqk = tokens[bq].kind;
                if (bqk == TOK_LBRACE) bd++;
                else if (bqk == TOK_RBRACE) bd--;
                bq++;
            }
            bool is_tail_blk = (bd == 0u && bq < st.end_tok && tokens[bq].kind == TOK_RBRACE);
            FeCtrlFrame parent_f = ctx.ctrl_stack[ctx.ctrl_top - 1u];
            st.pos++;
            if (ctx.ctrl_top >= FE_MAX_CTRL_STACK) { fe_set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            FeCtrlFrame bf;
            bf.kind = FE_CTRL_BLOCK;
            bf.saved_locals = uchar(st.local_count);
            bf.is_tail = is_tail_blk ? parent_f.is_tail : 0;
            bf.target_reg = is_tail_blk ? parent_f.target_reg : 0xFF;
            bf.target_tv = is_tail_blk ? parent_f.target_tv : 0xFF;
            bf.expect_semi = 0;
            bf.aux_reg = 0; bf.aux_reg2 = 0xFF; bf.slot_reg = 0xFF; bf.flags = 0;
            bf.loop_start_pc = 0u; bf.false_jmp_pc = 0u;
            bf.aux_u32 = 0u; bf.aux_u32_2 = 0u; bf.covered_mask = 0u;
            ctx.ctrl_stack[ctx.ctrl_top++] = bf;
            continue;
        }


        // --- General Assignment Statement: `lhs (= | += | -= | ...) rhs;` ---
        uint alu_op = 0u;
        uint assign_pos = fe_find_stmt_assign(st, alu_op);
        if (assign_pos != 0xFFFFFFFFu) {
            fe_stmt_assign(st, ctx, assign_pos, alu_op);
            continue;
        }

        // --- Block-body closure call statement / tail expression (`cl(args...);` or `cl(args...)`) ---
        {
            FeCtrlFrame cur_f = ctx.ctrl_stack[ctx.ctrl_top - 1u];
            // Check whether call is followed by `;` (statement -> no tail) or `}` (tail -> forward frame target!)
            if (st.pos + 1u < st.end_tok && tokens[st.pos].kind == TOK_IDENT &&
                tokens[st.pos + 1u].kind == TOK_LPAREN &&
                fe_find_closure(st, tokens[st.pos].data) >= 0 &&
                st.closures[fe_find_closure(st, tokens[st.pos].data)].is_block != 0u) {
                uint sp = st.pos + 2u;
                uint sd = 1u;
                while (sp < st.end_tok && sd > 0u) {
                    uint spk = tokens[sp].kind;
                    if (spk == TOK_LPAREN || spk == TOK_LBRACKET || spk == TOK_LBRACE) sd++;
                    else if (spk == TOK_RPAREN || spk == TOK_RBRACKET || spk == TOK_RBRACE) sd--;
                    sp++;
                }
                bool is_stmt_semi = (sp < st.end_tok && tokens[sp].kind == TOK_SEMI);
                uchar cl_tgt = is_stmt_semi ? 0xFF : cur_f.target_reg;
                uchar cl_tv  = is_stmt_semi ? 0xFF : cur_f.target_tv;
                uchar cl_tl  = is_stmt_semi ? 0 : cur_f.is_tail;
                if (fe_try_enter_block_closure(st, ctx.ctrl_stack, ctx.ctrl_top, cl_tgt, cl_tv, cl_tl, is_stmt_semi ? 1 : 0, 0xFF, 0)) {
                    continue;
                }
            }
        }

        // --- Expression statement (`expr;`) or tail expression (`expr` right before `}`) ---
        uint expr_tok = st.pos;
        FeVal ev = fe_parse_expr(st, false);
        if (st.error_code != ERR_NONE) break;

        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
            st.pos++;
        } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_RBRACE) {
            FeCtrlFrame frame = ctx.ctrl_stack[ctx.ctrl_top - 1u];
            if (frame.target_reg != 0xFF) {
                if (frame.target_tv != 0xFF) {
                    fe_uf_unify_desc(st, frame.target_tv, ev.ty, expr_tok);
                    if (st.error_code != ERR_NONE) break;
                    ev = fe_coerce_to_slice(st, fe_uf_resolve(st, frame.target_tv), ev, st.temp_top);
                }
                if (fe_ty_is_aggregate(ev.ty) && ev.is_fresh == 0) {
                    uint sz = fe_type_byte_size(ev.ty, structs, enums);
                    uchar tmp = fe_alloc_temp(st);
                    fe_emit(st, encode_insn(OP_ALLOCA, uint(tmp), 0u, 0u, int(sz)));
                    fe_emit_memcpy_qwords(st, tmp, 0u, ev.reg, 0u, sz);
                    fe_emit(st, encode_insn(OP_MOV, uint(frame.target_reg), uint(tmp), 0u, 0));
                } else if (ev.reg != frame.target_reg) {
                    fe_emit(st, encode_insn(OP_MOV, uint(frame.target_reg), uint(ev.reg), 0u, 0));
                }
            } else if (frame.is_tail != 0) {
                fe_emit_return(st, ev, expr_tok);
            }
        } else {
            fe_set_err(st, ERR_SYNTAX, st.pos);
            break;
        }
    }

    FnCompileResult res;
    res.code_len = (st.error_code == ERR_NONE) ? st.pc : 0u;
    res.max_regs = st.max_regs;
    res.error_code = st.error_code;
    res.error_tok = st.error_tok;
    results[fid] = res;
}

// ============================================================================
// Stage C: Parallel Pack & Relocate (1 GPU thread per final instruction)
// ============================================================================

kernel void fe_extract_code_lens(
    device const FnCompileResult* results   [[buffer(0)]],
    device uint*                  code_lens [[buffer(1)]],
    constant uint&                num_fns   [[buffer(2)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;
    code_lens[fid] = results[fid].code_len;
}

kernel void fe_pack_and_relocate(
    device const uint*  fn_code_offsets [[buffer(0)]],
    device const uint*  scratch_offsets [[buffer(1)]],
    device const ulong* scratch_code    [[buffer(2)]],
    device ulong*       final_code      [[buffer(3)]],
    constant uint&      num_fns         [[buffer(4)]],
    constant uint&      total_insns     [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_insns) return;

    uint lo = 0u;
    uint hi = num_fns;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (fn_code_offsets[mid] <= gid) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    uint f = lo - 1u;
    uint local_pc = gid - fn_code_offsets[f];
    ulong insn = scratch_code[scratch_offsets[f] + local_pc];

    if ((insn & 0xFFUL) == OP_CALL) {
        uint callee_id = uint(insn >> 32);
        uint callee_pc = fn_code_offsets[callee_id];
        insn = (insn & 0xFFFFFFFFUL) | (ulong(callee_pc) << 32);
    }

    final_code[gid] = insn;
}
